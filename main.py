"""Web app: product photo -> 1100x1100 white-background image with a permanent link.

Run:  start.bat (Windows) or ./start.sh
"""
from __future__ import annotations

import base64
import json
import csv
import io
import os
import queue
import secrets
import sqlite3
import threading
import time
import re
import unicodedata
import uuid
from pathlib import Path

import requests
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps

ROOT = Path(__file__).parent


def load_keys(path: Path):
    """Read KEY=value lines from keys.env (easier than Windows env vars)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if v.strip():
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


load_keys(ROOT / "keys.env")

import pipeline  # noqa: E402
from storage import LocalStorage, make_storage

ROOT = Path(__file__).parent
DATA = Path(os.environ.get("DATA_DIR", ROOT / "dados"))
ORIG = DATA / "originais"
ORIG.mkdir(parents=True, exist_ok=True)
MAX_BYTES = 25 * 1024 * 1024

storage = make_storage(DATA)

# What the screen offers. The paid API only shows when its key is set.
# The screen offers only these two. Both keep the
# white-background shortcut (no AI when the photo is already on white).
METHODS = {
    "auto_ia_local": "Local AI BiRefNet (free)",
    "auto_ia_api": "Photoroom AI (paid)",
}

# Older methods stay in pipeline.py, switched off here. Add one back to
# METHODS to show it again: "auto_texto" (SKU_NAME guided), "auto_gemini",
# "ia_local", "sem_recorte", "sem_ia".


def available_methods() -> dict[str, str]:
    m = dict(METHODS)
    if not os.environ.get("PHOTOROOM_API_KEY"):
        m["auto_ia_api"] = "Photoroom AI (paid) - key missing"
    return m


def check_method(method: str):
    if method not in METHODS:
        raise HTTPException(400, "method not available")
    if method == "auto_ia_api" and not os.environ.get("PHOTOROOM_API_KEY"):
        raise HTTPException(400, "Photoroom: key missing. Paste the key into PHOTOROOM_API_KEY in "
                                 "keys.env (create it at https://app.photoroom.com/api-dashboard) "
                                 "and restart the server.")


# ------------------------------------------------------------------ database
_db_lock = threading.Lock()
db = sqlite3.connect(DATA / "jobs.db", check_same_thread=False)
db.row_factory = sqlite3.Row
db.execute("""create table if not exists jobs(
  id text primary key, created real, source text, method text,
  status text, path text, review integer, seconds real,
  link text, error text)""")
if "box" not in [c[1] for c in db.execute("pragma table_info(jobs)")]:
    db.execute("alter table jobs add column box text")
if "sku" not in [c[1] for c in db.execute("pragma table_info(jobs)")]:
    db.execute("alter table jobs add column sku text")
if "notes" not in [c[1] for c in db.execute("pragma table_info(jobs)")]:
    db.execute("alter table jobs add column notes text")  # optional instructions
if isinstance(storage, LocalStorage) and not storage.base_url:
    # links saved by older versions with a fixed http://localhost:8000
    db.execute("update jobs set link=substr(link, length('http://localhost:8000')+1) "
               "where link like 'http://localhost:8000/i/%'")
db.commit()


def full_link(request: Request, link: str | None) -> str | None:
    if link and link.startswith("/"):
        return str(request.base_url).rstrip("/") + link
    return link


def q(sql: str, *args):
    with _db_lock:
        cur = db.execute(sql, args)
        db.commit()
        return cur.fetchall()


def row(job_id: str) -> dict:
    r = q("select * from jobs where id=?", job_id)
    if not r:
        raise HTTPException(404, "not found")
    return dict(r[0])


# ------------------------------------------------------------------- worker
# One image at a time: BiRefNet uses ~8 GB of RAM on CPU.
work: queue.Queue[str] = queue.Queue()


def worker():
    while True:
        job_id = work.get()
        try:
            j = row(job_id)
            q("update jobs set status='processando', error=null where id=?", job_id)
            img = Image.open(ORIG / job_id)
            img = ImageOps.exif_transpose(img)  # phone photos come rotated
            box = json.loads(j["box"]) if j.get("box") else None
            out, chk = pipeline.process(img, j["method"], box, j.get("sku"), j.get("notes"))
            buf = io.BytesIO()
            out.save(buf, "JPEG", quality=92, optimize=True)
            # new name every time: an old link never changes under anyone
            name = f"{slug(j.get('sku'))}{uuid.uuid4().hex[:12]}.jpg"
            link = storage.save(name, buf.getvalue())
            q("update jobs set status='pronto', path=?, review=?, seconds=?, link=? where id=?",
              chk.path, int(chk.needs_review), round(chk.seconds, 2), link, job_id)
        except Exception as e:  # keep the worker alive
            q("update jobs set status='erro', error=? where id=?", str(e)[:300], job_id)
        finally:
            work.task_done()


for r in q("select id from jobs where status in ('fila','processando') order by created"):
    work.put(r["id"])
threading.Thread(target=worker, daemon=True).start()

# ---------------------------------------------------------------------- app
app = FastAPI(title="Product images")
PASSWORD = os.environ.get("APP_PASSWORD")


@app.middleware("http")
async def password(request: Request, call_next):
    # optional shared password for a server on the internet; /i/ stays public
    if PASSWORD and not request.url.path.startswith("/i/"):
        auth = request.headers.get("authorization", "")
        ok = False
        if auth.startswith("Basic "):
            try:
                _, _, pw = base64.b64decode(auth[6:]).decode().partition(":")
                ok = secrets.compare_digest(pw, PASSWORD)
            except Exception:
                ok = False
        if not ok:
            return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="images"'})
    return await call_next(request)


def slug(text: str | None) -> str:
    """SKU name -> safe file-name prefix, e.g. 'Cama Pet 60x60' -> 'cama-pet-60x60-'."""
    t = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    t = re.sub(r"[^a-zA-Z0-9]+", "-", t).strip("-").lower()[:60].rstrip("-")
    return f"{t}-" if t else ""


def clean_sku(sku: str) -> str:
    sku = " ".join((sku or "").split())
    if not sku:
        raise HTTPException(400, "fill in the SKU_NAME of every image")
    if len(sku) > 150:
        raise HTTPException(400, "SKU_NAME is longer than 150 characters")
    return sku


def clean_notes(notes) -> str:
    notes = " ".join(str(notes or "").split())
    if len(notes) > 300:
        raise HTTPException(400, "Instructions are longer than 300 characters")
    return notes


def _new_job(data: bytes, source: str, method: str, sku: str, notes: str = "") -> str:
    try:
        Image.open(io.BytesIO(data)).verify()
    except Exception:
        raise HTTPException(400, f"not a valid image: {source}")
    job_id = uuid.uuid4().hex
    (ORIG / job_id).write_bytes(data)
    q("insert into jobs(id, created, source, method, status, sku, notes) values(?,?,?,?, 'fila',?,?)",
      job_id, time.time(), source, method, sku, notes or None)
    work.put(job_id)
    return job_id


def _download(url: str) -> bytes:
    if not url.startswith(("http://", "https://")):
        raise HTTPException(400, f"invalid link: {url}")
    try:
        r = requests.get(url, timeout=30, stream=True)
        r.raise_for_status()
        data = r.raw.read(MAX_BYTES + 1, decode_content=True)
    except requests.RequestException as e:
        raise HTTPException(400, f"could not download {url} ({type(e).__name__})")
    if len(data) > MAX_BYTES:
        raise HTTPException(400, f"image larger than 25 MB: {url}")
    return data


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/config")
def config():
    return {"methods": available_methods(),
            "storage": storage.kind}


@app.post("/api/jobs")
async def create_jobs(method: str = Form("auto_ia_local"), items: str = Form("[]"),
                      files: list[UploadFile] = File(default=[])):
    """items: JSON list, one per image, in queue order:
    {"file": <index in files>, "sku": "...", "notes": "..."} or {"url": "...", "sku": "..."}
    "notes" (Instructions) is optional.
    Every image needs its SKU_NAME."""
    check_method(method)
    try:
        entries = json.loads(items)
        assert isinstance(entries, list)
    except Exception:
        raise HTTPException(400, "invalid image list")
    if not entries:
        raise HTTPException(400, "no images sent")
    for e in entries:  # all-or-nothing check before anything is queued
        clean_sku(e.get("sku", ""))
        clean_notes(e.get("notes"))
    ids, errors = [], []
    for e in entries:
        sku = clean_sku(e.get("sku", ""))
        notes = clean_notes(e.get("notes"))
        try:
            if "file" in e:
                f = files[int(e["file"])]
                data = await f.read(MAX_BYTES + 1)
                if len(data) > MAX_BYTES:
                    raise HTTPException(400, f"image larger than 25 MB: {f.filename}")
                ids.append(_new_job(data, f.filename or "file", method, sku, notes))
            else:
                u = str(e.get("url", "")).strip()
                ids.append(_new_job(_download(u), u, method, sku, notes))
        except HTTPException as ex:
            errors.append(f"{sku}: {ex.detail}")
        except (IndexError, ValueError):
            errors.append(f"{sku}: file missing from the upload")
    return {"ids": ids, "errors": errors}


@app.get("/api/jobs")
def list_jobs(request: Request, limit: int = 300):
    rows = q("select * from jobs order by created desc limit ?", min(limit, 1000))
    return [dict(r) | {"link": full_link(request, r["link"])} for r in rows]


@app.post("/api/jobs/{job_id}/reprocess")
def reprocess(job_id: str, method: str = Form(...), box: str = Form("")):
    row(job_id)
    if method == "caixa":
        # box = "x1,y1,x2,y2" as fractions of the image (0-1)
        try:
            b = [min(1.0, max(0.0, float(v))) for v in box.split(",")]
            assert len(b) == 4
        except Exception:
            raise HTTPException(400, "invalid marked area")
        q("update jobs set box=? where id=?", json.dumps(b), job_id)
    else:
        check_method(method)
    q("update jobs set method=?, status='fila', error=null where id=?", method, job_id)
    work.put(job_id)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/sku")
def set_sku(job_id: str, sku: str = Form(...), notes: str | None = Form(None)):
    # fixes the record; a link already generated keeps its file name
    row(job_id)
    q("update jobs set sku=? where id=?", clean_sku(sku), job_id)
    if notes is not None:
        q("update jobs set notes=? where id=?", clean_notes(notes) or None, job_id)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/ok")
def approve(job_id: str):
    row(job_id)
    q("update jobs set review=0 where id=?", job_id)
    return {"ok": True}


@app.delete("/api/jobs/{job_id}")
def delete(job_id: str):
    # removes it from the list only; a link already handed out keeps working
    row(job_id)
    q("delete from jobs where id=?", job_id)
    (ORIG / job_id).unlink(missing_ok=True)
    return {"ok": True}


@app.post("/api/clear")
def clear_history(delete_images: str = Form("0")):
    """Clear the whole list. Queued/processing images stay (the worker is
    using them). Final images are kept unless delete_images=1, because their
    links may already be in a delivery spreadsheet."""
    rows = q("select id, link from jobs where status not in ('fila','processando')")
    files = 0
    for r in rows:
        (ORIG / r["id"]).unlink(missing_ok=True)
        if delete_images == "1" and r["link"]:
            name = r["link"].rsplit("/", 1)[-1]
            try:
                (_local if r["link"].startswith("/i/") else storage).delete(name)
                files += 1
            except Exception:
                pass  # missing file or R2 hiccup: the record still goes
        q("delete from jobs where id=?", r["id"])
    kept = q("select count(*) n from jobs")[0]["n"]
    return {"removed": len(rows), "images_deleted": files, "kept_in_queue": kept}


@app.get("/api/jobs/{job_id}/original")
def original(job_id: str):
    p = ORIG / job_id
    if not p.exists():
        raise HTTPException(404)
    img = ImageOps.exif_transpose(Image.open(p)).convert("RGBA")
    img.thumbnail((900, 900))
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    buf = io.BytesIO()
    Image.alpha_composite(bg, img).convert("RGB").save(buf, "JPEG", quality=85)
    return Response(buf.getvalue(), media_type="image/jpeg",
                    headers={"Cache-Control": "max-age=86400"})


# Status values stay in Portuguese inside the database (older records use them).
STATUS_EN = {"fila": "queued", "processando": "processing", "pronto": "done", "erro": "error"}


@app.get("/api/export.csv")
def export(request: Request):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["SKU_NAME", "instructions", "link", "source", "status", "needs_review", "method"])
    for r in q("select * from jobs order by created"):
        w.writerow([r["sku"] or "", r["notes"] or "", full_link(request, r["link"]) or "", r["source"], STATUS_EN.get(r["status"], r["status"]),
                    "yes" if r["review"] else "", r["method"]])
    return Response("﻿" + buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=links.csv"})


# Always served: images saved locally before switching to R2 keep their links.
_local = storage if isinstance(storage, LocalStorage) else LocalStorage(DATA / "imagens", "")


@app.get("/i/{name}")
def serve(name: str):
    p = _local.path(Path(name).name)
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=31536000, immutable"})
