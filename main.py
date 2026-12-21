"""E-Commerce Image Treatment: product photo -> 1100x1100 white-background
image with a permanent local link. Local AI only (BiRefNet + SAM); no paid API.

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
HOME = ROOT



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


load_keys(HOME / "keys.env")

import pipeline  # noqa: E402
import upscale  # noqa: E402
from storage import LocalStorage  # noqa: E402

VERSION = "0.1"
DATA = Path(os.environ.get("DATA_DIR", HOME / "dados"))
ORIG = DATA / "originais"
ORIG.mkdir(parents=True, exist_ok=True)
MAX_BYTES = 25 * 1024 * 1024

# Finished images are saved here and the app serves them at /i/<name>.
storage = LocalStorage(DATA / "imagens", os.environ.get("PUBLIC_BASE_URL", ""))

# Local AI only. "caixa" (Mark the product, SAM) is set by the reprocess call.
METHOD = "auto_ia_local"
METHOD_LABEL = "Local AI (BiRefNet)"


def check_method(method: str):
    if method != METHOD:
        raise HTTPException(400, "only the local AI is available in this version")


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
for col in ("diag", "mode", "url", "enhanced", "prev_link"):
    if col not in [c[1] for c in db.execute("pragma table_info(jobs)")]:
        db.execute(f"alter table jobs add column {col} text")
if not storage.base_url:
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
            if j.get("enhanced") == "1":
                # optional, per image: AI upscaler (may invent small text, so a
                # person turns it on and compares; see /enhance)
                img = upscale.enhance(img, pipeline.CANVAS)
            box = json.loads(j["box"]) if j.get("box") else None
            out, chk = pipeline.process(img, j["method"], box)
            buf = io.BytesIO()
            out.save(buf, "JPEG", quality=92, optimize=True)
            # new name every time: an old link never changes under anyone
            name = f"{slug(j.get('sku'))}{uuid.uuid4().hex[:12]}.jpg"
            link = storage.save(name, buf.getvalue())
            q("update jobs set status='pronto', path=?, review=?, seconds=?, link=? "
              "where id=?",
              chk.path, int(chk.needs_review), round(chk.seconds, 2), link, job_id)
        except Exception as e:  # keep the worker alive
            q("update jobs set status='erro', error=? where id=?", str(e)[:300], job_id)
        finally:
            work.task_done()


# Fetch pool: downloads the photo (when it came as a link) and runs the
# diagnosis (no AI, ~0.1 s). Several at once, because downloads wait on the
# network. "check" jobs stop there; "process" jobs go on to the worker.
fetch: queue.Queue[str] = queue.Queue()
FETCHERS = int(os.environ.get("DOWNLOADS_AT_ONCE", "4"))


def fetcher():
    while True:
        job_id = fetch.get()
        try:
            j = row(job_id)
            p = ORIG / job_id
            if not p.exists():
                p.write_bytes(_download_bytes(j["url"] or j["source"]))
            img = ImageOps.exif_transpose(Image.open(p))
            img.load()
            d = pipeline.diagnose(img)
            if j.get("mode") == "check":
                q("update jobs set diag=?, status='analisado' where id=?", json.dumps(d), job_id)
            else:
                q("update jobs set diag=?, status='fila' where id=?", json.dumps(d), job_id)
                work.put(job_id)
        except Exception as e:
            q("update jobs set status='erro', error=? where id=?", str(e)[:300], job_id)
        finally:
            fetch.task_done()


for r in q("select id from jobs where status='baixar' order by created"):
    fetch.put(r["id"])
for r in q("select id from jobs where status in ('fila','processando') order by created"):
    work.put(r["id"])
threading.Thread(target=worker, daemon=True).start()
for _ in range(max(1, FETCHERS)):
    threading.Thread(target=fetcher, daemon=True).start()

# ---------------------------------------------------------------------- app
app = FastAPI(title="E-Commerce Image Treatment")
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


def _new_job(source: str, method: str, sku: str, mode: str = "process",
             data: bytes | None = None, url: str | None = None) -> str:
    """Insert a job; the fetch pool downloads/diagnoses it, then the worker."""
    if data is not None:
        try:
            Image.open(io.BytesIO(data)).verify()
        except Exception:
            raise HTTPException(400, f"not a valid image: {source}")
    elif not url or not url.startswith(("http://", "https://")):
        raise HTTPException(400, f"invalid link: {url}")
    job_id = uuid.uuid4().hex
    if data is not None:
        (ORIG / job_id).write_bytes(data)
    q("insert into jobs(id, created, source, method, status, sku, mode, url) "
      "values(?,?,?,?, 'baixar',?,?,?)",
      job_id, time.time(), source, method, sku, mode, url)
    fetch.put(job_id)
    return job_id


def _download_bytes(url: str) -> bytes:
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"invalid link: {url}")
    try:
        r = requests.get(url, timeout=30, stream=True,
                         headers={"User-Agent": "Mozilla/5.0 (E-Commerce-Image-Treatment)"})
        r.raise_for_status()
        data = r.raw.read(MAX_BYTES + 1, decode_content=True)
    except requests.HTTPError as e:
        raise ValueError(f"could not download the photo (HTTP {e.response.status_code})")
    except requests.RequestException as e:
        raise ValueError(f"could not download the photo ({type(e).__name__})")
    if len(data) > MAX_BYTES:
        raise ValueError("image larger than 25 MB")
    try:
        Image.open(io.BytesIO(data)).verify()
    except Exception:
        raise ValueError("the link is not an image")
    return data


def check_mode(mode: str) -> str:
    if mode not in ("process", "check"):
        raise HTTPException(400, "mode must be process or check")
    return mode


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/config")
def config():
    # average of the last finished AI images, for the time estimate on screen
    r = q("select avg(seconds) s from (select seconds from jobs where status='pronto' "
          "and path like 'ia_local%' order by created desc limit 20)")
    return {"method": METHOD_LABEL, "storage": "local", "version": VERSION,
            "avg_ai_seconds": round(r[0]["s"], 1) if r and r[0]["s"] else None}


@app.get("/api/models")
def models_status():
    """Local AI models: ready, missing, downloading (with bytes) or error."""
    import models
    return models.status()


@app.post("/api/models/{key}/download")
def models_download(key: str):
    import models
    if key not in models.MODELS:
        raise HTTPException(404, "unknown model")
    models.start(key)
    return {"ok": True}


@app.post("/api/jobs")
async def create_jobs(method: str = Form(METHOD), items: str = Form("[]"), mode: str = Form("process"),
                      files: list[UploadFile] = File(default=[])):
    """items: JSON list, one per image, in queue order:
    {"file": <index in files>, "sku": "..."} or {"url": "...", "sku": "..."}
    Every image needs its SKU_NAME."""
    check_method(method)
    check_mode(mode)
    try:
        entries = json.loads(items)
        assert isinstance(entries, list)
    except Exception:
        raise HTTPException(400, "invalid image list")
    if not entries:
        raise HTTPException(400, "no images sent")
    for e in entries:  # all-or-nothing check before anything is queued
        clean_sku(e.get("sku", ""))
    ids, errors = [], []
    for e in entries:
        sku = clean_sku(e.get("sku", ""))
        try:
            if "file" in e:
                f = files[int(e["file"])]
                data = await f.read(MAX_BYTES + 1)
                if len(data) > MAX_BYTES:
                    raise HTTPException(400, f"image larger than 25 MB: {f.filename}")
                ids.append(_new_job(f.filename or "file", method, sku, mode, data=data))
            else:
                u = str(e.get("url", "")).strip()
                ids.append(_new_job(u, method, sku, mode, url=u))
        except HTTPException as ex:
            errors.append(f"{sku}: {ex.detail}")
        except (IndexError, ValueError):
            errors.append(f"{sku}: file missing from the upload")
    return {"ids": ids, "errors": errors}


@app.get("/api/jobs")
def list_jobs(request: Request, limit: int = 120, filter: str = "all"):
    where, args = _filter_sql(filter)
    rows = q(f"select * from jobs {where} order by created desc limit ?", *args, min(limit, 1000))
    return [dict(r) | {"link": full_link(request, r["link"]), "prev_link": full_link(request, r["prev_link"]),
                       "diag": json.loads(r["diag"]) if r["diag"] else None,
                       "has_original": (ORIG / r["id"]).exists()} for r in rows]


ACTIONS = ("none", *pipeline.CHECKS)


def _filter_sql(f: str):
    if f == "rev":
        return "where status='pronto' and review=1", []
    if f == "fila":
        return "where status in ('baixar','fila','processando')", []
    if f == "attn":
        return "where status='erro' or (status='pronto' and review=1)", []
    if f in ("erro", "pronto", "analisado"):
        return "where status=?", [f]
    if f in ACTIONS:
        return "where json_extract(diag,'$.action')=?", [f]
    return "", []


@app.get("/api/summary")
def summary():
    """Counts for the whole history (the list itself only loads a page)."""
    st = {r["status"]: r["n"] for r in q("select status, count(*) n from jobs group by status")}
    ac = {r["a"]: r["n"] for r in q("select json_extract(diag,'$.action') a, count(*) n "
                                    "from jobs where diag is not null group by a")}
    wt = {r["a"]: r["n"] for r in q("select json_extract(diag,'$.action') a, count(*) n "
                                    "from jobs where status='analisado' group by a")}
    rev = q("select count(*) n from jobs where status='pronto' and review=1")[0]["n"]
    ai = q("select count(*) n from jobs where status='analisado' and json_extract(diag,'$.level')='full'")[0]["n"]
    return {"status": st, "actions": {a: ac.get(a, 0) for a in ACTIONS},
            "waiting": {a: wt.get(a, 0) for a in ACTIONS},
            "waiting_ai": ai,
            "review": rev, "total": sum(st.values())}


@app.post("/api/import")
async def import_csv(file: UploadFile = File(...), mode: str = Form("check"), limit: int = Form(0)):
    """Spreadsheet saved as CSV with a SKU_NAME column and a link column.
    The header names are found by content; ',' ';' and TAB all work."""
    check_mode(mode)
    raw = await file.read(50 * 1024 * 1024)
    text = raw.decode("utf-8-sig", errors="replace")
    try:
        sep = csv.Sniffer().sniff(text[:5000], delimiters=",;\t").delimiter
    except csv.Error:
        sep = ","
    # only the separator comes from the sniffer: its quote guess breaks names
    # with "" inside (Plug "P" ... 5,7 X 2,6 Cm)
    rows = [r for r in csv.reader(io.StringIO(text), delimiter=sep) if any(c.strip() for c in r)]
    if not rows:
        raise HTTPException(400, "the file is empty")
    head = [c.strip().lower() for c in rows[0]]
    has_head = not any(c.startswith("http") for c in head)
    body = rows[1:] if has_head else rows
    # link column: the one with most http values; SKU: a header with "sku"/"name", else the other
    url_col = max(range(len(rows[0])), key=lambda i: sum(1 for r in body[:200] if len(r) > i and r[i].strip().startswith("http")))
    sku_col = next((i for i, c in enumerate(head) if has_head and i != url_col and ("sku" in c or "name" in c or "nome" in c)),
                   next((i for i in range(len(rows[0])) if i != url_col), None))
    if sku_col is None:
        raise HTTPException(400, "could not find the SKU_NAME column")
    if limit > 0:
        body = body[:limit]
    ids, errors = [], []
    for n, r in enumerate(body, start=2 if has_head else 1):
        sku = " ".join((r[sku_col] if len(r) > sku_col else "").split())[:150]
        u = (r[url_col] if len(r) > url_col else "").strip()
        if not sku or not u:
            errors.append(f"line {n}: SKU_NAME or link missing")
            continue
        try:
            ids.append(_new_job(u, METHOD, sku, mode, url=u))
        except HTTPException as ex:
            errors.append(f"line {n}: {ex.detail}")
    return {"added": len(ids), "errors": errors[:50], "error_count": len(errors)}


@app.post("/api/process-checked")
def process_checked(which: str = Form("needs_fix")):
    """Send analysed images on to processing.
    which = needs_fix (everything except "already meets the SOP") | all | an action name."""
    if which == "all":
        rows = q("select id from jobs where status='analisado' order by created")
    elif which == "needs_fix":
        rows = q("select id from jobs where status='analisado' and "
                 "json_extract(diag,'$.action')!='none' order by created")
    elif which in ACTIONS:
        rows = q("select id from jobs where status='analisado' and "
                 "json_extract(diag,'$.action')=? order by created", which)
    else:
        raise HTTPException(400, "unknown option")
    for r in rows:
        q("update jobs set mode='process', status='fila', error=null where id=?", r["id"])
        work.put(r["id"])
    return {"queued": len(rows)}


@app.post("/api/jobs/{job_id}/reprocess")
def reprocess(job_id: str, method: str = Form(METHOD), box: str = Form("")):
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
    if not (ORIG / job_id).exists():  # the download had failed: try it again
        q("update jobs set method=?, mode='process', status='baixar', error=null where id=?", method, job_id)
        fetch.put(job_id)
        return {"ok": True}
    q("update jobs set method=?, mode='process', status='fila', error=null where id=?", method, job_id)
    work.put(job_id)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/sku")
def set_sku(job_id: str, sku: str = Form(...)):
    # fixes the record; a link already generated keeps its file name
    row(job_id)
    q("update jobs set sku=? where id=?", clean_sku(sku), job_id)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/enhance")
def enhance(job_id: str):
    """Redo this image with the AI upscaler. The current result stays on disk
    (prev_link) so "Undo" brings it back without reprocessing."""
    j = row(job_id)
    if j["status"] != "pronto":
        raise HTTPException(400, "process the image first")
    q("update jobs set enhanced='1', prev_link=?, status='fila', error=null where id=?",
      j["link"], job_id)
    work.put(job_id)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/unenhance")
def unenhance(job_id: str):
    j = row(job_id)
    if j["enhanced"] != "1":
        raise HTTPException(400, "this image is not enhanced")
    if j["status"] in ("fila", "processando"):
        raise HTTPException(400, "wait for the image to finish")
    if j["prev_link"]:
        q("update jobs set enhanced=null, link=prev_link, prev_link=null, status='pronto' "
          "where id=?", job_id)
    else:  # no earlier result kept: reprocess without the upscaler
        q("update jobs set enhanced=null, status='fila' where id=?", job_id)
        work.put(job_id)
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
    rows = q("select id, link from jobs where status not in ('baixar','fila','processando')")
    files = 0
    for r in rows:
        (ORIG / r["id"]).unlink(missing_ok=True)
        if delete_images == "1" and r["link"]:
            name = r["link"].rsplit("/", 1)[-1]
            try:
                storage.delete(name)
                files += 1
            except Exception:
                pass  # missing file: the record still goes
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
STATUS_EN = {"baixar": "downloading", "fila": "queued", "processando": "processing",
             "pronto": "done", "erro": "error", "analisado": "checked"}


@app.get("/api/export.csv")
def export(request: Request):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["SKU_NAME", "link", "source", "status", "needs_review", "summary", "main_problem",
                "basic_standard", "higher_standard",
                "square", "background", "centre", "resolution", "margin_tight", "margin_wide",
                "plan", "error"])
    for r in q("select * from jobs order by created"):
        d = json.loads(r["diag"]) if r["diag"] else {}
        cell = lambda k: (("ok" if d[k]["ok"] else "-" if d[k]["ok"] is None else "FIX") + f" ({d[k]['info']})") if k in d else ""
        w.writerow([r["sku"] or "", full_link(request, r["link"]) or "", r["source"], STATUS_EN.get(r["status"], r["status"]),
                    "yes" if r["review"] else "", d.get("summary", ""), d.get("action", ""),
                    {True: "pass", False: "fail"}.get(d.get("standards", {}).get("basic"), ""),
                    {True: "pass", False: "fail"}.get(d.get("standards", {}).get("higher"), ""),
                    cell("square"), cell("background"), cell("center"), cell("resolution"),
                    cell("margin_tight"), cell("margin_wide"), " > ".join(d.get("plan", [])), r["error"] or ""])
    return Response("﻿" + buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=links.csv"})


@app.get("/i/{name}")
def serve(name: str):
    p = storage.path(Path(name).name)
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=31536000, immutable"})
