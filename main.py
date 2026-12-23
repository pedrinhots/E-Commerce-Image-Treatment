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
for col in ("diag", "mode", "url", "enhanced", "prev_link",
            "steps", "steps_own", "done", "result", "undo"):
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


def job_steps(j: dict) -> dict:
    """The choices saved with the image (older images: the defaults)."""
    if j.get("steps"):
        return pipeline.clean_steps(json.loads(j["steps"]))
    return pipeline.clean_steps({"enhance": "on"} if j.get("enhanced") == "1" else None)


def marked_box(j: dict):
    return json.loads(j["box"]) if j.get("method") == "caixa" and j.get("box") else None


def save_image(j: dict, img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92, optimize=True)
    # new name every time: an old link never changes under anyone
    return storage.save(f"{slug(j.get('sku'))}{uuid.uuid4().hex[:12]}.jpg", buf.getvalue())


def worker():
    while True:
        job_id = work.get()
        try:
            j = row(job_id)
            q("update jobs set status='processando', error=null where id=?", job_id)
            img = Image.open(ORIG / job_id)
            img = ImageOps.exif_transpose(img)  # phone photos come rotated
            diag = json.loads(j["diag"]) if j.get("diag") else pipeline.diagnose(img)
            res = pipeline.process(img, job_steps(j), marked_box(j), diag)
            link = save_image(j, res.image)
            # the AI upscaler can invent small text: keep the version without
            # it (compare / undo) and always ask a person to check
            plain = save_image(j, res.plain) if res.plain else None
            done = {"steps": res.done, "suggest_mark": res.suggest_mark, "review": res.review}
            q("update jobs set status='pronto', path=?, review=?, seconds=?, link=?, prev_link=?, enhanced=?, "
              "done=?, diag=?, result=? where id=?",
              res.path, int(res.review or plain is not None), round(res.seconds, 2), link, plain,
              "1" if plain else None, json.dumps(done), json.dumps(diag), json.dumps(res.check), job_id)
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
            if row(job_id)["mode"] == "check":  # read again: the user may have clicked Process
                q("update jobs set diag=?, status='analisado' where id=?", json.dumps(d), job_id)
            else:
                q("update jobs set diag=?, status='fila' where id=?", json.dumps(d), job_id)
                work.put(job_id)
        except Exception as e:
            q("update jobs set status='erro', error=? where id=?", str(e)[:300], job_id)
        finally:
            fetch.task_done()


def fill_results():
    """Images finished by an older version: write down what was applied and
    check the final image, so their cards also show the result."""
    for r in q("select * from jobs where status='pronto' and result is null and diag is not null"):
        try:
            diag, path = json.loads(r["diag"]), r["path"] or ""
            need, review, margin = pipeline.needs(diag), r["review"] or 0, None
            if r["done"]:
                done = json.loads(r["done"])
                if "closer" not in done["steps"] and need["closer"] is not False and r["link"]:
                    p = storage.path(r["link"].rsplit("/", 1)[-1])
                    if p.exists():
                        with Image.open(p) as im:
                            margin = pipeline.measured_margin(im)
            else:  # before the treatment steps: always enlarged to the 50 px margin
                steps = (["mark"] if path == "caixa" else ["background"] if path.startswith("ia_local") or path == "quadro_inteiro"
                         else ["clean"] if diag.get("clean") else [])
                steps += ["closer"] if need["closer"] else []
                steps += ["enhance"] if r["enhanced"] == "1" else ["low"] if need["enhance"] else []
                done = {"steps": steps + ["auto"], "suggest_mark": None, "review": bool(review)}
            if path == "quadro_inteiro" and not done["review"]:
                done["review"], review = True, 1  # now always checked by a person
            q("update jobs set result=?, done=?, review=? where id=?",
              json.dumps(pipeline.check_result(path, need["background"], margin)), json.dumps(done), review, r["id"])
        except Exception as e:  # one odd record must not stop the app
            print(f"could not check the result of {r['id']}: {e}")


fill_results()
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


def parse_steps(text: str) -> dict | None:
    """Form field: {"background": "auto|on|off", "closer": ..., "enhance": ...}.
    Empty = not sent."""
    if not text:
        return None
    try:
        v = json.loads(text)
        assert isinstance(v, dict)
        return pipeline.clean_steps(v)
    except Exception:
        raise HTTPException(400, "invalid treatment steps")


def _new_job(source: str, method: str, sku: str, mode: str = "process",
             data: bytes | None = None, url: str | None = None, steps: dict | None = None) -> str:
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
    q("insert into jobs(id, created, source, method, status, sku, mode, url, steps) "
      "values(?,?,?,?, 'baixar',?,?,?,?)",
      job_id, time.time(), source, method, sku, mode, url, json.dumps(pipeline.clean_steps(steps)))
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
                      steps: str = Form(""), files: list[UploadFile] = File(default=[])):
    """items: JSON list, one per image, in queue order:
    {"file": <index in files>, "sku": "..."} or {"url": "...", "sku": "..."}
    Every image needs its SKU_NAME."""
    check_method(method)
    check_mode(mode)
    chosen = parse_steps(steps)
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
                ids.append(_new_job(f.filename or "file", method, sku, mode, data=data, steps=chosen))
            else:
                u = str(e.get("url", "")).strip()
                ids.append(_new_job(u, method, sku, mode, url=u, steps=chosen))
        except HTTPException as ex:
            errors.append(f"{sku}: {ex.detail}")
        except (IndexError, ValueError):
            errors.append(f"{sku}: file missing from the upload")
    return {"ids": ids, "errors": errors}


def _view(j: dict) -> dict:
    """What the card needs: diagnosis, choices, and the plan for them."""
    diag = json.loads(j["diag"]) if j["diag"] else None
    steps, marked = job_steps(j), marked_box(j) is not None
    done = json.loads(j["done"]) if j["done"] else None
    if diag:
        keys = done["steps"] if done and j["status"] == "pronto" else pipeline.plan(diag, steps, marked)
        diag["plan"] = [pipeline.STEPS[k] for k in keys]
        diag["needs"] = pipeline.needs(diag)
    result = None
    if j["status"] == "pronto" and j["result"]:
        enhanced = j["enhanced"] == "1"
        result = pipeline.result_view(json.loads(j["result"]), diag, enhanced, bool(j["review"]),
                                      enhanced or bool(done and done["review"]))
    offers = [k for k in OFFERS if j.pop(f"up_{k}", 0)]
    past = json.loads(j["undo"]) if j["undo"] else []
    undo = {"link": past[-1]["link"], "only_enhance": _only_enhanced(j)} if past else None
    return j | {"diag": diag, "steps": steps, "marked": marked, "done": done, "result": result,
                "offers": offers, "undo": undo}


@app.get("/api/jobs")
def list_jobs(request: Request, limit: int = 120, filter: str = "all"):
    where, args = _filter_sql(filter)
    rows = q(f"select *, {OFFER_COLS} from jobs {where} order by created desc limit ?", *args, min(limit, 1000))
    out = []
    for r in rows:
        v = _view(dict(r))
        if v["undo"]:
            v["undo"]["link"] = full_link(request, v["undo"]["link"])
        out.append(v | {"link": full_link(request, r["link"]), "prev_link": full_link(request, r["prev_link"]),
                        "has_original": (ORIG / r["id"]).exists()})
    return out


ACTIONS = ("none", *pipeline.CHECKS)


def _in_group(a: str) -> str:
    """SQL: the original photo fails this check. A photo with several problems
    is in several groups. "none" = it passes every check. a is one of ACTIONS."""
    return "json_extract(diag,'$.action')='none'" if a == "none" else f"json_extract(diag,'$.{a}.ok')=0"


# Optional steps that could still improve a finished image. They are offered
# (tiles, cards), never run by themselves; the user can always go back.
_ran = lambda step: f"exists(select 1 from json_each(jobs.done,'$.steps') where value='{step}')"
OFFERS = {
    "enhance": "json_extract(diag,'$.resolution.ok')=0 and coalesce(enhanced,'')!='1'",
    "background": f"json_extract(result,'$.background.ok')=0 and method!='caixa' and not {_ran('background')}",
    "closer": "json_extract(result,'$.margin_wide.ok')=0",
    "mark": "json_extract(done,'$.suggest_mark') is not null and method!='caixa'",
}
OFFERS = {k: f"(status='pronto' and coalesce({v},0))" for k, v in OFFERS.items()}
OFFER_COLS = ", ".join(f"{v} as up_{k}" for k, v in OFFERS.items())
TILE_OFFERS = {"resolution": ["enhance"], "background": ["background", "mark"], "margin_wide": ["closer"]}


def _group_counts(where: str = "1") -> dict:
    cols = ", ".join(f"sum({_in_group(a)}) as {a}" for a in ACTIONS)
    r = q(f"select {cols} from jobs where diag is not null and {where}")[0]
    return {a: r[a] or 0 for a in ACTIONS}


def _filter_sql(f: str):
    if f == "rev":
        return "where status='pronto' and review=1", []
    if f == "fila":
        return "where status in ('baixar','fila','processando')", []
    if f == "attn":
        return "where status='erro' or (status='pronto' and review=1)", []
    if f == "ready":
        return "where status='pronto' and review=0", []
    if f.startswith("up_") and f[3:] in OFFERS:
        return f"where {OFFERS[f[3:]]}", []
    if f in ("erro", "pronto", "analisado"):
        return "where status=?", [f]
    if f in ACTIONS:
        return f"where {_in_group(f)}", []
    return "", []


@app.get("/api/summary")
def summary():
    """Counts for the whole history (the list itself only loads a page)."""
    st = {r["status"]: r["n"] for r in q("select status, count(*) n from jobs group by status")}
    rev = q("select count(*) n from jobs where status='pronto' and review=1")[0]["n"]
    ai = q("select count(*) n from jobs where status='analisado' and json_extract(diag,'$.level')='full'")[0]["n"]
    own = q("select count(*) n from jobs where status='analisado' and steps_own='1'")[0]["n"]
    up = q("select " + ", ".join(f"sum({v}) as {k}" for k, v in OFFERS.items()) + " from jobs")[0]
    tile = q("select " + ", ".join(f"sum({_in_group(t)} and ({' or '.join(OFFERS[k] for k in ks)})) as {t}"
                                   for t, ks in TILE_OFFERS.items()) + " from jobs where diag is not null")[0]
    return {"offers": {k: up[k] or 0 for k in OFFERS}, "tile_offers": {t: tile[t] or 0 for t in TILE_OFFERS},
            "last_batch": len(_last_batch()),
            "status": st, "actions": _group_counts(),  # one photo can be in several
            "checked": q("select count(*) n from jobs where diag is not null")[0]["n"],
            "waiting": _group_counts("status='analisado'"),
            "to_check": _group_counts("status='pronto' and review=1"),
            "ready": _group_counts("status='pronto' and review=0"),  # original problem -> treated and ready
            "waiting_ai": ai, "waiting_own": own,
            "review": rev, "total": sum(st.values())}


@app.post("/api/import")
async def import_csv(file: UploadFile = File(...), mode: str = Form("check"), limit: int = Form(0),
                     steps: str = Form("")):
    """Spreadsheet saved as CSV with a SKU_NAME column and a link column.
    The header names are found by content; ',' ';' and TAB all work."""
    check_mode(mode)
    chosen = parse_steps(steps)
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
            ids.append(_new_job(u, METHOD, sku, mode, url=u, steps=chosen))
        except HTTPException as ex:
            errors.append(f"line {n}: {ex.detail}")
    return {"added": len(ids), "errors": errors[:50], "error_count": len(errors)}


@app.post("/api/process-checked")
def process_checked(which: str = Form("needs_fix"), steps: str = Form("")):
    """Send analysed images on to processing. steps = choices for the batch;
    images with their own choices (made on the card) keep them.
    which = needs_fix (everything except "already OK") | all | an action name."""
    chosen = parse_steps(steps)
    if which == "all":
        rows = q("select id from jobs where status='analisado' order by created")
    elif which == "needs_fix":
        rows = q("select id from jobs where status='analisado' and "
                 "json_extract(diag,'$.action')!='none' order by created")
    elif which in ACTIONS:
        rows = q("select id from jobs where status='analisado' and "
                 f"{_in_group(which)} order by created")
    else:
        raise HTTPException(400, "unknown option")
    for r in rows:
        if chosen:
            q("update jobs set steps=? where id=? and steps_own is null", json.dumps(chosen), r["id"])
        _enqueue(r["id"])
    return {"queued": len(rows)}


# ------------------------------------------------------------- going back
# Every change to a finished image keeps the version before it (the image file
# is never overwritten), so going back is instant and works for every step.
VERSION_COLS = ("path", "review", "seconds", "link", "prev_link", "enhanced", "done", "result",
                "steps", "steps_own", "method", "box")


def _choices(j) -> tuple:
    return job_steps(j), marked_box(j)


def _keep_version(before: dict, batch: str | None):
    """before = the row before the new choices were saved."""
    if before["status"] != "pronto" or _choices(before) == _choices(row(before["id"])):
        return
    v = {c: before[c] for c in VERSION_COLS} | {"batch": batch}
    past = json.loads(before["undo"]) if before["undo"] else []
    q("update jobs set undo=? where id=?", json.dumps(past + [v]), before["id"])


def _go_back(j: dict):
    past = json.loads(j["undo"]) if j["undo"] else []
    if not past:
        raise HTTPException(400, "there is no earlier version of this image")
    if j["status"] not in ("pronto", "erro"):
        raise HTTPException(400, "wait for the image to finish")
    v = past.pop()
    q(f"update jobs set {', '.join(c + '=?' for c in VERSION_COLS)}, status='pronto', error=null, "
      "undo=? where id=?", *(v[c] for c in VERSION_COLS), json.dumps(past) if past else None, j["id"])


def _only_enhanced(j: dict) -> bool:
    """The last change was just turning the AI upscaler on."""
    past = json.loads(j["undo"]) if j["undo"] else []
    if not past or j["enhanced"] != "1" or past[-1]["enhanced"] == "1":
        return False
    (s1, b1), (s2, b2) = _choices(past[-1]), _choices(j)
    return b1 == b2 and s1 | {"enhance": ""} == s2 | {"enhance": ""}


def _last_batch() -> list[dict]:
    """Images whose latest change came from the most recent batch, except the
    ones a person already accepted with "Looks good"."""
    rows = [dict(r) for r in q("select * from jobs where undo is not null and status in ('pronto','erro')")]
    tops = {r["id"]: json.loads(r["undo"])[-1].get("batch") for r in rows}
    newest = max((b for b in tops.values() if b), default=None)

    def accepted(r):
        flagged = r["enhanced"] == "1" or (r["done"] and json.loads(r["done"])["review"])
        return r["status"] == "pronto" and flagged and not r["review"]
    return [r for r in rows if newest and tops[r["id"]] == newest and not accepted(r)]


def _improve(job_id: str, step: str, batch: str | None = None):
    j = row(job_id)
    q("update jobs set steps=?, steps_own='1' where id=?", json.dumps(job_steps(j) | {step: "on"}), job_id)
    _keep_version(j, batch)
    _enqueue(job_id)


def _batch_id() -> str:
    return f"{time.time():017.6f}"  # sorts by time


@app.post("/api/improve")
def improve_all(step: str = Form(...)):
    """An offered step, on every finished image it is offered for."""
    if step not in ("background", "closer"):  # the upscaler can invent text: one image at a time
        raise HTTPException(400, "this step is used one image at a time")
    rows, batch = q(f"select id from jobs where {OFFERS[step]} order by created"), _batch_id()
    for r in rows:
        _improve(r["id"], step, batch)
    return {"queued": len(rows)}


@app.post("/api/undo-batch")
def undo_batch():
    rows = _last_batch()
    for r in rows:
        _go_back(r)
    return {"restored": len(rows)}


@app.post("/api/jobs/{job_id}/undo")
def undo(job_id: str):
    _go_back(row(job_id))
    return {"ok": True}


def _enqueue(job_id: str):
    """(Re)process with the choices saved in the row."""
    st = row(job_id)["status"]
    if st == "baixar":  # still downloading: it goes on by itself afterwards
        q("update jobs set mode='process' where id=?", job_id)
    elif not (ORIG / job_id).exists():  # the download had failed: try it again
        q("update jobs set mode='process', status='baixar', error=null where id=?", job_id)
        fetch.put(job_id)
    else:
        q("update jobs set mode='process', status='fila', error=null where id=?", job_id)
        if st != "fila":  # already in the queue: it reads the new choices
            work.put(job_id)


@app.post("/api/apply-steps")
def apply_steps(steps: str = Form(...), filter: str = Form("all")):
    """Batch choices for images already in the list (the filter on screen),
    processed or not. Replaces the choices made image by image; a rectangle
    drawn with "Mark the product" stays."""
    chosen = parse_steps(steps)
    where, args = _filter_sql(filter)
    rows, batch = q(f"select id from jobs {where} order by created", *args), _batch_id()
    for r in rows:
        before = row(r["id"])
        q("update jobs set steps=?, steps_own=null where id=?", json.dumps(chosen), r["id"])
        _keep_version(before, batch)
        _enqueue(r["id"])
    return {"queued": len(rows)}


@app.post("/api/jobs/{job_id}/reprocess")
def reprocess(job_id: str, method: str = Form(""), box: str = Form(""), steps: str = Form("")):
    """steps = choices for this image only (empty: keep them).
    method: caixa + box = mark the product; auto_ia_local = drop the mark."""
    before = row(job_id)
    chosen = parse_steps(steps)
    if method == "caixa":
        # box = "x1,y1,x2,y2" as fractions of the image (0-1)
        try:
            b = [min(1.0, max(0.0, float(v))) for v in box.split(",")]
            assert len(b) == 4
        except Exception:
            raise HTTPException(400, "invalid marked area")
        q("update jobs set box=? where id=?", json.dumps(b), job_id)
    elif method:
        check_method(method)
    if method:
        q("update jobs set method=? where id=?", method, job_id)
    if chosen:
        q("update jobs set steps=?, steps_own='1' where id=?", json.dumps(chosen), job_id)
    _keep_version(before, None)
    _enqueue(job_id)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/sku")
def set_sku(job_id: str, sku: str = Form(...)):
    # fixes the record; a link already generated keeps its file name
    row(job_id)
    q("update jobs set sku=? where id=?", clean_sku(sku), job_id)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/improve")
def improve(job_id: str, step: str = Form(...)):
    """Button on the card: turn an offered step on for this image."""
    if step not in pipeline.OPTIONAL:
        raise HTTPException(400, "unknown treatment step")
    if row(job_id)["status"] != "pronto":
        raise HTTPException(400, "process the image first")
    _improve(job_id, step)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/unenhance")
def unenhance(job_id: str):
    """Back to the version without the upscaler (kept on disk: instant)."""
    j = row(job_id)
    if j["enhanced"] != "1":
        raise HTTPException(400, "this image is not enhanced")
    if j["status"] in ("fila", "processando"):
        raise HTTPException(400, "wait for the image to finish")
    if _only_enhanced(j):  # the version before it is exactly what is wanted
        _go_back(j)
        return {"ok": True}
    steps = json.dumps(job_steps(j) | {"enhance": "off"})
    if j["prev_link"]:
        done = json.loads(j["done"]) if j["done"] else {}
        if done:
            done["steps"] = [k for k in done["steps"] if k != "enhance"]
        q("update jobs set enhanced=null, link=prev_link, prev_link=null, status='pronto', "
          "steps=?, steps_own='1', done=?, review=? where id=?",
          steps, json.dumps(done) if done else None, int(done.get("review", j["review"] or 0)), job_id)
    else:  # no earlier result kept: reprocess without the upscaler
        q("update jobs set enhanced=null, steps=?, steps_own='1' where id=?", steps, job_id)
        _enqueue(job_id)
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
    rows = q("select id, link, prev_link, undo from jobs where status not in ('baixar','fila','processando')")
    files = 0
    for r in rows:
        (ORIG / r["id"]).unlink(missing_ok=True)
        # prev_link = the version without the AI upscaler, kept to compare
        old = [v[c] for v in json.loads(r["undo"] or "[]") for c in ("link", "prev_link")]
        for link in {r["link"], r["prev_link"], *old} if delete_images == "1" else ():
            if not link:
                continue
            try:
                storage.delete(link.rsplit("/", 1)[-1])
                files += link == r["link"]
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


RESULT_EN = {"ready": "ready", "approved": "approved by a person", "review": "to review",
             "problem": "still has a problem"}


@app.get("/api/export.csv")
def export(request: Request):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["SKU_NAME", "link", "source", "status", "needs_review", "summary", "main_problem",
                "basic_standard", "higher_standard",
                "square", "background", "centre", "resolution", "margin_tight", "margin_wide",
                "treatment", "error", "result", "issues_fixed", "still_open"])
    for r in q("select * from jobs order by created"):
        v = _view(dict(r))
        d, res = v["diag"] or {}, v["result"] or {}
        names = lambda ks: ", ".join(pipeline.LABELS[k] for k in ks)
        cell = lambda k: (("ok" if d[k]["ok"] else "-" if d[k]["ok"] is None else "FIX") + f" ({d[k]['info']})") if k in d else ""
        w.writerow([r["sku"] or "", full_link(request, r["link"]) or "", r["source"], STATUS_EN.get(r["status"], r["status"]),
                    "yes" if r["review"] else "", d.get("summary", ""), d.get("action", ""),
                    {True: "pass", False: "fail"}.get(d.get("standards", {}).get("basic"), ""),
                    {True: "pass", False: "fail"}.get(d.get("standards", {}).get("higher"), ""),
                    cell("square"), cell("background"), cell("center"), cell("resolution"),
                    cell("margin_tight"), cell("margin_wide"), " > ".join(d.get("plan", [])), r["error"] or "",
                    RESULT_EN.get(res.get("state"), ""), names(res.get("fixed", [])),
                    names(k for k in pipeline.CHECKS if res.get("checks", {}).get(k, {}).get("ok") is False)])
    return Response("﻿" + buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=links.csv"})


@app.get("/i/{name}")
def serve(name: str):
    p = storage.path(Path(name).name)
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=31536000, immutable"})
