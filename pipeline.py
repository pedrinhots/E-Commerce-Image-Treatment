"""Product image -> 1100x1100 pure-white e-commerce main image.

Background removal is pluggable (see REMOVERS). Composition (trim, fit,
center, white canvas) is the same for every remover.
"""
from __future__ import annotations

import io
import os
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

CANVAS = 1100      # final size (px)
SUBJECT = 1000     # max product box inside the canvas -> 50 px margin each side
ALPHA_CUT = 20     # alpha below this counts as background when trimming


# ---------------------------------------------------------------- removers
# Each remover takes an RGB(A) PIL image and returns an RGBA image whose
# alpha channel is the product mask.

def remove_none(img: Image.Image) -> Image.Image:
    """No AI: flood-fill the background colour from the image borders.

    Works only when the background is close to a single flat colour.
    """
    rgb = np.asarray(img.convert("RGB")).astype(np.int16)
    h, w, _ = rgb.shape
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg = np.median(border, axis=0)
    dist = np.abs(rgb - bg).max(axis=2)
    near_bg = dist < 18
    labels, _ = ndimage.label(near_bg)
    edge_labels = np.unique(np.concatenate(
        [labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    edge_labels = edge_labels[edge_labels != 0]
    background = np.isin(labels, edge_labels)
    # soften the edge a little so it does not look cut with scissors
    alpha = (~background).astype(np.float32)
    alpha = ndimage.gaussian_filter(alpha, 0.8)
    a = (alpha * 255).clip(0, 255).astype(np.uint8)
    out = img.convert("RGBA")
    out.putalpha(Image.fromarray(a))
    return out


_sessions: dict[str, object] = {}


def _rembg(model: str):
    def run(img: Image.Image) -> Image.Image:
        from rembg import new_session, remove
        if model not in _sessions:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            # without this the CPU memory arena grows to ~14 GB on BiRefNet
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
            _sessions[model] = new_session(model, sess_opts=opts)
        return remove(img.convert("RGB"), session=_sessions[model])
    run.__name__ = f"rembg_{model}"
    return run


def remove_box(img: Image.Image, box: tuple[float, float, float, float],
               strict: bool = False) -> Image.Image:
    """The user marks the product with a rectangle (fractions 0-1).

    For scenes with several objects (a dog on a pet bed) the salient-object
    models pick the wrong one. SAM segments whatever is inside the box; a
    3x3 grid of extra clicks inside the box makes it keep every part, and
    the union of those masks becomes the product.
    """
    from rembg import new_session
    if "sam" not in _sessions:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.enable_cpu_mem_arena = False
        _sessions["sam"] = new_session("sam", sess_opts=opts)
    rgb = img.convert("RGB")
    w, h = rgb.size
    x1, y1, x2, y2 = (int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h))
    x1, x2 = sorted((max(0, x1), min(w, x2)))
    y1, y2 = sorted((max(0, y1), min(h, y2)))
    if x2 - x1 < 8 or y2 - y1 < 8:
        raise ValueError("marked area is too small")
    prepared = _sessions["sam"].prepare_image(rgb)  # encode once, prompt many
    rect = {"type": "rectangle", "label": 1, "data": [x1, y1, x2, y2]}
    masks = [np.asarray(prepared.predict(sam_prompt=[rect])[0]) > 127]
    for fx in (0.3, 0.5, 0.7):
        for fy in (0.3, 0.5, 0.7):
            pt = {"type": "point", "label": 1,
                  "data": [int(x1 + fx * (x2 - x1)), int(y1 + fy * (y2 - y1))]}
            masks.append(np.asarray(prepared.predict(sam_prompt=[rect, pt])[0]) > 127)
    if strict:
        # automatic (loose) box: SAM may answer with the floor or the wall.
        # Keep the candidates whose outline matches the box best.
        def fit(mm):
            ys, xs = np.where(mm)
            if not len(xs):
                return 0.0
            bx = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
            ix = max(0, min(bx[2], x2) - max(bx[0], x1)) * max(0, min(bx[3], y2) - max(bx[1], y1))
            ua = (bx[2] - bx[0]) * (bx[3] - bx[1]) + (x2 - x1) * (y2 - y1) - ix
            return ix / ua if ua else 0.0
        def border(mm):  # floors and walls run into the photo's edges
            return float(np.concatenate([mm[0], mm[-1], mm[:, 0], mm[:, -1]]).mean())
        scores = [fit(mm) - 2 * max(0.0, border(mm) - 0.08) for mm in masks]
        best = max(scores)
        masks = [mm for mm, sc in zip(masks, scores) if sc >= best - 0.05]
    m = np.logical_or.reduce(masks)
    inside = np.zeros_like(m)
    inside[y1:y2, x1:x2] = True
    m = ndimage.binary_fill_holes(m & inside)
    lab, n = ndimage.label(m)  # drop specks
    if n:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, [i + 1 for i, v in enumerate(sizes) if v >= 0.02 * sizes.max()])
    a = ndimage.gaussian_filter(m.astype(np.float32), 0.8)
    out = rgb.convert("RGBA")
    out.putalpha(Image.fromarray((a * 255).clip(0, 255).astype(np.uint8)))
    return out


def _photoroom_error(r) -> str:
    msgs = {401: "invalid key (check PHOTOROOM_API_KEY)",
            402: "no credits left, or the plan does not include this feature",
            403: "the key's plan does not include this feature (SKU text needs the Plus plan; set PHOTOROOM_USE_SKU=0 for the Basic plan)",
            429: "limite de chamadas atingido (no modo teste: 100 por dia)"}
    return "Photoroom: " + msgs.get(r.status_code, f"error {r.status_code}: {r.text[:150]}")


def remove_api_photoroom(img: Image.Image, sku: str | None = None,
                         notes: str | None = None) -> Image.Image:
    """Paid AI: Photoroom (needs PHOTOROOM_API_KEY; a key starting with
    "sandbox_" is the free test mode, results carry a watermark).

    With a SKU_NAME and PHOTOROOM_USE_SKU=1 (default) it calls the Image
    Editing API v2 with text-guided segmentation: the SKU is turned into
    English ("Cama pet" -> "pet bed") and sent as segmentation.prompt, plus
    keepSalientObject so the main subject stays too (dog on the bed).
    The optional Instructions field ("keep only the bed, remove the dog")
    adds what to keep to the prompt, what to remove to
    segmentation.negativePrompt, and "only"/anything to remove turns off
    keepSalientObject. Instructions always use v2/edit.
    That is the Plus plan (US$0.10/img). PHOTOROOM_USE_SKU=0 uses the plain
    Remove Background API (Basic plan, US$0.02/img) and ignores the SKU.

    PHOTOROOM_LAYOUT=photoroom (opt-in, for comparison) asks Photoroom for the
    finished SOP image in the same call: 1100x1100, white, centred, 50 px
    padding (always v2/edit, so always the Plus price). Default "app": the
    app does that layout itself, same as for the free method.
    Lighting, shadow, beautify and upscale are never asked for: they change
    the product, and the SOP wants it preserved.

    remove.bg was the first choice, but its self-serve API shut down on
    1 Dec 2026 (moving into Canva).
    """
    import requests
    key = os.environ.get("PHOTOROOM_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Photoroom: PHOTOROOM_API_KEY is missing")
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "PNG")
    data = buf.getvalue()
    use_sku = os.environ.get("PHOTOROOM_USE_SKU", "1").strip() != "0"
    prompt = None
    if use_sku and sku:
        from textbox import to_english
        prompt = to_english(sku)
        if prompt == "product":  # word not in the list: let Photoroom decide
            prompt = None
    keep, drop, only = [], [], False
    if notes and notes.strip():
        from textbox import parse_instructions
        keep, drop, only = parse_instructions(notes)
        if keep:
            prompt = ", ".join(keep if only or not prompt else [prompt] + keep)
        if drop and not prompt:
            prompt = "product"  # the API needs a prompt next to negativePrompt
    full = os.environ.get("PHOTOROOM_LAYOUT", "app").strip().lower() == "photoroom"
    if prompt or full or drop:
        form = {"export.format": "png"}  # lossless; the app saves the JPEG
        if prompt:
            form["segmentation.prompt"] = prompt
            if os.environ.get("PHOTOROOM_KEEP_MAIN_SUBJECT", "1").strip() != "0" \
                    and not only and not drop:
                form["segmentation.mode"] = "keepSalientObject"
        if drop:
            form["segmentation.negativePrompt"] = ", ".join(drop)
        if full:
            form.update({"outputSize": f"{CANVAS}x{CANVAS}",
                         "padding": str(round((CANVAS - SUBJECT) / 2 / CANVAS, 4)),
                         "scaling": "fit", "background.color": "FFFFFF"})
        else:
            form["referenceBox"] = "originalImage"
        r = requests.post(
            "https://image-api.photoroom.com/v2/edit",
            files={"imageFile": ("in.png", data, "image/png")},
            data=form, headers={"x-api-key": key}, timeout=90,
        )
    else:
        r = requests.post(
            "https://sdk.photoroom.com/v1/segment",
            files={"image_file": ("in.png", data, "image/png")},
            headers={"x-api-key": key}, timeout=60,
        )
    if r.status_code != 200:
        raise RuntimeError(_photoroom_error(r))
    out = Image.open(io.BytesIO(r.content)).convert("RGBA")
    if full:
        out.info["final"] = True  # already the SOP image: do not compose again
    return out


def keep_whole(img: Image.Image) -> Image.Image:
    """No cutting at all: fit the whole photo (paintings, tiles, fabrics)."""
    out = img.convert("RGBA")
    out.putalpha(255)
    return out


GEMINI_PROMPT = """This is a product photo for an e-commerce catalogue.
The product being sold is: "{sku}" (the name may be in Spanish or Portuguese).
Return the bounding box of the COMPLETE product: every part of it, including
anything that is physically part of the product or its packaging. Do not box
the background, the floor, a table or a stand that is not part of the product.
If several separate units of the product are shown, box all of them together.
Answer only JSON: {{"found": true or false, "box_2d": [ymin, xmin, ymax, xmax],
"label": "short English name"}} with box_2d normalized to 0-1000."""


def gemini_box(img: Image.Image, sku: str) -> tuple[list[float], str]:
    """Ask Gemini where the product named `sku` is. Returns fractions
    [x1, y1, x2, y2] (0-1) and the label Gemini gave.

    Needs GEMINI_API_KEY (Google AI Studio). Model: GEMINI_MODEL.
    """
    import base64
    import json as _json
    import requests
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set (see keys.env)")
    if not sku:
        raise ValueError("this method needs the SKU_NAME")
    small = img.convert("RGB")
    small.thumbnail((1024, 1024))  # enough for a box, fewer tokens
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=88)
    model = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
    body = {
        "contents": [{"parts": [
            {"inline_data": {"mime_type": "image/jpeg",
                             "data": base64.b64encode(buf.getvalue()).decode()}},
            {"text": GEMINI_PROMPT.format(sku=sku.replace('"', "'"))},
        ]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0},
    }
    r = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        json=body, timeout=90)
    if r.status_code != 200:
        try:
            msg = r.json()["error"]["message"]
        except Exception:
            msg = r.text[:200]
        raise RuntimeError(f"Gemini answered {r.status_code}: {msg[:200]}")
    text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
    data = _json.loads(text)
    if isinstance(data, list):
        data = data[0] if data else {}
    if not data.get("found", True) or len(data.get("box_2d", [])) != 4:
        raise ValueError(f"Gemini did not find '{sku}' in the photo")
    ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) / 1000 for v in data["box_2d"]]
    # small safety margin so SAM does not shave the edges
    pad = 0.015
    box = [max(0, xmin - pad), max(0, ymin - pad), min(1, xmax + pad), min(1, ymax + pad)]
    if box[2] - box[0] < 0.02 or box[3] - box[1] < 0.02:
        raise ValueError("Gemini box is too small")
    return box, str(data.get("label", ""))


def remove_gemini(img: Image.Image, sku: str) -> Image.Image:
    """Gemini finds the product by its SKU_NAME, SAM cuts what is in the box."""
    box, _ = gemini_box(img, sku)
    return remove_box(img, box)


def remove_text(img: Image.Image, sku: str) -> Image.Image:
    """Free, local: SKU_NAME -> English phrase -> Grounding DINO box, then the
    background-removal model (BiRefNet) runs only on that part of the photo.

    Cropping to the product is what fixes multi-object photos: inside the
    crop the product is the main object, so the model keeps it whole. (SAM
    on a loose box was unreliable: it picked the rug or only the dark sides.)
    Things resting on the product (a dog on a pet bed) are kept.
    """
    import textbox
    if not sku:
        raise ValueError("this method needs the SKU_NAME")
    rgb = img.convert("RGB")
    w, h = rgb.size
    box, phrase, score = textbox.find_product(rgb, sku)
    pad = 0.04
    cb = (int(max(0, box[0] - pad) * w), int(max(0, box[1] - pad) * h),
          int(min(1, box[2] + pad) * w), int(min(1, box[3] + pad) * h))
    crop = rgb.crop(cb)
    ca = np.asarray(REMOVERS["ia_local"](crop).getchannel("A")) > 127
    if ca.mean() > 0.95:  # product fills its box (tile, fabric): keep the box
        ca[:] = True
    m = np.zeros((h, w), bool)
    m[cb[1]:cb[3], cb[0]:cb[2]] = ca
    # objects that stick out of the box but touch the product (dog's ears)
    sal = np.asarray(REMOVERS["ia_local_leve"](rgb).getchannel("A")) > 127
    lab, n = ndimage.label(sal)
    for i in range(1, n + 1):
        comp = lab == i
        if (comp & m).sum() > 0.5 * comp.sum():
            m |= comp
    # no hole filling: frames and grilles have real holes
    lab, n = ndimage.label(m)  # drop specks
    if n:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, [i + 1 for i, v in enumerate(sizes) if v >= 0.02 * sizes.max()])
    a = ndimage.gaussian_filter(m.astype(np.float32), 0.8)
    out = rgb.convert("RGBA")
    out.putalpha(Image.fromarray((a * 255).clip(0, 255).astype(np.uint8)))
    return out


REMOVERS = {
    "sem_ia": remove_none,
    "sem_recorte": keep_whole,
    "ia_local_leve": _rembg("u2net"),
    "ia_local": _rembg("birefnet-general"),
    "ia_api": remove_api_photoroom,
}


# -------------------------------------------------------------- composition

def compose(cutout: Image.Image, canvas: int = CANVAS,
            subject: int = SUBJECT) -> Image.Image:
    """Trim to the product, fit it in subject x subject, centre on white."""
    alpha = np.asarray(cutout.getchannel("A"))
    ys, xs = np.where(alpha > ALPHA_CUT)
    if len(xs) == 0:
        raise ValueError("no product found")
    box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    prod = cutout.crop(box)
    scale = subject / max(prod.size)
    new = (max(1, round(prod.width * scale)), max(1, round(prod.height * scale)))
    prod = prod.resize(new, Image.LANCZOS)
    out = Image.new("RGBA", (canvas, canvas), (255, 255, 255, 255))
    out.alpha_composite(prod, ((canvas - new[0]) // 2, (canvas - new[1]) // 2))
    return out.convert("RGB")


@dataclass
class Check:
    size_ok: bool
    corners_white: bool
    coverage: float      # share of the original kept as product
    seconds: float
    path: str = ""

    @property
    def needs_review(self) -> bool:
        if self.path in ("fundo_branco", "quadro_inteiro", "transparente", "sem_recorte", "caixa"):
            return not (self.size_ok and self.corners_white)
        if self.path.endswith("_moldura"):
            return True  # photo inside a white margin: is it the product?
        # nearly nothing removed or nearly everything removed is suspicious
        return not (self.size_ok and self.corners_white) or \
            self.coverage > 0.97 or self.coverage < 0.03


def border_is_white(img: Image.Image, level: int = 240, share: float = 0.92) -> bool:
    rgb = np.asarray(img.convert("RGB"))
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    return float((border.min(axis=1) >= level).mean()) >= share


def trim_white(img: Image.Image) -> Image.Image:
    """Image already on white: keep every product pixel, only crop the margins.

    Nothing is cut out, so white parts of white products survive. Near-white
    background noise is pushed to pure white so no faint box shows.
    """
    rgb = np.asarray(img.convert("RGB")).astype(np.int16)
    mins = rgb.min(axis=2)
    # white-on-white products only differ by a faint shadow: loosen the
    # threshold until something product-sized shows up
    for level in (238, 244, 248, 251):
        content = ndimage.binary_opening(mins < level, iterations=1)
        ys, xs = np.where(content)
        if len(xs) and (np.ptp(xs) + 1) * (np.ptp(ys) + 1) > 0.02 * mins.size:
            break
    # alpha marks the content box only; compose() trims to it
    alpha = np.zeros(mins.shape, np.uint8)
    if len(xs):
        alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = 255
    clean = rgb.copy()
    clean[rgb.min(axis=2) >= 246] = 255
    out = Image.fromarray(clean.astype(np.uint8)).convert("RGBA")
    out.putalpha(Image.fromarray(alpha))
    return out


def full_frame(img: Image.Image) -> Image.Image:
    out = img.convert("RGBA")
    out.putalpha(255)
    return out


def run_remover(name: str, img: Image.Image, sku=None, notes=None) -> Image.Image:
    if name == "gemini":
        return remove_gemini(img, sku)
    if name == "texto":
        return remove_text(img, sku)
    if name == "ia_api":
        return remove_api_photoroom(img, sku, notes)
    return REMOVERS[name](img)


def process(img: Image.Image, method: str, box=None, sku=None, notes=None) -> tuple[Image.Image, Check]:
    """method: a REMOVERS key, or auto_<remover> for the smart pipeline:

    1. transparent PNG -> use its alpha
    2. already on white -> crop margins only (no AI)
    3. otherwise -> remover; if it keeps >95% of the image the product fills
       the frame (tile, painting), so the whole image is fitted instead.
    """
    t = time.perf_counter()
    path = method
    if method == "caixa":
        if not box:
            raise ValueError("mark the product first")
        cut, path = remove_box(img, box), "caixa"
    elif img.mode == "RGBA" and np.asarray(img.getchannel("A")).min() < 250:
        cut, path = img, "transparente"
    elif method.startswith("auto_"):
        framed = None
        if border_is_white(img):
            cut, path = trim_white(img), "fundo_branco"
            box = cut.getchannel("A").getbbox()
            if not box:  # nothing found: keep the whole photo, ask a human
                cut, path = full_frame(img), "nada_encontrado"
            elif box:
                inner = img.convert("RGB").crop(box)
                # a coloured card/photo sitting inside a white margin
                r = np.asarray(inner)
                if min(r.shape[:2]) > 10:
                    ring = np.concatenate([r[2], r[-3], r[:, 2], r[:, -3]])
                    # only a clearly darker card (e.g. a studio gradient)
                    # counts; light grey edges are part of white products
                    if float((ring.min(axis=1) < 200).mean()) >= 0.6:
                        framed = inner
        if framed is not None or path != "fundo_branco":
            src = framed if framed is not None else img
            cut = run_remover(method[5:], src, sku, notes)
            if cut.info.get("final"):
                path = method[5:] + "_layout"
            elif float((np.asarray(cut.getchannel("A")) > ALPHA_CUT).mean()) > 0.95:
                cut, path = full_frame(src), "quadro_inteiro"
            else:
                path = method[5:] + ("_moldura" if framed is not None else "")
    else:
        cut = run_remover(method, img, sku, notes)
    if cut.info.get("final"):
        coverage, out = 0.5, cut.convert("RGB")  # only the white-corner check applies
    else:
        a = np.asarray(cut.getchannel("A"))
        coverage = float((a > ALPHA_CUT).mean())
        out = compose(cut)
    secs = time.perf_counter() - t
    px = np.asarray(out)
    corners = [px[0, 0], px[0, -1], px[-1, 0], px[-1, -1]]
    return out, Check(
        size_ok=out.size == (CANVAS, CANVAS),
        corners_white=all((c >= 250).all() for c in corners),
        coverage=coverage,
        seconds=secs,
        path=path,
    )
