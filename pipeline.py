"""Product image -> 1100x1100 pure-white e-commerce main image.

Only local AI (BiRefNet, plus SAM for "Mark the product").
Nothing is sent to a paid API. Composition (trim, fit,
center, white canvas) is the same for every remover.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

CANVAS = 1100      # final size (px)
# "Photo inside a white frame" (a dark studio card on white) sends the photo
# to the AI. Off by default: on real catalogue photos it mostly caught
# packaging that fills the frame, and the AI damaged it.
FRAME_CHECK = os.environ.get("FRAME_CHECK", "0") == "1"
SUBJECT = 1000     # max product box inside the canvas -> 50 px margin each side
ALPHA_CUT = 20     # alpha below this counts as background when trimming


# ---------------------------------------------------------------- removers
# Each remover takes an RGB(A) PIL image and returns an RGBA image whose
# alpha channel is the product mask.

_sessions: dict[str, object] = {}


def _rembg(model: str):
    def run(img: Image.Image) -> Image.Image:
        from rembg import new_session, remove
        if model not in _sessions:
            import models
            models.ensure(model)  # first use: download with progress on screen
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
        import models
        models.ensure("sam")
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


REMOVERS = {
    "ia_local": _rembg("birefnet-general"),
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
        if self.path in ("fundo_branco", "quadro_inteiro", "transparente", "caixa"):
            return not (self.size_ok and self.corners_white)
        if self.path.endswith("_moldura"):
            return True  # photo inside a white margin: is it the product?
        # nearly nothing removed or nearly everything removed is suspicious
        return not (self.size_ok and self.corners_white) or \
            self.coverage > 0.97 or self.coverage < 0.03


def border_is_white(img: Image.Image, level: int = 240, share: float = 0.92) -> bool:
    """White background, also when the product runs off one or two edges
    (a box or a pair of sandals cropped by the photo): then those sides are
    not white, but the others are. A coloured background has no white side."""
    rgb = np.asarray(img.convert("RGB"))
    sides = [rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]
    white = [float((sd.min(axis=1) >= level).mean()) for sd in sides]
    border = np.concatenate(sides)
    overall = float((border.min(axis=1) >= level).mean())
    if overall >= share:
        return True
    return overall >= 0.5 and sum(w >= 0.9 for w in white) >= 2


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


def run_remover(name: str, img: Image.Image) -> Image.Image:
    return REMOVERS[name](img)


def process(img: Image.Image, method: str, box=None) -> tuple[Image.Image, Check]:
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
            elif box and FRAME_CHECK:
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
            cut = run_remover(method[5:], src)
            if float((np.asarray(cut.getchannel("A")) > ALPHA_CUT).mean()) > 0.95:
                cut, path = full_frame(src), "quadro_inteiro"
            else:
                path = method[5:] + ("_moldura" if framed is not None else "")
    else:
        cut = run_remover(method, img)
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


# ---------------------------------------------------------------- diagnosis
# Checks follow a common marketplace main-image standard:
#   basic standard  : square canvas, white background, centred
#                     (sharpness is not automated yet)
#   higher standard : resolution, margin all around
# Limits can be changed in keys.env (percent of the image side).
def _pct(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default)) / 100
    except ValueError:
        return default / 100


MARGIN_MIN = _pct("MARGIN_MIN_PCT", 4)     # closer than this to an edge: too tight
MARGIN_MAX = _pct("MARGIN_MAX_PCT", 15)    # more than this on the long side: too wide
CENTER_TOL = _pct("CENTER_TOL_PCT", 8)     # opposite margins may differ this much
MIN_SIDE = int(os.environ.get("MIN_SIDE_PX", "700"))  # short side below this: low resolution
WHITE_SHARE = 0.995                        # share of border pixels that must be pure white

# order = priority of the "main problem" (the group on screen)
CHECKS = ["background", "margin_tight", "margin_wide", "center", "square", "resolution"]
LABELS = {"square": "Square canvas", "background": "White background", "center": "Centred",
          "resolution": "Resolution", "margin_tight": "Margin not too tight",
          "margin_wide": "Margin not too wide"}
STANDARD = {"square": "basic", "background": "basic", "center": "basic",
            "resolution": "higher", "margin_tight": "higher", "margin_wide": "higher"}
STEPS = {
    "ai": "remove the background with the local AI",
    "clean": "turn the almost-white background into pure white",
    "fit": "trim, set the 50 px margin and centre the product",
    "margin_tight": "add white margin around the product",
    "margin_wide": "enlarge the product to fill the frame",
    "center": "centre the product",
    "square": "put the photo on a square white canvas",
    "resolution": "low resolution: enlarged normally and may look soft (needs a bigger photo, or try Enhance resolution (AI) after processing)",
    "size": "save as 1100×1100 JPEG",
}
MANUAL = ("Not checked automatically (human review): sharpness, lighting, real product photo, "
          "contents, prohibited items, logos (own or competitor), image vs. name mismatch.")


def _estimate_content(rgb: np.ndarray) -> np.ndarray | None:
    """Rough product mask on a plain coloured background (no AI): pixels far
    from the border colour. None when the background is not plain."""
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]).astype(np.int16)
    bg = np.median(border, axis=0)
    if float((np.abs(border - bg).max(axis=1) < 30).mean()) < 0.85:
        return None  # busy background (a room, a gradient): only the AI knows
    m = np.abs(rgb.astype(np.int16) - bg).max(axis=2) >= 30
    m = ndimage.binary_opening(m, iterations=1)
    return m if m.mean() > 0.01 else None


def diagnose(img: Image.Image) -> dict:
    """Checklist of what a product photo needs, without any AI (~0.1 s).

    Each check is {"ok": True/False/None, "info": str, "std": basic|higher};
    None = cannot tell before the cutout. "plan" lists what processing will
    do, "action" is the main problem (first failing check in CHECKS order, or
    "none"), "level" is none | light (no AI) | full (AI).
    """
    w, h = img.size
    res: dict = {}
    res["square"] = {"ok": w == h, "info": f"{w}×{h} px" + ("" if w == h else f" (ratio {max(w, h) / min(w, h):.2f}:1)")}
    small = img.copy()
    small.thumbnail((600, 600))
    content = None
    estimated = needs_ai = clean = False
    if small.mode in ("RGBA", "LA", "P") and np.asarray(small.convert("RGBA").getchannel("A")).min() < 250:
        res["background"] = {"ok": False, "info": "transparent PNG: becomes pure white, no AI"}
        content = np.asarray(small.convert("RGBA").getchannel("A")) > ALPHA_CUT
    else:
        rgb = np.asarray(small.convert("RGB"))
        border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        pure = float((border.min(axis=1) >= 250).mean())
        if border_is_white(small):
            cut = trim_white(small)
            content = np.asarray(cut.getchannel("A")) > 0
            if pure >= WHITE_SHARE:
                res["background"] = {"ok": True, "info": "pure white"}
            else:
                sides = [rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]
                touching = sum(float((sd.min(axis=1) >= 240).mean()) < 0.9 for sd in sides)
                clean = not touching
                res["background"] = {"ok": False, "info":
                                     "white, but the product runs into the photo edge: fixed with margin, no AI" if touching
                                     else f"almost white ({pure*100:.0f}% of the border is pure white): cleaned, no AI"}
        else:
            needs_ai = True
            res["background"] = {"ok": False, "info": "not white (colour, scene or shadow): needs the AI cutout"}
            content = _estimate_content(rgb)
            estimated = content is not None
    est = " (estimate)" if estimated else ""
    if content is not None and content.any():
        sh, sw = content.shape
        ys, xs = np.where(content)
        left, right = xs.min() / sw, 1 - (xs.max() + 1) / sw
        top, bottom = ys.min() / sh, 1 - (ys.max() + 1) / sh
        lo = min(left, right, top, bottom)
        # the SOP margin is on the product's long side; the short side is free
        wide_side = (np.ptp(xs) + 1) / sw >= (np.ptp(ys) + 1) / sh
        long_margin = min(left, right) if wide_side else min(top, bottom)
        edges = [n for n, v in (("top", top), ("bottom", bottom), ("left", left), ("right", right)) if v < MARGIN_MIN]
        res["margin_tight"] = {"ok": not edges, "info":
                               (f"too close to the {' and '.join(edges)} edge{'s' if len(edges) > 1 else ''} ({lo*100:.1f}%)" if edges
                                else f"smallest margin {lo*100:.1f}%") + f"; minimum {MARGIN_MIN*100:g}%{est}"}
        res["margin_wide"] = {"ok": bool(long_margin <= MARGIN_MAX), "info":
                              (f"product too small: {long_margin*100:.0f}% margin" if long_margin > MARGIN_MAX
                               else f"{long_margin*100:.1f}% on the long side") + f"; maximum {MARGIN_MAX*100:g}%{est}"}
        off_x, off_y = abs(left - right), abs(top - bottom)
        off = max(off_x, off_y)
        where = ("left" if left < right else "right") if off_x >= off_y else ("up" if top < bottom else "down")
        res["center"] = {"ok": bool(off <= CENTER_TOL),
                         "info": ("centred" if off <= CENTER_TOL else f"shifted {where} by {off*100:.0f}%")
                                 + f"; tolerance {CENTER_TOL*100:g}%{est}"}
    else:
        for k in ("margin_tight", "margin_wide", "center"):
            res[k] = {"ok": None, "info": "known only after the AI cutout"}
    short = min(w, h)
    res["resolution"] = {"ok": short >= MIN_SIDE,
                         "info": f"short side {short} px" + ("" if short >= MIN_SIDE else f", below {MIN_SIDE} px: will look soft at 1100")}
    for k in res:
        res[k]["std"] = STANDARD[k]
        res[k]["label"] = LABELS[k]
    failed = [k for k in CHECKS if res[k]["ok"] is False]
    plan = []
    if needs_ai:
        plan = ["ai", "fit"]
    else:
        if clean:
            plan.append("clean")
        geo = [k for k in ("margin_tight", "margin_wide", "center") if k in failed]
        if len(geo) > 1 or ("background" in failed and not clean):
            plan.append("fit")
        else:
            plan += geo
    if "square" in failed and not needs_ai and "fit" not in plan:
        plan.append("square")
    plan.append("size")
    if "resolution" in failed:
        plan.append("resolution")
    basic = [k for k in failed if STANDARD[k] == "basic"]
    higher = [k for k in failed if STANDARD[k] == "higher"]
    res["failed"] = failed
    res["plan"] = [STEPS[k] for k in plan]
    # group on screen: "background" = needs the AI; a background fixed without
    # AI (almost white, product on the edge) counts after the geometry checks
    order = CHECKS if needs_ai else ["margin_tight", "margin_wide", "center", "square", "background", "resolution"]
    res["action"] = next((k for k in order if k in failed), "none")
    res["level"] = "full" if needs_ai else "light" if failed else "none"
    res["fixable"] = not (failed == ["resolution"])
    total = len([k for k in CHECKS if res[k]["ok"] is not None])
    res["standards"] = {"basic": not basic, "higher": not basic and not higher}
    res["summary"] = (f"failed {len(failed)} of {total} checks"
                      + (f" (basic: {', '.join(LABELS[k] for k in basic)})" if basic else "")
                      + (f" (higher: {', '.join(LABELS[k] for k in higher)})" if higher else "")
                      + ": " + ("full treatment (AI)" if needs_ai else "light treatment, no AI" if failed else "nothing to fix"))
    res["manual"] = MANUAL
    return res
