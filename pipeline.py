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
    # in a loose rectangle some clicks land on the background, and SAM then
    # answers with the background: a mask that fills the rectangle's edge and
    # goes on outside it. The product stays inside.
    def background(mm):
        part = mm[y1:y2, x1:x2]
        edge = np.concatenate([part[0], part[-1], part[:, 0], part[:, -1]]).mean()
        return edge > 0.4 and part.sum() < 0.96 * mm.sum()
    product = [mm for mm in masks if not background(mm)]
    unsure = not product
    m = np.logical_or.reduce(product or masks)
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
    out.info["unsure"] = unsure
    return out


REMOVERS = {
    "ia_local": _rembg("birefnet-general"),
}


# ------------------------------------------------------------- treatment steps
# AUTOMATIC, every photo (the right answer never changes): 1100x1100 canvas,
# pure white, minimum margin, centred.
# OPTIONAL, per image or for the batch. Each one is "auto" (runs when the
# diagnosis says it is needed), "on" (always) or "off" (never):
#   background : BiRefNet cutout
#   closer     : enlarge a product that is too small in the frame (no AI)
#   enhance    : Real-ESRGAN; off by default because it can invent small text
# "Mark the product" (SAM) is the fourth one: always per image, needs a box.
OPTIONAL = ("background", "closer", "enhance")
DEFAULT_STEPS = {"background": "auto", "closer": "auto", "enhance": "off"}


def clean_steps(steps: dict | None) -> dict:
    out = dict(DEFAULT_STEPS)
    for k, v in (steps or {}).items():
        if k not in OPTIONAL or v not in ("auto", "on", "off"):
            raise ValueError(f"unknown treatment step: {k}={v}")
        out[k] = v
    return out


# -------------------------------------------------------------- composition

def _bbox(cutout: Image.Image) -> tuple[int, int, int, int] | None:
    alpha = np.asarray(cutout.getchannel("A"))
    ys, xs = np.where(alpha > ALPHA_CUT)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def centred_margin(prod: tuple[int, int], photo: tuple[int, int]) -> float:
    """Margin on the long side if the product keeps its size and the photo is
    only put on a square canvas and centred (0.27 = 27%)."""
    return (1 - max(prod) / max(photo)) / 2


def measured_margin(img: Image.Image) -> float | None:
    """Margin on the long side of a finished image, read from its pixels."""
    ys, xs = np.where(np.asarray(img.convert("RGB")).min(axis=2) < 246)
    if not len(xs):
        return None
    return centred_margin((int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1), img.size)


def place(prod: Image.Image, long_side: float) -> Image.Image:
    """Resize the product so its long side is long_side, centre it on white."""
    scale = long_side / max(prod.size)
    new = (max(1, round(prod.width * scale)), max(1, round(prod.height * scale)))
    prod = prod.resize(new, Image.LANCZOS)
    out = Image.new("RGBA", (CANVAS, CANVAS), (255, 255, 255, 255))
    out.alpha_composite(prod, ((CANVAS - new[0]) // 2, (CANVAS - new[1]) // 2))
    return out.convert("RGB")


def _enhance(prod: Image.Image, source: Image.Image, white: bool) -> Image.Image:
    """AI upscale of the product area only. source = the same area of the
    photo before the cutout: the upscaler must not see the cut-out edge."""
    import models
    import upscale
    models.ensure("real-esrgan")
    rgb, alpha = source.convert("RGB"), prod.getchannel("A")
    if max(rgb.size) > SUBJECT:  # already bigger than it will be shown
        rgb.thumbnail((SUBJECT, SUBJECT), Image.LANCZOS)
    big = upscale.upscale4(rgb)
    if white:  # keep the white background exactly white
        px = np.array(big)
        px[px.min(axis=2) >= 246] = 255
        big = Image.fromarray(px)
    big = big.convert("RGBA")
    big.putalpha(alpha.resize(big.size, Image.LANCZOS))
    return big


@dataclass
class Result:
    image: Image.Image            # final image (enhanced when that step ran)
    plain: Image.Image | None     # same image without the upscaler, to compare
    path: str                     # how the product was found
    done: list[str]               # keys of STEPS, in order
    review: bool                  # a person should look (without the upscaler)
    coverage: float               # share of the photo kept as product
    seconds: float
    suggest_mark: str | None      # why "Mark the product" may help
    check: dict                   # the checklist again, on the final image: see check_result()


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


def has_alpha(img: Image.Image) -> bool:
    return (img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info) and \
        np.asarray(img.convert("RGBA").getchannel("A")).min() < 250


def _on_white(img: Image.Image) -> Image.Image:
    rgba = img.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba).convert("RGB")


def _why_mark(cut: Image.Image, coverage: float) -> str | None:
    """After an automatic cutout: could a person's rectangle do better?"""
    if coverage < 0.03:
        return "the AI kept almost nothing"
    small = cut.getchannel("A").copy()
    small.thumbnail((400, 400))
    lab, n = ndimage.label(np.asarray(small) > 128)
    if n > 1:
        sizes = ndimage.sum(lab > 0, lab, range(1, n + 1))
        big = int((sizes >= 0.15 * sizes.max()).sum())
        if big > 1:
            return f"{big} separate objects were kept"
    return None


def _without_ai(img: Image.Image, alpha: bool, scene: bool, steps: dict):
    """Find the product without AI -> (cutout, path, closer possible)."""
    if alpha:
        return img, "transparente"
    if not scene:
        cut = trim_white(img)
        return (cut, "fundo_branco") if _bbox(cut) else (full_frame(img), "nada_encontrado")
    # the background stays: the whole photo goes on the white canvas. On a
    # plain colour the product position is known, so the photo can be cropped
    # closer to it; in a busy scene only the AI could tell.
    if steps["closer"] != "off":
        small = img.convert("RGB")
        small.thumbnail((600, 600))
        m = _estimate_content(np.asarray(small))
        if m is not None:
            ys, xs = np.where(m)
            f = img.width / small.width
            box = [xs.min() * f, ys.min() * f, (xs.max() + 1) * f, (ys.max() + 1) * f]
            size = (box[2] - box[0], box[3] - box[1])
            if steps["closer"] == "on" or centred_margin(size, img.size) > MARGIN_MAX:
                pad = 0.06 * max(size)
                crop = (max(0, int(box[0] - pad)), max(0, int(box[1] - pad)),
                        min(img.width, int(box[2] + pad)), min(img.height, int(box[3] + pad)))
                return full_frame(img.crop(crop)), "fundo_mantido_perto"
    return full_frame(img), "fundo_mantido"


def process(img: Image.Image, steps: dict | None = None, box=None,
            diag: dict | None = None) -> Result:
    """steps: see OPTIONAL. box: rectangle drawn by the user (fractions 0-1),
    replaces the automatic background removal. diag: result of diagnose(), so
    "auto" does what the screen announced."""
    t = time.perf_counter()
    steps = clean_steps(steps)
    diag = diag or diagnose(img)
    need = needs(diag)
    alpha = has_alpha(img)
    if alpha:
        img = img.convert("RGBA")
    done: list[str] = []
    suggest = None
    cut = None
    source = _on_white(img) if alpha else img.convert("RGB")
    if box:
        cut, path = remove_box(source, box), "caixa"
        if _bbox(cut) is None:
            raise ValueError("nothing found inside the marked area: draw it again")
        if cut.info.get("unsure"):
            suggest = "background may be left inside the rectangle, draw it closer to the product"
        done.append("mark")
    elif steps["background"] == "on" or (steps["background"] == "auto" and need["background"]):
        cut, path = REMOVERS["ia_local"](source), "ia_local"
        share = float((np.asarray(cut.getchannel("A")) > ALPHA_CUT).mean())
        suggest = _why_mark(cut, share)
        done.append("background")
        if _bbox(cut) is None:
            cut, path = full_frame(source), "nada_encontrado"
        elif share > 0.95:  # the product fills the photo (tile, painting)
            cut, path = full_frame(source), "quadro_inteiro"
            suggest = "the AI kept the whole photo"
    if cut is None:
        cut, path = _without_ai(img, alpha, need["background"], steps)
        if path == "fundo_branco":
            source = cut.convert("RGB")
            if diag.get("clean"):
                done.append("clean")
        elif path.startswith("fundo_mantido"):
            source = cut.convert("RGB")  # it may be a crop of the photo
            done.append("kept")
    a = np.asarray(cut.getchannel("A"))
    coverage = float((a > ALPHA_CUT).mean())
    bbox = _bbox(cut)
    if bbox is None:
        raise ValueError("no product found")
    prod = cut.crop(bbox)

    # how big on the canvas: the automatic part only guarantees the minimum
    # margin; making a small product bigger is the optional "closer" step
    if path in ("quadro_inteiro", "nada_encontrado", "fundo_mantido", "fundo_mantido_perto"):
        size = float(SUBJECT)
        if path == "fundo_mantido_perto":
            done.append("closer")
        elif path == "fundo_mantido" and steps["closer"] == "on":
            done.append("closer_unknown")
    else:
        margin = centred_margin(prod.size, img.size)
        size = min(float(SUBJECT), CANVAS * (1 - 2 * margin))
        wide = margin > MARGIN_MAX
        if path in ("fundo_branco", "transparente"):
            wide = need["closer"]  # known since the diagnosis: do what it said
        if size < SUBJECT and (steps["closer"] == "on" or (steps["closer"] == "auto" and wide)):
            size = float(SUBJECT)
            done.append("closer")
    out = place(prod, size)
    plain = None
    if steps["enhance"] == "on" or (steps["enhance"] == "auto" and need["enhance"]):
        plain = out
        out = place(_enhance(prod, source.crop(bbox), path == "fundo_branco"), size)
        done.append("enhance")
    elif need["enhance"]:
        done.append("low")
    done.append("auto")

    px = np.asarray(out)
    corners = [px[0, 0], px[0, -1], px[-1, 0], px[-1, -1]]
    ok = out.size == (CANVAS, CANVAS) and all((c >= 250).all() for c in corners)
    review = (not ok or (path == "caixa" and suggest is not None)
              or path in ("nada_encontrado", "quadro_inteiro") or path.startswith("fundo_mantido")
              # nearly nothing or nearly everything removed is suspicious, and
              # so is a cutout on a photo that was already white
              or (path == "ia_local" and (coverage < 0.03 or not need["background"])))
    check = check_result(path, need["background"], (CANVAS - size) / 2 / CANVAS, out)
    return Result(out, plain, path, done, review, coverage, time.perf_counter() - t, suggest, check)


# ---------------------------------------------------------------- diagnosis
# Checks follow common marketplace main-image rules:
#   basic standard  : square canvas, white background, centred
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
    "mark": "cut out what was marked by hand (SAM)",
    "background": "remove the background with the local AI (BiRefNet)",
    "kept": "background kept: the photo goes on the white canvas as it is",
    "clean": "turn the almost-white background into pure white",
    "closer": "enlarge the product up to the 50 px margin",
    "closer_later": f"enlarge the product, if the margin is still above {MARGIN_MAX*100:g}% after the cutout",
    "closer_unknown": "product not enlarged: its position is unknown in this scene (remove the background or mark the product)",
    "enhance": "improve the resolution with AI (Real-ESRGAN): a person must check small text",
    "low": "low resolution: enlarged normally and may look soft",
    "auto": "automatic: white 1100×1100 canvas, product centred, at least 50 px of margin",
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
    None = cannot tell before the cutout. "needs" says which optional steps
    this photo needs (see plan()), "action" is the main problem (first failing check in CHECKS order, or
    "none"), "level" is none | light (no AI) | full (AI).
    """
    w, h = img.size
    res: dict = {}
    res["square"] = {"ok": w == h, "info": f"{w}×{h} px" + ("" if w == h else f" (ratio {max(w, h) / min(w, h):.2f}:1)")}
    small = img.copy()
    small.thumbnail((600, 600))
    content = None
    estimated = needs_ai = clean = False
    if has_alpha(small):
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
    square_margin = None
    if content is not None and content.any():
        sh, sw = content.shape
        ys, xs = np.where(content)
        square_margin = centred_margin((int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1), (sw, sh))
        left, right = xs.min() / sw, 1 - (xs.max() + 1) / sw
        top, bottom = ys.min() / sh, 1 - (ys.max() + 1) / sh
        lo = min(left, right, top, bottom)
        # the margin is on the product's long side; the short side is free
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
    basic = [k for k in failed if STANDARD[k] == "basic"]
    higher = [k for k in failed if STANDARD[k] == "higher"]
    res["failed"] = failed
    res["clean"] = clean
    # what each optional step would do on this photo: True, False or None
    # (None = known only after the cutout)
    res["needs"] = {"background": needs_ai, "enhance": "resolution" in failed,
                    "closer": None if square_margin is None else bool(square_margin > MARGIN_MAX)}
    res["closer_info"] = "" if square_margin is None else f"{square_margin*100:.0f}% margin once centred{est}"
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


def check_result(path: str, scene: bool, margin: float | None, out: Image.Image | None = None) -> dict:
    """The checklist again, now for the final image.

    The position comes from where the app placed the product, not from the
    pixels: a white product on the white canvas cannot be measured.
    scene = the original background was not white. margin = on the long side,
    None = not known. "warn" = worth a look, but not a failure.
    Resolution is added by result_view(), because Undo can change it.
    """
    whole = path.startswith("fundo_mantido") or path in ("nada_encontrado", "quadro_inteiro")
    res = {"square": {"ok": True, "info": f"{CANVAS}×{CANVAS} px"}}
    if path == "quadro_inteiro":
        res["background"] = {"ok": False, "warn": True, "info": "the AI kept the whole photo: check if the background is still there"}
    elif whole and scene:
        res["background"] = {"ok": False, "info": "the original background is still in the image"}
    else:
        pure = 1.0
        if out is not None:
            px = np.asarray(out)
            pure = float((np.concatenate([px[0], px[-1], px[:, 0], px[:, -1]]).min(axis=1) >= 250).mean())
        res["background"] = {"ok": pure >= WHITE_SHARE, "info": "pure white" if pure >= WHITE_SHARE
                             else f"{pure*100:.0f}% of the border is pure white"}
    if whole:  # the photo was placed, not the product
        for k in ("center", "margin_tight", "margin_wide"):
            res[k] = {"ok": None, "info": "unknown: the whole photo was placed on the canvas"}
        return res
    res["center"] = {"ok": True, "info": "centred by the app"}
    res["margin_tight"] = {"ok": True, "info": "at least 50 px on every side"}
    wide = margin is not None and margin > MARGIN_MAX
    res["margin_wide"] = {"ok": not wide, "info": f"{margin*100:.0f}% margin: to enlarge the product, set Bring the product closer to Yes"
                          if wide else "within the limit"}
    if wide:
        res["margin_wide"]["warn"] = True
    return res


def result_view(check: dict, diag: dict | None, enhanced: bool, review: bool, flagged: bool) -> dict:
    """What the card says about a finished image.

    review = waiting for a person now; flagged = it was sent to a person.
    state: ready | approved (a person accepted it) | review | problem
    """
    diag = diag or {}
    checks = {k: dict(v) for k, v in check.items()}
    orig = diag.get("resolution")
    if orig:
        if orig["ok"]:
            checks["resolution"] = {"ok": True, "info": orig["info"]}
        elif enhanced:
            checks["resolution"] = {"ok": True, "info": "improved with the local AI"}
        else:
            checks["resolution"] = {"ok": False, "warn": True, "info":
                                    "the original photo is small, so the image may look a little soft. Improving it is optional"}
    for k, v in checks.items():
        v["fixed"] = v["ok"] is True and diag.get(k, {}).get("ok") is False
    problems = [k for k in CHECKS if k in checks and checks[k]["ok"] is False and not checks[k].get("warn")]
    if review:
        state = "problem" if problems else "review"
    else:
        state = "approved" if problems or flagged else "ready"
    return {"state": state, "checks": checks, "problems": problems,
            "fixed": [k for k in CHECKS if k in checks and checks[k]["fixed"]],
            "had_issues": any(diag.get(k, {}).get("ok") is False for k in CHECKS)}


def needs(diag: dict) -> dict:
    """Which optional steps the photo needs, also for diagnoses saved by
    versions before the steps existed."""
    if "needs" in diag:
        return diag["needs"]
    wide = diag.get("margin_wide", {}).get("ok")
    return {"background": diag.get("level") == "full",
            "closer": None if wide is None else not wide,
            "enhance": diag.get("resolution", {}).get("ok") is False}


def plan(diag: dict, steps: dict | None = None, marked: bool = False) -> list[str]:
    """What processing will do with these choices -> keys of STEPS."""
    steps, need = clean_steps(steps), needs(diag)
    on = {k: v == "on" or (v == "auto" and need[k]) for k, v in steps.items()}
    out = []
    cut = marked or on["background"]
    if marked:
        out.append("mark")
    elif on["background"]:
        out.append("background")
    elif need["background"]:
        out.append("kept")
    elif diag.get("clean"):
        out.append("clean")
    if steps["closer"] == "auto" and cut:
        out.append("closer_later")  # only an estimate until the cutout exists
    elif on["closer"]:
        out.append("closer_unknown" if not cut and need["closer"] is None else "closer")
    if on["enhance"]:
        out.append("enhance")
    elif need["enhance"]:
        out.append("low")
    out.append("auto")
    return out
