"""Find a product in a photo from its name, 100% local and free.

Grounding DINO (tiny, ONNX, no PyTorch) reads an English phrase and returns
boxes. The SKU_NAME is turned into a short English phrase first (translate.py
style word list, see to_english). The best box then goes to the SAM box cut.
"""
from __future__ import annotations

import os
import re
import threading
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image

REPO = "https://huggingface.co/onnx-community/grounding-dino-tiny-ONNX/resolve/main/"
MODEL_FILE = os.environ.get("GDINO_FILE", "model_int8.onnx")  # 204 MB; model.onnx = 719 MB
HOME = Path(os.environ.get("MODELOS_DIR", Path.home() / ".modelos-imagens"))
SIZE = 800
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

_lock = threading.Lock()
_state: dict = {}


def _download(name: str) -> Path:
    import requests
    HOME.mkdir(parents=True, exist_ok=True)
    p = HOME / name
    if p.exists() and p.stat().st_size > 0:
        return p
    tmp = p.with_suffix(".parcial")
    sub = "onnx/" if name.endswith(".onnx") else ""
    with requests.get(REPO + sub + name, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(p)
    return p


def _load():
    with _lock:
        if not _state:
            import onnxruntime as ort
            from tokenizers import Tokenizer
            opts = ort.SessionOptions()
            opts.enable_cpu_mem_arena = False
            _state["sess"] = ort.InferenceSession(str(_download(MODEL_FILE)), opts)
            _state["tok"] = Tokenizer.from_file(str(_download("tokenizer.json")))
    return _state["sess"], _state["tok"]


def detect(img: Image.Image, phrase: str) -> list[tuple[float, list[float]]]:
    """Return [(score, [x1, y1, x2, y2] as fractions)], best first."""
    sess, tok = _load()
    text = phrase.lower().strip().rstrip(".") + "."
    enc = tok.encode(text)
    ids = np.array([enc.ids], np.int64)
    # the image is stretched to 800x800: boxes come back as fractions of it
    rgb = img.convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
    px = ((np.asarray(rgb, np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
    logits, boxes = sess.run(None, {
        "pixel_values": px,
        "input_ids": ids,
        "token_type_ids": np.zeros_like(ids),
        "attention_mask": np.ones_like(ids),
        "pixel_mask": np.ones((1, SIZE, SIZE), np.int64),
    })
    n = ids.shape[1]
    # ignore [CLS], [SEP] and the final "."
    keep = [i for i, t in enumerate(enc.tokens) if t not in ("[CLS]", "[SEP]", ".")]
    prob = 1 / (1 + np.exp(-logits[0, :, :n]))
    score = prob[:, keep].max(axis=1)
    out = []
    for q in np.argsort(-score)[:20]:
        cx, cy, w, h = boxes[0, q]
        out.append((float(score[q]), [float(max(0, cx - w / 2)), float(max(0, cy - h / 2)),
                                      float(min(1, cx + w / 2)), float(min(1, cy + h / 2))]))
    return out


# ------------------------------------------------------------------ SKU -> EN
# Small local word list for catalogue words in Spanish/Portuguese. Unknown
# words are dropped; sizes, brands and codes are dropped too, since the
# detector only needs "what kind of object".
WORDS = {
    "cama": "bed", "pet": "pet", "perro": "dog", "cachorro": "dog", "gato": "cat",
    "rejilla": "grille", "grade": "grille", "ventilacion": "vent", "ventilacao": "vent",
    "tapa": "cover", "tampa": "cover", "registro": "access panel",
    "teja": "roof sheet", "telha": "roof sheet", "tubo": "pipe", "cano": "pipe",
    "bajante": "downspout", "canal": "gutter", "canaleta": "gutter", "calha": "gutter",
    "perfil": "profile strip", "tira": "strip", "angular": "angle strip",
    "piso": "floor tile", "pisos": "floor tile", "porcelanato": "tile", "ceramica": "tile",
    "azulejo": "tile", "baldosa": "tile", "pared": "wall tile",
    "pintura": "paint can", "esmalte": "paint can", "tinta": "paint can", "lata": "can",
    "balde": "bucket", "cubeta": "bucket", "masilla": "bucket", "massa": "bucket",
    "cemento": "cement bag", "cimento": "cement bag", "saco": "bag", "bolsa": "bag",
    "cinta": "tape", "fita": "tape", "adhesiva": "tape", "dupla": "tape",
    "botella": "bottle", "garrafa": "bottle", "frasco": "bottle", "refrigerante": "bottle",
    "gaseosa": "bottle", "spray": "spray bottle", "rociador": "spray bottle",
    "jabon": "detergent bottle", "sabao": "detergent bottle", "detergente": "detergent bottle",
    "limpiador": "cleaner bottle", "limpador": "cleaner bottle", "shampoo": "shampoo bottle",
    "xampu": "shampoo bottle", "desodorante": "deodorant can", "aerosol": "spray can",
    "vela": "candle", "jarron": "vase", "vaso": "cup", "copo": "cup", "taza": "mug", "cuadro": "painting", "quadro": "painting",
    "toalla": "towel", "toalha": "towel", "cobertor": "blanket", "edredon": "comforter",
    "edredom": "comforter", "manta": "blanket", "almohada": "pillow", "travesseiro": "pillow",
    "colchon": "mattress", "colchao": "mattress", "protector": "mattress protector",
    "cortina": "curtain", "puerta": "door", "porta": "door", "plegable": "folding door",
    "repisa": "shelf", "estante": "shelf", "prateleira": "shelf", "soporte": "bracket",
    "suporte": "bracket", "lavadero": "sink", "pia": "sink", "escalon": "step stool",
    "escada": "step stool", "papelera": "trash can", "lixeira": "trash can", "caneca": "trash can",
    "dispensador": "soap dispenser", "dispenser": "soap dispenser", "jabonera": "soap dish",
    "guantes": "gloves", "luvas": "gloves", "mascarilla": "mask", "mascara": "mask",
    "chinelo": "flip flops", "sandalia": "sandal", "zapato": "shoe", "sapato": "shoe",
    "abrazadera": "hose clamp", "abracadeira": "hose clamp", "manguera": "hose", "mangueira": "hose",
    "mediacana": "molding", "moldura": "molding", "zocalo": "baseboard", "rodape": "baseboard",
    "cuerda": "rope", "corda": "rope", "caja": "box", "caixa": "box", "kit": "kit",
    # things that often share the photo (for the Instructions field)
    "tapete": "rug", "alfombra": "rug", "cadeira": "chair", "silla": "chair", "mesa": "table",
    "almofada": "pillow", "travesseiro": "pillow", "cojin": "pillow", "almohada": "pillow",
    "cabide": "hanger", "percha": "hanger", "gancho": "hook", "mao": "hand", "maos": "hand",
    "mano": "hand", "manos": "hand", "pessoa": "person", "persona": "person",
    "homem": "person", "mulher": "person", "planta": "plant", "vaso": "vase", "florero": "vase",
    "etiqueta": "label", "rotulo": "label", "logo": "logo", "embalagem": "package",
    "embalaje": "package", "manequim": "mannequin", "maniqui": "mannequin", "suporte": "stand",
    "soporte": "stand", "base": "base", "brinquedo": "toy", "juguete": "toy",
}


def to_english(sku: str) -> str:
    """'Cama pet quadrada 60x60 preta' -> 'pet bed'."""
    t = unicodedata.normalize("NFKD", sku.lower()).encode("ascii", "ignore").decode()
    words = re.findall(r"[a-z]+", t)
    found, translated = [], False
    for w in words:
        en = WORDS.get(w) or WORDS.get(w.rstrip("s")) or WORDS.get(w.rstrip("es"))
        if en and en not in found:
            found.append(en)
            if en != w:
                translated = True
    if not translated:
        # SKU already in English ("Square pet bed 60x60"): keep the known
        # English product words in their own order
        en_words = {x for v in WORDS.values() for x in v.split()}
        kept = []
        for w in words:
            w = w if w in en_words else w.rstrip("s")
            if w in en_words and w not in kept:
                kept.append(w)
        return " ".join(kept[-3:]) or "product"
    # Portuguese/Spanish put the noun first: "cama pet" -> "pet bed"
    return " ".join(reversed(found[:3]))


def find_product(img: Image.Image, sku: str, min_score: float = 0.25):
    """-> (box fractions with a small margin, phrase, score) or raises."""
    phrase = to_english(sku)
    hits = detect(img, phrase)
    if not hits or hits[0][0] < min_score:
        raise ValueError(f"did not find '{phrase}' in the photo (confidence {hits[0][0]:.2f})")
    score, b = hits[0]
    # kits and sets ("dispenser and cup", "candle with box"): join every
    # other confident box, as long as it is not the whole photo
    for sc, o in hits[1:]:
        if sc < max(min_score, 0.5 * score):
            break
        if (o[2] - o[0]) * (o[3] - o[1]) > 0.9:
            continue
        b = [min(b[0], o[0]), min(b[1], o[1]), max(b[2], o[2]), max(b[3], o[3])]
    pad = 0.015
    box = [max(0, b[0] - pad), max(0, b[1] - pad), min(1, b[2] + pad), min(1, b[3] + pad)]
    return box, phrase, score


# ------------------------------------------------ optional "Instructions" field
REMOVE_VERBS = {"remove", "without", "no", "delete", "drop", "exclude", "erase", "hide",
                "remover", "remova", "tirar", "tire", "retirar", "retire", "sem", "apagar",
                "apague", "excluir", "exclua", "quitar", "quita", "sin", "eliminar", "elimina",
                "borrar", "borra"}
ONLY_WORDS = {"only", "just", "apenas", "somente", "so", "solo", "solamente", "unicamente"}
SPLIT = re.compile(r"[,;.\n]|\b(?:and|but|e|mas|y|pero)\b")


def parse_instructions(text: str) -> tuple[list[str], list[str], bool]:
    """'keep only the bed, remove the dog' -> (['bed'], ['dog'], True).
    'manter só a cama e tirar o cachorro' -> (['bed'], ['dog'], True).

    Returns English object names to keep, to remove, and whether "only" was
    asked. Words outside the word list are skipped (written in English they
    are kept as they are)."""
    t = unicodedata.normalize("NFKD", (text or "").lower()).encode("ascii", "ignore").decode()
    keep, remove, only = [], [], False
    for clause in SPLIT.split(t):
        words = re.findall(r"[a-z]+", clause or "")
        if not words:
            continue
        if any(w in ONLY_WORDS for w in words):
            only = True
        target = remove if any(w in REMOVE_VERBS for w in words) else keep
        rest = " ".join(w for w in words if w not in REMOVE_VERBS and w not in ONLY_WORDS)
        name = to_english(rest) if rest else "product"
        if name == "product":  # not in the list: keep plain English nouns as typed
            stop = {"keep", "the", "a", "an", "of", "on", "in", "with", "manter", "mantenha",
                    "deixar", "deixe", "o", "a", "os", "as", "do", "da", "de", "el", "la",
                    "los", "las", "mantener", "dejar", "background", "fundo", "fondo"}
            plain = [w for w in rest.split() if w not in stop and len(w) > 2]
            name = " ".join(plain[-2:]) if plain else ""
        if name and name not in target:
            target.append(name)
    return keep, remove, only
