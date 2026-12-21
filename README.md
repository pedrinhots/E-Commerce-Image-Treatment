# E-Commerce Image Treatment

Turn any product photo into a store-ready main image: **1100×1100 px, pure white background, product centred with a 50 px margin**. Everything runs on your own computer with free, local AI models. No cloud, no API keys, no cost per photo, and no quota that can take your links down.

![Before and after: a detergent bottle photographed in a kitchen sink becomes a 1100×1100 image on a pure white background](docs/before-after.jpg)

*Processed with the local AI (BiRefNet) in about 20 seconds.*

## Features

- **Diagnosis before any AI.** Each photo is checked against common marketplace main-image rules (square canvas, white background, centred, resolution, margins). Photos that are already fine are not touched, and the AI only runs when the background really needs it.
- **Automatic background removal** with BiRefNet, running locally on the CPU.
- **Mark the product:** draw a box around the product when the photo has more than one object, and SAM cuts out only what is inside.
- **Enhance resolution (AI), optional:** a small upscaler for low-resolution photos, with a before/after comparison and Undo.
- **Batch work:** drop photos, paste spreadsheet rows, or import a CSV with a `SKU_NAME` column and a link column. "Check only" mode shows the diagnosis first so you choose what to process.
- **Links and export:** each finished image gets a link served by the app (`/i/<name>`). Copy all links as `SKU_NAME + link`, or download a CSV with the link and every check.
- **First-run model download** with a progress bar on the screen.

![The app screen: add images, diagnosis groups and the processed images](docs/screenshot.jpg)

## Run it

Requirements: Python 3.11 or newer (on Windows, tick "Add Python to PATH" when installing) and 16 GB of RAM (the background AI uses about 8 GB while it works).

1. Download the code: `git clone` this repository, or on GitHub click **Code → Download ZIP** and unzip it.
2. **Windows:** double-click `start.bat`.
   **Mac/Linux:** in a terminal, `bash path/to/E-Commerce-Image-Treatment/start.sh`.
3. The first time it installs everything (a few minutes) and opens http://localhost:7560.

If you prefer the terminal, run it **inside the folder that holds `main.py`**:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 7560
```

On the first photo that needs AI, the screen shows "Preparing the local AI" and downloads the models once (needs access to github.com). After that they are reused.

## How it works

1. **Transparent PNG:** uses the cutout already in the file.
2. **Photo already on white:** only trims and fits it. No AI, under 1 s.
3. **Any other background:** BiRefNet cuts out the product.
4. **Product fills the whole photo (tile, fabric):** fits the whole photo.
5. **Mark the product** (button on each result): SAM cuts out what is inside your box.

Every result is placed on a pure white 1100×1100 canvas, centred, with the product at most 1000 px on its long side.

### Diagnosis checklist

| Standard | Check | Fails when | What is done |
|---|---|---|---|
| Basic | Square canvas | width ≠ height | square white canvas |
| Basic | White background | less than 99.5 % of the border is pure white | AI cutout |
| Basic | Centred | opposite margins differ more than `CENTER_TOL_PCT` (8 %) | centre |
| Higher | Resolution | short side below `MIN_SIDE_PX` (700 px) | needs a bigger photo (or the optional upscaler) |
| Higher | Margin not too tight | product closer than `MARGIN_MIN_PCT` (4 %) to an edge | add margin |
| Higher | Margin not too wide | more than `MARGIN_MAX_PCT` (15 %) on the long side | enlarge the product |

Each image is grouped by its main problem. The ⓘ on each card shows every check and what will be done.

## AI models

All models run on your computer (ONNX on the CPU) and download once on first use.

| Model | Used for | Size |
|---|---|---|
| **BiRefNet** (`birefnet-general`, via [rembg](https://github.com/danielgatis/rembg)) | automatic background removal | ~930 MB |
| **SAM ViT-B** (Segment Anything, via rembg) | Mark the product | ~360 MB |
| **Real-ESRGAN General x4v3** (Qualcomm AI Hub ONNX export, BSD-3-Clause) | Enhance resolution, optional | ~5 MB |

BiRefNet and SAM go to `~/.u2net`, Real-ESRGAN to `~/.modelos-imagens`.

**About the upscaler:** it makes logos and big text sharper, but on very small photos it can invent small letters. That is why it never runs by itself: you click it per image, compare, and Undo if needed.

## Links

Finished images are saved in `dados/imagens` and served by the app at `/i/<name>`. A link keeps working while the app is running and the file is there. Each processing creates a new file name, so a link already handed out never changes under anyone. "Clear history" keeps the final images unless you tick the option to delete them.

## Settings (optional)

Copy `keys.env.example` to `keys.env` and change what you need. `keys.env` is ignored by git.

| Variable | What it does |
|---|---|
| `APP_PASSWORD` | Asks for a password to open the app (for a server on the internet). Image links stay public. |
| `PUBLIC_BASE_URL` | App address used in links (default: the address you opened in the browser). |
| `DATA_DIR` | Folder for the database and images (default `dados`). |
| `MARGIN_MIN_PCT`, `MARGIN_MAX_PCT`, `CENTER_TOL_PCT`, `MIN_SIDE_PX` | Diagnosis limits (see the checklist above). |
| `DOWNLOADS_AT_ONCE` | How many links are downloaded and checked at the same time (default 4). |
| `FRAME_CHECK` | `1` sends a photo inside a white frame to the AI (off by default). |
| `PORT` | Port used by `start.bat` / `start.sh` (default 7560). |

## Files

- `main.py`: server, queue (one AI image at a time), API.
- `pipeline.py`: diagnosis, background removal and fitting into 1100×1100.
- `models.py`: model status and first-run download.
- `upscale.py`: optional AI upscaler.
- `storage.py`: local image folder.
- `static/index.html`: the screen.
