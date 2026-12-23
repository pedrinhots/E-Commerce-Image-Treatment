# E-Commerce Image Treatment

Turn any product photo into a store-ready main image: **1100×1100 px, pure white background, product centred with a 50 px margin**. Everything runs on your own computer with free, local AI models. No cloud, no API keys, no cost per photo, and no quota that can take your links down.

![Before and after: a detergent bottle photographed in a kitchen sink becomes a 1100×1100 image on a pure white background](docs/before-after.jpg)

*Processed with the local AI (BiRefNet) in about 20 seconds.*

## Features

- **Diagnosis before any AI.** Each photo is checked against common marketplace main-image rules (square canvas, white background, centred, resolution, margins). Photos that are already fine are not touched, and by default the AI only runs when the background really needs it.
- **You choose the treatment**, for the whole batch or image by image: remove the background (BiRefNet), bring the product closer, improve the resolution (Real-ESRGAN).
- **Mark the product:** draw a box around the product when the photo has more than one object, and SAM cuts out only what is inside.
- **A checklist of the final image** on every card: ready for e-commerce, check before using, or still needs attention.
- **Go back at any time:** every change keeps the version before it, for one image or for the last batch.
- **Batch work:** drop photos, paste spreadsheet rows, or import a CSV with a `SKU_NAME` column and a link column. "Check only" mode shows the diagnosis first so you choose what to process.
- **Links and export:** each finished image gets a link served by the app (`/i/<name>`). Copy all links as `SKU_NAME + link`, or download a CSV with the link and every check.
- **First-run model download** with a progress bar on the screen.

![The app screen: treatment choices, add images, diagnosis groups and the processed images](docs/screenshot.jpg)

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

## Treatment steps

Some fixes are always automatic, because the right answer is the same for any photo. The others are optional, because the right answer changes from photo to photo.

**Automatic:** 1100×1100 size, white canvas, minimum margin (50 px) and centring. An almost-white background also becomes pure white.

**Optional:**

| Step | AI | Options | Default |
|---|---|---|---|
| **Remove the background** | BiRefNet | When needed / Always / Off | When needed |
| **Bring the product closer** (margin too wide) | none | When needed / Always / Off | When needed |
| **Improve the resolution** | Real-ESRGAN | When needed / Always / Off | Off |
| **Mark the product** (draw a rectangle) | SAM | per image only | |

- **For the batch:** section 1 of the screen. It is used for images added or processed from then on. "Apply to images already in the list" processes the images of the current filter again.
- **For one image:** "Treatment steps" on its card, with "suggested" on what the app recommends. These choices win over the batch ones.
- With the background removal off, a photo that is not white goes whole onto the white canvas and is marked for review.
- With "Bring the product closer" off, the product keeps its size in the frame (it still gets the minimum margin and is centred).
- A transparent PNG uses the cutout already in the file. A product that fills the photo (tile, fabric) is fitted whole.

### After the treatment

Once an image is treated, its card shows the checklist of the **final** image: **Ready for e-commerce**, **Check before using** (click "Looks good" to approve it) or **Still needs attention**. "What was wrong in the original" opens the first diagnosis. Whether the cutout itself is right still needs a person's eye.

When an optional step could still help, the group and the card say "can still be improved" and offer it. Nothing runs without your click. "Compare with previous" and "Go back" are on the card, and "Undo the last batch" does it for the whole batch, except the images you accepted with "Looks good".

### Diagnosis checklist

| Standard | Check | Fails when | What is done |
|---|---|---|---|
| Basic | Square canvas | width ≠ height | square white canvas |
| Basic | White background | less than 99.5 % of the border is pure white | Remove the background (AI), only if it is not almost white already |
| Basic | Centred | opposite margins differ more than `CENTER_TOL_PCT` (8 %) | centre |
| Higher | Resolution | short side below `MIN_SIDE_PX` (700 px) | bigger photo, or Improve the resolution (AI) |
| Higher | Margin not too tight | product closer than `MARGIN_MIN_PCT` (4 %) to an edge | add margin |
| Higher | Margin not too wide | more than `MARGIN_MAX_PCT` (15 %) on the long side | Bring the product closer |

An image with several problems is counted in every group it belongs to, so the groups can add up to more than the number of images. The CSV column `main_problem` names only the most important one. The ⓘ on each card shows every check and what will be done.

## AI models

All models run on your computer (ONNX on the CPU) and download once on first use.

| Model | Used for | Size |
|---|---|---|
| **BiRefNet** (`birefnet-general`, via [rembg](https://github.com/danielgatis/rembg)) | Remove the background | ~930 MB |
| **SAM ViT-B** (Segment Anything, via rembg) | Mark the product | ~360 MB |
| **Real-ESRGAN General x4v3** (Qualcomm AI Hub ONNX export, BSD-3-Clause) | Improve the resolution, optional | ~5 MB |

BiRefNet and SAM go to `~/.rembg` (or stay in `~/.u2net`, if an older version already downloaded them), Real-ESRGAN to `~/.modelos-imagens`.

**About the upscaler:** it makes logos and big text sharper, but on very small photos it can invent small letters. That is why it is off every time the page opens and works best one image at a time, from the card. Every result goes to "To review", where you compare it and undo it if needed.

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
| `PORT` | Port used by `start.bat` / `start.sh` (default 7560). |

## Files

- `main.py`: server, queue (one AI image at a time), API.
- `pipeline.py`: diagnosis, background removal and fitting into 1100×1100.
- `models.py`: model status and first-run download.
- `upscale.py`: optional AI upscaler.
- `storage.py`: local image folder.
- `static/index.html`: the screen.
