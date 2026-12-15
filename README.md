# E-Commerce Image Treatment

This app turns product photos into e-commerce main images: 1100×1100 px, pure white background, product centered with a 50 px margin. Each image is processed **only once** and becomes a file with a permanent link. There is no quota that can take the links down.

Background removal runs locally for free (BiRefNet) or through the paid Photoroom API (bring your own key).

![Before and after: a detergent bottle photographed in a kitchen sink becomes a 1100×1100 image on a pure white background](docs/before-after.jpg)

*Processed with the free local AI (BiRefNet), in about 20 seconds.*

## How the automatic mode works

1. **Transparent PNG:** uses the cutout already in the file.
2. **Photo already on a white background:** only trims the margin and fits it. No AI, under 1 s, and white parts of the product are not erased.
3. **Any other background (dark, gray, gradient, photo inside a frame):** the AI cuts out the product.
4. **Product fills the whole photo (floor tile, fabric):** fits the whole photo.

**Queue rule: SKU_NAME and (link or photo).** Each row on the screen is one image, with its SKU_NAME and a link or a photo attached on that row ("Attach photo" button, or drag the photo onto the row). The Status column shows what is missing, and the Process button only unlocks when no row is incomplete. You can paste several spreadsheet rows at once into either column, or both columns together. The SKU_NAME shows on the card (with an Edit button), goes into the CSV and into the final file name (`square-pet-bed-80edd2553a4b.jpg`).

**Instructions (optional):** a third field on each row for special cases. Write what to keep or remove, e.g. `keep only the bed, remove the dog` or `sem o tapete`. Only Photoroom AI uses it: the words are translated with the same list as the SKU and sent as what to keep (`segmentation.prompt`) and what to remove (`segmentation.negativePrompt`). "Only" or anything to remove stops Photoroom from also keeping the main subject. Requests outside the SOP, like changing colors, are not supported. The field shows on the card (Edit changes it; click Reprocess to apply) and goes into the CSV.

Doubtful results are flagged **review**. On the screen you can reprocess with the other method or click "Looks good".

**Clear history** (button above the list) removes every image from the list, after a confirmation. Images still queued or processing stay. The final images and their links are kept unless you tick "Also delete the final images", which makes those links stop working.

| Option on screen                        | When to use it                                                                                                                                                                                                                                                  |
| --------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Local AI BiRefNet (free)                | Default for everything. About 20 s per photo that is not on a white background.                                                                                                                                                                                 |
| Photoroom AI (paid)                     | Compare with the paid AI. Always listed; without a key it says "key missing". Create the key at https://app.photoroom.com/api-dashboard and paste it into `PHOTOROOM_API_KEY` in `keys.env`. Uses the SKU_NAME as text to point at the product (see below). |
| Mark the product (button on each image) | Photos with more than one object, like a dog lying on the bed that is the product. Draw a rectangle around the product and everything inside goes into the cutout (local AI SAM, about 5 s).                                                                    |

With both options, a photo already on a white background only gets its margin adjusted, with no AI and no Photoroom credit spent.

**Switched-off methods:** the SKU_NAME-guided cutout (`textbox.py`), Gemini, "Forced local AI", "No cutout" and "No AI" are still in the code but do not show on screen. To turn one back on, add it back to `METHODS` in `main.py`.

## Run it on your computer (free version)

Requirements: Python 3.11 or newer (on Windows, tick "Add Python to PATH" when installing) and 16 GB of RAM (the local AI uses about 8 GB while it works).

1. Download the code: `git clone` this repository, or on GitHub click **Code → Download ZIP** and unzip it.
2. **Windows:** double-click `start.bat`.
   **Mac/Linux:** in a terminal, `bash path/to/e-commerce-image-treatment/start.sh`.
3. The first time it installs everything (a few minutes). After that it opens right away.

If you prefer the terminal, the command must run **inside the folder that holds `main.py`**. Outside it you get the error `Could not import module "main"`:

```bash
cd path/to/e-commerce-image-treatment
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 7560
```

Open http://localhost:7560 (`start.bat` opens the browser by itself). Do not use the `http://0.0.0.0:...` address the terminal shows when the server starts with `--host 0.0.0.0`: it does not open in the browser. The first image that needs AI downloads the BiRefNet model (about 900 MB) once.

With no settings, images are saved in the `dados/imagens` folder and the links work while the computer is on. For links that always work, set up Cloudflare R2 in `keys.env` (below). Images saved locally before the switch keep their old links.

## Settings (keys.env file or environment variables)

The easiest way is to copy `keys.env.example` to `keys.env` and fill it in.

| Variable                                                                                            | What it does                                                                                                                                                                                                                                                                                                   |
| --------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET`, `R2_PUBLIC_URL` | Save to Cloudflare R2. The link becomes `R2_PUBLIC_URL/name.jpg` and works even with the app off.                                                                                                                                                                                                            |
| `PHOTOROOM_API_KEY`                                                                               | Unlocks the paid Photoroom AI method. A `sandbox_...` key is the free test mode (with a watermark).                                                                                                                                                                                                          |
| `PHOTOROOM_USE_SKU`                                                                               | 1 (default): sends the SKU_NAME, translated to English ("Cama pet" becomes "pet bed"), as text so Photoroom cuts out that product (Plus plan, US$0.10/image). 0: only removes the background (Basic plan, US$0.02/image). If no SKU word is in the `textbox.py` list, it uses the normal background removal. |
| `PHOTOROOM_KEEP_MAIN_SUBJECT`                                                                     | 1 (default): also keeps the main subject of the photo together with the SKU product.                                                                                                                                                                                                                           |
| `PHOTOROOM_LAYOUT`                                                                                | `app` (default): Photoroom only cuts out the product and the app builds the 1100×1100 white image, same as the free method. `photoroom`: Photoroom returns the finished image (1100×1100, white, centered, 50 px margin) in the same call, to compare. Always the Plus price.                            |
| `GEMINI_API_KEY`, `GEMINI_MODEL`                                                                | Unlocks the Gemini + SKU_NAME methods (switched off on screen).                                                                                                                                                                                                                                                |
| `APP_PASSWORD`                                                                                    | Asks for a password to open the app (use it on a server on the internet). Image links stay public.                                                                                                                                                                                                             |
| `PUBLIC_BASE_URL`                                                                                 | App address used in links when there is no R2 (without it, links use the address you opened in the browser).                                                                                                                                                                                                   |
| `DATA_DIR`                                                                                        | Folder for the database and files (default `dados`).                                                                                                                                                                                                                                                         |

### Create the R2 bucket

1. In the Cloudflare dashboard, open **R2** and create a bucket (e.g. `product-images`).
2. In the bucket's **Settings**, turn on public access (an `r2.dev` domain or your own domain). Copy the public URL into `R2_PUBLIC_URL`.
3. In **R2 > Manage API tokens**, create a token with read and write permission on that bucket. Copy the Access Key ID, the Secret Access Key and the Account ID.

## Files

- `pipeline.py`: background removal (pluggable) and fitting into 1100×1100.
- `main.py`: server, queue (one image at a time), API.
- `storage.py`: local disk or R2.
- `static/index.html`: the screen.
- Export: the "Download spreadsheet (CSV)" button produces `SKU_NAME, instructions, link, source, status, needs_review, method`, ready to paste into the delivery spreadsheet.
