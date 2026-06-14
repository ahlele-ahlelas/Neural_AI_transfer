# Atelier — Advanced Neural Style Transfer

A higher-accuracy take on the AdaIN NST project
([shradha-khapra/ai-nst-project](https://github.com/shradha-khapra/ai-nst-project)),
in two pieces:

1. **`AI_NST_Advanced_Colab.ipynb`** — the heavy engine, runs **entirely on Google Colab** (nothing on your PC).
2. **`docs/`** — a deployable dark-themed web app (HTML/CSS/JS) that stylizes images right in the browser, and can optionally call the Colab engine for maximum quality.

---

## Part 1 — The Colab notebook (high quality)

### Run it
1. [Google Colab](https://colab.research.google.com/) → **File → Upload notebook** → `AI_NST_Advanced_Colab.ipynb`.
2. **Runtime → Change runtime type → GPU (T4)**.
3. **Runtime → Run all**. Cell **5A** = sample images, **5B** = upload your own.

### Why it beats the original
The original uses a fast feed-forward **AdaIN** decoder (one shot, lower fidelity).
This version uses **optimization-based** transfer plus modern upgrades:

- Optimization NST (Gatys et al.) — optimizes the pixels directly → far more faithful texture
- Multi-scale coarse-to-fine → sharp high-res output, fewer artifacts
- VGG19 with average pooling → smoother, cleaner style
- Total-variation regularization → denoised result
- Per-layer style weights + `alpha` content/style trade-off
- Color preservation (keep original colors, transfer only texture)
- Multi-style blending (mix styles with weights)

### Tuning (cell 6)
| Knob | Effect |
|---|---|
| `style_weight` (1e5–1e7) | stronger style |
| `content_weight` / `alpha` | keep more original structure |
| `tv_weight` (1e-4–1e-2) | smoother / less noise |
| `scales` | `(256,512)` fast preview, `(512,1024)` high-res |
| `steps` (200–500) | closer convergence |
| `preserve_color=True` | keep photo colors |
| `optimizer_name='adam'` | fallback if L-BFGS OOMs on big images |

---

## Part 2 — The web app (`docs/`)

A static, dependency-free front-end. Two engines:

- **Browser** (default): TensorFlow.js arbitrary stylization. Instant, on-device, works fully deployed with zero setup.
- **Colab HQ** (optional): sends the job to the notebook's GPU over a public URL for the high-quality optimization engine.

Features:
- Drag / drop / paste / preset inputs, style-strength slider, output-size selector, color preservation
- Before/after compare slider, multi-engine toggle, one-click PNG download
- **Webcam + live video** — snapshot a frame as content, or stylize the camera stream in real time
- **Two-style blend** — pick a second style and a slider mixes them (interpolated style bottlenecks)
- **PWA / offline** — installable; a service worker caches the app + TF.js models, so it runs with no internet after first load
- Dark studio theme, keyboard-accessible, responsive, reduced-motion aware

### Deploy to GitHub Pages
1. Push this repo to GitHub.
2. **Settings → Pages → Source: Deploy from a branch → Branch: `main`, Folder: `/docs`** → Save.
3. Visit `https://<you>.github.io/<repo>/`. Done — the Browser engine works immediately.

(Test locally first with: `cd docs && python -m http.server 8000`, open <http://localhost:8000>.)

### Install as an app (PWA)
Once deployed over HTTPS (GitHub Pages qualifies), open it in Chrome/Edge and use the
install icon in the address bar (or Android "Add to home screen"). After the first online
run it works offline.

### Connect the Colab GPU (optional, for top quality)
1. Run the notebook through **cell 11** (FastAPI + ngrok). Paste your free
   [ngrok authtoken](https://dashboard.ngrok.com/get-started/your-authtoken) into the cell.
2. Copy the **public URL** it prints.
3. In the web app: click the gear → paste the URL → **Test connection** → **Save & use**.
4. Flip the engine toggle to **Colab HQ** and stylize.

---

## Files
```
AI_NST_Advanced_Colab.ipynb   Colab notebook (engine + optional web backend)
build_notebook.py             regenerates the notebook (python build_notebook.py)
docs/                         the web app (GitHub Pages root)
  index.html  styles.css  app.js  manifest.webmanifest  service-worker.js
  .nojekyll  icon-*.png  styles/*.jpg
PRODUCT.md                    design/product brief
```

## Credits
Style presets are public-domain / classic style-transfer images. In-browser model:
[reiinakano/arbitrary-image-stylization-tfjs](https://github.com/reiinakano/arbitrary-image-stylization-tfjs).
