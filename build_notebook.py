import json

cells = []

def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text})

def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text})

md(r'''# 🎨 Advanced Neural Style Transfer — Colab Edition

A higher-accuracy reimplementation of the AdaIN NST project
([shradha-khapra/ai-nst-project](https://github.com/shradha-khapra/ai-nst-project)),
rebuilt to run **100% on Google Colab** — nothing installed on your own PC.

### What is improved vs the original (fast AdaIN feed-forward)
| Upgrade | Why it is more accurate |
|---|---|
| **Optimization-based transfer** (Gatys et al.) | Directly optimizes the image → far more faithful texture & detail than a one-shot decoder |
| **Multi-scale coarse-to-fine** | Sharp high-resolution output, fewer artifacts |
| **VGG19 + average pooling** | Smoother gradients, cleaner style (Gatys recommendation) |
| **Total-variation regularization** | Removes high-frequency noise |
| **Per-layer style weights + `alpha`** | Fine control of content/style trade-off |
| **Color preservation** | Keep the photo's original colors, transfer only texture |
| **Multi-style blending** | Mix several styles with weights |

### How to run
1. `Runtime → Change runtime type → Hardware accelerator: **GPU (T4)**`
2. `Runtime → Run all` (or run cells top to bottom).
''')

code(r'''#@title 1. Check GPU
import torch
print('PyTorch', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
else:
    print('No GPU detected. Runtime -> Change runtime type -> GPU for ~50x speedup.')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')''')

code(r'''#@title 2. Imports & helpers
import io, requests
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
from torchvision.models import vgg19, VGG19_Weights
import matplotlib.pyplot as plt

to_tensor = T.ToTensor()
to_pil = T.ToPILImage()

def load_image(src, max_size=512):
    """Load from local path, URL, file-like, or PIL.Image -> RGB PIL (long side <= max_size)."""
    if isinstance(src, Image.Image):
        img = src.convert('RGB')
    elif isinstance(src, str) and src.startswith(('http://', 'https://')):
        img = Image.open(io.BytesIO(requests.get(src, timeout=30).content)).convert('RGB')
    else:
        img = Image.open(src).convert('RGB')
    if max_size:
        w, h = img.size
        scale = max_size / max(w, h)
        if scale < 1:
            img = img.resize((round(w*scale), round(h*scale)), Image.LANCZOS)
    return img

def pil_to_tensor(img, size=None):
    if size is not None:
        w, h = img.size
        scale = size / max(w, h)
        img = img.resize((max(1, round(w*scale)), max(1, round(h*scale))), Image.LANCZOS)
    return to_tensor(img).unsqueeze(0)

def tensor_to_pil(t):
    return to_pil(t.detach().cpu().clamp(0, 1).squeeze(0))

def show(images, titles, figsize=(16, 6)):
    n = len(images)
    plt.figure(figsize=figsize)
    for i, (im, t) in enumerate(zip(images, titles)):
        plt.subplot(1, n, i + 1); plt.imshow(im); plt.title(t); plt.axis('off')
    plt.tight_layout(); plt.show()''')

code(r'''#@title 3. VGG19 feature extractor (avg-pool, ImageNet-normalized)
VGG_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
VGG_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
def normalize(x):
    return (x - VGG_MEAN) / VGG_STD

LAYER_NAMES = {1: 'relu1_1', 6: 'relu2_1', 11: 'relu3_1', 20: 'relu4_1', 22: 'relu4_2', 29: 'relu5_1'}
STYLE_LAYERS = ['relu1_1', 'relu2_1', 'relu3_1', 'relu4_1', 'relu5_1']
CONTENT_LAYERS = ['relu4_2']

class VGGFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features.eval()
        for i, layer in enumerate(vgg):          # avg-pool -> smoother style (Gatys)
            if isinstance(layer, nn.MaxPool2d):
                vgg[i] = nn.AvgPool2d(kernel_size=2, stride=2)
        self.vgg = vgg
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x, layers):
        feats, want, last = {}, set(layers), max(k for k, v in LAYER_NAMES.items() if v in layers)
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            name = LAYER_NAMES.get(i)
            if name in want:
                feats[name] = x
            if i >= last:
                break
        return feats

vgg_model = VGGFeatures().to(device)
print('VGG19 feature extractor ready.')''')

code(r'''#@title 4. Losses + multi-scale style-transfer engine
def gram_matrix(x):
    b, c, h, w = x.size()
    f = x.view(b, c, h * w)
    return torch.bmm(f, f.transpose(1, 2)) / (c * h * w)

def tv_loss(x):
    return (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean() + \
           (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()

def preserve_colors(content_pil, output_pil):
    """Keep content colors, use stylized luminance (YCbCr trick)."""
    out = output_pil.resize(content_pil.size, Image.LANCZOS).convert('YCbCr')
    con = content_pil.convert('YCbCr')
    y, _, _ = out.split()
    _, cb, cr = con.split()
    return Image.merge('YCbCr', (y, cb, cr)).convert('RGB')

def style_transfer(content_pil, style_pil,
                   scales=(400, 640), steps=300,
                   content_weight=1.0, style_weight=1e6, tv_weight=1e-3,
                   alpha=1.0, style_layer_weights=None, style_blend=None,
                   init='content', optimizer_name='lbfgs',
                   preserve_color=False, verbose=True):
    """Multi-scale optimization NST. `style_pil` may be a single PIL or a list (blended)."""
    styles = list(style_pil) if isinstance(style_pil, (list, tuple)) else [style_pil]
    blend = style_blend or [1.0 / len(styles)] * len(styles)
    if style_layer_weights is None:
        style_layer_weights = {l: 1.0 for l in STYLE_LAYERS}

    prev = None
    for scale in scales:
        content_t = pil_to_tensor(content_pil, scale).to(device)
        H, W = content_t.shape[2], content_t.shape[3]
        with torch.no_grad():
            content_target = vgg_model(normalize(content_t), CONTENT_LAYERS)['relu4_2'].detach()
            style_targets = {l: 0.0 for l in STYLE_LAYERS}
            for w, sp in zip(blend, styles):
                sf = vgg_model(normalize(pil_to_tensor(sp, scale).to(device)), STYLE_LAYERS)
                for l in STYLE_LAYERS:
                    style_targets[l] = style_targets[l] + w * gram_matrix(sf[l]).detach()

        if prev is None:
            img = content_t.clone() if init == 'content' else torch.rand_like(content_t)
        else:
            img = F.interpolate(prev, size=(H, W), mode='bilinear', align_corners=False)
        img = img.clone().clamp(0, 1).requires_grad_(True)

        if optimizer_name == 'lbfgs':
            optimizer = torch.optim.LBFGS([img], max_iter=steps, line_search_fn='strong_wolfe')
        else:
            optimizer = torch.optim.Adam([img], lr=0.02)

        run = [0]
        def closure():
            optimizer.zero_grad()
            x = img.clamp(0, 1)
            feats = vgg_model(normalize(x), STYLE_LAYERS + CONTENT_LAYERS)
            c_loss = F.mse_loss(feats['relu4_2'], content_target)
            s_loss = sum(style_layer_weights[l] * F.mse_loss(gram_matrix(feats[l]), style_targets[l])
                         for l in STYLE_LAYERS)
            loss = content_weight * alpha * c_loss + style_weight * s_loss + tv_weight * tv_loss(x)
            loss.backward()
            run[0] += 1
            if verbose and run[0] % 50 == 0:
                print(f'  scale {scale}  step {run[0]:4d}  total {loss.item():9.2f}  '
                      f'content {c_loss.item():.4f}  style {s_loss.item():.4f}')
            return loss

        if optimizer_name == 'lbfgs':
            optimizer.step(closure)
        else:
            for _ in range(steps):
                optimizer.step(closure)
        prev = img.detach().clamp(0, 1)

    out = tensor_to_pil(prev)
    if preserve_color:
        out = preserve_colors(content_pil, out)
    return out

print('Engine ready.')''')

md(r'''## 5. Provide your images
**Option A** below uses sample images from the web. Skip to **Option B** to upload your own.''')

code(r'''#@title 5A. Use sample images (web)
content_url = 'https://pytorch.org/tutorials/_static/img/neural-style/dancing.jpg'
style_url   = 'https://pytorch.org/tutorials/_static/img/neural-style/picasso.jpg'

content_img = load_image(content_url, max_size=512)
style_img   = load_image(style_url,   max_size=512)
show([content_img, style_img], ['Content', 'Style'])''')

code(r'''#@title 5B. (Optional) Upload your own images
# Run this cell, pick your CONTENT image, then your STYLE image.
from google.colab import files

print('Upload CONTENT image:')
c = files.upload()
content_img = load_image(io.BytesIO(list(c.values())[0]), max_size=512)

print('Upload STYLE image:')
s = files.upload()
style_img = load_image(io.BytesIO(list(s.values())[0]), max_size=512)

show([content_img, style_img], ['Content', 'Style'])''')

code(r'''#@title 6. Run high-accuracy style transfer
result = style_transfer(
    content_img, style_img,
    scales=(400, 640),      # coarse->fine. Raise 640 to 768/1024 for more detail (slower)
    steps=300,              # L-BFGS iterations per scale
    content_weight=1.0,
    style_weight=1e6,       # higher = stronger style
    tv_weight=1e-3,         # higher = smoother / less noise
    alpha=1.0,              # higher = preserve content more
    preserve_color=False,   # True = keep original colors, transfer only texture
)
show([content_img, style_img, result], ['Content', 'Style', 'Stylized'])''')

code(r'''#@title 7. Save & download result
result.save('stylized.png')
from google.colab import files
files.download('stylized.png')''')

md(r'''## 8. Parameter cheat-sheet
- **style_weight** `1e5`–`1e7`: strength of stylization.
- **content_weight / alpha**: raise to keep more of the original structure.
- **tv_weight** `1e-4`–`1e-2`: raise to denoise/smooth, lower to keep fine texture.
- **scales**: `(256, 512)` fast preview; `(512, 1024)` high-res (needs T4/▶ more time).
- **steps** `200`–`500`: more = closer convergence.
- **preserve_color=True**: keep the photo's colors, transfer only brush texture.
- **optimizer_name='adam'**: fallback if L-BFGS runs out of memory on huge images.''')

md(r'''## 9. (Bonus) Blend multiple styles
Mix several style images with weights that sum to 1.''')

code(r'''#@title 9. Multi-style blend
style_a = load_image('https://pytorch.org/tutorials/_static/img/neural-style/picasso.jpg', 512)
style_b = load_image('https://upload.wikimedia.org/wikipedia/commons/thumb/e/ea/Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg/640px-Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg', 512)

blended = style_transfer(
    content_img, [style_a, style_b],
    style_blend=[0.5, 0.5],   # weights must sum to 1
    scales=(400, 640), steps=300, style_weight=1e6,
)
show([content_img, style_a, style_b, blended], ['Content', 'Style A', 'Style B', 'Blended'], figsize=(20, 6))''')

md(r'''## 10. (Optional) The original AdaIN project, for reference
This clones the original repo into Colab so you can inspect the fast feed-forward
AdaIN implementation and its Flask app. It is **not** required for the steps above.''')

code(r'''#@title 10. Clone original repo (reference only)
!git clone --depth 1 https://github.com/shradha-khapra/ai-nst-project.git
!ls -R ai-nst-project/NST_Code | head -40''')

md(r'''## 11. (Optional) Serve this engine to the Atelier web app
Turn this notebook into a GPU backend for the deployed front-end. Run the cell,
copy the printed **public URL**, open the web app, click the gear -> paste the URL ->
**Save & use**. Switch the engine toggle to **Colab HQ**.

> ngrok now needs a free authtoken: grab it at
> https://dashboard.ngrok.com/get-started/your-authtoken and paste it below.''')

code(r'''#@title 11. Launch GPU backend (FastAPI + ngrok)
!pip -q install fastapi "uvicorn[standard]" pyngrok nest_asyncio python-multipart

import io, nest_asyncio, uvicorn
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pyngrok import ngrok

NGROK_AUTHTOKEN = ''  #@param {type:"string"}
if NGROK_AUTHTOKEN:
    ngrok.set_auth_token(NGROK_AUTHTOKEN)

api = FastAPI(title='Atelier NST backend')
api.add_middleware(CORSMiddleware, allow_origins=['*'],
                   allow_methods=['*'], allow_headers=['*'])

@api.get('/health')
def health():
    return {'status': 'ok', 'device': str(device)}

@api.post('/stylize')
async def stylize(content: UploadFile = File(...),
                  style: UploadFile = File(...),
                  max_size: int = Form(512),
                  steps: int = Form(200),
                  style_weight: float = Form(1e6),
                  preserve_color: bool = Form(False)):
    c = load_image(io.BytesIO(await content.read()), max_size=max_size)
    s = load_image(io.BytesIO(await style.read()), max_size=512)
    out = style_transfer(c, s, scales=(max_size,), steps=steps,
                         style_weight=style_weight,
                         preserve_color=preserve_color, verbose=False)
    buf = io.BytesIO(); out.save(buf, 'PNG')
    return Response(buf.getvalue(), media_type='image/png')

ngrok.kill()
public = ngrok.connect(8000)
print('=' * 60)
print('PUBLIC URL (paste into the web app):', public.public_url)
print('=' * 60)

nest_asyncio.apply()
uvicorn.run(api, host='0.0.0.0', port=8000)''')

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

with open("AI_NST_Advanced_Colab.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print("wrote AI_NST_Advanced_Colab.ipynb with", len(cells), "cells")
