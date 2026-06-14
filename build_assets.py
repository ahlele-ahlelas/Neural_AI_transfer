"""Resize bundled style images and generate PWA icons. Re-runnable."""
import os
from PIL import Image, ImageDraw

STYLE_DIR = 'docs/styles'

# 1) downscale style images in place (<= 400px long side)
for f in sorted(os.listdir(STYLE_DIR)):
    if not f.lower().endswith('.jpg'):
        continue
    p = os.path.join(STYLE_DIR, f)
    im = Image.open(p).convert('RGB')
    w, h = im.size
    s = min(1.0, 400 / max(w, h))
    if s < 1:
        im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    im.save(p, 'JPEG', quality=86, optimize=True)
    print('style', f, im.size, os.path.getsize(p) // 1024, 'KB')

# 2) PWA icons
def make(size):
    img = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    r = round(size * 0.22)
    d.rounded_rectangle([0, 0, size - 1, size - 1], radius=r, fill=(18, 20, 24, 255))
    c = size / 2
    rad = size * 0.26
    d.ellipse([c - rad, c - rad, c + rad, c + rad], fill=(240, 138, 93, 255))
    rad2 = size * 0.085
    cx, cy = size * 0.66, size * 0.36
    d.ellipse([cx - rad2, cy - rad2, cx + rad2, cy + rad2], fill=(120, 200, 220, 255))
    return img

make(192).save('docs/icon-192.png')
make(512).save('docs/icon-512.png')
m = Image.new('RGBA', (512, 512), (18, 20, 24, 255))
inner = make(512).resize((360, 360))
m.paste(inner, (76, 76), inner)
m.save('docs/icon-maskable-512.png')
print('icons: icon-192.png, icon-512.png, icon-maskable-512.png')
