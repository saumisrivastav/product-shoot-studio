#!/usr/bin/env python3
"""Draw a labelled pixel grid on an image so a knit box and the centre-front x can be read off.
  python3 grid.py IMAGE OUT.jpg [--step 50]                       whole image, scaled to 1000 px
  python3 grid.py IMAGE OUT.jpg --crop x0,y0,x1,y1 --zoom 3        zoomed crop, 10 px grid, labels in image pixels
Always read the centre front (middle of the neck rib, outer edges) from a --crop zoom of the neckline."""
import argparse
from PIL import Image, ImageDraw
ap = argparse.ArgumentParser(); ap.add_argument('image'); ap.add_argument('out')
ap.add_argument('--step', type=int, default=50); ap.add_argument('--crop'); ap.add_argument('--zoom', type=float, default=3)
a = ap.parse_args()
im = Image.open(a.image).convert('RGB')
if a.crop:
    x0, y0, x1, y1 = [int(v) for v in a.crop.split(',')]
    z = a.zoom; c = im.crop((x0, y0, x1, y1)); c = c.resize((int(c.width * z), int(c.height * z))); d = ImageDraw.Draw(c)
    for x in range(x0 - x0 % 10, x1, 10):
        X = (x - x0) * z; big = x % 50 == 0
        d.line([(X, 0), (X, c.height)], fill=(255, 255, 0) if big else (255, 0, 0), width=1)
        if big: d.text((X + 2, 2), str(x), fill=(255, 255, 0))
    for y in range(y0 - y0 % 50, y1, 50):
        Y = (y - y0) * z; d.line([(0, Y), (12, Y)], fill=(0, 255, 255), width=2); d.text((14, Y - 6), str(y), fill=(0, 255, 255))
    c.save(a.out, quality=90); print(f'{a.out}: crop {a.crop} zoom {z}; labels are image pixels'); raise SystemExit
w, h = im.size; d = ImageDraw.Draw(im)
for x in range(0, w, a.step):
    big = x % (a.step * 4) == 0
    d.line([(x, 0), (x, h)], fill=(255, 255, 0) if big else (255, 0, 0), width=2 if big else 1)
    if big: d.text((x + 4, 4), str(x), fill=(255, 255, 0))
for y in range(0, h, a.step * 4):
    d.line([(0, y), (w, y)], fill=(0, 255, 255), width=2); d.text((5, y + 5), str(y), fill=(0, 255, 255))
s = 1000 / max(w, h)
im.resize((int(w * s), int(h * s))).save(a.out, quality=85)
print(f'{a.out}: shown at scale {s:.3f}; divide what you read by {s:.3f} to get image pixels')
