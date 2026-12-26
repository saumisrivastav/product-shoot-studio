#!/usr/bin/env python3
"""Build a true-finish pattern sheet from REAL product photos (no drawing).

The knit relief (stitches, cable twists, ribs) is taken from a frontal original photo; the
colour and dip-dye fade are measured from an original photo of the target colourway, so the
sheet shows the real finish in the right colour and the right layout. Output: PNG (to use as an
image reference) and SVG (the same PNG embedded, plus a hidden 'measurements' layer).

  python3 pattern_sheet.py --relief FRONTAL.jpg --relief-box x0,y0,x1,y1 \
      --colour TARGET.jpg --colour-box x0,y0,x1,y1 --spec spec.json --out sheet
"""
import argparse, base64, json, io, numpy as np, cv2, svgwrite
from scipy.ndimage import gaussian_filter

def crop(path, box):
    im = cv2.imread(path); x0, y0, x1, y1 = box
    return im[y0:y1, x0:x1]

ap = argparse.ArgumentParser()
ap.add_argument('--relief', required=True); ap.add_argument('--relief-box', required=True)
ap.add_argument('--colour', required=True); ap.add_argument('--colour-box', required=True)
ap.add_argument('--spec'); ap.add_argument('--out', required=True)
a = ap.parse_args()
rb = [int(v) for v in a.relief_box.split(',')]; cb = [int(v) for v in a.colour_box.split(',')]
rel = cv2.cvtColor(crop(a.relief, rb), cv2.COLOR_BGR2LAB).astype(np.float32)
col = cv2.cvtColor(crop(a.colour, cb), cv2.COLOR_BGR2LAB).astype(np.float32)
H, W = rel.shape[:2]
# relief = local luminance detail of the real knit, lighting and fade removed
L = rel[..., 0]
relief = L - gaussian_filter(L, 25)
relief /= (relief.std() + 1e-6)
# fade = per-row mean L*a*b of the target colourway, resampled to the sheet height
rows = col.reshape(col.shape[0], -1, 3).mean(axis=1)
rows = np.stack([np.interp(np.linspace(0, len(rows) - 1, H), np.arange(len(rows)), rows[:, i]) for i in range(3)], 1)
rows = gaussian_filter(rows, (H * 0.01, 0))
tgt_std = float((col[..., 0] - gaussian_filter(col[..., 0], 25)).std())
out = np.empty((H, W, 3), np.float32)
out[..., 0] = rows[:, None, 0] + relief * tgt_std
out[..., 1] = rows[:, None, 1]; out[..., 2] = rows[:, None, 2]
bgr = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
cv2.imwrite(a.out + '.png', bgr)
ok, buf = cv2.imencode('.png', bgr)
dwg = svgwrite.Drawing(a.out + '.svg', size=(W, H))
dwg.add(dwg.image('data:image/png;base64,' + base64.b64encode(buf.tobytes()).decode(), insert=(0, 0), size=(W, H)))
if a.spec:
    s = json.load(open(a.spec)); g = dwg.g(id='measurements', style='display:none')
    for x in s.get('cable_x', []):
        X = x - s['box'][0]; g.add(dwg.line((X, 0), (X, H), stroke='lime', stroke_width=2))
    c = s['centre_x'] - s['box'][0]; g.add(dwg.line((c, 0), (c, H), stroke='red', stroke_width=2))
    dwg.add(g)
dwg.save()
print(a.out + '.png', a.out + '.svg', W, H)
