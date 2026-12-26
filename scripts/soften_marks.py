#!/usr/bin/env python3
"""Soften thin marks that a render puts into a knit: dark dots, pale nicks and thread lines.

  python3 soften_marks.py IN OUT --area "20:30,80:30,80:75,20:75" [--area ...] [--dark 6] [--pale 4]

Only marks that stand out by more than the limit (in L) are brought back, towards that limit; everything else stays pixel for pixel.
Measure the limits on the original photo first (print with --measure): the real knit has dots and light threads too, and a knit
without any looks melted. Never paint a whole area over or inpaint it: the wool grain goes flat. For a pale hair on trousers take only the
hair itself (a thin area around it, --pale 2) and nothing around it."""
import argparse
import cv2
import numpy as np
from edit_part import bgr, lab, points


def hats(im, kd=11, kb=9, s=.8):
    l = cv2.GaussianBlur(lab(im)[..., 0], (0, 0), s); e = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(l, cv2.MORPH_CLOSE, e(kd)) - l, l - cv2.morphologyEx(l, cv2.MORPH_OPEN, e(kb))


def soften(im, area, dark=None, pale=None, keep=.25):
    D, B = hats(im); d = np.zeros(D.shape, np.float32)
    if dark is not None: d += np.clip(D - dark, 0, None) * (1 - keep)
    if pale is not None: d -= np.clip(B - pale, 0, None) * (1 - keep)
    d = cv2.GaussianBlur(d, (0, 0), .7) * area * 1.15; c = np.abs(d) > .25; L = lab(im); L[..., 0] += d
    out = im.copy(); out[c] = bgr(L).round().astype(np.uint8)[c]; print('changed: %.2f%% of the picture' % (100 * c.mean())); return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src'); ap.add_argument('out', nargs='?'); ap.add_argument('--area', action='append', required=True); ap.add_argument('--dark', type=float); ap.add_argument('--pale', type=float); ap.add_argument('--measure', action='store_true')
    a = ap.parse_args(); im = cv2.imread(a.src); h, w = im.shape[:2]; m = np.zeros((h, w), np.uint8)
    for t in a.area: cv2.fillPoly(m, [np.round(np.array(points(t)) * (w / 100, h / 100)).astype(np.int32)], 1)
    if a.measure or not a.out:
        D, B = hats(im); print('dark dots 95/99/99.8%:', np.percentile(D[m > 0], [95, 99, 99.8]).round(1), ' pale marks 95/99/99.8%:', np.percentile(B[m > 0], [95, 99, 99.8]).round(1))
    if a.out: cv2.imwrite(a.out, soften(im, cv2.GaussianBlur(m.astype(np.float32), (0, 0), 6), a.dark, a.pale))
