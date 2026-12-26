#!/usr/bin/env python3
"""Size of a small all-over knit (honeycomb, moss, waffle): distance between stitches, measured instead of counted by eye.

  python3 stitch_pitch.py IMAGE x0,y0,x1,y1 [--body 480] [--lo 6] [--hi 60]

The box is in percent of the picture: a flat, evenly lit piece of the knit, at least 12 stitches wide, no fold, no seam.
Prints the strongest repeats as (strength, px across, px down). With --body (width of the body in px at that height) also how many
stitches fit across the body: compare that number with the same number from the original photo. Small knits drew 20-30 % too big
in several renders and passed by eye. Repeats at (dx, dy) and (-dx, dy) belong to a honeycomb: stitches in one row are 2 x dx apart."""
import argparse
import cv2
import numpy as np


def repeats(p, lo=6, hi=60, top=7):
    g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype(np.float32); g -= cv2.GaussianBlur(g, (0, 0), 9 * max(1, p.shape[0] / 400)); g /= np.sqrt(cv2.GaussianBlur(g * g, (0, 0), 20)) + 1e-3
    w = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1])); n = 1024
    a = np.fft.fftshift(np.fft.ifft2(np.abs(np.fft.fft2(g * w, (n, n))) ** 2).real); a = (a / a.max()).astype(np.float32)
    ys, xs = np.where((a == cv2.dilate(a, np.ones((5, 5)))) & (a > .03)); out = []
    for y, x in zip(ys, xs):
        dy, dx = y - n // 2, x - n // 2
        if lo < np.hypot(dx, dy) < hi and (dy > 0 or (dy == 0 and dx > 0)): out.append((round(float(a[y, x]), 2), int(dx), int(dy)))
    return sorted(out, reverse=True)[:top]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('image'); ap.add_argument('box'); ap.add_argument('--body', type=float); ap.add_argument('--lo', type=float, default=6); ap.add_argument('--hi', type=float, default=60)
    a = ap.parse_args(); im = cv2.imread(a.image); h, w = im.shape[:2]; b = [float(v) for v in a.box.split(',')]
    r = repeats(im[int(b[1] * h / 100):int(b[3] * h / 100), int(b[0] * w / 100):int(b[2] * w / 100)], a.lo, a.hi); print(r or 'no clear repeat: take a flatter, better lit box')
    side = [abs(x) for _, x, y in r if abs(y) <= .25 * abs(x)]; slant = [2 * abs(x) for _, x, y in r if abs(x) >= 3 and abs(y) > .25 * abs(x)]
    d = min(side) if side else min(slant) if slant else 0        # columns side by side; in a honeycomb every second row is moved by half a column
    if a.body and d: print('stitches side by side across the body: about %.0f (one every %d px)' % (a.body / d, d))
