#!/usr/bin/env python3
"""Bring a soft knit up to the crispness of its sister picture (one frame of a set often has a sharp face and a woolly knit).

  python3 knit_detail.py SOFT SISTER OUT --mask MASK.png --box 38,40,60,62 --sister-box 38,40,60,62

MASK = garment mask of SOFT (garment_mask.py). The two boxes (percent) show the same piece of knit in both pictures.
The knit is split into fine bands; each band is raised, inside the garment only, to the strength it has in the sister picture and
only where it is weaker, so a neckband that is already crisp stays as it is. A little yarn grain is added. Tone and colour do not move."""
import argparse
import cv2
import numpy as np

SIGMAS, CAPS = (.7, 1.2, 2., 3.4), (2.5, 1.9, 1.35, 1.2)


def bands(a):
    g = cv2.cvtColor(np.clip(a, 0, 255).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)[..., 0]; p = g; o = []
    for s in SIGMAS: q = cv2.GaussianBlur(g, (0, 0), s); o.append(p - q); p = q
    return g, o


def cut(shape, box):
    h, w = shape[:2]; x0, y0, x1, y1 = box; return slice(int(y0 * h / 100), int(y1 * h / 100)), slice(int(x0 * w / 100), int(x1 * w / 100))


def raise_detail(im, sister, mask, box, sbox, grain=1.5):
    im = im.astype(np.float32); g, B = bands(im); _, C = bands(sister); b, c = cut(g.shape, box), cut(sister.shape, sbox)
    print('strength needed per band', [round(float(C[i][c].std() / B[i][b].std()), 2) for i in range(4)])
    M = cv2.GaussianBlur(cv2.erode(np.clip((mask.astype(np.float32) / 255 - .5) / .3, 0, 1), np.ones((5, 5), np.uint8)), (0, 0), 2.5); k = cv2.GaussianBlur(M, (0, 0), 14) + 1e-3
    lum = cv2.GaussianBlur(g * M, (0, 0), 14) / k / np.median(g[b]); d = 0
    for i, cap in enumerate(CAPS):
        loc = np.sqrt(cv2.GaussianBlur(B[i] ** 2 * M, (0, 0), 14) / k); d = d + (np.clip(C[i][c].std() * np.clip(lum, .45, 1.25) / (loc + 1e-3), 1, cap) - 1) * B[i]
    f = cv2.GaussianBlur(np.random.default_rng(2).normal(0, 1, g.shape).astype(np.float32), (0, 0), sigmaX=.55, sigmaY=.9); d = d + f / f.std() * grain * np.clip(g / 50, .3, 1.1)
    L = cv2.cvtColor(im / 255, cv2.COLOR_BGR2LAB); L[..., 0] = np.clip(L[..., 0] + 16 * np.tanh(d / 16) * M, 0, 100)
    return (cv2.cvtColor(L, cv2.COLOR_LAB2BGR) * 255).clip(0, 255).round().astype(np.uint8)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('soft'); ap.add_argument('sister'); ap.add_argument('out'); ap.add_argument('--mask', required=True); ap.add_argument('--box', required=True); ap.add_argument('--sister-box', required=True)
    a = ap.parse_args(); f = lambda s: [float(v) for v in s.split(',')]; im = cv2.imread(a.soft); m = cv2.resize(cv2.imread(a.mask, 0), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_LINEAR)
    cv2.imwrite(a.out, raise_detail(im, cv2.imread(a.sister), m, f(a.box), f(a.sister_box)))
