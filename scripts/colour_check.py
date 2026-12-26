#!/usr/bin/env python3
"""Is the knit in the new pictures the colour of the real garment? Measures only, changes nothing.

  python3 colour_check.py old  ORIG1.jpg "KNIT" "WHITE" ORIG2.jpg "KNIT" "WHITE" ... [--true a,b]
  python3 colour_check.py even NEW1.jpg MASK1.png NEW2.jpg MASK2.png ... [--target a,b] [--part top|bottom]
  python3 colour_check.py leak BEFORE.jpg AFTER.png MASK.png [--map map.jpg]

Boxes are "x0,y0,x1,y1" in % of the picture. KNIT = a wide lit area of the garment (for a fade one end at a time).
WHITE = something in the same light that is white or grey in reality: white trousers, a white shirt, a grey sister
sweater. Is it cream in reality, give its true colour with --true (for example 0,5).

old   Old photos were taken in lamp or evening light, and that tint is on the knit as well. For each photo it prints the
      knit as seen, the tint of the light, and the knit with the light taken out; then the mean over all photos and the
      span "half to all of the light taken out". The knit in the new pictures belongs inside that span.
      Never match to one photo alone (the bluest or the warmest), nor to the photos as seen.
even  Every new picture in small cells: lit and shaded cloth separately, and how far the cells lie from the target.
      One picture that differs from its sisters shows at once. MASK = outline from garment_mask.py.
leak  After a colour step: did anything but the garment change? Looks at everything outside the outline, and also inside
      it at what is lighter than the knit or looks like skin, because an outline can cover the gap beside an arm.

Colours are printed as L, a, b (CIE Lab) and as "share" = a/(L+16), b/(L+16). The share stays the same when a fold gets
lighter or darker, so pictures of different brightness can be compared. A difference below about 2 units is not visible
next to a different backdrop; correct only what is off by more than that and is backed by a second sign (a sister
photo, the colour's name, the shop's swatch; a swatch taken from the same old photos carries the same tint).
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from match_colour import lab, lin, srgb, unlab  # noqa: E402


def rd(p, flag=1):
    im = cv2.imread(p, flag)
    if im is None:
        sys.exit(f'cannot read {p}')
    return im


def box(q, im):
    v = [float(k) for k in q.split(',')]
    if len(v) != 4 or not (0 <= v[0] < v[2] <= 100 and 0 <= v[1] < v[3] <= 100):
        sys.exit(f'box "{q}" must be x0,y0,x1,y1 in % of the picture')
    h, w = im.shape[:2]
    return im[int(v[1] * h / 100):int(v[3] * h / 100), int(v[0] * w / 100):int(v[2] * w / 100)]


soft = lambda im, s=2.: lab(cv2.GaussianBlur(im, (0, 0), s).astype(np.float32) / 255)
share = lambda v: (v[..., 1] / (v[..., 0] + 16), v[..., 2] / (v[..., 0] + 16))
txt = lambda v: 'L %4.1f a %+5.1f b %+5.1f (share %+.3f,%+.3f)' % (*v, *share(np.asarray(v)))


def white_of(im, q):
    p = soft(box(q, im)).reshape(-1, 3)
    p = p[(p[:, 0] < 97) & (p[:, 0] > np.percentile(p[:, 0], 40))]          # folds and burnt-out spots left out
    return np.median(p, 0)


def light_out(knit, seen, true):
    """one gain per channel in linear light: the light that turns the true colour of the white into the seen one"""
    g = lin(unlab(np.float32(seen))) / lin(unlab(np.float32([seen[0], *true])))
    return lab(srgb(lin(unlab(np.float32(knit))) / g).astype(np.float32).reshape(1, 1, 3))[0, 0]


def old(a):
    if len(a.files) % 3:
        sys.exit('old: photo, knit box, white box; three values per photo')
    S, O = [], []
    for p, k, q in zip(*[iter(a.files)] * 3):
        im = rd(p); knit = np.median(soft(box(k, im)).reshape(-1, 3), 0); w = white_of(im, q); o = light_out(knit, w, a.true)
        note = '' if w[0] > 55 else '  (reference is dark: do not trust)'
        print(f'{os.path.basename(p)}\n  as seen   {txt(knit)}\n  the white {txt(w)}{note}\n  light out {txt(o)}'); S.append(knit); O.append(o)
    s, o = np.mean(S, 0), np.mean(O, 0); h = (s + o) / 2
    print(f'\nmean of {len(S)} photos\n  as seen   {txt(s)}\n  half out  {txt(h)}\n  light out {txt(o)}')
    (a0, b0), (a1, b1) = share(h), share(o)
    print(f'the new knit belongs between share {a0:+.3f},{b0:+.3f} and {a1:+.3f},{b1:+.3f}; middle {(a0 + a1) / 2:+.3f},{(b0 + b1) / 2:+.3f}')
    if len(S) > 1:
        d = [np.hypot(*(np.array(share(x)) - share(o))) * (x[0] + 16) for x in O]
        print(f'with the light out, single photos lie up to {max(d):.1f} units from the mean' + ('; too much for a tight target, look for a better white' if max(d) > 3 else ''))


def even(a):
    if len(a.files) % 2:
        sys.exit('even: picture, mask; two values per picture')
    R = []
    for p, q in zip(*[iter(a.files)] * 2):
        im = rd(p); m = cv2.resize(rd(q, 0), im.shape[1::-1]) > 128; h, w = m.shape; k = max(h, w) / 2400
        c = int(np.clip(np.sqrt(m.sum()) / 32, 6, 40))                      # cells follow the size of the garment, not of the picture
        m = cv2.erode(m.astype(np.uint8), np.ones((3, 3)), iterations=max(1, int(8 * k)))
        ys = np.nonzero(m.any(1))[0]
        if not len(ys):
            sys.exit(f'{q}: empty mask')
        y0, y1 = ys[0], ys[-1]; third = (y1 - y0) // 3
        if a.part == 'top':
            m[y0 + third:] = 0
        if a.part == 'bottom':
            m[:y1 - third] = 0
        L = soft(im, 2 * k); C = []
        for y in range(0, h - c, c):
            for x in range(0, w - c, c):
                z = m[y:y + c, x:x + c] > 0
                if z.mean() > .8:
                    C.append(np.median(L[y:y + c, x:x + c][z], 0))
        C = np.array(C)
        if len(C) < 10:
            print(f'{os.path.basename(p)}: left out, hardly any garment under the mask'); continue
        C = C[C[:, 0] > min(12, np.percentile(C[:, 0], 30))]; R.append((os.path.basename(p), C))
    if not R:
        sys.exit('nothing to compare')
    lit = lambda C: C[C[:, 0] >= np.percentile(C[:, 0], 60)]
    dark = lambda C: C[C[:, 0] <= np.percentile(C[:, 0], 30)]
    mid = lambda C: np.array([np.median(v) for v in share(C)])
    t = np.array(a.target) if a.target else np.median([mid(lit(C)) for _, C in R], 0)
    print(f'target share {t[0]:+.3f},{t[1]:+.3f} ({"given" if a.target else "median of the lit cloth of these pictures"})')
    for n, C in R:
        l, d = lit(C), dark(C); u, v = share(C); off = np.hypot(u - t[0], v - t[1]) * (C[:, 0] + 16); g = np.hypot(*(mid(l) - t)) * (np.median(l[:, 0]) + 16)
        print('%-34s lit L %3.0f %+.3f,%+.3f | shade L %3.0f %+.3f,%+.3f | cells off by %.1f, worst tenth %.1f%s' % (
            n[:34], np.median(l[:, 0]), *mid(l), np.median(d[:, 0]), *mid(d), np.median(off), np.percentile(off, 90),
            '  <- near black: does the mask run into the trousers?' if np.median(l[:, 0]) < 12 < np.median([np.median(lit(x)[:, 0]) for _, x in R]) else f'  <- lit cloth {g:.1f} off' if g > 2 else ''))


def leak(a):
    if len(a.files) != 3:
        sys.exit('leak: before, after, mask')
    p, q = rd(a.files[0]), rd(a.files[1]); m = rd(a.files[2], 0)
    if p.shape != q.shape or p.shape[:2] != m.shape:
        sys.exit(f'sizes differ: {p.shape[:2]}, {q.shape[:2]}, {m.shape}')
    h, w = m.shape; k = max(h, w) / 2400; A, B = soft(p), soft(q); d = np.linalg.norm(A - B, axis=2)
    e = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(r * k)) + 1,) * 2)
    knit = (m > 128).astype(np.uint8); far = cv2.dilate(knit, e(10)) == 0; L, u, v = cv2.split(A)
    moved = (d > .6) & (knit > 0); kl = np.percentile(L[knit > 0], 90); hue = np.degrees(np.arctan2(v, u)); c = np.hypot(u, v)
    pale = (knit > 0) & (L > kl + 18); pale = cv2.morphologyEx(pale.astype(np.uint8), cv2.MORPH_OPEN, e(6)) > 0
    skin = ~far & (u > 9) & (v > 9) & (L > 25) & (c > 17) & (hue < 63); skin = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_OPEN, e(6)) > 0
    inner = cv2.erode(knit, e(12)) > 0; bad = tan = False
    for n, z, lim in (('away from the garment', far, 1.5), ('pale areas under the outline', pale & ~skin, 2.5), ('skin-like areas next to it', skin, 2)):
        if z.sum() < 400 * k * k:
            print(f'{n}: none'); continue
        x = float(np.percentile(d[z], 99.5)); bad = bad or x > lim; tan = tan or (z is skin and x > lim)
        print(f'{n}: {100 * z.mean():.1f}% of the picture, changed by up to {x:.1f}' + ('  <- LOOK HERE' if x > lim else ''))
    print(f'garment: changed by {d[inner].mean():.1f} on average; {100 * (1 - moved[inner].mean()):.0f}% of it hardly changed (fine for a fade with one end left alone, else patches)')
    print(('something outside the knit changed: look at the map' + ('; skin-like areas can be the knit itself when it is tan, camel, mocha or terracotta' if tan else '')) if bad else 'nothing outside the knit changed')
    if a.map:
        x = cv2.applyColorMap(np.clip(d * 40, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO); cv2.imwrite(a.map, cv2.resize(x, None, fx=900 / h, fy=900 / h, interpolation=cv2.INTER_AREA)); print('map:', a.map)


if __name__ == '__main__':
    pair = lambda s: tuple(float(v) for v in s.split(','))
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('what', choices=('old', 'even', 'leak')); P.add_argument('files', nargs='+')
    P.add_argument('--true', type=pair, default=(0, 0)); P.add_argument('--target', type=pair); P.add_argument('--part', choices=('top', 'bottom')); P.add_argument('--map')
    argv = sys.argv[1:]                                              # "--target -.03,.10": a minus sign is not an option
    argv = [f'{argv[i]}={argv[i + 1]}' if v in ('--true', '--target') and i + 1 < len(argv) else v for i, v in enumerate(argv) if i == 0 or argv[i - 1] not in ('--true', '--target')]
    a = P.parse_args(argv)
    {'old': old, 'even': even, 'leak': leak}[a.what](a)
