#!/usr/bin/env python3
"""Correct the depth of a ribbed hem (or cuff) band without a new render and without a mask.

Image models often draw a hem rib too deep or too shallow while everything else is right. Asking for
another edit risks the face, the knit and the colour. This stretches or squeezes ONLY the rib band with
one smooth displacement field, so there is no cut edge and every other pixel stays as it was. It works
because the ribs run vertically: scaling them vertically does not change how they look.

Read the two edges of the band from a zoomed grid (grid.py --crop ... --zoom 3), then:

  python3 hem_depth.py IN.png OUT.png --top "530:1270,700:1267,900:1270" --bottom "522:1328,700:1324,1008:1338" \
          --raise-bottom 11 --window 503,522,1008,1030

  --top / --bottom   x:y points along the band's top and bottom edge, in image pixels
  --lower-top N      move the top edge down N px (band gets shallower; use when the body knit above is
                     plain or vertical ribs). Negative moves it up (band gets deeper).
  --raise-bottom N   move the bottom edge up N px (band gets shallower). Negative moves it down.
  --window a,b,c,d   effect fades in from x=a to x=b and out from x=c to x=d. Put a..b and c..d in the
                     gap between the body and the arms, or where a hand covers the band.
  --above / --below  how far above and below the band the shift is absorbed (default 240 / 320 px)
  --even-tone        also level a left/right step across the band: one side of the hem darker and with
                     fainter ribs than the other (a common render fault). Works on its own too, with
                     no --lower-top / --raise-bottom: then nothing moves, only the tone changes.

Limits: up to about -40% or +70% of the band. More than that needs a new render. Never use it to invent a
rib that is not in the image, and always measure hem / cuff and hem / hem width again afterwards.
"""
import argparse
import cv2
import numpy as np


def pts(s):
    p = sorted((float(a), float(b)) for a, b in (q.split(':') for q in s.split(',')))
    return np.array([a for a, _ in p]), np.array([b for _, b in p])


def curve(s, xs):
    """Smooth curve through the points (Catmull-Rom style cubic; flat beyond the ends)."""
    px, py = pts(s)
    if len(px) < 3:
        return np.interp(xs, px, py)
    m = np.gradient(py, px)
    i = np.clip(np.searchsorted(px, xs) - 1, 0, len(px) - 2)
    h = px[i + 1] - px[i]
    t = np.clip((xs - px[i]) / h, 0, 1)
    return ((2 * t**3 - 3 * t**2 + 1) * py[i] + (t**3 - 2 * t**2 + t) * h * m[i]
            + (-2 * t**3 + 3 * t**2) * py[i + 1] + (t**3 - t**2) * h * m[i + 1])


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('image'); ap.add_argument('out')
    ap.add_argument('--top', required=True); ap.add_argument('--bottom', required=True)
    ap.add_argument('--lower-top', type=float, default=0); ap.add_argument('--raise-bottom', type=float, default=0)
    ap.add_argument('--window', required=True)
    ap.add_argument('--above', type=float, default=240); ap.add_argument('--below', type=float, default=320)
    ap.add_argument('--even-tone', action='store_true')
    ap.add_argument('--rib-sigma', type=float, default=5, help='--even-tone: about the width of one rib, px')
    ap.add_argument('--rib-max', type=float, default=3, help='--even-tone: most the faint ribs may be strengthened; 1 = off')
    a = ap.parse_args()
    im = cv2.imread(a.image, cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    xs = np.arange(w, dtype=np.float64)
    top, bot = curve(a.top, xs), curve(a.bottom, xs)
    wa, wb, wc, wd = [float(v) for v in a.window.split(',')]
    win = smooth((xs - wa) / max(wb - wa, 1)) * (1 - smooth((xs - wc) / max(wd - wc, 1)))

    if a.even_tone:
        # level the slow left/right brightness change inside the band; rib lines (fast changes) are untouched
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
        x0, x1 = int(wb), int(wc)
        col = np.array([lab[int(top[x]) + 4:int(bot[x]) - 3, x, 0].mean() for x in range(x0, x1)])
        k = 9
        col = np.convolve(np.pad(col, k, mode='edge'), np.ones(2 * k + 1) / (2 * k + 1), mode='valid')
        n = np.arange(len(col))
        target = np.polyval(np.polyfit(n, col, 1), n)
        gain = np.ones(w); gain[x0:x1] = np.clip(target / col, 0.8, 1.25)
        gain = 1 + (gain - 1) * smooth((xs - x0) / 25) * (1 - smooth((xs - (x1 - 25)) / 25))
        yy = np.arange(h, dtype=np.float64)[:, None]
        inside = smooth((yy - (top[None] - 2)) / 4) * (1 - smooth((yy - (bot[None] - 2)) / 4))
        # rib contrast: only detail that runs on vertically counts as rib, so grain is not amplified with it
        fine = lab[..., 0] - cv2.GaussianBlur(lab[..., 0], (0, 0), sigmaX=a.rib_sigma, sigmaY=0.1)
        ribs = cv2.GaussianBlur(fine, (0, 0), sigmaX=0.6, sigmaY=2.5 * a.rib_sigma)
        rms = np.array([np.sqrt((ribs[int(top[x]) + 8:int(bot[x]) - 7, x] ** 2).mean()) for x in range(x0, x1)])
        k = 24
        rms = np.convolve(np.pad(rms, k, mode='edge'), np.ones(2 * k + 1) / (2 * k + 1), mode='valid')
        boost = np.ones(w); boost[x0:x1] = np.clip(np.percentile(rms, 70) / rms, 1, a.rib_max)
        boost = 1 + (boost - 1) * smooth((xs - x0) / 25) * (1 - smooth((xs - (x1 - 25)) / 25))
        lab[..., 0] = np.clip(lab[..., 0] * (1 + (gain[None] - 1) * inside) + ribs * (boost[None] - 1) * inside, 0, 255)
        print(f'tone levelled by {100 * (gain[x0:x1].min() - 1):+.0f}% to {100 * (gain[x0:x1].max() - 1):+.0f}%, '
              f'ribs strengthened up to x{boost[x0:x1].max():.2f}')
        im = cv2.cvtColor(lab.round().astype(np.uint8), cv2.COLOR_LAB2BGR)

    nt, nb = top + a.lower_top * win, bot - a.raise_bottom * win
    if np.any(nb - nt < 4):
        raise SystemExit('band would vanish: check the points and the amounts')
    up, dn = np.minimum(top, nt) - a.above, np.maximum(bot, nb) + a.below
    y = np.repeat(np.arange(h, dtype=np.float64)[:, None], w, axis=1)
    src = y.copy()
    s1 = (y > up) & (y <= nt); s2 = (y > nt) & (y <= nb); s3 = (y > nb) & (y < dn)
    src = np.where(s1, up + (y - up) * (top - up) / (nt - up), src)
    src = np.where(s2, top + (y - nt) * (bot - top) / (nb - nt), src)
    src = np.where(s3, bot + (y - nb) * (dn - bot) / (dn - nb), src)
    mapx = np.repeat(xs[None].astype(np.float32), h, axis=0)
    out = cv2.remap(im, mapx, src.astype(np.float32), cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
    same = np.abs(src - y) < 1e-6
    out[same] = im[same]
    cv2.imwrite(a.out, out)
    c = (xs > wb) & (xs < wc)
    print(f'{a.out}: band {np.mean((bot - top)[c]):.1f} px -> {np.mean((nb - nt)[c]):.1f} px '
          f'(x {wb:.0f} to {wc:.0f}); {100 * np.mean(same):.0f}% of the image not moved')


if __name__ == '__main__':
    main()
