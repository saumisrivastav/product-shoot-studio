#!/usr/bin/env python3
"""Move the knit's own colour onto the colour of the original photo. No new render; the shape and the stitches never change.

  python3 match_colour.py IN OUT --mask GARMENT.png --at "x:y:rx:ry=L,C,h" [--at ...] [--not "x:y,x:y,..."] [--weight map.png]
  python3 match_colour.py IN --measure "x:y:rx:ry,..."

--mask  garment outline from garment_mask.py. Look at it first: if it runs into the trousers, cut that part off with --not.
        Without --mask the sweater is found by its colour alone: good for close-ups of a cuff or a hem on trousers of
        another colour, not safe for brown knits (hair, beard) or near-black ones (trousers).
--at    a spot on the garment (centre and half-width, half-height in px) and the colour the knit should have there:
        CIE L, chroma, hue in degrees. One spot for a plain colour; for a fade two or three, from the neck down.
        Take WIDE spots, about the whole chest: a small one in a shaded part makes the lit parts overshoot.
        Match hue and chroma fully, but move L only part of the way (a third to three quarters): the light is new.
--fade-by hue   for a fade whose two ends differ in hue (petrol to navy, black to olive): find the place in the fade by
        the hue alone. The default also uses the lightness, and then takes a shaded shoulder for a lower part of the fade
        and leaves it uncorrected. Keep the default for a fade that only gets darker (stone to brown, light to dark taupe).
--not   a polygon that is certainly not the garment, in % of the picture's width and height; may be given several times.
--is    a polygon that certainly is.
--max-l nothing lighter than this L is touched (only without --mask, for browns: same colour ratio as skin).
--measure   print the colour of these spots. For the target use colour_check.py old: it takes the tint of the old photos'
        lamp light out, which would otherwise be copied into the new pictures.

How it works: light on a sweater multiplies its colour, so the change is one gain per colour channel in linear light;
folds and stitches keep their relative contrast. Along the outline each pixel is split into garment and surroundings by
the colours found on either side (local matting) and snapped to the real edge, so there is no outline to see.
"""
import argparse
import cv2
import numpy as np

lin = lambda v: np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)
srgb = lambda v: np.where(v <= .0031308, v * 12.92, 1.055 * np.clip(v, 1e-9, None) ** (1 / 2.4) - .055)
lab = lambda v: cv2.cvtColor(v.astype(np.float32), cv2.COLOR_BGR2LAB)
unlab = lambda v: cv2.cvtColor(np.float32(v).reshape(1, 1, 3), cv2.COLOR_LAB2BGR)[0, 0]
ss = lambda v: (lambda t: t * t * (3 - 2 * t))(np.clip(v, 0, 1)).astype(np.float32)
blur = lambda v, s: cv2.GaussianBlur(v, (0, 0), float(s))


def spot(q, s):
    v = [int(float(k)) for k in q.split(':')]
    return (*v[:2], *(v[2:4] if len(v) == 4 else (max(3, round(14 * s)),) * 2))


def at(L, x, y, rx, ry):
    return np.median(L[max(0, y - ry):y + ry + 1, max(0, x - rx):x + rx + 1].reshape(-1, 3), 0)


def lch(v):
    return v[0], float(np.hypot(v[1], v[2])), float(np.degrees(np.arctan2(v[2], v[1])) % 360)


def poly(q, w, h):
    m = np.zeros((h, w), np.uint8)
    p = np.array([[float(v) for v in k.split(':')] for k in q.split(',')]) * (w / 100, h / 100)
    cv2.fillPoly(m, [p.round().astype(np.int32)], 1); return m > 0


def wide_blur(v, sg):                                             # a big blur, done at a quarter of the size
    h, w = v.shape[:2]; z = 4
    return cv2.resize(blur(cv2.resize(v, (w // z, h // z), interpolation=cv2.INTER_AREA), sg / z), (w, h), interpolation=cv2.INTER_LINEAR)


def by_outline(mask, no, yes, im, soft, dist, lo, sure, s):
    """sure inside, sure outside, and in the band between them a split by the colours on either side"""
    hard = (blur(mask, 1.5 * s) > .5).astype(np.uint8)
    hard[no] = 0; hard[yes] = 1
    n, lb, st, _ = cv2.connectedComponentsWithStats(hard)
    big = st[1:, 4].max(); hard = np.isin(lb, [i for i in range(1, n) if st[i, 4] > .05 * big]).astype(np.uint8)
    n, lb, st, _ = cv2.connectedComponentsWithStats(1 - hard)     # small holes: fill, unless the colour there is clearly another
    far = blur(((dist > 2.2 * lo) & (sure > .8)).astype(np.float32), 2 * s) > .5
    for i in range(1, n):
        if st[i, 4] < .004 * hard.size and far[lb == i].mean() < .5: hard[lb == i] = 1
    e = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(r * s) + 1,) * 2)
    ins = cv2.erode(hard, e(9), borderValue=1).astype(np.float32); out = 1 - cv2.dilate(hard, e(9)).astype(np.float32)
    ins[far] = 0                                                  # a gap between arm and body the outline missed, a label, a hand
    out = np.maximum(out, far.astype(np.float32) * (cv2.dilate(ins.astype(np.uint8), e(2)) == 0))
    v = lab(blur(im, .8 * s)) / 100; sg = 18 * s
    F = wide_blur(v * ins[..., None], sg) / (wide_blur(ins, sg)[..., None] + 1e-4); B = wide_blur(v * out[..., None], sg) / (wide_blur(out, sg)[..., None] + 1e-4)
    d = F - B; dd = (d ** 2).sum(-1); al = np.clip(((v - B) * d).sum(-1) / np.maximum(dd, 1e-5), 0, 1)
    ok = ss((np.sqrt(dd) - .05) / .08)                            # both sides alike (dark hem on dark trousers): trust the outline
    al = ok * al + (1 - ok) * blur(hard.astype(np.float32), 2 * s)
    p = np.where(ins > 0, 1, np.where(out > 0, 0, al)).astype(np.float32); p[no] = 0
    return p


def by_colour(no, yes, soft, dist, lo, sure, spots, s, max_l, tight, Y):
    h, w = dist.shape
    p = 1 - ss((dist - lo) / (.18 * tight))
    if max_l:
        p *= 1 - ss((soft[..., 0] - max_l) / 6)
    other = (dist > 2.6 * lo) & (sure > .8); p[no] = 0; other |= no; p[yes] = 1; q = np.where(no | yes, 1, sure).astype(np.float32)
    fill = blur(p * q, 13 * s) / (blur(q, 13 * s) + 1e-3); p = q * p + (1 - q) * np.clip(fill, 0, 1)
    k = int(9 * s) * 2 + 1; el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    p = np.where(cv2.dilate(other.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, p, cv2.morphologyEx(p.astype(np.float32), cv2.MORPH_CLOSE, el)); p[no] = 0
    z = 4; m = (cv2.resize(blur(p, 5 * s), (w // z, h // z), interpolation=cv2.INTER_AREA) > .5).astype(np.uint8)
    cnt, lb, st, _ = cv2.connectedComponentsWithStats(m)          # the garment only, not look-alikes elsewhere
    keep = {int(lb[min(m.shape[0] - 1, y // z), min(m.shape[1] - 1, x // z)]) for x, y, _, _ in spots} - {0}
    keep |= {i for i in range(1, cnt) if st[i, 4] > .012 * m.size}
    reg = cv2.dilate(np.isin(lb, list(keep)).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)
    return (p * cv2.resize(blur(reg, 2), (w, h), interpolation=cv2.INTER_LINEAR)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src'); ap.add_argument('dst', nargs='?')
    ap.add_argument('--at', action='append', default=[]); ap.add_argument('--mask'); ap.add_argument('--measure')
    ap.add_argument('--not', dest='no', action='append', default=[]); ap.add_argument('--is', dest='yes', action='append', default=[])
    ap.add_argument('--max-gain', type=float, default=3.0); ap.add_argument('--max-l', type=float); ap.add_argument('--weight')
    ap.add_argument('--fade-by', choices=['light', 'hue'], default='light')
    ap.add_argument('--tight', type=float, default=1.0, help='below 1: stricter about what counts as the garment (without --mask)')
    a = ap.parse_args()
    im = cv2.imread(a.src).astype(np.float32) / 255
    h, w = im.shape[:2]; s = max(h, w) / 2400
    sm = blur(im, 2.0 * s); soft = lab(sm)
    if a.measure:
        for q in a.measure.split(','):
            print(q, ' L %.1f  C %.1f  h %.0f' % lch(at(soft, *spot(q, s))))
        return
    pts = []
    for q in a.at:
        p, c = q.split('='); sp = spot(p, s); L, C, H = map(float, c.split(','))
        cur = at(soft, *sp); want = np.array([L, C * np.cos(np.radians(H)), C * np.sin(np.radians(H))])
        g = np.clip(lin(unlab(want)) / np.maximum(lin(unlab(cur)), 1e-4), 1 / a.max_gain, a.max_gain)
        pts.append((cur, g, sp)); print('at', p, 'L %.1f C %.1f h %.0f' % lch(cur), '-> L %.1f C %.1f h %.0f' % lch(want), ' gain R,G,B', np.round(g[::-1], 2))
    # how far a pixel's colour is from the garment's: R/G and B/G do not depend on light and shade
    ratio = lambda v: np.stack([np.log((v[..., 2] + 2e-3) / (v[..., 1] + 2e-3)), np.log((v[..., 0] + 2e-3) / (v[..., 1] + 2e-3))], -1)
    li = lin(sm).astype(np.float32); r = ratio(li).astype(np.float32); Y = li @ np.float32([.0722, .7152, .2126])
    rs = [ratio(lin(unlab(c))) for c, _, _ in pts]; dist = np.full((h, w), 9, np.float32)
    for r1, r2 in zip(rs, rs[1:] or rs):
        d = r2 - r1; n = float(d @ d); t = np.clip(((r - r1) @ d) / n, 0, 1)[..., None] if n > 1e-4 else 0
        dist = np.minimum(dist, np.linalg.norm(r - (r1 + t * d), axis=-1).astype(np.float32))
    lo = (.17 + .12 * np.exp(-Y / .008)) * a.tight; sure = ss((Y - .0022) / .005)   # near-black: the ratios say nothing
    no, yes = np.zeros((h, w), bool), np.zeros((h, w), bool)
    for q in a.no: no |= poly(q, w, h)
    for q in a.yes: yes |= poly(q, w, h)
    if a.mask:
        m = cv2.imread(a.mask, 0).astype(np.float32) / 255; m = cv2.resize(m, (w, h), interpolation=cv2.INTER_CUBIC) if m.shape != (h, w) else m
        pale = max(max(c[0] for c, _, _ in pts) + 28, np.percentile(soft[..., 0][m > .5], 90) + 14)
        dist[soft[..., 0] > pale] = 9                             # far lighter than the knit: a pale wall in the gap beside the arm
        p = by_outline(m, no, yes, im, soft, dist, lo, sure, s)
    else:
        p = by_colour(no, yes, soft, dist, lo, sure, [q[2] for q in pts], s, a.max_l, a.tight, Y)
    # snap to the real edges, flat inside
    wt = cv2.ximgproc.guidedFilter(lab(im) / 100, p, max(3, round(5 * s)), 2e-4); wt = ss((wt - .12) / .74)
    # where in the fade: averaged over folds, garment pixels only
    if len(pts) > 1:
        if a.fade_by == 'hue':                                    # a and b as a share of the light: the same in sun and shade
            see = lambda c: np.asarray(c, np.float32)[..., 1:] / (np.asarray(c, np.float32)[..., :1] + 16)
            view, trust = see(soft), np.maximum(sure, .02) * np.clip(soft[..., 0] / 15, .05, 1)
        else:
            zc = np.float32([.45, 1, 1]); see = lambda c: np.asarray(c, np.float32) * zc
            view, trust = see(soft), np.maximum(sure, .02)
        c1 = see(pts[0][0]); ax = see(pts[-1][0]) - c1; al = float((ax ** 2).sum()); ww = (wt * trust).astype(np.float32) + 1e-4; den = wide_blur(ww, 26 * s)
        t = sum((wide_blur(view[..., i] * ww, 26 * s) / den - c1[i]) * ax[i] for i in range(len(ax))) / al
        tk = [float((see(c) - c1) @ ax / al) for c, _, _ in pts]; o = np.argsort(tk)
        g = np.exp(np.stack([np.interp(np.clip(t, 0, 1), np.array(tk)[o], np.log([pts[j][1][i] for j in o])) for i in range(3)], -1))
    else:
        g = pts[0][1]
    out = np.clip(srgb(np.clip(lin(im) * (1 + wt[..., None] * (g - 1)), 0, 1)) * 255, 0, 255).round().astype(np.uint8)
    cv2.imwrite(a.dst, out)
    if a.weight:
        cv2.imwrite(a.weight, (wt * 255).astype(np.uint8))
    new = lab(blur(out.astype(np.float32) / 255, 2.0 * s))
    for q, (_, _, sp) in zip(a.at, pts):
        print('   now', q.split('=')[0], 'L %.1f C %.1f h %.0f' % lch(at(new, *sp)))
    print(f'{a.dst}: {100 * float((wt > .5).mean()):.0f}% of the picture is garment')


if __name__ == '__main__':
    main()
