#!/usr/bin/env python3
"""Move the empty side of a studio picture to the other side, so page text gets the free space it needs.

  python3 move_space.py IN OUT --cut 0.56 [--start 0.036] [--add-top 30] [--add-sides 122] [--grow 60] [--check CHECK.jpg]

For a picture with the man on the left and plain backdrop on the right: everything right of --cut (share of the
width) becomes the new left side, so the man ends up on the right. His part of the picture is copied pixel for pixel;
only backdrop is joined to backdrop. Beside him his own wall runs on first and then passes over, very slowly, into the
moved backdrop (long_wall): a change of light over only 3 % of the width shows as a soft vertical edge.

--cut       must lie in plain backdrop to the right of him and of everything he touches (stool, shadow, book).
--start     drops that much of the left edge first. Use it when the picture gets lighter again at its very edge (a soft
            dark streak beside the join in the check picture): join where the backdrop is darkest.
--add-sides px of backdrop to add beside the picture (nothing is cut off): 122 turns a 1760 x 2352 render into 4:5 with
            every hand and all hair whole. export.py does this by itself for front, angle and back.
--add-top   px of backdrop to add above the hair (the same amount goes off the bottom, so check that no shoe is cut).
            Works alone too, without --cut.
--grow      px of backdrop above and the matching width at the sides: he gets smaller in the picture and nothing is cut.
--check     writes the result with very strong contrast, so a join that shows would be obvious. Always look at it.
Never mirror the whole picture instead: that would flip cables, buttons, labels and the light.
"""
import argparse
import cv2
import numpy as np


def smooth(v):
    v = np.clip(v, 0, 1); return v * v * (3 - 2 * v)


def low(p, sx, sy, k=8):
    """very wide blur, done on a small copy"""
    q = cv2.resize(p, (max(4, p.shape[1] // k), max(4, p.shape[0] // k)), interpolation=cv2.INTER_AREA)
    q = cv2.GaussianBlur(q, (0, 0), sigmaX=max(sx / k, .01), sigmaY=max(sy / k, .01), borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(q, (p.shape[1], p.shape[0]), interpolation=cv2.INTER_CUBIC)


def rows_mean(v, w, sg):
    """mean of v over the columns with weight w, then smoothed over neighbouring rows; rows with more wall count more"""
    q = lambda z: cv2.GaussianBlur(z.astype(np.float32), (0, 0), sigmaX=.01, sigmaY=sg, borderType=cv2.BORDER_REFLECT_101).reshape(z.shape)
    return q((v * w[..., None]).sum(1, keepdims=True)) / (q(w.sum(1, keepdims=True))[..., None] + 1e-3)


def long_wall(man, side, rise=.35):
    """Backdrop to the left of `man` (log picture that begins with plain wall), as wide as `side`.
    side = the real empty backdrop from the other side of the photo, its column 0 nearest to him. Returned with column 0 at the join.
    1. Close to the join the man's own wall runs on: mirrored along its light edges, its sideways change of light carried on and
       slowly coming to rest (over up to 8 % of the width). A change of slope over only 3 % was visible as a soft vertical edge.
    2. That passes over into the real backdrop, moved up or down until the floor lines meet, its light brought to the same level.
       Where a knee or a stool is close to the join the crossing is narrower: `free` is found row by row."""
    H = man.shape[0]; n = side.shape[1]; W = man.shape[1] + n; c = int(min(.17 * W, man.shape[1] - 40, n - 8)); d = np.arange(1, c + 1, dtype=np.float32)
    g = cv2.GaussianBlur(man[:, :c], (0, 0), 4); ref = g[:, :10].mean(1, keepdims=True)
    bad = np.abs(g - ref).max(2) > .30; hue = g - g.mean(2, keepdims=True); bad |= np.abs(hue - hue[:, :10].mean(1, keepdims=True)).max(2) > .11
    first = np.where(bad.any(1), bad.argmax(1), c).astype(np.float32)[:, None]
    free = -cv2.dilate(-first, np.ones((61, 1), np.uint8)); free = np.clip(cv2.GaussianBlur(free, (0, 0), sigmaX=.01, sigmaY=16).reshape(H, 1) - 14, 14, c)
    ok = (d[None] <= free).astype(np.float32)
    tilt, _ = edge_run(man, min(90, c)); mx = np.repeat(d[None] - 1, H, 0).astype(np.float32); my = (np.arange(H, dtype=np.float32)[:, None] + tilt * np.minimum(2 * d - 1, 160)[None]).astype(np.float32)
    E = np.stack([cv2.remap(man[:, :c, i].copy(), mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101) for i in range(3)], -1)
    wl = low(ok, .015 * W, .02 * H)[..., None]; m = low(man[:, :c] * ok[..., None], .015 * W, .02 * H) / (wl + 1e-3)      # the wall's light without the man in it
    k = int(.05 * W); x = d[:k][None] - .5; wk = ok[:, :k] + 1e-4; xm = (wk * x).sum(1, keepdims=True) / wk.sum(1, keepdims=True); xx = (x - xm) * wk
    q = lambda z: cv2.GaussianBlur(z.astype(np.float32), (0, 0), sigmaX=.01, sigmaY=.03 * H, borderType=cv2.BORDER_REFLECT_101).reshape(z.shape)
    slope = q((m[:, :k] * xx[..., None]).sum(1, keepdims=True)) / (q((xx * (x - xm)).sum(1, keepdims=True))[..., None] + 1.)
    D = np.clip(.11 / (np.abs(slope).max(2, keepdims=True) + 1e-6), .03 * W, .08 * W)                       # never more than about 5 L darker
    E = E - (m - m[:, :1]) - slope * D * (1 - np.exp(-d[None, :, None] / D))
    f = d[None] / free; zone = ok * (f > .35); lo = int(.6 * H)
    line = lambda p: np.gradient(cv2.GaussianBlur((p * zone[..., None]).sum((1, 2))[:, None] / (zone.sum(1)[:, None] * 3 + 1e-3), (0, 0), 2)[:, 0])
    u, v = line(E)[lo:H - 60], line(side[:, :c]); r = {}
    for t in range(-32, 33):
        z = np.roll(v, t)[lo:H - 60]; r[t] = float((u * z).sum() / (np.sqrt((u * u).sum() * (z * z).sum()) + 1e-9))
    best = max(r, key=r.get); best = best if r[best] > .5 and r[best] > r[0] + .08 and abs(best) < 32 else 0
    S = np.stack([cv2.warpAffine(side[..., i].copy(), np.float32([[1, 0, 0], [0, 1, best]]), (n, H), borderMode=cv2.BORDER_REFLECT_101) for i in range(3)], -1)
    gap = rows_mean(E - S[:, :c], zone, .012 * H)
    back = smooth((np.arange(n, dtype=np.float32) - .1 * W) / max(1, n - .1 * W))[None, :, None]
    S = S + gap * (1 - back * np.where(gap < 0, rise, 1.))                  # the light falls away from him; it does not rise much again
    wz = low(ok, .02 * W, .03 * H)[..., None]; drift = low((E - S[:, :c]) * ok[..., None], .02 * W, .03 * H) / (wz + 1e-2) * np.clip(wz * 2, 0, 1)
    S[:, :c] += drift * (1 - smooth((f - .5) / .8))[..., None]               # the light also changes sideways at the same pace where they cross
    w = (1 - smooth((f - .25) / .7))[..., None]; k = np.sqrt(w ** 2 + (1 - w) ** 2)
    le, ls = cv2.GaussianBlur(E, (0, 0), 5), cv2.GaussianBlur(S[:, :c + 20], (0, 0), 5)[:, :c]
    l = np.abs(np.gradient(cv2.GaussianBlur(ref.mean(2), (0, 0), 2)[:, 0])); l = cv2.GaussianBlur((l > 4 * np.median(l)).astype(np.float32)[:, None], (0, 0), 6)[..., None]; k = k * (1 - l) + l
    S[:, :c] = le * w + ls * (1 - w) + ((E - le) * w + (S[:, :c] - ls) * (1 - w)) / k            # the grain stays equally strong where two walls mix
    return S, best, free


def move(im, cut, start=0, rise=.35):
    """empty backdrop from the right side (from `cut` on) goes to the left of the man"""
    H, W = im.shape[:2]; x0 = int(round(start * W)); xc = int(round(cut * W)); n = W - xc + x0
    a = np.log(im.astype(np.float32) + 4); new = long_wall(a[:, x0:xc], a[:, W - n:], rise)[0]
    new = np.exp(new) - 4; new = np.clip(new + np.random.default_rng(1).uniform(-.5, .5, new.shape), 0, 255)
    out = np.empty_like(im); out[:, n:] = im[:, x0:xc]; out[:, :n] = np.round(new[:, ::-1]).astype(np.uint8)
    return out, n


def add_top(im, px, grow=False):
    """px more rows of backdrop above the picture. The same number goes off the bottom, or with grow=True nothing does and the
    picture gets px rows taller"""
    H, W = im.shape[:2]; a = np.log(im.astype(np.float32) + 4); s = .022 * W; n = px + 12
    g = cv2.GaussianBlur(a[:n].mean(2), (0, 0), 3)                      # hair: a dark shape much narrower than the backdrop's own shading
    hair = cv2.morphologyEx(cv2.copyMakeBorder(g, 0, 0, W, W, cv2.BORDER_REFLECT_101), cv2.MORPH_CLOSE, np.ones((1, int(.2 * W) | 1), np.uint8))[:, W:-W] - g > .3
    e = int(.05 * W); hair[:, :e] = hair[:, -e:] = False                # dark corners of the frame are not hair
    hair = cv2.dilate(hair.astype(np.uint8), np.ones((9, 13), np.uint8)) > 0
    if hair[:4].any() or hair.any(0).mean() > .25: raise SystemExit('the head already touches the top edge, or no clean backdrop was found: nothing written')
    top = max(3, int(np.argmax(hair.any(1))) if hair.any() else n)       # rows without any hair
    col = a[:min(top, max(8, px // 3))].mean(0, keepdims=True)
    light = cv2.GaussianBlur(col, (0, 0), sigmaX=.006 * W, sigmaY=.01, borderType=cv2.BORDER_REFLECT_101)
    k = np.arange(top, dtype=np.float32) - (top - 1) / 2
    slope = (a[:top] * k[:, None, None]).sum(0, keepdims=True) / (k * k).sum()   # how the light changes towards the edge
    slope = np.clip(cv2.GaussianBlur(slope, (0, 0), sigmaX=.05 * W, sigmaY=.01), -.0016, .0016)
    grain = a[:n] - cv2.GaussianBlur(np.where(hair[..., None], light, a[:n]).astype(np.float32), (0, 0), s, borderType=cv2.BORDER_REFLECT_101)
    for sh in (int(.13 * W), -int(.13 * W), int(.2 * W), -int(.2 * W)):  # where hair would be mirrored: grain from the backdrop beside it
        ok = hair & ~np.roll(hair, sh, 1); grain[ok] = np.roll(grain, sh, 1)[ok]; hair = hair & ~ok
    d = np.arange(1, px + 1, dtype=np.float32)[:, None, None]
    new = np.exp(light - slope * d * np.exp(-d / px) + grain[:px]) - 4  # row 1 above the edge mirrors row 1 below it
    w = np.clip(1 - (d - 1) / 6, 0, 1); new = new * (1 - w) + im[:1].astype(np.float32) * w * .5 + new * w * .5
    new = np.clip(new + np.random.default_rng(2).uniform(-.5, .5, new.shape), 0, 255)
    return np.vstack([np.round(new[::-1]).astype(np.uint8), im if grow else im[:H - px]])


def edge_run(a, c):
    """how the wall's light runs on at the left edge of a log picture: tilt (rows down per column) of its light edges, and
    rest (change of light per column that is not a light edge, e.g. the corner of the frame getting darker)"""
    H = a.shape[0]; g = cv2.GaussianBlur(a[:, :c + 30], (0, 0), 6, borderType=cv2.BORDER_REPLICATE)
    gx, gy = np.gradient(g, axis=1)[:, 3:c], np.gradient(g, axis=0)[:, 3:c]
    q = lambda v, sg: cv2.GaussianBlur(v.astype(np.float32).reshape(H, 1, -1), (0, 0), sigmaX=.01, sigmaY=sg * H).reshape(H, -1)
    m = lambda v: q(v.mean((1, 2)), .012); mx, my = m(gx), m(gy); var = m(gy * gy) - my * my; cov = m(gx * gy) - mx * my
    tilt = np.clip(-cov / (var + 2 * np.median(var)), -1.2, 1.2); tilt = q(tilt, .004)      # flat wall has no direction: stays near 0
    rest = np.clip(q((gx + tilt[:, None] * gy).mean(1), .02), -.0016, .0016)
    return tilt, rest


def things(a, n, tilt):
    """arms, stools and so on (not wall, not a light edge) in the first n columns, None when one is cut by the edge itself"""
    H = a.shape[0]; g = cv2.GaussianBlur(a[:, :n], (0, 0), 3); e = g[:, :6].mean(1, keepdims=True); x = np.arange(n, dtype=np.float32)[None]
    my = (np.arange(H, dtype=np.float32)[:, None] - tilt * x).astype(np.float32)                 # what the wall would look like if only its light ran on
    say = np.stack([cv2.remap(e[..., i].copy(), np.zeros_like(my), my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for i in range(3)], -1)
    t = (np.abs(g - say).max(2) > .32).astype(np.uint8); t = cv2.morphologyEx(t, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    e = e[:, 0]; hue = e - e.mean(1, keepdims=True); jump = max(np.abs(e[8:] - e[:-8]).max() / 2.2, np.abs(hue[8:] - hue[:-8]).max())   # a hard step in colour or a very hard one in light
    return None if jump > .24 or t[:, :8].any() else cv2.dilate(t, np.ones((13, 13), np.uint8)) > 0


def wall_beside(im, px):
    """px new columns of backdrop to the left of the picture (returned alone, nearest column last).
    The wall is mirrored at the edge along its own light edges, so a slanted light edge or floor line runs straight on."""
    H, W = im.shape[:2]; a = np.log(im.astype(np.float32) + 4); n = px + 12
    tilt, rest = edge_run(a, min(72, n)); t = things(a, n, tilt)
    if t is None: return None
    d = np.arange(1, px + 1, dtype=np.float32); far = 2 * d - 1
    mx = np.repeat(d[None] - 1, H, 0).astype(np.float32); my = (np.arange(H, dtype=np.float32)[:, None] + tilt * far[None]).astype(np.float32)
    new = np.stack([cv2.remap(a[:, :n, i].copy(), mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101) for i in range(3)], -1)
    new -= rest[:, None] * (far * np.exp(-d / (1.5 * px)))[None, :, None]
    hit = cv2.remap(t.astype(np.float32), mx, my, cv2.INTER_LINEAR) > .01      # an arm would be mirrored here: plain wall instead
    if hit.any():
        s = .022 * W; m = (~t).astype(np.float32); w = cv2.GaussianBlur(m, (0, 0), s)[..., None]
        wall = cv2.GaussianBlur(a[:, :n] * m[..., None], (0, 0), s) / (w + 1e-4); grain = np.where(t[..., None], 0, a[:, :n] - wall)[:, :px]; bad = t[:, :px].copy()
        for sh in (int(.07 * H), -int(.07 * H), int(.15 * H), -int(.15 * H), int(.3 * H), -int(.3 * H)):
            ok = bad & ~np.roll(bad, sh, 0); grain[ok] = np.roll(grain, sh, 0)[ok]; bad &= ~ok
        plain = wall[:, :1] - rest[:, None] * (far * np.exp(-d / (1.5 * px)))[None, :, None] + grain; k = cv2.GaussianBlur(hit.astype(np.float32), (0, 0), 6)[..., None]; k = np.maximum(k, hit[..., None])
        new = new * (1 - k) + plain * k
    new = np.exp(new) - 4; new = np.clip(new + np.random.default_rng(3).uniform(-.5, .5, new.shape), 0, 255)
    return np.round(new[:, ::-1]).astype(np.uint8)


def add_sides(im, total):
    """total px of backdrop added at the sides, half left and half right; all on one side when something is cut by the other edge.
    Returns the wider picture and (left, right), or None when neither side is free. The picture itself stays pixel for pixel."""
    for l in (total // 2, 0, total):
        r = total - l; a = wall_beside(im, l) if l else im[:, :0]; b = wall_beside(im[:, ::-1], r) if r else im[:, :0]
        if a is not None and b is not None:
            return np.hstack([a, im, b[:, ::-1]]), (l, r)
    return None


def grow_all(im, px):
    """px more backdrop above and as much at the sides as keeps the picture's shape. Nothing is cut anywhere."""
    H, W = im.shape[:2]; r = add_sides(add_top(im, px, True), int(round((H + px) * W / H)) - W)
    if r is None: raise SystemExit('something is cut by both side edges: nothing written')
    return r[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src'); ap.add_argument('out'); ap.add_argument('--cut', type=float)
    ap.add_argument('--add-top', type=int, default=0); ap.add_argument('--add-sides', type=int, default=0); ap.add_argument('--grow', type=int, default=0)
    ap.add_argument('--start', type=float, default=0); ap.add_argument('--check')
    a = ap.parse_args()
    im = cv2.imread(a.src); out = im
    if a.cut:
        out, n = move(im, a.cut, a.start)
        x0 = int(round(a.start * im.shape[1])); same = np.array_equal(out[:, n:], im[:, x0:x0 + im.shape[1] - n])
        print(f'{a.out}: join at {100 * n / im.shape[1]:.0f}% of the width; the man\'s part is unchanged: {same}')
    if a.grow:
        b = out; out = grow_all(out, a.grow); print(f'{a.out}: {a.grow} px of backdrop added above and the matching width at the sides, now {out.shape[1]}x{out.shape[0]}; nothing cut')
    if a.add_top:
        b = out; out = add_top(out, a.add_top)
        print(f'{a.out}: {a.add_top} px of backdrop added above; the rest is unchanged: {np.array_equal(out[a.add_top:], b[:len(b) - a.add_top])}')
    if a.add_sides:
        b = out; r = add_sides(out, a.add_sides)
        if r is None: raise SystemExit('something is cut by both side edges: nothing written')
        out, (l, q) = r; print(f'{a.out}: {l} px of backdrop added left, {q} px right; the picture itself is unchanged: {np.array_equal(out[:, l:l + b.shape[1]], b)}')
    cv2.imwrite(a.out, out)
    if a.check:
        s = cv2.resize(out, None, fx=.4, fy=.4, interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(s, cv2.COLOR_BGR2LAB); lab[..., 0] = cv2.createCLAHE(14, (6, 6)).apply(lab[..., 0])
        c = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR); cv2.imwrite(a.check, np.vstack([s, c]), [1, 90])


if __name__ == '__main__':
    main()
