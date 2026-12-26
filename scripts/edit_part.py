#!/usr/bin/env python3
"""Put only the changed part of an edited picture back into our own picture, so that everything else keeps its own pixels.

  python3 edit_part.py OURS EDIT OUT --take "10:60,90:60,90:80,10:80" [--take ...] [--keep "..."] [--wall 60,100,-5,15,5,40]

An image model redraws the whole picture even when it is asked to change one thing. So: edit a crop or the whole frame, then
bring home only the part you asked for.
--take  polygon(s), x:y in percent of the width and height: must come from the edit.
--keep  polygon(s): must stay ours (hands, sleeves, face). Everything further than --reach px from --take stays ours anyway.
--wall  plain backdrop as Lab limits L0,L1,a0,a1,b0,b1: the edit's wall gets our wall's colour, so no pale patch remains.
Steps: line the edit up with ours, match the wall, find the least visible seam between the two, blend 1.6 px.
Look at the result at 3x along the seam and at both ends of the changed part. Two things it cannot do for you: rows missing at the
picture's edge when the edit was drawn a few px too low (stretch the first rows, never repeat one), and a different knit colour in
the edit (match it with a wide blur inside the garment mask, see knit_swap.py)."""
import argparse
import cv2
import numpy as np


def lab(im):
    return cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def bgr(l):
    return (cv2.cvtColor(l.astype(np.float32), cv2.COLOR_LAB2BGR) * 255).clip(0, 255)


def points(text):
    return [tuple(float(v) for v in p.split(':')) for p in text.split(',')]


def poly(P, shape):
    h, w = shape[:2]; m = np.zeros((h, w), np.uint8)
    for p in P: cv2.fillPoly(m, [np.round(np.array(p, float) * (w / 100, h / 100)).astype(np.int32)], 1)
    return m


def register(cur, new, free, k=.5):
    """affine line-up of new with cur, judged only where free == 1. Returns the moved picture, the likeness (0..1) and the matrix"""
    g = lambda z: cv2.GaussianBlur(cv2.resize(cv2.cvtColor(z, cv2.COLOR_BGR2GRAY), None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (0, 0), 1.2).astype(np.float32)
    a, b = g(cur), g(new); m = cv2.resize(free, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
    c, M = cv2.findTransformECC(a, b, np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE, (3, 120, 1e-6), m, 5); M[:, 2] /= k
    return cv2.warpAffine(new, M, (cur.shape[1], cur.shape[0]), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE), c, M


def within(l, w):
    return (l[..., 0] > w[0]) & (l[..., 0] < w[1]) & (l[..., 1] > w[2]) & (l[..., 1] < w[3]) & (l[..., 2] > w[4]) & (l[..., 2] < w[5])


def part(cur, new, take, keep=(), wall=None, sigma=45, soft=1.6, reach=60):
    h, w = cur.shape[:2]; new = cv2.resize(new, (w, h), interpolation=cv2.INTER_AREA if new.shape[1] > w else cv2.INTER_CUBIC)
    T, K = poly(take, cur.shape), poly(keep, cur.shape)
    K = np.maximum(K, (cv2.distanceTransform(1 - T, cv2.DIST_L2, 5) > reach).astype(np.uint8))
    E, c, _ = register(cur, new, 1 - cv2.dilate(T, np.ones((25, 25), np.uint8))); print('line-up %.4f (below about .97 look twice)' % c)
    if wall is not None:
        A, B = lab(cur), lab(E); W = cv2.erode((within(A, wall) & within(B, wall)).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)
        q = lambda z: cv2.resize(z, None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA); s = lambda z, v: cv2.GaussianBlur(z, (0, 0), v / 8)
        W8, D8 = q(W), q((A - B) * W[..., None]); f = np.zeros_like(D8); tot = np.zeros_like(W8)
        for v, u in ((sigma, 1.), (sigma * 4, .02), (sigma * 12, .0004)):       # the nearest wall counts most, further away the wider average
            f += s(D8, v) * u; tot += s(W8, v) * u
        f = cv2.resize(f / (tot[..., None] + 1e-9), (w, h), interpolation=cv2.INTER_CUBIC)
        near = cv2.GaussianBlur(cv2.dilate(within(B, wall).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.5)
        E = bgr(B + f * near[..., None])
    E = E.astype(np.float32); k = 360 / max(h, w)                               # the seam is searched on a small copy: seconds instead of minutes
    z = lambda v: cv2.resize(v, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32)
    y = lambda v: cv2.UMat(((cv2.resize((v * 255).astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_AREA) > 250) * 255).astype(np.uint8))
    r = cv2.detail_GraphCutSeamFinder('COST_COLOR_GRAD').find([z(cur), z(E)], [(0, 0), (0, 0)], [y(1 - T), y(1 - K)])
    S = cv2.resize((r[1].get() > 0).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) > .5; S = ((S | (T > 0)) & (K == 0)).astype(np.uint8)
    n, L = cv2.connectedComponents(S)
    for i in range(1, n):
        if not T[L == i].any(): S[L == i] = 0                                   # crumbs that do not touch the wanted part
    a = cv2.GaussianBlur(S.astype(np.float32), (0, 0), soft)[..., None]
    o = (cur * (1 - a) + E * a).clip(0, 255).round().astype(np.uint8); o[a[..., 0] < .004] = cur[a[..., 0] < .004]
    print('taken from the edit: %.1f%% of the picture' % (100 * S.mean())); return o, S


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('ours'); ap.add_argument('edit'); ap.add_argument('out')
    ap.add_argument('--take', action='append', required=True); ap.add_argument('--keep', action='append', default=[]); ap.add_argument('--wall'); ap.add_argument('--reach', type=int, default=60)
    a = ap.parse_args()
    o, _ = part(cv2.imread(a.ours), cv2.imread(a.edit), [points(t) for t in a.take], [points(t) for t in a.keep], [float(v) for v in a.wall.split(',')] if a.wall else None, reach=a.reach)
    cv2.imwrite(a.out, o)
