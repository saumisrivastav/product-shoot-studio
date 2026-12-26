#!/usr/bin/env python3
"""Take only the knit from an edited picture (right stitch size) into our own picture; ribs, neck, hands, trousers and wall stay ours.

  python3 knit_swap.py OURS EDIT OUT --mask MASK.png --ribs "24:83,50:87,86:83,86:97,24:97" [--ribs ...] --wall 30,100,-20,30,14,60

Use it when the pattern is right but its size is not. First get the edit: blur the knit inside the sweater of our own picture (ribs left
sharp), upload that as image 1, upload a crop of the original photo or of a correct own frame as image 2, and ask for the knit "exactly as
small and as dense in relation to the body as in the second photo", with the number of stitches across the body.
MASK    garment mask of OURS (garment_mask.py).
--ribs  polygon(s) in percent that must stay ours: neckband, hem band, cuffs. Draw them a little larger than the rib itself.
--wall  Lab limits L0,L1,a0,a1,b0,b1 of the backdrop beside the sweater, so that the outline gets our wall's colour.
The edit is lined up, bent by a few px until its outline meets ours, and its wide light and colour are set back to our approved
picture (edits come back darker or bluer). Check: outline at 2.5x, both ends of every rib, stitch count with stitch_pitch.py, colour of the set."""
import argparse
import cv2
import numpy as np
from edit_part import bgr, lab, points, poly, register, within


def flow_home(ours, E, k):
    """small local shifts between the edit and ours, measured along the outline of the knit and carried softly inwards"""
    h, w = k.shape; g = lambda z: cv2.resize(cv2.cvtColor(z, cv2.COLOR_BGR2GRAY), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); a, b = g(ours), g(E)
    f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(cv2.GaussianBlur(a, (0, 0), 3), cv2.GaussianBlur(b, (0, 0), 3), None)
    ring = cv2.resize(cv2.dilate(k, np.ones((25, 25), np.uint8)) - cv2.erode(k, np.ones((13, 13), np.uint8)), (f.shape[1], f.shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    e = a.astype(np.float32); m = ring * np.minimum(cv2.magnitude(cv2.Sobel(e, cv2.CV_32F, 1, 0), cv2.Sobel(e, cv2.CV_32F, 0, 1)), 60); s = 26
    f = np.clip(cv2.GaussianBlur(f * m[..., None], (0, 0), s) / (cv2.GaussianBlur(m, (0, 0), s)[..., None] + 1e-2), -5, 5); f = cv2.resize(f, (w, h), interpolation=cv2.INTER_CUBIC) * 2
    y, x = np.mgrid[:h, :w].astype(np.float32); print('bent by up to %.1f px' % np.abs(f[k > 0]).max())
    return cv2.remap(E, x + f[..., 0], y + f[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def swap(ours, edit, mask, ribs, wall, sg=13):
    h, w = ours.shape[:2]; X = poly(ribs, ours.shape); k = ((mask > 128) & (X == 0)).astype(np.uint8)
    edit = edit if edit.shape == ours.shape else cv2.resize(edit, (w, h), interpolation=cv2.INTER_AREA)
    E, c, _ = register(ours, edit, 1 - cv2.erode(k, np.ones((31, 31), np.uint8))); print('line-up %.4f' % c); E = flow_home(ours, E, k); A, B = lab(ours), lab(E)
    q = lambda z: cv2.resize(z, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA); up = lambda z: cv2.resize(z, (w, h), interpolation=cv2.INTER_LINEAR); G = lambda z, s: cv2.GaussianBlur(z, (0, 0), s)
    W = cv2.erode((within(A, wall) & within(B, wall)).astype(np.float32), np.ones((7, 7), np.uint8)); dw = up(G(q((A - B) * W[..., None]), 6) / (G(q(W), 6)[..., None] + 1e-3))
    soft = [wall[0] - 6, wall[1] + 6, wall[2] - 6, wall[3] + 6, wall[4] - 6, wall[5] + 6]; iw = G(within(B, soft).astype(np.float32), 1.2)[..., None]
    kk = cv2.erode(k, np.ones((7, 7), np.uint8)).astype(np.float32); K = q(kk); lo = lambda z: G(q(z * kk[..., None]), sg) / (G(K, sg)[..., None] + 1e-3); LA, LB = lo(A), lo(B)
    C = B.copy(); C[..., 0] = (B[..., 0] + 1) * up(np.clip((LA[..., 0] + 1) / (LB[..., 0] + 1), .7, 1.9)) - 1; C[..., 1:] += up(LA[..., 1:] - LB[..., 1:])
    print('light and colour set back by', np.round(np.median((LA - LB)[K > .5], 0), 2)); R = bgr(C) * (1 - iw) + bgr(B + dw) * iw
    U = ((cv2.dilate(k, np.ones((15, 15), np.uint8)) > 0) & ((k > 0) | within(A, wall)) & (cv2.dilate(X, np.ones((3, 3), np.uint8)) == 0)).astype(np.float32); a = G(U, 2.2)[..., None]
    o = (ours * (1 - a) + R * a).clip(0, 255).round().astype(np.uint8); o[a[..., 0] < .004] = ours[a[..., 0] < .004]; return o


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('ours'); ap.add_argument('edit'); ap.add_argument('out'); ap.add_argument('--mask', required=True); ap.add_argument('--ribs', action='append', default=[]); ap.add_argument('--wall', required=True)
    a = ap.parse_args(); im = cv2.imread(a.ours); m = cv2.resize(cv2.imread(a.mask, 0), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_LINEAR)
    cv2.imwrite(a.out, swap(im, cv2.imread(a.edit), m, [points(r) for r in a.ribs], [float(v) for v in a.wall.split(',')]))
