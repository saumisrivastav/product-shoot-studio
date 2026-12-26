"""Let the ribs of a hem or cuff run on to its outer end, where an edit often leaves a smooth strip.

The missing ribs are the ribs beside the strip, laid out once more: they join their neighbours rib to rib and with the same
slant, end with the slant of the outline and stand closer together towards it (as on a round body). Only the light and dark of
the ribs is laid in; colour and shading of the strip stay, and nothing outside the band changes.

python3 ribs_to_edge.py IN.png OUT.png --join 345 --side "272,1750 262,1815 243,1900" --top "272,1750 300,1772 400,1808 540,1821" --bottom "243,1905 300,1950 410,1988 540,1995"
  --join     x where good ribs begin (px, at mid height of the band)
  --side     the outer outline of the band from top to bottom, points "x,y x,y ..." in px (a few px inside the garment)
  --top / --bottom   upper and lower edge of the band; they must also cover the ribs that are copied (join + squeeze * width + 60 px)
             Put --join where the ribs are really crisp; ribs that are only half there look like a blank patch afterwards.
  --mirror   lay the ribs out mirrored: only when there are too few good ribs to copy; leaves a small fan at the join
  --squeeze  how much closer the ribs stand at the outline (default 1.8)      --strength  contrast of the new ribs (default 1)
Works for a left or a right end. Look at the result at 100% and enlarged.
"""
import argparse
import cv2, numpy as np
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('inp'); p.add_argument('out'); p.add_argument('--join', type=float, required=True)
for n in ('side', 'top', 'bottom'): p.add_argument('--' + n, required=True)
p.add_argument('--squeeze', type=float, default=1.8); p.add_argument('--strength', type=float, default=1.); p.add_argument('--blend', type=float, default=None); p.add_argument('--mirror', action='store_true')
a = p.parse_args(); a.blend = a.blend or (22 if a.mirror else 14)
im = cv2.imread(a.inp); assert im is not None, a.inp
h, w = im.shape[:2]; L = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
pts = lambda s, k: np.array(sorted((tuple(map(float, q.split(','))) for q in s.split()), key=lambda c: c[k]), np.float32)
S, T, B = pts(a.side, 1), pts(a.top, 0), pts(a.bottom, 0)
side = lambda y: np.interp(y, S[:, 1], S[:, 0]); top = lambda x: np.interp(x, T[:, 0], T[:, 1]); bot = lambda x: np.interp(x, B[:, 0], B[:, 1]); low = lambda z, g: cv2.GaussianBlur(z, (0, 0), g)
E = a.join; s = 1 if S[:, 0].mean() < E else -1; W = abs(E - S[:, 0].mean()); ym = (top(E) + bot(E)) / 2; far = E + s * (W * a.squeeze + (0 if a.mirror else 60))             # s = +1: the end is on the left, ribs are copied from the right
assert min(T[0, 0], B[0, 0]) <= min(E, far) + 2 and max(T[-1, 0], B[-1, 0]) >= max(E, far) - 2, f'--top and --bottom must reach x = {far:.0f}'
X = np.arange(w); y0, y1 = max(0, int(min(T[:, 1].min(), S[:, 1].min())) - 40), min(h, int(max(B[:, 1].max(), S[:, 1].max())) + 40); yb = np.arange(y0, y1)[:, None]
inb = ((yb > top(X)[None] + 2) & (yb < bot(X)[None] - 2) & ((X[None] - side(yb)) * s > 1)).astype(np.float32); band = L[y0:y1, :, 0]
det = np.where(inb > 0, band / np.maximum(low(band * inb, 7) / (low(inb, 7) + 1e-3), 1) - 1, 0).astype(np.float32)                              # ribs as a share of their own light
q0, q1 = sorted((E, E + s * W * 1.1)); hy = (bot(E) - top(E)) * .3; Y, Xs = np.mgrid[int(ym - hy):int(ym + hy), int(q0):int(q1)].astype(np.float32)  # slant of the neighbours: the shear that makes the columns clearest
shear = max(np.arange(-.45, .451, .03), key=lambda k: cv2.remap(det, (Xs + k * (Y - ym)).astype(np.float32), Y - y0, cv2.INTER_LINEAR).mean(0).std())
yy, xx = np.mgrid[y0:y1, 0:w].astype(np.float32); Ey = E + shear * (yy - ym); dn = (Ey - xx) / (Ey - side(yy)); d = np.clip(dn, -a.blend / W, 1.05)       # 0 at the join, 1 at the outline
u0 = s * W * np.maximum(d, 0) * (1 + (a.squeeze - 1) * np.maximum(d, 0))
if a.mirror: sx = Ey + u0
else:                                                                                                                      # copy: start K px further in, where the ribs stand exactly as they do at the join
    y2, i2 = np.mgrid[int(ym - hy * .5):int(ym + hy * .5), 0:36].astype(np.float32); at = lambda k, m: cv2.remap(det, np.float32(E + s * i2 + k + m * (y2 - ym)), np.float32(y2 - y0), cv2.INTER_LINEAR)
    m2 = max(np.arange(-.3, .301, .02), key=lambda m: at(s * (W * a.squeeze + 12), m).mean(0).std()); r0 = at(0, shear).mean(0); r0 = r0 - r0.mean()   # m2 = slant of the ribs there
    ks = np.arange(W * a.squeeze - 2, W * a.squeeze + 26, .5) * s; pr = [at(k, m2).mean(0) for k in ks]; cc = [float((r0 * (q - q.mean())).sum() / (np.sqrt((r0 ** 2).sum() * ((q - q.mean()) ** 2).sum()) + 1e-6)) for q in pr]
    K = ks[int(np.argmax(cc))]; sx = E + K - u0; print(f'copied from {abs(K):.0f} px further in; ribs match at the join: {max(cc):.2f} (1 = exactly)')
t = (yy - top(xx)) / np.maximum(bot(xx) - top(xx), 1); sy = top(sx) + t * (bot(sx) - top(sx)); sl = shear if a.mirror else np.interp(sx, sorted((E, E + K)), (shear, m2) if K > 0 else (m2, shear))
sx = np.where(d > 0, sx + shear * (sy - yy), xx) if a.mirror else sx + sl * (sy - ym) + np.where(d > 0, 0, xx - Ey); sy = np.where(d > 0, sy, yy)
D = cv2.remap(det, sx.astype(np.float32), (sy - y0).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
C = L[y0:y1].copy(); Cl = low(C[..., 0] * inb, 5) / (low(inb, 5) + 1e-3); fade = 1 - .55 * np.clip(d, 0, 1) ** 1.6; u = np.clip((d * W + a.blend) / a.blend, 0, 1)
al = u * u * (3 - 2 * u) * low(inb, 1.2) * inb * (dn > -a.blend / W) * (dn < 1.02); N = C.copy(); N[..., 0] = C[..., 0] * (1 - al) + Cl * (1 + D * fade * a.strength) * al
o = im.copy(); q = np.clip(np.round(cv2.cvtColor(N.astype(np.float32), cv2.COLOR_LAB2BGR) * 255), 0, 255).astype(np.uint8); o[y0:y1] = np.where((al > .004)[..., None], q, im[y0:y1]); cv2.imwrite(a.out, o)
z = lambda A: float(((A[y0:y1, :, 0] - low(A[y0:y1, :, 0], 5)) / np.maximum(Cl, 1))[(inb > 0) & (dn > .35) & (dn < .85)].std() * 100)
print(f'slant of the neighbouring ribs {shear:+.2f} px per px; rib contrast in the outer strip: before {z(L):.1f}%, now {z(cv2.cvtColor(o.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)):.1f}%, good ribs {float(det[(inb > 0) & (dn < 0) & (dn > -1)].std() * 100):.1f}%; {int((np.abs(o.astype(int) - im).max(2) > 0).sum())} px changed')
