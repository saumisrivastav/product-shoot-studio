"""Give a too-soft patch of knit the same fine grain as the crisp knit beside it (shape, colour and shading stay).

An edited or stretched part of a picture often comes back softer: colour and light match, but the fine
stitch grain is only half as strong, and a straight line shows where it starts. This measures the grain
of the crisp part and adds what is missing to the soft part, using real stitches of the same picture.

python3 even_grain.py IN.png OUT.png --soft x0,y0,x1,y1[,x2,y2,...] --from x0,y0,x1,y1 [--feather 14] [--max-light 40]
  --soft   the soft area in fractions of the picture: a box (4 numbers) or a polygon (6 or more numbers)
  --max-light  leave out everything lighter than this (0-100): keeps the grain off the wall when the area reaches the outline
  --from   a box of crisp, evenly lit, PLAIN knit in the same picture, in about the same light (best right above the line; between the cables,
           never across them: a piece of cable edge would come out as a faint scratch)
Prints the grain before and after next to the target. Look at the result at 100% and at page size.
"""
import argparse, sys
import cv2, numpy as np
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('inp'); p.add_argument('out'); p.add_argument('--soft', required=True); p.add_argument('--from', dest='src', required=True); p.add_argument('--feather', type=float, default=14); p.add_argument('--seed', type=int, default=3); p.add_argument('--max-light', type=float, default=100)
a = p.parse_args()
im = cv2.imread(a.inp); assert im is not None, a.inp
h, w = im.shape[:2]; lab = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2LAB); L = lab[..., 0]
nums = lambda s: [float(v) for v in s.split(',')]
s = nums(a.soft); pts = [(s[0], s[1]), (s[2], s[1]), (s[2], s[3]), (s[0], s[3])] if len(s) == 4 else list(zip(s[::2], s[1::2]))
M = np.zeros((h, w), np.uint8); cv2.fillPoly(M, [np.round(np.array(pts) * [w, h]).astype(np.int32)], 255)
M[cv2.dilate((cv2.GaussianBlur(L, (0, 0), 2) > a.max_light).astype(np.uint8), np.ones((9, 9))) > 0] = 0
E = cv2.erode(cv2.copyMakeBorder(M, 1, 1, 1, 1, cv2.BORDER_CONSTANT), np.ones((3, 3)), iterations=max(1, int(a.feather)))[1:-1, 1:-1]
m = cv2.GaussianBlur(E.astype(np.float32) / 255, (0, 0), a.feather / 2)
if not (m > .01).any(): sys.exit('Nothing to repair: the area is empty, narrower than twice --feather, or everything in it is lighter than --max-light. No file written.')
hp = L - cv2.GaussianBlur(L, (0, 0), 1.5); low = cv2.GaussianBlur(L, (0, 0), 9)
std = lambda x, g=11: np.sqrt(np.maximum(cv2.GaussianBlur(x * x, (0, 0), g), 1e-6))
S = std(hp)
x0, y0, x1, y1 = [int(v * n) for v, n in zip(nums(a.src), (w, h, w, h))]
# grain fades with the light: strength = c * lightness ** p, fitted on the crisp box (its stronger marks, folds and cables, are left out).
# p is held between .75 and 1.1 (measured on real knits); without that limit dark folds come out far too grainy
sl, ss = low[y0:y1:6, x0:x1:6].ravel(), S[y0:y1:6, x0:x1:6].ravel(); ok = (ss < np.percentile(ss, 80)) & (sl > 1); lx, ly = np.log(sl[ok]), np.log(ss[ok])
c1 = float(np.clip(np.polyfit(lx, ly, 1)[0], .75, 1.1)); T = np.exp(np.median(ly) - c1 * np.median(lx)) * np.maximum(low, 1) ** c1
# knit beside a wall or skin: grain laid there looks like sand
top = np.percentile(low[y0:y1, x0:x1], 95); odd = float((low[m > .5] > max(1.6 * top, top + 12)).mean()) if (m > .5).any() else 0
if odd > .02: print(f'WARNING: {100 * odd:.0f}% of the soft area is much lighter than the crisp box. Is that wall or skin? Then draw a tighter area or add --max-light {top + 10:.0f}')
# grain of strength 1, laid from random real pieces of the crisp box
n = 48; rng = np.random.default_rng(a.seed); g1 = np.clip(hp / S, -3, 3)[y0:y1, x0:x1]; cand = S[y0:y1, x0:x1]; lim = np.percentile(cand, 70)
P = [(yy, xx) for yy in range(0, y1 - y0 - n, 7) for xx in range(0, x1 - x0 - n, 7) if cand[yy:yy + n:8, xx:xx + n:8].max() < lim * 1.15] or [(yy, xx) for yy in range(0, y1 - y0 - n, 7) for xx in range(0, x1 - x0 - n, 7)]
# leave out pieces that hold a line (a cable edge, a seam): they would show up as scratches
line = lambda q: max(q.mean(0).std(), q.mean(1).std()) / (q.std() + 1e-6)
R = np.array([line(g1[yy:yy + n, xx:xx + n]) for yy, xx in P]); P = [q for q, r in zip(P, R) if r <= np.percentile(R, 40)]
v = np.sin(np.pi * (np.arange(n) + .5) / n); W = np.outer(v, v).astype(np.float32)
G = np.zeros((h + 3 * n, w + 3 * n), np.float32); Q = np.zeros_like(G); ys, xs = np.where(m > .01); by0, by1, bx0, bx1 = ys.min(), ys.max(), xs.min(), xs.max()
for yy in range(by0 - n // 2, by1 + n // 2, n // 2):
    for xx in range(bx0 - n // 2, bx1 + n // 2, n // 2):
        u, z = yy + n, xx + n                                                    # room for pieces that reach over the picture's edge
        sy, sx = P[rng.integers(len(P))]; t = g1[sy:sy + n, sx:sx + n]; G[u:u + n, z:z + n] += t * W; Q[u:u + n, z:z + n] += W * W
G, Q = G[n:n + h, n:n + w], Q[n:n + h, n:n + w]; G = G / np.sqrt(np.maximum(Q, 1e-4)); G /= std(G)
k = np.sqrt(np.maximum(T * T - S * S, 0)); k = cv2.GaussianBlur(k, (0, 0), 4)
new = lab.copy(); new[..., 0] = np.clip(L + m * k * G, 0, 100)
o = np.clip(np.round(cv2.cvtColor(new, cv2.COLOR_LAB2BGR) * 255), 0, 255).astype(np.uint8); o[m < .004] = im[m < .004]; cv2.imwrite(a.out, o)
L2 = new[..., 0]; S2 = std(L2 - cv2.GaussianBlur(L2, (0, 0), 1.5)); b = m > .9
print(f'grain in the soft area: before {np.median(S[b]):.2f}, now {np.median(S2[b]):.2f}, target {np.median(T[b]):.2f}; crisp box {np.median(ss):.2f}; lightness moved by {abs(float(L2[b].mean() - L[b].mean())):.3f}; {100 * float((np.abs(o.astype(int) - im).max(2) > 0).mean()):.1f}% of the picture changed')
