"""Lattice / diamond-column knits: dark-ridge column profile and 2D periods.
Usage: python3 lattice.py IMAGE x0,y0,x1,y1 CENTRE_X"""
import sys, numpy as np, cv2, json
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.signal import find_peaks
path, box, centre = sys.argv[1], [int(v) for v in sys.argv[2].split(',')], float(sys.argv[3])
im = cv2.imread(path); L = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[...,0].astype(np.float32)
x0,y0,x1,y1 = box; r = L[y0:y1, x0:x1]
hp = r - gaussian_filter(r, 30); hp /= (np.sqrt(gaussian_filter(hp**2, 30))+1e-3)
# 2D autocorrelation for lattice periods
F = np.fft.fft2(hp - hp.mean()); ac = np.real(np.fft.ifft2(np.abs(F)**2)); ac /= ac[0,0]
ac = np.fft.fftshift(ac); cy, cx = np.array(ac.shape)//2
hrow = ac[cy, cx:]; vcol = ac[cy:, cx]
hrow_s = gaussian_filter1d(hrow, 2); vcol_s = gaussian_filter1d(vcol, 2)
ph,_ = find_peaks(hrow_s[30:], prominence=0.02); pv,_ = find_peaks(vcol_s[30:], prominence=0.02)
print('horizontal AC peaks', (ph[:6]+30).tolist(), [round(float(hrow_s[p+30]),3) for p in ph[:6]])
print('vertical AC peaks', (pv[:6]+30).tolist(), [round(float(vcol_s[p+30]),3) for p in pv[:6]])
# vertical dark lines: column mean of dark-ridge response (narrow vertical structures)
g = gaussian_filter(hp, (6, 1.5))
ridge = gaussian_filter(hp,(6,6)) - g  # dark narrow -> positive
prof = gaussian_filter1d(ridge.mean(0), 2)
prof = (prof-prof.mean())/prof.std()
pk,_ = find_peaks(prof, distance=40, prominence=0.8)
xs = (pk+x0).tolist(); print('dark vertical lines x', xs); print('diffs', np.diff(xs).tolist())
