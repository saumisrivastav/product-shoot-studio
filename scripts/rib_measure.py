"""Fine flat ribs / rib lines: column profile for rib pitch, count and evenness.
Usage: python3 rib_measure.py IMAGE x0,y0,x1,y1 CENTRE_X"""
import os, sys, json, numpy as np, cv2
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
img, box, centre = sys.argv[1], [int(v) for v in sys.argv[2].split(',')], float(sys.argv[3])
im = cv2.imread(img); L = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[...,0].astype(float)
x0,y0,x1,y1 = box; r = L[y0:y1, x0:x1]
p = r.mean(0); p = p - gaussian_filter1d(p, 15); p = gaussian_filter1d(p, 1.2)
ac = np.correlate(p - p.mean(), p - p.mean(), 'full')[len(p)-1:]; ac /= ac[0]
lag = 4 + np.argmax(ac[4:60])
pk,_ = find_peaks(-p, distance=max(3, int(lag*0.6)))
xs = (pk + x0).tolist(); d = np.diff(xs)
sp = float(np.median(d)); cv = float(d.std()/d.mean())
# offset of centre relative to dark channels
rel = ((centre - np.array(xs)) / sp); near = rel[np.argmin(np.abs(rel))]
off = abs(near) % 1; off = min(off, 1-off)
out = dict(image=img, box=box, centre_x=centre, channel_x=xs, count=len(xs), spacing_px=sp, spacing_autocorr_px=int(lag),
           spacing_cv=round(cv,3), centre_offset_from_channel=round(off,3), spacing_over_box_width=round(sp/(x1-x0),4))
print(json.dumps(out)); 
if len(sys.argv)>4: json.dump(out, open(sys.argv[4],'w'), indent=1)
viz = im.copy()
for x in xs: cv2.line(viz, (x,y0), (x,y1), (0,255,0), 1)
cv2.line(viz, (int(centre),y0-30), (int(centre),y1), (0,0,255), 2); cv2.rectangle(viz,(x0,y0),(x1,y1),(255,0,0),2)
cv2.imwrite(os.path.dirname(os.path.abspath(img)) + '/viz_rib_' + os.path.basename(img).rsplit('.',1)[0] + '.jpg', viz[max(0,y0-80):y1+20, max(0,x0-40):x1+40])
