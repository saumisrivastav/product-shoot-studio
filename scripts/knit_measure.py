#!/usr/bin/env python3
"""Measure a knit pattern (vertical cable / rib columns) inside a box of a photo.

Free libraries only (numpy, scipy, opencv, pillow). Works the same on a real
product photo and on a generated image, so the two can be compared.

  python3 knit_measure.py IMAGE --box x0,y0,x1,y1 --centre X [--out spec.json] [--viz viz.jpg]

--box     the knit area to read: below the neck rib, above the hem rib, between the arms
--centre  x of the garment's centre front (middle of the neckline) in IMAGE pixels
Prints / writes: twist period, cable x positions, spacing, count, where the centre
front falls relative to the cables (0 = on a cable, 0.5 = exactly between two).
"""
import argparse, json, numpy as np, cv2
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.signal import find_peaks

def load_gray(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    return im, lab[..., 0].astype(np.float32)

def measure(path, box, centre, min_period=12, max_period=None):
    im, L = load_gray(path)
    x0, y0, x1, y1 = box
    r = L[y0:y1, x0:x1]
    # flatten lighting and the dip-dye fade, keep stitch/cable relief
    hp = r - gaussian_filter(r, 18)
    hp /= (np.sqrt(gaussian_filter(hp ** 2, 18)) + 1e-3)
    if max_period is None: max_period = min(140, hp.shape[0] / 4)
    # vertical spectrum per column
    win = np.hanning(hp.shape[0])[:, None]
    F = np.abs(np.fft.rfft(hp * win, axis=0))
    freqs = np.fft.rfftfreq(hp.shape[0])
    band = (freqs > 1 / max_period) & (freqs < 1 / min_period)
    spec = F[band].mean(axis=1)
    k = np.argmax(spec)
    f0 = freqs[band][k]
    period = 1 / f0
    # column energy around the twist frequency
    sel = np.abs(freqs - f0) <= (freqs[1] * 1.5)
    col = F[sel].sum(axis=0)
    col = gaussian_filter1d(col, max(2, period * 0.12))
    col = (col - np.median(col)) / (col.std() + 1e-6)
    # spacing from autocorrelation of the column profile
    ac = np.correlate(col - col.mean(), col - col.mean(), 'full')[len(col) - 1:]
    ac /= ac[0]
    lo = int(period * 0.8)
    pk, _ = find_peaks(ac[lo:], prominence=0.05)
    spacing_ac = float(pk[0] + lo) if len(pk) else None
    dist = int((spacing_ac or period * 2) * 0.6)
    peaks, props = find_peaks(col, distance=max(4, dist), prominence=0.6)
    xs = (peaks + x0).tolist()
    d = np.diff(xs)
    spacing = float(np.median(d)) if len(d) else None
    out = {'image': path, 'box': box, 'centre_x': centre, 'twist_period_px': round(float(period), 1),
           'cable_x': xs, 'count_in_box': len(xs), 'spacing_px': spacing, 'spacing_autocorr_px': spacing_ac,
           'spacing_cv': round(float(d.std() / d.mean()), 3) if len(d) > 1 else None}
    if spacing and xs:
        rel = [(centre - x) / spacing for x in xs]
        nearest = min(rel, key=abs)
        out['centre_offset'] = round(abs(nearest) % 1, 3)   # 0 = on a cable, 0.5 = midway
        out['centre_on_cable'] = out['centre_offset'] < 0.25
        out['box_width_in_spacings'] = round((x1 - x0) / spacing, 2)
    out['_profile'] = col.round(3).tolist()
    return im, out

def viz(im, out, path):
    v = im.copy()
    x0, y0, x1, y1 = out['box']
    cv2.rectangle(v, (x0, y0), (x1, y1), (0, 200, 255), 3)
    for x in out['cable_x']:
        cv2.line(v, (x, y0), (x, y1), (0, 255, 0), 3)
    c = int(out['centre_x'])
    cv2.line(v, (c, y0 - 40), (c, y1 + 40), (0, 0, 255), 3)
    cv2.imwrite(path, v)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('image'); ap.add_argument('--box', required=True); ap.add_argument('--centre', type=float, required=True)
    ap.add_argument('--out'); ap.add_argument('--viz')
    a = ap.parse_args()
    box = [int(v) for v in a.box.split(',')]
    im, out = measure(a.image, box, a.centre)
    if a.viz: viz(im, out, a.viz)
    prof = out.pop('_profile')
    if a.out: json.dump(dict(out, profile=prof), open(a.out, 'w'), indent=1)
    print(json.dumps(out, indent=1))
