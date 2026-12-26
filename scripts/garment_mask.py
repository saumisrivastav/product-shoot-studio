#!/usr/bin/env python3
"""Outline of the garment in a photo, with a free cloth-segmentation model that runs on this machine (no outside service, no cost).

  python3 garment_mask.py IN [IN ...] --out DIR [--part upper|lower]

Writes DIR/<name>.png: white = garment, black = the rest, same size as the photo. About 10 seconds a photo; run at most two at a time, each needs a lot of memory.
Use it as --mask for match_colour.py. It is a rough outline (a few px off at the edges, gaps between arm and body can be
missed); match_colour.py finds the exact edge itself. Look at the masks before using them.
The model (U2-Net cloth segmentation, MIT licence, 176 MB) is downloaded once to ~/.cache/product-shoot/.
"""
import argparse, os, urllib.request
import cv2, numpy as np

URL = 'https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_cloth_seg.onnx'
CACHE = os.path.expanduser('~/.cache/product-shoot/u2net_cloth_seg.onnx')


def session(threads=2):
    import onnxruntime as ort
    if not os.path.exists(CACHE):
        os.makedirs(os.path.dirname(CACHE), exist_ok=True); urllib.request.urlretrieve(URL, CACHE + '.part'); os.replace(CACHE + '.part', CACHE)
    o = ort.SessionOptions(); o.intra_op_num_threads = threads
    return ort.InferenceSession(CACHE, o, providers=['CPUExecutionProvider'])


def mask(ses, im, part=1):
    """im: BGR uint8. Returns the probability 0..1 of upper clothes (1) or lower clothes (2), at the photo's size."""
    x = cv2.resize(im, (768, 768), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255
    x = ((x - (.485, .456, .406)) / (.229, .224, .225)).transpose(2, 0, 1)[None].astype(np.float32)
    y = ses.run(None, {ses.get_inputs()[0].name: x})[0][0]; y = np.exp(y - y.max(0)); y /= y.sum(0)
    p = y[part] + (y[3] if part == 1 else 0)                      # 3 = dress or overall: count it as upper
    return np.clip(cv2.resize(p.astype(np.float32), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_CUBIC), 0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src', nargs='+'); ap.add_argument('--out', required=True); ap.add_argument('--part', default='upper'); ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--name', help='name for the output file (one photo only)')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); s = session(a.threads)
    for f in a.src:
        im = cv2.imread(f); m = mask(s, im, 1 if a.part == 'upper' else 2)
        n = a.name or os.path.splitext(os.path.basename(f))[0]
        cv2.imwrite(os.path.join(a.out, n + '.png'), (m * 255).round().astype(np.uint8)); print(n, f'{100 * float((m > .5).mean()):.0f}%')


if __name__ == '__main__':
    main()
