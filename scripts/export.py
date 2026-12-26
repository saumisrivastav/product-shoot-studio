#!/usr/bin/env python3
"""Export a finished work folder: final/ (jpg, full size) and web/ (webp, longest side 1400).

  python3 export.py WORK_DIR [--only g1_front,s5_note] [--keep DIR] [--recrop]

WORK_DIR holds g1_front.png g2_angle.png g3_back.png g4_chest.png g5_cuff.png s1_hero.png s2_story.png
s3_strip.png s4_dip.png s5_note.png s6_strip2.png; frames that are missing are skipped.

Shapes: 3:4 renders become 4:5, wide ones 16:9 and 21:9, strips 9:16.
  - Full-figure frames (front, angle, back) are never cropped: a crop cut the hair in one picture and the finger tips in the
    next. They keep their full height and get plain backdrop at the sides (move_space.add_sides). Only when something is cut
    by both side edges does the script fall back to cropping, at the bottom, and says so: look at that picture.
  - A frame that was exported before and is still the same picture (a tone, colour or hem fix) keeps its old crop.
    --recrop turns that off.
--keep DIR moves the previous jpg and webp there before they are replaced.
"""
import argparse, os, shutil
import numpy as np
from PIL import Image
from move_space import add_sides

WIDEN = {'g1_front', 'g2_angle', 'g3_back'}
#        source      name               ratio  share of the surplus height cut from the top
FRAMES = [('g1_front', 'gallery-1-front', 4 / 5, 0), ('g2_angle', 'gallery-2-angle', 4 / 5, 0),
          ('g3_back', 'gallery-3-back', 4 / 5, 0), ('g4_chest', 'gallery-4-chest', 4 / 5, .3),
          ('g5_cuff', 'gallery-5-cuff', 4 / 5, .5), ('s1_hero', 'section-hero', 16 / 9, .5),
          ('s2_story', 'section-story', 16 / 9, .5), ('s3_strip', 'section-strip', 9 / 16, .5),
          ('s4_dip', 'section-dip', 4 / 5, .5), ('s5_note', 'section-note', 21 / 9, .5),
          ('s6_strip2', 'section-strip2', 9 / 16, .5)]


def box(size, ratio, top):
    w, h = size
    if w / h > ratio:
        nw = round(h * ratio); x = (w - nw) // 2
        return x, 0, x + nw, h
    nh = round(w / ratio); y = round((h - nh) * top)
    return 0, y, w, y + nh


def old_box(im, old):
    """Where the old jpg sits in the new picture, or None when it is a different picture.
    Compares the fine detail, not the brightness, so a changed tone or colour still counts as the same picture."""
    dx, dy = im.width - old.width, im.height - old.height
    if dx < 0 or dy < 0:
        return None
    a, b = np.asarray(im.convert('L'), np.float32), np.asarray(old.convert('L'), np.float32)
    a, b = np.clip(a[:, 2:] - a[:, :-2], -12, 12), np.clip(b[:, 2:] - b[:, :-2], -12, 12)
    s = 5; q = b[::s, ::s]; qn = np.sqrt((q * q).sum()) + 1e-6

    def like(x, y):
        p = a[y:y + b.shape[0]:s, x:x + b.shape[1]:s]
        return float((p * q).sum() / (qn * (np.sqrt((p * p).sum()) + 1e-6)))
    best = max((like(x, y), x, y) for x in range(dx + 1) for y in range(dy + 1) if (dx == 0 or dy == 0 or x == dx // 2))
    return (best[1], best[2], best[1] + old.width, best[2] + old.height) if best[0] > .8 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('work'); ap.add_argument('--only', default=''); ap.add_argument('--keep'); ap.add_argument('--recrop', action='store_true')
    a = ap.parse_args()
    only = {x for x in a.only.split(',') if x}
    for d in ('final', 'web'):
        os.makedirs(os.path.join(a.work, d), exist_ok=True)
    for src, name, ratio, top in FRAMES:
        p = os.path.join(a.work, src + '.png')
        if (only and src not in only) or not os.path.exists(p):
            continue
        im = Image.open(p).convert('RGB')
        jpg, webp = os.path.join(a.work, 'final', name + '.jpg'), os.path.join(a.work, 'web', name + '.webp')
        b, how, wide = None, 'new crop', None
        need = round(im.height * ratio) - im.width
        if src in WIDEN and need > 0:
            wide = add_sides(np.asarray(im)[..., ::-1].copy(), need)
            how = 'CROPPED at the bottom, something touches both side edges: check hands and hair'
        if wide:
            wide, sides = wide; b = (0, 0) + im.size
        elif os.path.exists(jpg) and not a.recrop:
            b = old_box(im, Image.open(jpg)); how = 'same crop as before' if b else how
        b = b or box(im.size, ratio, top)
        if a.keep:
            os.makedirs(a.keep, exist_ok=True)
            for f in (jpg, webp):
                if os.path.exists(f):
                    shutil.move(f, os.path.join(a.keep, os.path.basename(f)))
        out = Image.fromarray(wide[..., ::-1]) if wide is not None else im.crop(b)
        out.save(jpg, quality=93)
        s = min(1, 1400 / max(out.size))
        small = out.resize((round(out.width * s), round(out.height * s)), Image.LANCZOS) if s < 1 else out
        small.save(webp, quality=86)
        did = f'nothing cut, backdrop added: {sides[0]} px left, {sides[1]} px right' if wide is not None else f'cut from {im.size[0]}x{im.size[1]} at x {b[0]}, y {b[1]} ({how})'
        print(f'{name:16s} {out.size[0]}x{out.size[1]}  {did}; web {small.size[0]}x{small.size[1]}')


if __name__ == '__main__':
    main()
