#!/usr/bin/env python3
"""Plan, generate and check a product shoot from photos of the real garment.

  python3 shoot.py prompts  product.yml                     print every prompt, no key needed
  python3 shoot.py generate product.yml --out work [--only g1_front,g3_back]
  python3 shoot.py gate     original.json frame.json --chest 1210,980 [--config product.yml]

`gate` compares two files written by scripts/knit_measure.py. --chest is the width of
the body from armpit to armpit in each photo, in pixels, original first.
It exits with 1 when the frame should be rejected.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def load(path):
    path = Path(path)
    return yaml.safe_load(path.read_text(encoding="utf-8")), path.resolve().parent


def frames(only=""):
    shots, _ = load(HERE / "config/shots.yml")
    wanted = {x.strip() for x in only.split(",") if x.strip()}
    known = {f["id"] for f in shots["frames"]}
    if wanted - known:
        raise SystemExit(f"Unknown frame: {', '.join(sorted(wanted - known))}. Known: {', '.join(sorted(known))}")
    return [f for f in shots["frames"] if not wanted or f["id"] in wanted]


def references(product, frame):
    """(label, path) in the order they are sent. Missing optional photos are skipped."""
    refs = product.get("references") or {}
    out = [(f"garment, {k}", refs[k]) for k in frame["needs"] if refs.get(k)]
    if not out and refs.get("front"):
        out = [("garment, front", refs["front"])]
    if product.get("identity"):
        out.append(("face and hair only", product["identity"]))
    return out


def prompt(product, frame):
    refs = references(product, frame)
    roles = " ".join(f"Image {i} is the {label}." for i, (label, _) in enumerate(refs, 1))
    face = next((i for i, (label, _) in enumerate(refs, 1) if label.startswith("face")), None)
    person = (f"The person has the face and hair of the man or woman in image {face}. Take nothing else from image {face}."
              if face else f"The person is {product['model']}.")
    light = product["light"]
    if frame.get("raking"):
        light = "hard raking key light from camera left at a low angle, so every stitch and rib casts a soft shadow"
    lines = [
        roles,
        f"Show the same garment, identical in every detail: {' '.join(product['garment'].split())}.",
        "Copy its pattern, the position and spacing of every line, the stitches or weave, the colour and any fade, "
        "the neck, cuffs and hem from the garment photos. Do not invent, move or drop anything.",
        f"{product['keep_plain'].strip().capitalize()}." if product.get("keep_plain") else "",
        person,
        f"The shot: {frame['pose']}.",
        f"Worn {product['worn']}, with {product['trousers']}.",
        f"Seamless {product['backdrop']} paper studio backdrop, flat even colour, soft contact shadow under the feet only.",
        f"Light: {light}. True-to-life colour.",
        "Photorealistic e-commerce photograph with natural skin texture and correct hands. No text, no added logos, no watermark.",
    ]
    return "\n".join(x for x in lines if x)


def cmd_prompts(a):
    product, _ = load(a.product)
    for f in frames(a.only):
        print(f"## {f['id']}  ({f['aspect']})")
        for i, (label, path) in enumerate(references(product, f), 1):
            print(f"image {i}: {path}  [{label}]")
        print(prompt(product, f) + "\n")


def cmd_generate(a):
    from providers import ProviderError, edit_image
    product, base = load(a.product)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for f in frames(a.only):
        target = out / f"{f['id']}.png"
        if target.exists() and not a.overwrite:
            print(f"{f['id']}: already there, skipped (use --overwrite)")
            continue
        paths = [base / p for _, p in references(product, f)]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing or not paths:
            raise SystemExit(f"{f['id']}: missing reference photo {', '.join(missing) or '(none set)'}")
        try:
            data = edit_image(prompt(product, f), paths, f["aspect"])
        except ProviderError as err:
            failed += 1
            print(f"{f['id']}: {err}", file=sys.stderr)
            continue
        import cv2
        import numpy as np
        cv2.imwrite(str(target), cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR))
        print(f"{f['id']}: {target}")
    print("Measure and look at every frame before using it. See docs/QA_CHECKLIST.md.")
    return 1 if failed else 0


def gate(old, new, chest_old, chest_new, rules=None):
    """List of reasons to reject, empty when the frame passes."""
    rules = rules or {}
    why = []
    if not old.get("spacing_px") or not new.get("spacing_px"):
        return ["no repeating pattern found in one of the photos, so it cannot be compared"]
    if rules.get("min_offset_match", True) and old.get("centre_on_cable") != new.get("centre_on_cable"):
        place = {True: "on a column", False: "between two columns"}
        why.append(f"centre front moved: original is {place[bool(old.get('centre_on_cable'))]}, "
                   f"frame is {place[bool(new.get('centre_on_cable'))]}")
    limit = rules.get("max_spacing_cv", 0.20)
    if (new.get("spacing_cv") or 0) > limit:
        why.append(f"uneven columns: spacing_cv {new['spacing_cv']} is over {limit}")
    a, b = old["spacing_px"] / chest_old, new["spacing_px"] / chest_new
    limit = rules.get("max_ratio_error", 0.15)
    if abs(b / a - 1) > limit:
        why.append(f"pattern size is off by {abs(b / a - 1):.0%}: spacing/chest {b:.3f}, original {a:.3f}")
    return why


def cmd_gate(a):
    try:
        w_old, w_new = (float(v) for v in a.chest.split(","))
        if min(w_old, w_new) <= 0:
            raise ValueError
    except ValueError:
        raise SystemExit("--chest needs two widths above zero, for example --chest 1210,980")
    rules = (load(a.config)[0].get("gate") if a.config else None) or {}
    why = gate(json.loads(Path(a.original).read_text()), json.loads(Path(a.frame).read_text()), w_old, w_new, rules)
    print("PASS" if not why else "REJECT\n- " + "\n- ".join(why))
    return 1 if why else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts"); p.add_argument("product"); p.add_argument("--only", default=""); p.set_defaults(run=cmd_prompts)
    p = sub.add_parser("generate"); p.add_argument("product"); p.add_argument("--out", required=True)
    p.add_argument("--only", default=""); p.add_argument("--overwrite", action="store_true"); p.set_defaults(run=cmd_generate)
    p = sub.add_parser("gate"); p.add_argument("original"); p.add_argument("frame"); p.add_argument("--chest", required=True)
    p.add_argument("--config"); p.set_defaults(run=cmd_gate)
    a = ap.parse_args(argv)
    return a.run(a) or 0


if __name__ == "__main__":
    sys.exit(main())
