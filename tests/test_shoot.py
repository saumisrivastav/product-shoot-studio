import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import knit_measure  # noqa: E402
import shoot  # noqa: E402


def knit(path, spacing, shift=0, size=(900, 900)):
    """A flat grey sheet with vertical twisted columns, standing in for a cable knit."""
    h, w = size
    y, x = np.mgrid[:h, :w].astype(np.float32)
    im = np.full((h, w), 128, np.float32)
    for c in np.arange(w / 2 + shift - 20 * spacing, w, spacing):
        im += 45 * np.exp(-((x - c) / (spacing * .16)) ** 2) * np.sin(2 * np.pi * y / 40)
    im += np.random.default_rng(1).normal(0, 2, im.shape)
    cv2.imwrite(str(path), np.repeat(im.clip(0, 255).astype(np.uint8)[..., None], 3, 2))
    return knit_measure.measure(str(path), [60, 60, w - 60, h - 60], w / 2)[1]


def test_measures_known_spacing(tmp_path):
    out = knit(tmp_path / "a.png", 90)
    assert out["spacing_px"] == pytest.approx(90, abs=3)
    assert out["centre_on_cable"]


def test_gate_accepts_same_knit_at_another_scale(tmp_path):
    a, b = knit(tmp_path / "a.png", 90), knit(tmp_path / "b.png", 72)
    assert shoot.gate(a, b, 900, 720) == []


def test_gate_rejects_moved_centre_and_wrong_size(tmp_path):
    a = knit(tmp_path / "a.png", 90)
    assert any("centre front" in w for w in shoot.gate(a, knit(tmp_path / "b.png", 90, shift=45), 900, 900))
    assert any("pattern size" in w for w in shoot.gate(a, knit(tmp_path / "c.png", 70), 900, 900))


def test_prompts_cover_every_frame():
    out = subprocess.run([sys.executable, str(ROOT / "shoot.py"), "prompts", str(ROOT / "config/product.example.yml")],
                         capture_output=True, text=True, check=True).stdout
    assert out.count("## ") == 8
    assert "Image 1 is the garment, back." in out
    assert "{" not in out


def test_generate_stops_on_missing_photos(tmp_path):
    with pytest.raises(SystemExit, match="missing reference photo"):
        shoot.main(["generate", str(ROOT / "config/product.example.yml"), "--out", str(tmp_path)])


@pytest.mark.parametrize("script", sorted(p.name for p in (ROOT / "scripts").glob("*.py")))
def test_scripts_compile(script):
    compile((ROOT / "scripts" / script).read_text(), script, "exec")


def test_export_shapes(tmp_path):
    cv2.imwrite(str(tmp_path / "g1_front.png"), np.full((1600, 1200, 3), 170, np.uint8))
    cv2.imwrite(str(tmp_path / "s1_hero.png"), np.full((1000, 1900, 3), 170, np.uint8))
    subprocess.run([sys.executable, str(ROOT / "scripts/export.py"), str(tmp_path)], check=True, cwd=ROOT / "scripts")
    front = cv2.imread(str(tmp_path / "final/gallery-1-front.jpg"))
    hero = cv2.imread(str(tmp_path / "final/section-hero.jpg"))
    assert front.shape[:2] == (1600, 1280)
    assert hero.shape[1] / hero.shape[0] == pytest.approx(16 / 9, abs=.01)
