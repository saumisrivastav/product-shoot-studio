# product-shoot-studio

Turns photos of a real garment into a full set of studio pictures, and measures each one against the original so the pattern does not drift. The method comes from a 17-sweater shoot. Most of the work there went into catching knits that looked right and were not.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env          # GEMINI_API_KEY or OPENAI_API_KEY
set -a; . ./.env; set +a
```

`shoot.py prompts` and everything in `scripts/` run without a key.

## A shoot, start to finish

```bash
cp config/product.example.yml my-sweater.yml      # describe the garment, point to its photos
python3 shoot.py prompts my-sweater.yml           # read the prompts first
python3 shoot.py generate my-sweater.yml --out work
```

Then check the frames that show the pattern front-on:

```bash
python3 scripts/grid.py originals/front.jpg grid.jpg          # read off the knit box and centre front
python3 scripts/knit_measure.py originals/front.jpg --box 400,600,1300,1500 --centre 850 --out old.json
python3 scripts/knit_measure.py work/g1_front.png   --box 380,590,1250,1480 --centre 820 --out new.json
python3 shoot.py gate old.json new.json --chest 1210,1180
```

`gate` rejects a frame when the centre front has moved, the columns are uneven, or the pattern is more than 15% too big or small. When a set is approved:

```bash
python3 scripts/export.py work        # crops, and jpg + webp for the page
```

## Scripts

| Job | Script |
|---|---|
| Measure cables | `knit_measure.py` |
| Measure ribs, diamonds, checks, small all-over stitches | `rib_measure.py`, `lattice.py`, `check_grid.py`, `stitch_pitch.py` |
| Check the colour against the originals | `colour_check.py` |
| Fix the colour | `garment_mask.py`, then `match_colour.py` |
| Fix a hem that is too deep or shallow | `hem_depth.py`, `ribs_to_edge.py` |
| Keep one good part of an edit | `edit_part.py`, `knit_swap.py` |
| Fix soft knit, specks and nicks | `knit_detail.py`, `even_grain.py`, `soften_marks.py` |
| Move empty space to the text side | `move_space.py` |
| Build a pattern reference from a real photo | `pattern_sheet.py` |

Each script prints its own help with `--help` or in the comment at the top.

## Docs

- [docs/METHOD.md](docs/METHOD.md) - the steps and why they are in that order
- [docs/REPAIR_RECIPES.md](docs/REPAIR_RECIPES.md) - fault by fault fixes, with wording that worked
- [docs/QA_CHECKLIST.md](docs/QA_CHECKLIST.md) - what to look at before a picture goes live

## Limits

- The gate handles vertical columns (cables). Other knits need their matching script and a judgement call.
- Turned or seated poses shift the centre front, so compare those with an original taken from the same angle.
- `garment_mask.py` downloads a 176 MB model the first time it runs.
