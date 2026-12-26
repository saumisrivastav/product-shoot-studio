# Method

## Rules that held up

1. References are photos of the real garment. Reusing generated pictures as references adds a little error each round.
2. Never draw the pattern. A vector or hand-drawn sheet changes the finish of the fabric. If a new pose needs a pattern reference, `pattern_sheet.py` builds one from the real knit.
3. If an original photo already shows the pose, edit that photo. Generate only the poses that do not exist.
4. Measure before and after. By eye, knits that were more than 20% off in size got approved.

## Steps

**1. Sort the originals.** Label each one front, three-quarter, back or detail. Note whether the garment is tucked in (then its hem is hidden), whether the photos agree on the pattern, and whether the room light was warm. Warm light tints the fabric too, so run `colour_check.py old` over all of them to get the colour target.

**2. Measure the pattern** on the most front-on original. In the `--viz` picture the green lines have to sit on the cables. Write down where the centre front falls: on a cable or between two.

**3. Generate in one batch**, so model, light and backdrop stay the same.

**4. Check every frame.** The front is not enough. In the original shoot two sweaters passed with the wrong knit on the side frames because only the fronts had been measured.

**5. Put the whole set on one sheet** beside the originals. Differences in colour, hem and face show up there and not in single pictures.

**6. Get a second person to look,** with the originals and without being told what was repaired. The first outside review found faults in all 17 sweaters that had passed the first check.

**7. Crop and export,** then look at the real product page with the new files before replacing anything. Keep a backup of the live files.

## Fixing instead of regenerating

A new render moves everything. If one thing is wrong, try in this order:

1. Fix it in code (`hem_depth.py`, `match_colour.py` and the rest).
2. Edit your own approved frame once and take only the changed part from it with `edit_part.py`.
3. Go back to the original photo and generate again.

If a frame fails twice with the same prompt, drop it or switch image model.

## Page layout

Wide pictures usually carry text on the left. Keep the person in the right third and the left 60% empty, with about 5% of the height free above the hair. `move_space.py` can move the empty side over without a new render.

## Common faults

| Fault | What to do |
|---|---|
| Hem and cuff ribs 1.4 to 3 times too deep on new poses | Compare with an original where the band hangs flat, then `hem_depth.py` |
| A cable lands on the centre front when it should not | Edit the original instead of generating from text |
| Colour drifts darker or greyer | Measure all frames, then `match_colour.py` |
| Neckband comes out rolled | Describe the band and its width. The words "fine rolled edge" caused it |
| Person appears twice in wide frames | Say "exactly one person, once" and send fewer references |
| Hands, hair or shoes cut off | Do not crop full-figure frames. `export.py` adds backdrop at the sides |
