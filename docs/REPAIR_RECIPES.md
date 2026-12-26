# Repair recipes

What to do when a finished frame has one fault. Order of choice: fix by code, then one edit of our own approved frame and bring
home only the changed part (`edit_part.py`), then a new restage of the original photo. Never re-render a good frame for a small fault.

Every edit starts from our own approved file as image 1. Image 2 is an original product photo or a crop of our own correct frame of
the same garment. Name what must stay, name the knit exactly as it is in the picture, and describe only the one change.

## Sweater looks tucked in

Restaging an original copies its tuck. A thin sliver of hem with the belt loops showing below also reads as tucked.
Keep one way of wearing within a gallery and follow the page's own words ("Wear it untucked").

> Edit the first photo. At the moment the sweater is tucked into the trousers. Show it worn untucked instead: the lower end of the
> sweater hangs down over the trousers by about 6 cm, so the waistband, the belt loops and the waistband button are completely
> covered and the trousers begin below it. The sweater ends in its real ribbed hem band, exactly like the hem band of the sweater in
> the second photo: fine even vertical ribs, in the same colour as the knit directly above it, about 4 cm deep, which is three quarters
> of the depth of the sleeve cuff, lying flat on the hips with a clean lower edge. The [cables / lines / honeycomb] run straight down
> to the top edge of this band and stop there. Keep everything else exactly as it is: [knit, colour and fade, neckband, sleeves,
> hands, trousers, backdrop, light]. Photorealistic, sharp focus, no text.

Image 2 = an original in which the band hangs flat (yardsticks in METHOD.md). Bring home the body from mid-torso to a little below the
hem, sleeves and hands stay ours. Then check at 3-4x: both ends of the band (the edit can leave a strip without ribs), the outline of the
trousers right under each corner, leftovers of belt loops, a jump in tone at the trouser fly.

## Knit too coarse or too fine

Measure with `stitch_pitch.py`; the eye passed knits that were more than 20 % off. Blur the knit inside the sweater of our own picture (ribs stay
sharp; if the size changes a lot, smooth the bumpy outline too), upload it as image 1, a crop of the real knit as image 2:

> ... Give the sweater its real knit back: exactly the stitch of the second photo, exactly as small and as dense in relation to the
> body as in the second photo, about [55] stitches side by side across the body and [87] rows from shoulder to hem ...

For flat knits add: "flat, dense, grainy honeycomb stitch: tiny low stitches of matt cotton yarn; not round shiny beads, no deep dark
gaps". Then `knit_swap.py` (only the knit comes home, our tone stays). Two originals of one sweater can disagree (one had 55 across the
back and 46 across the chest): take the one with the same framing and note the question for the owner.

## Pattern missing on a visible bit of the body

Cuff and side frames show a strip of the front beside the hand. It must carry the front's cables or lines. One edit with our own close-up of
the same sweater as image 2; say where the cables stand, that they stop at the hem band, how wide they are against the cuff, and "the
sleeve stays completely plain".

## Collar or neckband wrong

Never write "fine rolled edge": it gave 26 frames a wrong collar. Describe the band ("one flat ribbed band, 2 cm, with one
thin raised line where it meets the body"). Enlarge the collars of several frames onto one sheet, edit the sheet once with the original
neckband as image 2, line each tile up again and bring home only the band.

## Cut hand, foot or hair

Do not crop full-figure gallery frames; `export.py` adds plain backdrop at the sides instead. When a hand is cut by the bottom edge, put the picture on
a taller canvas with a flat grey band below and ask: "The flat grey band at the bottom of this picture is empty. Fill it by continuing the photo
downwards: ...". Bring home only the new rows. Give the new floor the light of our last real rows; check with contrast x4 on dark sets.

## Knit soft under a sharp face

`knit_detail.py` with a sister picture of the same set.

## Soft line above a new hem, soft patch in the knit

An edited part comes back in the right colour but with half the grain, and the eye sees a line where it starts.

- Join high: let the edited part begin well above the changed place, where both pictures still match, along a cable or a fold, never
  along a straight level line.
- `even_grain.py --soft ... --from ...` gives the patch the grain of the crisp knit beside it. The `--from` box is plain knit between two
  cables, in the same light as the patch: with a patch much lighter than the box the grain came out 30 % too strong. The tool warns when
  the area reaches the wall; then add `--max-light`.
- Cloth copied from another place of the picture: shift it, never mirror it. A mirror leaves a symmetrical line. In deep shadow lay in
  half the grain.

## Ribs stop before the end of the band

`ribs_to_edge.py`. Draw the outline a few px inside the garment; `--top` and `--bottom` must also cover the ribs that are copied. Put
`--join` where the ribs are really crisp: ribs that are only half there look like a blank patch once crisp ones stand beside them. Start
with `--strength 1`; where the neighbouring ribs are faint use about .45. It prints the rib contrast before, now and of the good ribs:
stay below the good ones. Then look at the end of the band enlarged: the new ribs follow the outline and the slant of their neighbours.
The ribs are copied, not mirrored; `--mirror` is only for a band with too few good ribs, because it leaves a small fan at the join.

## Ribs jump sideways along a line

Where a patch was laid into a hem, the ribs above and below its edge can stand half a rib apart. Seen at page size this is a thin broken
line across the hem. Measure it: average the rows of a narrow window above and below the line (along the slant of the ribs), and find the
sideways shift where the two profiles match best (match above .9; without the shift it is about 0 or below). Do that every 20 px along
the line. Shift the lower part by that amount, let the shift grow and fade over about 60 px at both ends, and let it die out towards the
free edge of the hem, looking the shift up along the slant of the ribs. Cross over in 18 rows at the line.

## One part of a band has another colour or light

A colour step that stopped at an old outline leaves a band, or a quarter of it, greyer or redder than the rest. Compare the colour as share
of the light, a/(L+16) and b/(L+16), on both sides of the edge and give the odd part the share of the other; never add a fixed amount of
colour, the dark ribs would turn. For a step in the light, multiply all three channels so that one long ramp replaces the step.

## Dots, nicks, pale threads, hairs on the trousers

`soften_marks.py`. Limits come from the original photo. Only the thin mark itself, never an area.

## Colour

- **The target first.** `colour_check.py old` with every old photo of the garment. The knit belongs between "half" and "all" of the
  light taken out. White trousers may be cream: compare with a sister product shot in the same room. No white in the picture: the
  skin of the same man in another photo that has one, or a grey sister sweater; the whites of the eyes are too small to trust.
- Correct only what is about 2 units or more off and has a second witness (another old photo with other light, the colour's name).
  The shop's swatches were sampled from the same old photos and carry the same tint, so they confirm nothing by themselves.
- `garment_mask.py`, look at the mask, `match_colour.py`. Judge the whole set on one sheet, measured on wide lit areas; the eye misjudges
  dark blues, and every colour looks warmer on slate or charcoal than on sand.
- The new studio light has a tint of its own (skin is coolest on slate and charcoal, warmest on sand and terracotta), so measure each
  picture; never move a whole set by one fixed amount.
- Take the `--at` spot in wide, lit cloth. A spot in the shade of a close-up made the lit parts too cool.
- The mask fails on close-ups of a cuff or hem (it needs the shape of a body) and runs across the wall in the gap beside an arm. Trace
  close-ups by hand with `--is` / `--not`, and always run `colour_check.py leak`; its map shows a coloured gap at once.
- A fade between two hues (petrol to navy, black to olive): `--fade-by hue`, otherwise a shaded shoulder counts as a lower part of the
  fade and stays uncorrected, a blotch. If only one end is wrong, give the other end its present colour.
- Look at old | before | after on one sheet, then at the outline at 3x: neck, cuffs, hem, the gaps beside the arms.
- After an edit always take the wide colour difference out again (blur of about 26-46 px inside the garment only).
- A fade: its place and softness are part of the garment. Softness = width from 10 to 90 % of the change, divided by the body width,
  measured down the middle of the torso. Two sleeves of one man must fade alike, also the bent one.
- Never ask for a coloured lamp: it leaves patches. Ask for "one even colour from edge to edge".

## Backdrop

- Look at every wall and floor with contrast raised (about x2, dark sets x4). Look for: a soft vertical step beside a leg, streaks, a cloud
  without a cause, the end of a paper roll on the floor, a hard floor line, a repeat, another wall colour than the sister pictures.
- Moving empty wall to the other side: `move_space.py`. A change of slope of the light over 3 % of the width still shows as an edge.
- Wall between arm and body: take it from the edit when the outline changed. Beside a blue garment take the outline from the colour itself
  (every warm pixel is wall), otherwise a pale rim stays.
- After repairing a wall look at it once more with the contrast raised about x20: a faint cloud or step shows only there.
- Grain for a filled place comes from a clean piece of the same picture's wall; a piece that holds an edge leaves a ghost of it.

## Label

Look at every original for a woven hem label and list which garments have one. An edit draws a wrong mark, so composite the real one from
the brand's own artwork, same size and place in every frame that shows that corner of the hem.
