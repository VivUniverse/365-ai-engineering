# Day 115 (Session 2 continuation) — CNN Session 1, Part 2

**Topic:** Finishing the convolution sweep on the toy 4×4 image, then introducing stride.

## What we did

### 1. Completed the full convolution sweep (stride=1)
Toy image:
```
[1,  2,  3,  4]
[5,  6,  7,  8]
[9, 10, 11, 12]
[13,14, 15, 16]
```
Kernel: `[[1,0],[0,1]]`

Computed all 9 patches (Patches 1-3 done in a prior session; Patches 4-9 completed today):

- Patch 4 `[[5,6],[9,10]]` = 15 (one slip: initially wrote 0×6 and 0×9 as "6" and "9" instead of 0 — corrected same-turn, writing slip not comprehension)
- Patch 5 `[[6,7],[10,11]]` = 17
- Patch 6 `[[7,8],[11,12]]` = 19
- Patch 7 `[[9,10],[13,14]]` = 23
- Patch 8 `[[10,11],[14,15]]` = 25
- Patch 9 `[[11,12],[15,16]]` = 27

**One real error surfaced:** while trying to "save time" by computing multiple patches together instead of one at a time, produced an invalid patch `[[9,13],[10,14]]` = 23 — not a real sliding-window position (9 and 13 are actually in the same COLUMN of the real grid, not the same row). Caught and named as the same root pattern as prior shape-tracking slips: momentum-driven shortcut skipping a required step. Recovered fully once redirected back to one-at-a-time.

**Final feature map, self-assembled correctly:**
```
[[7,  9,  11],
 [15, 17, 19],
 [23, 25, 27]]
```
Correctly recognized 4×4 input → 3×3 output size drop as a direct, non-coincidental consequence of the kernel not being able to hang off the image edge.

**Terms closed out:** convolution (position-matched multiply-then-sum at every valid position) and feature map (the resulting output grid) — both mapped directly onto what he'd just built by hand, not just defined abstractly.

### 2. Stride — introduced, partially landed
Confirmed zero prior exposure to the word "stride" in any context.

Taught direct: **stride = how many positions the kernel jumps each slide.** Everything done in the sweep above was stride=1 (jump of 1 column/row each time). Bigger stride → fewer positions visited → smaller feature map; smaller stride → more positions visited → bigger feature map.

Comprehension check on this relationship (smaller vs. bigger stride → bigger vs. smaller map) was answered correctly, though initial phrasing tangled the two directions together before he confirmed the clean version matched his intent.

**Applying it to real numbers — this is where he got stuck, likely fatigue-related (self-flagged as "maybe" tired, not a clean confirmed fatigue call):**
- Correctly rebuilt the "start column, start column + 1" rule for a 2-wide window by referencing his own stride=1 Patch 1 and Patch 3 examples.
- Correctly reasoned starting column for stride=2's next patch = 1+2 = 3, and correctly built `[3,4]` as the covered columns from that rule.
- Correctly confirmed `[3,4]` fits inside the 4-wide row (valid patch).
- Correctly reasoned that only 2 patches exist in row 1 under stride=2 (vs. 3 under stride=1), since a second jump of 2 would need columns 5-6 which don't exist.
- **Got stuck at the actual computation of this second patch** (`[[3,4],[7,8]]` against kernel `[[1,0],[0,1]]`) — flagged not understanding and asked to stop for the day rather than push through it confused.

## RESUME POINT (next session)
Pick up exactly here: compute patch `[[3,4],[7,8]]` under stride=2 (kernel `[[1,0],[0,1]]`), same position-by-position method he's used all session. This is NOT new conceptual ground — it's the identical multiply-and-sum mechanism from the stride=1 sweep, applied to a different patch. Recommend opening with a fresh, simple worked example of this exact computation before asking him to do it solo, since the stall happened on application/fatigue, not on the stride concept itself (which he demonstrated correctly just before this).

After stride=2 is resolved: finish stride generally (maybe try deriving how many total patches a full stride=2 sweep would produce), then padding, then feature map usage / multiple kernels → multiple feature maps, then pooling, then first `nn.Conv2d` code. Full remaining CNN topic list given to him this session: stride, padding, feature map usage, multiple kernels/feature maps, pooling, nn.Conv2d code (6 items, he's now mid-item-1).

## Standing reminders (unchanged)
- Copyright/resource rule: all datasets/images/materials across the series must be copyright-free/open — this toy 4×4 array was hand-invented, not sourced, no issue. Once real image datasets enter (likely soon for CNNs), this needs active re-checking, not passive assumption.
- Stream-safety flagging: nothing sensitive came up this session.
- Session ended for a legitimate stated reason (video recording + college assignments) — respected without pushback.
