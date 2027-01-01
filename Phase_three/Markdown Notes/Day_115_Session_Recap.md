# Day 115 — CNN Introduction (Session 1) Recap

**Status:** IN PROGRESS — paused for legitimate external reason (recording a video + college assignments), not fatigue or confusion. Clean stopping point mid-explanation of feature maps.

## Confirmed zero prior exposure
No prior exposure to CNNs, convolutions, or image-as-data concepts before this session.

## What was built

### 1. Images as tensors
- Grayscale image = 2D grid of brightness values (0-255).
- Color image = 3 stacked 2D grids (Red, Green, Blue channels) — a 3D tensor, shape `(channels, height, width)`.
- Correctly derived shape `(3, 64, 64)` for a 64×64 color image after initial confusion (first guessed `(64,64)`).
- **Real recurring-pattern moment:** briefly substituted shape-numbers as if they were data values (`x=[[3.0, 64.0, 64.0]]`), then separately misapplied addition instead of multiplication when computing total pixel count (`64+64=128`, then a `2`-based detour pulling a number from nowhere). Fully resolved via bedrock counting, rebuilt from a tiny `(3,2,2)` toy example first, then scaled up. Correctly derived `64×64=4096` per channel, `3×4096=12,288` total — his own multiplication, no shortcuts skipped.

### 2. Why MLPs don't work well on images
- Correctly derived that feeding a flattened 12,288-value image into `nn.Linear` with 100 neurons would require `100 × 12,288 = 1,228,800` weights for one layer alone — real numbers, his own multiplication, using the Day 111 weights-per-layer rule (`inputs × neurons`), after one slip where he first guessed weights = inputs alone (corrected by pointing back to his own Day 111 derivation).
- Correctly identified computational cost as one real problem (1.2M weights × millions of training steps).
- **Core motivating problem for CNNs, self-derived after guided questioning:** an MLP's weights are tied to specific pixel *positions*, so a pattern (e.g. a cat ear shape) learned in one position must be re-learned completely separately if it appears elsewhere in the image — correctly reasoned this through from his own stated fact (each neuron has a full separate weight set per input position), after an initial wrong guess that positional generalization would happen automatically "because it's all numbers."

### 3. Kernels / filters — the CNN fix
- Correctly understood and restated (with coaching on phrasing) that a CNN uses a small grid of weights (a **kernel/filter**, e.g. 3×3) that slides across every position of the image using the *exact same* weights each time — not a separate weight set per position.
- Correctly identified this as the direct fix to the position-generalization problem: one shared set of weights tested at every location, rather than one set per location.
- Introduced formal terms: **parameter/weight sharing** (same weights reused across positions) and **convolution** (the sliding-and-checking operation itself — source of "Convolutional" in CNN).

### 4. Weight — plain-language definition (side-quest, prompted by his own stream chat)
- Real gap surfaced: could describe what he DOES with a weight (multiply with input, nudge during training) but not what a weight conceptually IS.
- Rebuilt via his own Session-1 neuron numbers (`weight=3`→output 12, `weight=0.1`→output 0.4, `weight=0`→output 0) — correctly concluded weight = how much influence/importance an input has on the output.
- Formal phrasing given after, mapped back word-by-word: "a weight represents the strength and direction of an input's contribution to a neuron's output."

### 5. Convolution operation — hand-traced, real numbers
- Clarified real distinction between **convolution** (element-wise multiply between kernel and a same-shaped patch, then sum into ONE number) vs. **matmul** (row-dotted-with-column, summed across a shared dimension) — he initially mislabeled the convolution operation as "MATMUL." Corrected by walking back through his own Session 5 matmul work (3 numbers from a row × 3 numbers from a column) to contrast against the position-to-position patch multiply.
- Toy example: 4×4 image `[[1,2,3,4],[5,6,7,8],[9,10,11,12],[13,14,15,16]]`, kernel `[[1,0],[0,1]]`.
- **Patch 1** `[[1,2],[5,6]]` → correctly computed `1×1 + 0×2 + 0×5 + 1×6 = 7`. Verified via image upload, correct.
- **Patch 2** (slid one column right) `[[2,3],[6,7]]` → correctly computed `1×2 + 0×3 + 0×6 + 1×7 = 9`. All four multiplications correct; one addition-recount detour (briefly unsure `2+7`, resolved by counting up and calculator check — confirmed correct, no error on his part; SENSEII incorrectly doubted a correct answer here, corrected and owned in-session).
- Correctly reasoned (unprompted, before being told) why `4` and `5` never get grouped into the same patch: the kernel stays within the same two rows while sliding across columns, so `4` (end of row 1) and `5` (start of row 2) are never spatial neighbors in the 2D grid.
- **Feature map** term introduced (session end, brief): the output grid produced by sliding a kernel over every valid position of the image — mechanism confirmed understood; what's DONE with a feature map is not yet covered.

## Not yet taught (explicitly open for next session)
- Completing the full convolution sweep across an entire image (multiple rows, not just one row of patches).
- Stride (term mentioned in passing, not formally taught).
- Padding.
- What a feature map is used for / how multiple kernels combine into multiple feature maps.
- Pooling layers.
- Actual CNN code in PyTorch (`nn.Conv2d` or equivalent) — zero code written this session, pure mechanism/concept only.
- Batching, DataLoader, real multi-sample datasets — still fully unexercised from the Phase 3 MLP arc, flagged again as relevant once CNNs move to real datasets.

## Resume point
Next session: continue the convolution mechanism — finish sliding the kernel across the rest of the 4×4 image (remaining rows), then move toward stride/padding and what a feature map actually represents/is used for, before touching any PyTorch code (`nn.Conv2d`).
