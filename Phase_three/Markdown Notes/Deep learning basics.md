PHASE 3 — Deep Learning & Neural Architectures 🔨 IN PROGRESS

Confirmed zero prior exposure to neural networks, calculus, and PyTorch before starting — being taught fully from scratch on all three. Still pre-PyTorch: no code has been written or run yet this phase.

Session 1 — Neurons, Layers, Weights/Biases, Derivatives/Gradients (concept only)

Neuron: one instance of weight × input + bias, then squashed through an activation function.

ReLU taught: negative → 0, positive/zero → unchanged
Hand-calculated 3 full neurons (input=4 each): (w=3, b=1) → 13 · (w=-2, b=5) → -3 → ReLU → 0 · (w=0.5, b=0) → 2

Layer: several neurons run in parallel on the same input, each with its own independent weight/bias, producing a list of outputs that becomes the next layer's input (e.g. [13, 0, 2]).

Weight = how strongly one input influences the output (same underlying idea as a Ridge coefficient's size — new vocabulary, same concept). Bias = flat baseline offset.

Training = repeatedly adjusting every weight/bias so predictions get closer to correct — the same core idea as .fit(), scaled up to millions of parameters. (Not "identifying which inputs the model is sensitive to and fixing that" — sensitivity to real signal is the goal, not a bug.)

Derivatives & Gradients — built from zero:

Car-speed analogy: speed = derivative of position with respect to time = "for every unit time changes, how much does position change."
Working analogy going forward: fog-on-a-hill — height = error, your position = current weight values, feeling the ground slope = the derivative. Flat ground = derivative of 0 (true valley floor or a local-minimum ledge).
Gradient points toward the direction of steepest error increase (uphill). Gradient descent always steps opposite the gradient — that's why it's called "descent."
Derivative = rate of change for ONE input. Gradient = the full bundle of derivatives across ALL inputs (e.g. all weights) at once.
ReLU's negative→0 rule and gradient descent are two unrelated mechanisms (a real early mix-up, now resolved).
Session 2 — Output/Target/Error, Hand-Calculated Derivatives, the Formula

Output vs. Target vs. Error:

Output = the neuron's guess (weight × input + bias, possibly through an activation function)
Target = the real, correct answer for that input — exists independently of the neuron's math (same idea as Project 2's real house sale prices vs. the model's predictions). The neuron isn't "wrong" arithmetically when output ≠ target; they're just two separate numbers being compared.
Error = (output − target)² — same squaring logic as RMSE, punishes bigger misses harder.

Worked example (weight=2, input=3, bias=0, target=4):

Weight	Output	Error	Change
2.0 (baseline)	6.0	4.00	—
2.1 (nudged up)	6.3	5.29	+1.29
1.9 (nudged down)	5.7	2.89	−1.11

Weight up → error up. Weight down → error down. (Nudges weren't symmetric in effect despite equal step size — real, and exactly why an exact formula beats trial-and-error nudging.)

The formula:

∂
error
∂
weight
=
2
×
(
output
−
target
)
×
input
∂weight
∂error
	​

=2×(output−target)×input
The ∂ symbol just means "derivative of." The / is literally a ratio: (tiny change in error) ÷ (tiny change in weight) — same shape as speed = Δposition/Δtime.
The leading 2× isn't new squaring — it's the leftover of the power rule from differentiating the already-squared error term.
Verified against the worked example: 2 × (6 − 4) × 3 = 12.

Where it applies: a derivative tells you how sensitive one thing is to a tiny change in another thing. ∂error/∂weight tells you: if I nudge this one weight slightly, how much and in which direction does total error move? This is exactly what PyTorch's autograd computes automatically at scale later on — same meaning, just millions of these at once.

Scoping note: a full calculus course isn't required to keep going — professional AI engineers apply known derivative rules (like the one above) rather than re-deriving them from scratch each time. The core conceptual piece (rate of change / sensitivity) is already built by hand.

Self-identified next gap (precisely scoped, not the arithmetic): trusting why this specific formula applies, when to reach for it, and how to know it's the right one to use — not more practice reps, not re-deriving it.
