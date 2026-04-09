"""
Gradient Explainer
==================
Explains textual gradient mathematics to a junior engineer when DSPy
optimization drift is detected.

What are textual gradients?
---------------------------
In classical deep learning, a gradient is a scalar derivative:
    ∂L/∂θ  — how much does the loss change when parameter θ changes?

In DSPy (Large Language Model programs), there are no real-valued parameters
to differentiate.  The "parameters" are the prompt strings themselves.
DSPy's MIPROv2 / BootstrapFewShot optimizers compute a "textual gradient":
a natural language critique that describes WHY the current prompt failed
and HOW to improve it.

Textual gradient computation (3-step process):
----------------------------------------------
1. FORWARD PASS:
    Given (current_prompt, input_example) → LLM produces (output).
    Compare output to expected → compute loss = metric(output, expected).

2. GRADIENT COMPUTATION:
    Show the LLM:
        - current_prompt
        - failing_example  (input + expected_output)
        - actual_output    (what the LLM produced)
    Ask: "Why did this fail? What change to the prompt would fix this?"
    LLM produces: "The prompt should specify X more clearly because..."
    This natural language critique IS the textual gradient.

3. GRADIENT APPLICATION (prompt update):
    The gradient is "applied" by asking a proposer LLM:
        "Rewrite this prompt to incorporate this feedback: {gradient}"
    The new prompt is the result of gradient descent.

Why gradients can go wrong
--------------------------
1. CIRCULAR GRADIENTS:
    Gradient_t+1 suggests a change already incorporated at step t.
    The optimization is stuck in a local minimum.
    Signal: gradient text similarity between steps t and t+1 is high.

2. HALLUCINATED GRADIENTS:
    The gradient LLM makes up plausible-sounding but wrong critiques.
    Signal: the "fix" makes the loss worse on held-out examples.

3. OVERFITTING GRADIENTS:
    The gradient captures training-set-specific patterns.
    Signal: val_loss increases while train_loss decreases (divergence).

4. METRIC CORRUPTION:
    The metric itself is poorly defined → the optimization direction is wrong.
    Signal: metric values fluctuate non-monotonically on same data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class GradientMathExplanation:
    """Structured explanation of textual gradient math for the junior engineer."""
    concept: str
    formula: str
    analogy: str
    what_went_wrong: str
    code_example: str
    recommended_fix: str


# ──────────────────────────────────────────────────────────────────────────────
# Library of gradient explanations
# ──────────────────────────────────────────────────────────────────────────────

CIRCULAR_GRADIENT_EXPLANATION = GradientMathExplanation(
    concept="Circular Textual Gradients",
    formula=(
        "Loss(θ_t+1) ≈ Loss(θ_t)  when  cosine_sim(grad_t, grad_t+1) > 0.85\n"
        "The gradient is pointing back toward where you just came from."
    ),
    analogy=(
        "In SGD, circular gradients mean the optimizer is oscillating around a saddle point. "
        "In DSPy, it means the 'improve the prompt' LLM is recycling the same suggestion "
        "because the prompt has already absorbed the change — but the LLM wasn't told that."
    ),
    what_went_wrong=(
        "The textual gradient at step t said: 'Be more specific about date format.'\n"
        "The prompt was updated to include date format instructions.\n"
        "At step t+1, the gradient STILL says: 'Be more specific about date format.'\n"
        "Why? The gradient LLM is seeing the same failing example, and without knowing\n"
        "the full prompt history, it produces the same critique.\n\n"
        "This is equivalent to getting stuck in a flat region where the gradient is nonzero\n"
        "but the actual update direction doesn't reduce the loss."
    ),
    code_example=(
        "# Detecting circular gradients:\n"
        "def gradient_similarity(grad1: str, grad2: str) -> float:\n"
        "    # Use TF-IDF or embedding cosine similarity\n"
        "    words1 = set(grad1.lower().split())\n"
        "    words2 = set(grad2.lower().split())\n"
        "    intersection = words1 & words2\n"
        "    union = words1 | words2\n"
        "    return len(intersection) / len(union) if union else 0.0\n\n"
        "# In your optimizer loop:\n"
        "if gradient_similarity(grad_t, grad_t_minus_1) > 0.7:\n"
        "    teleport_to_checkpoint(best_checkpoint_idx)\n"
        "    change_few_shot_examples()  # Break the cycle\n"
    ),
    recommended_fix=(
        "1. Reset to your best checkpoint (not the latest — the best).\n"
        "2. Change the failing examples shown to the gradient LLM.\n"
        "3. Add a 'what was tried before' section to the gradient prompt:\n"
        "   'Previous attempted fix: {last_gradient}. This did not help. Try a different approach.'\n"
        "4. If the issue persists: your metric may be saturated on easy examples. "
        "Add harder examples to the training set."
    ),
)

OVERFIT_GRADIENT_EXPLANATION = GradientMathExplanation(
    concept="Overfitting Textual Gradients (Val/Train Divergence)",
    formula=(
        "Divergence = val_accuracy - train_accuracy\n"
        "When Divergence < -0.05 (val drops while train improves),\n"
        "the prompt is memorizing training patterns rather than learning the task."
    ),
    analogy=(
        "This is classical overfitting but for prompts instead of weights. "
        "The prompt has become so tailored to your 20 training examples that it "
        "performs poorly on the 80 validation examples it has never seen. "
        "In neural nets, you'd add dropout or reduce model capacity. "
        "In DSPy, you reduce the number of few-shot examples or increase example diversity."
    ),
    what_went_wrong=(
        "Your training accuracy is climbing to 95%, but validation accuracy is at 82%.\n"
        "This means the optimized prompt contains patterns specific to your training set:\n"
        "  - Examples that are too similar to each other\n"
        "  - Gradients that say 'use language like: {specific training example phrasing}'\n"
        "  - The prompt has memorized claim IDs, patient names, or specific amounts\n"
        "    from the training set and is using them as implicit few-shot examples."
    ),
    code_example=(
        "# Correct DSPy evaluation pattern (you are probably missing this):\n"
        "import dspy\n\n"
        "# Split BEFORE optimization — never evaluate on training examples!\n"
        "all_examples = load_labeled_claims()  # e.g., 500 examples\n"
        "train_set = all_examples[:200]        # used for optimization\n"
        "val_set   = all_examples[200:400]     # used ONLY for evaluation\n"
        "test_set  = all_examples[400:]        # held out until final report\n\n"
        "# The optimizer should NEVER see val_set or test_set:\n"
        "optimizer = dspy.MIPROv2(metric=claim_accuracy, num_candidates=10)\n"
        "optimized_program = optimizer.compile(ClaimExtractor(), trainset=train_set)\n\n"
        "# Evaluate on VALIDATION set (not training):\n"
        "val_score = dspy.Evaluate(devset=val_set)(optimized_program)\n"
    ),
    recommended_fix=(
        "1. Increase training set diversity — add examples from different hospitals,\n"
        "   different date formats, different language mixing ratios.\n"
        "2. Reduce few-shot examples from 8 to 3 to reduce memorization.\n"
        "3. Add a 'generalization test': manually check the optimized prompt for\n"
        "   any patient names, IDs, or specific amounts copied from training data.\n"
        "4. Use bootstrapped few-shot filtering: keep only examples where the \n"
        "   program was WRONG before optimization (high-signal examples)."
    ),
)

OSCILLATING_LOSS_EXPLANATION = GradientMathExplanation(
    concept="Loss Oscillation (Non-Converging Optimization)",
    formula=(
        "Loss oscillates if: |loss_t+1 - loss_t| > δ for >5 consecutive steps\n"
        "where δ = 0.02 (2% accuracy swing).\n"
        "In gradient descent terms: the learning rate α is too high relative to\n"
        "the curvature of the loss surface, causing overshooting."
    ),
    analogy=(
        "Imagine gradient descent with a step size so large that each update jumps "
        "past the minimum to the opposite hillside. The loss never converges — "
        "it keeps bouncing. In DSPy, this happens when each textual gradient "
        "proposes an overcorrection: 'Add more detail' followed by 'Too verbose, "
        "remove detail' followed by 'Add more detail'..."
    ),
    what_went_wrong=(
        "Your optimization trajectory shows:\n"
        "  Step 1: accuracy = 0.72\n"
        "  Step 2: accuracy = 0.85 (+0.13) ← good\n"
        "  Step 3: accuracy = 0.71 (-0.14) ← overcorrection\n"
        "  Step 4: accuracy = 0.86 (+0.15) ← bouncing back\n"
        "  Step 5: accuracy = 0.70 (-0.16) ← getting worse!\n\n"
        "The gradient is overcorrecting because:\n"
        "  1. The metric is too sensitive to a single example type\n"
        "  2. The proposer LLM is making large structural changes instead of\n"
        "     incremental refinements\n"
        "  3. The failing examples shown to the gradient LLM are not representative"
    ),
    code_example=(
        "# Stabilize optimization with checkpointing:\n"
        "import dspy\n\n"
        "optimizer = dspy.MIPROv2(\n"
        "    metric=claim_accuracy,\n"
        "    num_candidates=10,\n"
        "    max_bootstrapped_demos=3,  # Reduce from default 8\n"
        "    max_labeled_demos=3,\n"
        ")\n\n"
        "# Track trajectory manually:\n"
        "best_score = 0.0\n"
        "best_program = None\n"
        "for candidate in optimizer.candidate_programs:\n"
        "    score = dspy.Evaluate(devset=val_set)(candidate)\n"
        "    if score > best_score:\n"
        "        best_score = score\n"
        "        best_program = candidate  # Always keep the best, not the latest\n"
    ),
    recommended_fix=(
        "1. Reset to the checkpoint with the BEST validation score (step 2 in the example).\n"
        "2. Reduce the number of few-shot examples shown per gradient step (from 8 to 3).\n"
        "3. Use a more stable metric: instead of exact match, use partial credit\n"
        "   (e.g., correct patient ID + correct date = 0.5 score).\n"
        "4. Diversify the gradient prompt: show 3 passing examples alongside\n"
        "   the failing example so the gradient LLM sees what 'good' looks like."
    ),
)

# Map from drift_type to explanation
GRADIENT_EXPLANATIONS: Dict[str, GradientMathExplanation] = {
    "circular": CIRCULAR_GRADIENT_EXPLANATION,
    "overfit": OVERFIT_GRADIENT_EXPLANATION,
    "oscillating": OSCILLATING_LOSS_EXPLANATION,
}


def explain_drift(drift_type: str) -> Optional[GradientMathExplanation]:
    return GRADIENT_EXPLANATIONS.get(drift_type)


def format_explanation(explanation: GradientMathExplanation) -> str:
    """Format an explanation as human-readable text for the junior engineer."""
    lines = [
        f"{'='*70}",
        f"TEXTUAL GRADIENT ISSUE: {explanation.concept.upper()}",
        f"{'='*70}",
        "",
        "MATHEMATICAL FORMULATION:",
        *[f"  {line}" for line in explanation.formula.splitlines()],
        "",
        "ANALOGY TO CLASSICAL OPTIMIZATION:",
        *[f"  {line}" for line in explanation.analogy.splitlines()],
        "",
        "WHAT WENT WRONG IN YOUR RUN:",
        *[f"  {line}" for line in explanation.what_went_wrong.splitlines()],
        "",
        "CORRECT DSPy PATTERN:",
        *[f"  {line}" for line in explanation.code_example.splitlines()],
        "",
        "RECOMMENDED FIX:",
        *[f"  {line}" for line in explanation.recommended_fix.splitlines()],
        f"{'='*70}",
    ]
    return "\n".join(lines)
