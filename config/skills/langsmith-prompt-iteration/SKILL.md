---
name: langsmith-prompt-iteration
description: "INVOKE THIS SKILL when systematically improving a prompt against real production data — 'the outputs are mediocre', 'make this prompt better', 'iterate on this LLM step'. Covers the full loop: build train/holdout datasets from prod, validate your metric and your judge BEFORE iterating (two gates), iterate without overfitting, then prove the win with a pairwise A/B in LangSmith."
---

<oneliner>
A disciplined prompt-improvement loop: **(1) Setup** - datasets from real prod data with existing outputs as the baseline; **(2) Two gates** - prove your metric matters and your judge agrees with humans before burning cycles; **(3) Iterate** - generalizable prompt changes only, scored in seconds; **(4) Validate** - one holdout run, aggregate scores only; **(5) Prove it** - pairwise comparative experiment in LangSmith.
</oneliner>

<setup>
Environment Variables

```bash
LANGSMITH_API_KEY=lsv2_pt_your_api_key_here          # REQUIRED
LANGSMITH_PROJECT=your-project-name                   # Where your app's traces live
OPENAI_API_KEY=your_openai_key                        # Or your judge model provider's key
```

Python Dependencies
```bash
pip install langsmith langchain-openai python-dotenv scipy
```

Related skills: use **langsmith-trace** to find production examples, **langsmith-dataset** to build datasets from traces, **langsmith-evaluator** for evaluator mechanics. This skill is the methodology layer on top of all three.
</setup>

<workflow>
```
┌──────────────────────────────────────────────────────────┐
│  1. SETUP:    Pull prod data → train + holdout datasets  │
│  2. GATES:    Metric correlates? Judge agrees w/ humans? │
│  3. BASELINE: Score the existing prod outputs            │
│  4. ITERATE:  Improve prompt → re-run → check scores     │
│  5. VALIDATE: Run holdout ONCE → confirm no overfitting  │
│  6. A/B:      Pairwise comparative experiment            │
└──────────────────────────────────────────────────────────┘
```
</workflow>

<phase_setup>
## Phase 1: Setup — datasets from real production data

### Identify the target

- **The function** being improved (the actual code path that runs in prod — never a copy)
- **Its inputs** (the fields the prompt is rendered from)
- **Its output** (what users actually see)
- **What "good" looks like** — 3-6 quality dimensions, each with a 1-5 rubric

Dimension template:
```
## DIMENSION_NAME
What it measures in one line.
1=Worst case. 2=Bad. 3=Acceptable. 4=Good. 5=Excellent.
```

### Pull real data — BOTH inputs AND existing outputs

Pull ~100 training examples spread across many distinct users/accounts/contexts, plus
~20 holdout examples from contexts NOT represented in training. Source them from
LangSmith traces (see **langsmith-trace**: `trace export --full`) or your own database.

**CRITICAL: store the existing production outputs as the `outputs` (reference) field on
each dataset example.** The prod outputs are your baseline — they are what users actually
saw. Without them you cannot run a true old-vs-new comparison later; you would have to
re-generate with the old prompt, which is a simulation, not the real thing.

```python
from langsmith import Client

client = Client()
for name, examples in [("MY_STEP Train", train), ("MY_STEP Holdout", holdout)]:
    ds = client.create_dataset(dataset_name=name)
    client.create_examples(
        inputs=[e["inputs"] for e in examples],     # the fields the prompt receives
        outputs=[{"existing_output": e["prod_output"]} for e in examples],  # the baseline
        dataset_id=ds.id,
    )
```

**Diversity beats volume.** 100 examples from 50 different contexts generalize; 100
examples from 3 power users overfit. The holdout must come from contexts (industries,
user segments, languages) the training set doesn't cover.
</phase_setup>

<gates>
## Phase 2: Two gates — pass these BEFORE iterating

Most failed prompt-improvement projects die here, after weeks of wasted iteration.
Run both gates first; each takes minutes.

### Gate 1: Does your metric actually matter? (hypothesis test)

You are about to optimize a proxy metric `r` (e.g. "clarity score") hoping it moves a
downstream truth metric `f` (e.g. "user approved the output"). Before iterating, confirm
they correlate:

1. Take a stratified sample of labeled examples (some `f`-good, some `f`-bad).
2. Compute the **phi coefficient** between `r` and `f`, and **Fisher's exact test** for
   significance:

```python
from scipy.stats import fisher_exact
import numpy as np

# 2x2 contingency: rows = proxy pass/fail, cols = truth pass/fail
table = np.array([[a, b], [c, d]])
phi = (a*d - b*c) / np.sqrt((a+b)*(c+d)*(a+c)*(b+d))
_, p = fisher_exact(table)
```

3. **If φ < 0.3 or p > 0.05 → STOP.** Pivot to a different proxy metric (or a different
   truth metric) before spending any cycles on judge alignment or prompt iteration.
   Optimizing a metric that doesn't correlate with the outcome is pure waste.

### Gate 2: Does your judge agree with humans? (judge alignment)

An LLM judge that doesn't agree with human labels measures nothing. Align it first:

1. Hand-label 50-100 examples on your dimension(s). Keep classes reasonably balanced.
2. **Stratified 70/30 train/test split.**
3. Run the judge on the train split; compare to human labels with **Cohen's κ** plus
   accuracy and the confusion matrix.
4. Read the *disagreements*, revise the judge prompt **by hand**, repeat.
5. Ship the judge when train κ meets your target AND test κ is within 0.15 of train κ.

**Hard-won rules for judge iteration:**

- **Write judge prompt revisions by hand, not via an LLM mutator.** Mutator-driven
  rewrites are unstable — large restructurings overshoot and regress. Read the
  disagreements yourself and make a targeted change per version.
- **Generalize, don't memorize.** The judge prompt must encode general principles, never
  blocklists of training-set-specific terms. If you're listing acronyms or insider
  phrases from the training data, you're overfitting the judge: the cheat sheet lifts
  train κ while test κ stays flat.
- **Sweep several judge models on the same prompt before declaring a ceiling.** The best
  judge is often not the most expensive model — flash-tier models regularly beat frontier
  models on narrow classification tasks. Sweep your obvious candidates before assuming
  the prompt is the bottleneck.

### Metric of record: Cohen's κ, not accuracy

Accuracy is misleading whenever classes are imbalanced: if 90% of outputs are "good" and
the judge always says "good", accuracy is 90% but the judge is doing no work. κ corrects
for chance agreement:

```
κ = (po - pe) / (1 - pe)     po = observed agreement, pe = chance agreement
```

Reference benchmarks (Landis & Koch 1977):

| κ range | Interpretation |
|---|---|
| < 0.20 | Slight |
| 0.21-0.40 | Fair |
| 0.41-0.60 | Moderate |
| 0.61-0.80 | **Substantial** ← typical production target |
| 0.81-1.00 | Almost perfect |

Decision thresholds:
- **κ ≥ 0.6**: acceptable for *advisory* signals (eval gates, drift alerts, dashboards)
- **κ ≥ 0.8**: required before *automating irreversible decisions* (auto-approve,
  auto-reject, no human review)

If you hit a κ ceiling and the next move is "automate anyway", the right answer is
usually cleaning up label noise or collecting more labels — not shipping.
</gates>

<phase_baseline_iterate>
## Phase 3: Baseline, then iterate

### Baseline

Score the **existing prod outputs** (the reference outputs stored on the dataset) with
your aligned judge. This is the number to beat. Record it.

### The iteration loop

```python
from langsmith import evaluate

results = evaluate(
    run_current_prompt,            # the ACTUAL prod function, same code path
    data="MY_STEP Train",
    evaluators=[judge],
    experiment_prefix="my-step-v2",
    max_concurrency=100,           # whole dataset in parallel: seconds, not minutes
)
```

Each round:

1. **Read the low-score justifications** (scores 1-3 only — 4s and 5s are fine).
   What pattern do the failures share?
2. **Make ONE generalizable prompt change.**
3. **Re-run, compare in LangSmith** (the experiment comparison view shows deltas).
4. **Record the scores** in a tracking table:

```markdown
| Version | Change | dim1 | dim2 | overall | holdout |
|---------|--------|------|------|---------|---------|
| baseline | existing prod outputs | 2.3 | 3.1 | 2.7 | — |
| v1 | added specificity principle | 3.5 | 3.2 | 3.4 | — |
```

5. Stop at the target, or at diminishing returns (last 2 rounds < 0.05 improvement).

### Anti-overfitting rules (critical)

| DO | DON'T |
|----|-------|
| Add generalizable principles | Add context-specific rules |
| Teach the model to reason | Give it answers to memorize |
| Add universal anti-patterns | Add blocklists built from single failures |
| Add examples that illustrate principles | Add examples that only help one segment |

**The test:** would this prompt change help a user NOT in the training set? If yes, add
it. If it only helps training examples, it's overfitting.

### Cost optimization: justify only low scores

In the judge prompt:
```
If ALL dimension scores are 4 or 5, set justification to "pass".
If ANY score is 3 or below, explain specifically what made those dimensions score low.
```
High scores don't need explanations; low-score justifications are what the iteration
loop learns from. This cuts judge output tokens by 50-80%.
</phase_baseline_iterate>

<phase_validate>
## Phase 4: Validate on holdout — ONCE

Only after training scores look good:

**Rules:**
- Run the holdout **once**, not per-iteration.
- Do **NOT** read the qualitative feedback from holdout runs — aggregate scores only.
  The moment you iterate against holdout feedback, it's a second training set.
- Holdout within 0.5 of training → no overfitting, proceed.
- Holdout > 0.5 below training → you overfit; revert the most recent changes and
  re-validate.
</phase_validate>

<phase_ab>
## Phase 5: Prove it — pairwise comparative experiment

Because the prod outputs are stored as reference outputs on the dataset (Phase 1), the
"old" arm needs no re-generation:

```python
from langsmith import evaluate, Client

client = Client()

# Arm A: a target that just returns the stored prod output, scored by the judge
old_exp = evaluate(lambda inputs, reference: reference, data="MY_STEP Holdout",
                   evaluators=[judge], experiment_prefix="A-old")

# Arm B: the real function with the improved prompt, same judge
new_exp = evaluate(run_new_prompt, data="MY_STEP Holdout",
                   evaluators=[judge], experiment_prefix="B-new")

comp = client.create_comparative_experiment(
    name="MY_STEP: Old vs New",
    experiments=[old_exp.experiment_id, new_exp.experiment_id],
    reference_dataset=ds_id,
)
```

**Always output the LangSmith comparison URL** — it is the deliverable. For
high-stakes prompts, add a blind human pairwise pass (randomize left/right, count
wins, binomial test): a one-sided sign test on 20+ labeled pairs is cheap and ends
arguments.
</phase_ab>

<versioning>
## Prompt versioning (required on every change you ship)

Keep a version string and changelog next to every prompt you iterate on, and stamp the
version into output metadata at generation time:

```python
# PROMPT_CHANGELOG:
# my-step-v3: grounding rules for zero-context readers (2026-06-01)
# my-step-v2: front-loaded value + terseness constraints (2026-05-20)
MY_STEP_PROMPT_VERSION = "my-step-v3"
```

Without the stamp, you can never attribute a production metric change to a prompt
change — deploys and prompt versions blur together and before/after analysis becomes
impossible. (Learned the hard way: a winning prompt shipped without a version bump is
invisible in prod data forever.)
</versioning>

<checklist>
- [ ] Identify the function, its inputs/outputs, and 3-6 scored dimensions
- [ ] Pull ~100 train + ~20 holdout examples from prod, **prod outputs as references**
- [ ] Gate 1: proxy metric correlates with truth metric (φ ≥ 0.3, p ≤ 0.05)
- [ ] Gate 2: judge κ at target on train AND test within 0.15 of train
- [ ] Baseline: score existing prod outputs
- [ ] Iterate: generalizable changes only, record every round
- [ ] Holdout once, aggregate scores only, within 0.5 of train
- [ ] Pairwise comparative experiment; share the LangSmith URL
- [ ] Bump the prompt version string + changelog before shipping
</checklist>

<resources>
- [LangSmith Evaluation Concepts](https://docs.langchain.com/langsmith/evaluation-concepts)
- [Comparative Experiments](https://docs.langchain.com/langsmith/compare-experiment-results)
- Landis & Koch (1977), *Biometrics* 33(1):159-174 — the κ interpretation benchmarks
</resources>
