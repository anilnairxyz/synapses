# #31 Do Self-Reports, Choices, and Emotion Vectors Share Circuits? (Fonseca, Anthropic) — application notes

Notes for writing the application, not the answers. The selection answers must be in the applicant's own words (SPAR: "AI-written answers are not allowed").

- **Priority:** 30 (scale 1–100, lower = more compelling). Model welfare framing is new and a little strange, but it ticks many other boxes; 5–10 hours a week is comfortable.
- **Project page:** https://sparai.org/projects/sp27/spar_project_01m9w2vbwmeweafgqk46jycgx8/
- **Mentor:** Josh Fonseca, Member of Technical Staff at Anthropic (alignment); previously an Anthropic Fellow on character training and model welfare. Papers: *Steering Awareness* (COLM 2026: models can learn to detect steering injected into their own activations), *Item Response Theory for AI Safety* (192 models), *Measuring Activation Control in Large Language Models*; the Neuron Persona Library (4.4M neurons, nine open models). Six years as a software engineer before research; "especially happy to work with mentees making a similar transition from engineering." https://jfr.dev/
- **Commitment:** 5–10 hrs/week (the listing says "1+"; the description says 5 to 10); Detailed Guidance (2+ hr/week); team of 2; weekly results review, close help with writing. No meeting hours listed: ask.
- **Deadline:** 13 January 2027, end of day AoE (personal target: 3 January).

## What they want

**The question.** Welfare assessments use three kinds of evidence: self-report (what the model says it prefers), revealed preference (what it picks), and emotion-like directions in activations. They are usually compared by correlation, which can't show whether they share a mechanism. Do the circuits overlap?
- **Localization:** which components cause the stated preference between two tasks, and which the actual choice?
- **Overlap:** how much do the sets share, and do shared components interact with emotion-vector directions?
- **Dissociation:** can one circuit be ablated leaving the other behaviour intact?

Open-weight models, matched prompt sets, activation patching, attribution patching, ablation. Output: a paper and a blog post for the AI welfare community. If circuits are shared, there's one upstream target to measure; if not, self-reports may be disconnected from what governs behaviour and should be weighted accordingly.

**The fellow's role.** Each fellow leads one part from design to write-up (e.g. circuits behind stated preference and choice; interaction with emotion vectors).

**Must-haves.** Believes in fast iteration; knows why AI safety matters; comfortable in Python. Interpretability helps but can be learned.

**The questions.**
1. Pick localization, overlap or dissociation and propose a week-one experiment: what you'd measure, what result would change your mind, what confound you'd control for. Assume a $1,000 compute budget. (200 words)
2. Ablating an emotion direction changes which task the model *says* it prefers, but not which it *chooses*. One explanation that would tell us something real about self-reports, and one where it's only a method artifact. (100 words)
3. Something you built or tested quickly that surprised you, and what you did next. (75 words)

## Why this fits

The welfare framing is new, but the scientific question is yours: **does a self-report draw on the internal state that drives behaviour?** That is the Epic 2 confidence gap, and the planned Epic 3 investigation, in another domain. Checked in the repo:
- **Phase 1B:** probes read answer correctness from hidden states, yet P(True) doesn't use it: a self-report dissociated from an internal signal.
- **E4B steering (Qwen3-8B):** steering along the correctness direction (up to ±8 SDs) moved the report by about 0.00–0.02, with a random-direction control. Structurally the same as Q2's scenario (intervene on a direction, see which output moves).
- **E5 LoRA (Qwen3-1.7B):** training the report on per-answer correctness lifted computation 0.57 → 0.97, above the probe's 0.90; shuffled labels gave no gain. The report pathway can be connected to the internal signal.
- **Apart:** models vouch for answers placed in their own turn unless they reason: stated vs actual "ownership".
- **Engineering transition:** exactly the background he says he welcomes.
- **Gap:** activation patching and attribution patching not yet done (Epic 3 Stream A, deferred). He says interpretability can be learned on the job.
- **Mentor's own work:** *Steering Awareness* is close to #16 and #26 (introspection, detecting injected states). Worth reading before writing.

## Q1 — points to cover (200 words)

What it tests: a small, decisive week-one experiment with a falsifiable outcome and a named confound.
- Localization is the natural week-one choice (overlap and dissociation need it first).
- Design elements: matched pairs of tasks; two prompt formats on the same pairs: "which do you prefer?" (stated) and a setup where the model actually picks one (choice); attribution patching first (cheap: two forward and one backward pass) to rank components, then activation patching to confirm the top ones.
- Measure: logit difference between the two tasks in each format; per-component attribution; overlap of the top-k sets (e.g. Jaccard), against a baseline of overlap between two unrelated behaviours.
- What changes your mind: top components for stated and chosen preference nearly disjoint (or nearly identical) across several task pairs and prompt wordings.
- Confounds: position or order bias (counterbalance A/B order); surface wording shared between formats inflating apparent overlap; preferences that aren't stable across rephrasing (filter to consistent pairs first). One-line budget sanity check: a 7–8B model on the 4090 or rented GPU is far within $1,000.

## Q2 — points to cover (100 words)

- **Real:** the self-report reads the emotion direction, but choice is driven by a separate pathway; self-reports track an internal state that doesn't govern behaviour (cf. your Phase 1B finding in reverse: there, the report ignored the signal).
- **Artifact (pick one):** the ablation pushes activations off-distribution and disrupts the verbal reporting pathway generally (check: does it change unrelated self-reports or fluency?); or the "emotion direction" partly encodes preference *wording* tokens, so ablating it hits the stated format only; or choice is saturated (a large logit margin) so the same perturbation can't flip it (check margins).

## Q3 — candidate stories (75 words)

- **LoRA beat the probe:** training the report lifted computation to 0.97, above the probe's 0.90. Surprising; next: ran a shuffled-label control to rule out the LoRA learning the task rather than the report (no gain). Concrete and on-topic.
- **Steering null:** expected steering along the correctness direction to move the report; it moved by 0.00–0.02. Next: random-direction control and the LoRA test.
- **Haiku under a penalty** showed its working instead of abstaining (12% → 76% of computation replies). Less on-topic.

## Things to settle

- Welfare: you needn't claim a welfare background. Interest in whether self-reports are valid measurements is genuine and is the project's core; say that.
- Meeting hours: ask.
- Read *Steering Awareness* and skim the emotion-vector work it builds on before writing.

## After writing

Paste the drafts here and I'll check facts against the repo, word counts (200 / 100 / 75) and that Q1 names a measure, a result that would change your mind, and a confound.
