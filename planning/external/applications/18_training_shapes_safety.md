# #18 How Training Shapes Safety Behaviors (CMU) — application notes

Notes for writing the application, not the answers. The selection answers must be in the applicant's own words (SPAR: "AI-written answers are not allowed").

- **Priority:** 38 (scale 1–100, lower = more compelling). Similar to #8 in intent, but academic and US-based. Hands-on fit is strong (LoRA on Qwen, probe directions, steering, controls); low hours (10+). Gaps: RL fine-tuning and SAEs, both pluses rather than must-haves.
- **Project page:** https://sparai.org/projects/sp27/spar_project_01m9w2yvkae38rbebdhng6kh8z/
- **Mentor:** Guannan Qu, Associate Professor of Electrical and Computer Engineering, Carnegie Mellon University (background in ML, RL and control). Group works on how data, architecture and training dynamics shape representations and behaviour: BLOCK-EM (ICML 2026), Representational Effective Theory (macrostates to predict and steer sycophancy, alignment faking, reward hacking), internal planning in LLMs (ICLR 2026). https://www.guannanqu.com/
- **Commitment:** 10+ hrs/week; Guidance (1+ hr/week); team of 2; weekly meeting. No meeting hours listed (Pittsburgh, US Eastern: a US morning is a UK afternoon).
- **Tag:** none ("Fewer applications so far" absent as of 2026-12-28, so likely popular).
- **Deadline:** 13 January 2027, end of day AoE (personal target: 3 January).

## What they want

**The problem.** Fine-tuning and RL shift safety behaviours unintentionally (emergent misalignment, eroded refusals, amplified reward hacking or sycophancy), and today this is found only after training. The project studies how training reshapes the internal representations behind these behaviours, and uses that to train for wanted behaviour without the misalignment.

**Starting point: [BLOCK-EM](https://arxiv.org/abs/2602.00767) (ICML 2026).** A small set of SAE latents causally controls emergent misalignment; a one-sided training-time penalty stops them moving in the misaligned direction. About 93% less emergent misalignment across six fine-tuning domains, little task loss, beating KL regularisation, inoculation prompting and steering. But with prolonged training misalignment returns, mainly because the model reroutes around the blocked features upstream.

**Directions (each fellow owns one thread):**
1. Mechanism: track behaviour directions (difference-of-means, SAE latents) for misalignment, refusal, sycophancy and reward hacking across checkpoints. Does training push along an existing direction, rotate it, or build new pathways? Shared directions across behaviours? Predict shifts before training from gradient alignment?
2. Robust blocking: re-estimate blocked directions during training, constrain subspaces or several layers, detect rerouting live; compare against BLOCK-EM, KL and data fixes.
3. Inducing good behaviour: use representations of honesty, appropriate refusal or faithful task-solving as regularisers or auxiliary rewards in SFT and RL.
4. Obfuscation check: held-out probes, independent monitors and behavioural evals the training signal never sees.

**Getting started:** reproduce emergent misalignment and the rerouting effect on a 1.5B–8B Qwen or Llama model; compute behaviour directions at each checkpoint and plot them against behavioural metrics. Existing BLOCK-EM code. Aim: workshop or conference paper and open-source tooling.

**Must-haves.** Python and PyTorch; coding agents to build ML infra; fine-tuning open-weight LLMs (Hugging Face transformers/TRL, LoRA); RL fine-tuning a plus. Solid ML fundamentals; SAEs, probes or steering a plus. Careful experimenter who reports negative results honestly. Curiosity about models.

**The question (300 words).** Propose one experiment to find out how the model routes around the blocked latents, and one change to the method that might prevent it. What would you measure, and what result would convince you?

## Why this fits

Checked in the repo:
- **LoRA fine-tuning on Qwen:** E5 (`experiments/epic2/phase2_confidence_gap/lora_confidence.py`, rank 16, Qwen3-1.7B) with a shuffled-label control.
- **Directions and probes:** Phase 1B hidden-state probes (`experiments/epic2/phase1_confidence/probe.py`), base vs instruct, across layers; E4B steering along a probe direction with a random-direction control (a null result, reported).
- **ML fundamentals:** Epic 1 trained VAEs and SimCLR, SimSiam and VICReg from scratch; signal processing, optimisation and information theory. Training dynamics and "how features emerge across checkpoints" is literally Epic 1's longitudinal question.
- **Honest negatives:** the steering null result and the reviewers' ownership-vs-verification caveat, both reported.
- **Epic fit:** this is Epic 4 Phase 5 (how post-training changes representations) using Epic 3 tools.
- **Gap:** no RL fine-tuning and no SAE work yet (Epic 1 Phase 3 is planned, not started); both are listed as pluses, not must-haves.

## Q — points to cover

What it tests: understanding of the method and the failure, and a measurable, falsifiable plan. Two parts, both with measures and a convincing result. 300 words: about 150 each.

**Read BLOCK-EM first.** Check where the blocked latents sit (which layer, which SAE), how the penalty is applied, and what evidence they give for upstream rerouting. Build on what they already showed rather than repeating it.

**Experiment: how does the model reroute? (angles; choose one)**
- Checkpoint tracking: at each checkpoint, the misalignment difference-of-means direction at every layer; does a new direction appear upstream of the blocked layer, or does the old one rotate away from the blocked latents' span? Measure cosine similarity to the original direction and the share of misalignment explained by blocked vs unblocked components.
- Causal test: activation patching from a late (rerouted) checkpoint into an early one, layer by layer, to find where the misalignment now enters.
- Prediction: does gradient alignment with the original direction fall as the model reroutes?
- Convincing result: misalignment returns while blocked latents stay fixed, *and* patching a specific upstream component restores misalignment in the early checkpoint.

**Change to the method (angles; choose one)**
- Re-estimate the blocked latents or direction every N steps (moving target).
- Block a subspace (e.g. top-k principal directions of misalignment-related activation differences) or across several layers.
- Penalise the downstream effect (the behaviour direction at the output layers) rather than specific latents.
- Convincing result: emergent misalignment stays low over a run several times longer than where BLOCK-EM degrades, at similar task performance, and held-out probes (not used in training) show no hidden misalignment (direction 4).

**Your edge to show:** controls (random direction, shuffled labels), honesty about nulls, and a measurement that distinguishes "rerouted" from "hidden".

## Things to settle

- Meeting hours: not listed; ask.

## After writing

Paste the draft here and I'll check it against the BLOCK-EM paper and the repo, and the word count (300).
