# #16 Do Models Introspect? Building and Testing an Evaluative Standard (Rochester) — application notes

Notes for writing the application, not the answers. The selection answers must be in the applicant's own words (SPAR: "AI-written answers are not allowed").

- **Priority:** 23 (scale 1–100, lower = more compelling). Very similar to #21 and for the same reasons, but more relevant and better; both rank below #3 on aspiration and post-project "door openings" (mentor profiles).
- **Project page:** https://sparai.org/projects/sp27/spar_project_01m9w2tmynead8tfpna2xwbeje/
- **Mentors:** Juan Cadile (philosophy PhD student, University of Rochester; philosophy of mind meets mechanistic interpretability; mentored three SPAR projects in Fall 2026; also a mentor on #21), Jens Kipper (Associate Professor of Philosophy, Rochester; Juan's advisor), Nick Meyer (Pivotal Fellow, on leave from a CS Master's at Columbia; Cambridge Digital Minds). Their framework: https://lmintrospection.com (presented at NYU's Workshop on Introspection and Self-Report in Language Models; BlueDot rapid grant).
- **Commitment:** 10+ hrs/week; Guidance (1+ hr/week) or Detailed Guidance (2+ hr/week); team of 3 fellows, one per strand; weekly team meeting plus a one-on-one every two weeks. **Meeting hours:** US Eastern daytime, roughly 15:00–23:00 UTC, exact slot set with the team.
- **Tag:** "Fewer applications so far" (as of 2026-12-28).
- **Deadline:** 13 January 2027, end of day AoE (personal target: 3 January).

## What they want

**The question.** When is a model's self-report evidence of introspection, and when is it an after-the-fact inference from its own output or training ("extrospection")? They define introspection as a bag of capabilities and score published studies against evidential criteria. Two criteria get most attention: **grounding** (the report changes when the internal state changes) and **internality** (the report can't be recovered from the model's output or training data alone).

**Work plan.**
1. Extend the standard: score studies across paradigms (concept injection: Lindsey 2025, Macar et al. 2026, Lederman & Mahowald 2026; self-prediction: Binder et al. 2024; reports of fine-tuned behaviour: Plunkett et al. 2025, Betley et al. 2025, Atkinson et al. 2026; self-explanation: Mayne et al. 2026) and name each study's missing control.
2. Build and run the controls on open-weight 7–14B models (Qwen3, Llama 3.1): output masking (hide or swap the model's prior output), cross-model predictor (does another model predict the reports as well, from behaviour, then with activations), grounding (steer or fine-tune, check the report follows); optional layer freezing.
3. Mechanism: attention heads carrying self-attribution in prefill-detection and authorship tasks (path patching, head ablation).
4. Scale: repeat the main controls across model sizes.

**Preliminary evidence:** in injection detection, a probe detected the injection on 39% of trials while the model's reports were at chance. Measurement work only: no training models to introspect better. Outputs: extended public grid, open-source controls repo, a short paper (workshop or Alignment Forum); fellows co-author.

**Strands (one fellow each).** Controls (steering, fine-tuning, evaluation); Attention (path patching, head ablation in prefill and authorship tasks); Conceptual (philosophy or cognitive science; leads the write-up). High autonomy within a strand: propose, defend, run and interpret each design.

**Must-haves.** Python and PyTorch / Hugging Face with hands-on **LoRA fine-tuning or activation steering**. Attention strand: TransformerLens or nnsight and activation patching. A clear reason for this specific project. No prior knowledge of the introspection literature required.

**The questions.**
1. Pick one published study that claims LLM introspection. Name one alternative explanation it does not rule out, and describe a control that would rule it out. (250 words max)
2. Optional (answer it): link to your code involving fine-tuning, steering or activation patching, with one sentence on what you did.

## Why this fits

The match is close, item by item (all checked in the repo):

| Their project | Your work |
|---|---|
| Probe detects injection 39% of the time; reports at chance | Phase 1B / Phase 2: the probe reads answer correctness; P(True) doesn't use it (the same gap, for confidence) |
| Grounding control: steer, check the report follows | E4B: steering Qwen3-8B along the correctness direction (up to ±8 SDs) shifted the report by about 0.00–0.02; random-direction control |
| Grounding via fine-tuning | E5 LoRA (rank 16, Qwen3-1.7B): per-answer correctness targets lift computation 0.57 → 0.97, above the probe's 0.90; shuffled labels give no gain |
| Prefill detection, authorship | Apart: answers planted in the model's own turn are vouched for (Qwen3-8B gives planted wrong answers 0.97–1.00) unless it reasons |
| Qwen3, 7–14B, open weights | Qwen3-8B and Qwen3-14B (judge) on the 4090 |

**Strand: Controls.** It needs exactly what you have (LoRA and steering, evals at scale). The attention strand needs activation patching, which you haven't done yet (Epic 3 Stream A, deferred). Say which strand you want in the "clear reason" part of the form.

## Q1 — points to cover

What it tests: one sharp, specific alternative explanation and a control that actually discriminates. 250 words: one study, one alternative, one control. Resist listing several.

**Candidate studies (choose one you can read in full and know well; verify every detail against the paper):**
- **Betley et al. 2025** (*Tell me about yourself*): you are reading it anyway for #26's Q2. Alternative: the trained disposition generalises to self-description prompts (the model answers "about itself" in the trained style), so no internal state is consulted; or self-knowledge by learned association that an outside observer trained on the same data could also produce. Control: their cross-model predictor idea: train a second model on the same behavioural outputs (not the fine-tuning data's labels) and ask it to describe the first model; if it describes it as well, internality fails.
- **Lindsey 2025** (concept injection, *Emergent Introspective Awareness*): includes a prefill experiment (the model disavows a prefilled word unless the matching concept was injected beforehand). Your Apart result is directly relevant to the prefill side: models accept text in their own turn as theirs. Alternative explanations to examine: the injection changes the output distribution and the "detection" reads the perturbation in its own next-token behaviour rather than an internal state; check what controls Lindsey ran first.
- **Binder et al. 2024** (*Looking Inward*): self-prediction beats cross-prediction; check whether the cross-predictor had equal data and capacity.

**Shape:** the claim (one sentence), the alternative (why the evidence fits it equally), the control (what you'd run, and what result would favour each explanation), one line on feasibility on open weights.

## Q2 — code link (one sentence)

Candidates (public repo):
- `experiments/epic2/phase2_confidence_gap/steer.py`: steering along a probe-derived correctness direction with a random-direction control (the grounding control in miniature, with a null result).
- `experiments/epic2/phase2_confidence_gap/lora_confidence.py`: LoRA on Qwen3-1.7B trained on per-answer correctness, with shuffled-label control.
- `experiments/epic2/phase1_confidence/probe.py`: hidden-state probes.

Both steering and LoRA match their must-have; link one and mention the other.

## Things to settle

- **#16 and #21 share a mentor (Juan Cadile).** Applying to both is allowed, but the same person may read both applications. Make them clearly distinct (different strand, different study), or apply to only one and free a slot.
- Meeting hours: 15:00–23:00 UTC, US Eastern daytime; a slot early in that window (15:00–17:00 UK) is within your day, later ones are evenings.

## Before writing

- Look through https://lmintrospection.com (their criteria and grid): use their vocabulary (grounding, internality, extrospection).
- Read the chosen study in full; check whether it already ran your control (if it did, choose another).

## After writing

Paste the draft and the code link here and I'll check facts against the paper and the repo and the word count (250).
