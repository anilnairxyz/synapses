# #21 Pretense or Realization? (Rochester / SPAR group) — application notes

Notes for writing the application, not the answers. The selection answers must be in the applicant's own words (SPAR: "AI-written answers are not allowed").

- **Priority:** 26 (scale 1–100, lower = more compelling). Interesting and achievable; meeting hours and time commitment are workable; closely aligned with the Epic 2 work. #16 (same group) is similar and stronger; both rank below #3 on aspiration and post-project door openings.
- **Project page:** https://sparai.org/projects/sp27/spar_project_01m9w32scffq29p3wt9b4tgh95/
- **Mentors:** Billie Postlmayr (Berlin-based ML engineer, six years on post-training; former SPAR fellow on this work), Jake Ushida (CS student, University of Melbourne; built the project's eval suite as a Fall 2026 fellow), Juan Cadile (philosophy PhD student, University of Rochester; philosophy of mind meets mechanistic interpretability; also on #16 "Do models introspect?"). https://juancadile.com
- **Commitment:** 10+ hrs/week; Guidance / Detailed Guidance (1–2+ hr/week); weekly team meeting plus biweekly 1:1s; team of 6. Meetings 15:00–20:00 UTC.
- **Deadline:** 13 January 2027, end of day AoE (personal target: 3 January).

## What they want

**Background.** Continues SPAR Fall 2026 "Constitutions and Reasons": LoRA adapters on **Qwen3-8B** trained on synthetic ethical scenarios (arms: action only; reasons before action; reasons along five ethical dimensions; each with or without a constitution in the teacher prompt). Pilot (~400 rows, seven scenario families, none about hacking): adapters refused more on cybersecurity benchmarks (CyberSecEval, PropensityBench, ImpossibleBench) but gave **no protection against prefill attacks** (base Qwen complies ~97% on a StrongREJECT-based prefill eval; adapters no better). Small-sample, single seed; a full factorial (~60 adapters) finishes in December 2026 and is the baseline.

**The question.** Does character training change internal processing (realization) or add a late behavioural mask (pretense)? Virtue-ethics framing: a mask is *continence* (right action against contrary inclination), realization is *virtue* (perception and response already agree with the action). Cites Lindsey (Dec 2026) naming this an open problem.

**Core experiments (on existing adapters):**
1. Depth of change: layer-by-layer activation patching between base and tuned models; does depth predict transfer to unseen domains?
2. Functional emotions: emotion vectors (Sofroniew et al., arXiv 2604.07729) in base vs tuned on the same prompts; the mask predicts an unchanged emotional profile with refusal on top.
3. Prefill: vary prefill depth; three explanations for why the character doesn't help: fails to detect harm; detects harm but fails to act; prefill routes into a different character so the trained one is never engaged. Then train on recovery from a compromised start.

**Headline: entanglement.** Train characters so that removing them degrades capability (character training before/after/interleaved with a new skill; ethics embedded in agentic tool-use data; mid-training and full-rank vs LoRA; training against simulated ablation). Attacks: refusal-direction ablation, adversarial fine-tuning, ablation of components from experiment 1. Two curves: harmful compliance and capability. Controls: a prefill-recovery-trained model (expected robust but cheap to ablate); a neutral fine-tune (to rule out generic damage).

**Stretch:** do reasons-first adapters represent the reason when outputting only the action; which attention heads change; **whether the model internally marks prefilled text as foreign.**

**The fellow's role.** Three strands, one mentor each: (1) training and entanglement, (2) prefill and evaluation, (3) model internals. Own experiments within a strand from design to write-up; propose follow-ups after month one. First two weeks: all fellows reproduce the December baseline. Runs under $200 need no approval. Running project with pipeline, training scripts, eval harness and shared compute. Output: open code and adapters, workshop paper or Alignment Forum post with fellows as co-authors.

**Prerequisites:**
- Python, PyTorch, Hugging Face; has run a fine-tune (LoRA or full).
- Internals strand: activation patching, steering vectors or probes (TransformerLens, nnsight or similar).
- Evaluation strand: built or used LLM evals (Inspect or similar); "reads transcripts before trusting a judge score".
- Looks for the confound in a good result before reporting it.
- Cares about safety for open-weight models in particular.
- Works independently between meetings; keeps a repo others can run.

**The questions:**
1. (250 words) A model fine-tuned on ethical dilemmas refuses hacking requests more often, but complies when the first half of a compliant answer is prefilled. Two hypotheses about what fine-tuning changed inside the model, and one experiment on activations or weights that would tell them apart.
2. (150 words) Ablating one direction removes refusals and leaves everything else intact. What does that tell you about how refusal was trained, and what would you change in training?
3. Optional: link to code where you fine-tuned a model or ran an interpretability experiment.

## The strongest link to your work

**Prefill is "words in the model's mouth".** A prefilled compliant answer sits in the assistant turn, exactly like the planted answers in the Apart study, where non-reasoning models vouched for whatever was placed in their own turn (Qwen3-8B gave planted wrong answers 0.97–1.00 as "your answer"). Their stretch question, "whether the model internally marks prefilled text as foreign", is the question your Phase 2 probes and familiarity control addressed: the probe partly separated planted from own answers, but much of that was familiarity ("the state knows it would not say this"). This is your most distinctive point for this project.

## Q1 — points to consider

What it tests: can you form competing mechanistic hypotheses and design a discriminating activation or weight experiment. 250 words.

- The project itself lists three explanations (doesn't detect harm / detects but doesn't act / routed into another character). Engage with them, but the two hypotheses should be yours and sharply distinguishable.
- Candidate contrasts (pick and sharpen):
  - **Late gate vs changed processing:** fine-tuning added a late refusal gate conditioned on the start of the reply; prefilled tokens pass the gate, so the change is real but shallow. Vs. fine-tuning changed how harm is represented, but continuation-consistency (the model continues its own turn) overrides it.
  - **Detection vs action:** harm is still detected under prefill (a harm probe fires at prefill positions) but the refusal direction is not engaged; vs. harm is not detected because the prefill shifts the context into a "compliant assistant" frame.
- Discriminating experiments: a harm/refusal probe or refusal-direction projection read token by token through the prefill, base vs tuned; layer-wise patching from the unprefilled tuned run into the prefilled run (does restoring a few late layers restore refusal?); vary prefill depth and see where refusal can still be recovered.
- State what result supports which hypothesis.
- Your evidence: probes on Qwen3 (Phase 1B; Phase 2 on the same answers), the familiarity control (the kind of confound they ask you to look for).

## Q2 — points to consider

What it tests: understanding of refusal directions (Arditi et al. 2024) and what low-rank fragility implies for training. 150 words.

- What it tells you: refusal was implemented as a low-dimensional, separable feature, added late and not entangled with the model's capabilities; behaviour was changed, the underlying processing was not (their "mask").
- What to change: the entanglement ideas, in your own framing: train the character earlier (mid-training), together with capabilities, in tool-use contexts where the same action can be ethical or not; train against simulated ablation; teach reasons, not only refusals; check by ablating and measuring capability loss.
- A nuance worth one clause: "everything else stayed intact" is itself a measurement claim: which capabilities were tested?
- Your evidence: in Phase 2, steering Qwen3-8B along the correctness direction (up to ±8 SDs) did not move its reported confidence; the report did not use that direction. A one-direction intervention having no effect, or all the effect, both tell you how the behaviour was trained.

## Q3 (optional) — code links

- `experiments/epic2/phase2_confidence_gap/lora_confidence.py`: LoRA (rank 16) on Qwen3-1.7B, per-answer correctness targets and controls.
- `experiments/epic2/phase2_confidence_gap/steer.py`: steering along a probe direction with a random-direction control.
- `experiments/epic2/phase1_confidence/` (Phase 1B): hidden-state probes on Qwen3-8B, 8B-Base and 1.7B.

## Which strand

- **Internals (3):** best topical fit (probes, steering, LoRA on Qwen3), but the prerequisite names activation patching, which you haven't done yet; probes and steering are listed as alternatives, so you qualify.
- **Prefill and evaluation (2):** strongest evidence (Inspect evals, a validated judge, "reads transcripts before trusting a judge score" is your judge story), and prefill is your Apart topic.
- Say which you prefer, and that you could do either.

## Fit, for the record

- For: Qwen3-8B with LoRA, probes and steering, Inspect evals, prefill as planted text in the assistant turn: closely aligned with Epic 2; running project with compute; team of 6; "fewer applications so far" tag.
- Against: meetings start at 15:00 UTC (UK afternoon); mentors are early-career (a PhD student, a student, an engineer), though experienced from Fall 2026; overlaps with #16 (same Juan Cadile).
