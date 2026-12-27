# #24 Multi-Agent Security (UCL, Witt Lab) — application notes

Notes for writing the application, not the answers. The selection answers must be in the applicant's own words (SPAR: "AI-written answers are not allowed").

- **Priority:** 54 (scale 1–100, lower = more compelling). Compared with #27: more hours (20+, at the ceiling), a purely university project, solo work (each fellow leads their own project), lower chances.
- **Project page:** https://sparai.org/projects/sp27/spar_project_01m9w2wx1xetb8c05jvcg95p9x/
- **Mentor:** Christian Schroeder de Witt, tenured Associate Professor for AI and Information Security, UCL; Witt Lab (https://wittlab.ai). Additional supervision offered by Witt Lab members.
- **Commitment:** **20+ hrs/week**; Guidance (1+ hr/week) / limited involvement; team of 3, but each fellow leads their own project by default. Meetings: "flexible, but during UK day time".
- **Deadline:** 13 January 2027, end of day AoE (personal target: 3 January).

## What they want

**The agenda.** Which classical security guarantees still hold for systems of learned strategic agents (agents that model each other, adapt, and coordinate through shared context without explicit agreement), where they fail, and what replaces them. Working hypothesis: security becomes a fundamental bottleneck for deploying superintelligent systems. Goal per fellow: a concrete result of publishable quality (a theorem, an attack, a defence, a benchmark or an evaluation). The project is agreed with each fellow at the start; theoretical or empirical.

**Directions and their starting points:**
1. Classical guarantees under strategic agents: Strategic Confinement (arXiv 2606.09931); Open Challenges in Multi-Agent Security (arXiv 2505.02077).
2. Collusion and its detection, from behaviour or activations: Secret Collusion (arXiv 2402.07510); NARCBench (arXiv 2604.01151).
3. Steganography and covert channels, how much hidden information and what limits it: Perfectly Secure Steganography Using Minimum Entropy Coupling (arXiv 2210.14889).
4. Backdoors that pre-deployment testing cannot reveal: Unelicitable Backdoors (arXiv 2406.02619).
5. Statistically undetectable attacks on RL agents' observations: Illusory Attacks (arXiv 2207.10170).
6. Multi-agent security evaluations: ORBIT (NeurIPS 2026); built on UK AISI's Inspect.
7. Capability work with a security purpose: h1 (arXiv 2510.07312); Rubric Curriculum RL (ICML 2026).

**Prerequisites (not all expected):**
- Strong background in at least one of: security or cryptography, ML or RL, **information theory**, game theory.
- Empirical: Python, experiments on LLM agents; PyTorch for model internals; Inspect a plus.
- Theoretical: formal definitions and proofs.
- Takes a loose question, makes it precise, progresses between meetings without close supervision.
- Wants a publishable result and will write it up.
- Clear reasons for multi-agent security *specifically*, not only general AI safety interest.
- Likes shaping their own project.

**The questions:**
1. (300 words) Choose one direction. Describe the first experiment you would run, or the first result you'd try to prove, in the first few weeks. State what outcome would make you drop the idea.
2. (200 words) A research or engineering project you carried through largely on your own. The hardest decision you made without guidance, and what you'd do differently now.
3. (50 words + link) One piece of your own work; two sentences on exactly what your contribution was.

## Q1 — points to consider

What it tests: can you turn a direction into a concrete, falsifiable first step, and do you know when to stop. The kill criterion is explicitly asked for: don't omit it.

- **Natural direction for your background: 3, steganography and covert channels.** It is information theory (minimum entropy coupling, channel capacity, detectability) and cryptography; signal processing helps with detection. Read arXiv 2210.14889 first.
- **Alternative: 2, collusion detection from activations.** Draws on your probe work (Phase 1B; Phase 2 probes on the same answers). The "detect from activations" framing is exactly what you've done for correctness.
- **Shape of a good answer:** one precise question; the first experiment (models, setup, measurement) or the first proposition; what result you expect; what outcome kills the idea (e.g. the effect is not distinguishable from a baseline at a stated sample size, or capacity is negligible under a realistic monitor).
- Keep it achievable in the first few weeks on your hardware (4090, APIs).

## Q2 — points to consider

What it tests: independent judgement. 200 words.

- Candidate project: Synapses, especially the Epic 2 confidence work and the Apart sprint, carried through alone with no supervisor.
- Candidate hard decisions (pick one, and be specific):
  - Replacing the grading judge after hand-checking it (77/120 → 114/120 against hand labels), which meant re-scoring every run.
  - Dropping meta-d′ from the Phase 1 analysis plan (open-ended answers have no type-1 d′) in favour of within-level AUROC.
  - Using strict strata (level × task type or relation) rather than level-only, which lowered perception scores (0.70 → 0.60) but removed a confound.
- "What would you do differently": e.g. the Apart reviewers' point that ownership and verification were not fully separated; a design that crosses reasoning on/off with your/my-answer framing.

## Q3 — points to consider

- 50 words plus one link: pick the piece that best shows your own contribution.
- **Check the Apart infohazard hold first.** Apart asked not to publish the project or repo externally until its review finishes. A link in a private application is probably fine, but confirm with Apart, or link work that's already public (the lifeandtimes posts: Phase 1 confidence audit, Epic 1 VAE and SSL posts). This applies to every application.

## Fit, for the record

- For: the prerequisites name information theory and cryptography, which few applicants will have; UK daytime meetings; a tenured security professor; ORBIT and HELIOS built on Inspect, which you've used.
- Against: 20+ hrs/week (at the ceiling, including meetings); solo project, light mentor involvement; competitive ("I am looking for the best people").
