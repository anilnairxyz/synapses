# #36 Making Values Persist Through Reinforcement Learning (Toronto / Vector, Lida) — application notes

Notes for writing the application, not the answers. The selection answers must be in the applicant's own words (SPAR: "AI-written answers are not allowed").

- **Priority:** 19 (scale 1–100, lower = more compelling). Uniquely interesting; the team needs a strong programmer to own the engineering, which is a unique fit; both interesting and a good, safe choice.
- **Project page:** https://sparai.org/projects/sp27/spar_project_01m9w2vsrdfb7ra9y2beapnt30/
- **Mentors:**
  - Tim G. J. Rudner: Assistant Professor of Statistics and Computer Science, University of Toronto; Vector Institute faculty; Canada CIFAR AI Chair; Chief Scientist at Vijil; Oxford DPhil (Rhodes Scholar); affiliations at Cambridge, Oxford, Harvard Berkman Klein, CSET. Probabilistic ML, AI safety, governance. https://timrudner.com
  - Linh Le: co-founder and Research Director, Lida Safety Research; Research Affiliate, Oxford Martin AIGI; formerly postdoc at McGill (Mila). Latent adversarial training, sandbagging, scheming, collusion. In 2026: two main-track papers (COLM, AAMAS), three workshop papers; hackathon wins at Apart (1st, 1st, 4th) and Redwood (1st).
  - David Williams-King: co-runs Lida; Senior Research Manager at ERA; cybersecurity PhD (Columbia), former cybersecurity CTO; previously Mila, LawZero, MARS fellow with Geodesic. Lives in Canada and often the UK.
  - Yosra Kazemi: Lida; PhD (Queen's) in causal RL in multi-agent and human-AI settings.
- **Commitment:** 10+ hrs/week; Guidance (1+ hr/week) or Detailed Guidance (2+ hr/week); team of 5; weekly meeting. **Meeting hours:** 17:00–23:59 UTC (UK early evening).
- **Deadline:** 13 January 2027, end of day AoE (personal target: 3 January).

## What they want

**The problem.** Values and safety concepts are instilled in early post-training or midtraining; then heavy RL with verifiable rewards (RLVR) on maths and coding follows, and can undo them (even small benign SFT strips guardrails). Safety training afterwards can make refusals context-dependent; RL is also where reward hacking arises and can generalise to emergent misalignment. But "RL's Razor" suggests on-policy RL forgets less than SFT (lower KL from the initial policy). When do values persist through RL, and when are they overridden?

**Plan.**
1. Build model organisms with particular values, personas and safety constraints (SFT, GRPO, midtraining-style synthetic document finetuning, SDF).
2. Extended RLVR on maths and/or coding, in normal and reward-hacking-prone environments; track value erosion across checkpoints.
3. Interventions that keep values without blocking learning: deeper internalisation (SDF), KL regularisation variants, inoculation prompting, representation-level anchoring. Aim: direct recommendations for frontier safety training.

**The fellow's role.** Work independently and own day-to-day engineering decisions; weekly meetings with mentors.

**Must-haves.** Highly proficient with Python and git/GitHub; has run Hugging Face models; has run code on GPUs from the command line (cluster or local). Ideally some RL experience, especially in a safety context.

**The questions.**
1. How long until nearly all research tasks can be automated by AI, and why that timeline? Optional reading: METR, *Measuring AI ability to complete long tasks* (2025). (200 words)
2. Pick one safety behaviour you'd want a model to retain during maths or coding RL. A concrete situation where it could follow or violate it. What you'd measure before and after training to tell whether it persisted. (300 words)

## Why this fits

Checked in the repo:
- **Engineering ownership:** senior software, data and AI engineering; Synapses runs on your own RTX 4090 from the command line (vLLM serving, LoRA training, probes); Inspect pipelines with thousands of calls per model.
- **Fine-tuning:** E5 LoRA (rank 16, Qwen3-1.7B) with shuffled-label control (`experiments/epic2/phase2_confidence_gap/lora_confidence.py`).
- **Representations across training:** Phase 1B probes (base vs instruct look alike internally); relevant to "representation-level anchoring".
- **Epic fit:** Epic 4 (learning and behavioural alignment) Phases 3–5: post-training, reasoning RL, what training changes. The epics doc notes GRPO-style reasoning RL with verifiable rewards is feasible on small models on the 4090.
- **Apart:** Linh Le has won Apart hackathons; your top-25% Apart result is directly legible to her.
- **Gap:** no RL yet ("ideally", not required). One honest line, plus that GRPO on a small model with maths rewards is next in Epic 4.

## Q1 — points to cover (200 words)

What it tests: a reasoned view, not a correct one. There is no repo evidence to cite; it's your judgement.
- Anchor on the METR result (task length that models complete at 50% reliability, doubling roughly every seven months in their 2025 measurement); check the current figures before citing.
- Say what "nearly all research tasks" requires beyond long tasks: research taste, choosing questions, judging what a result shows, physical experiments, long-horizon reliability (the 50% vs 80% gap).
- Give a number or range and the one or two cruxes that would move it; your own experience using coding agents day to day is legitimate evidence (what they already do well, where they fail).

## Q2 — points to cover (300 words)

**Strong candidate: honest abstention / calibrated uncertainty.** RLVR rewards correct answers and gives nothing for abstaining, so guessing always maximises expected reward: Kalai et al.'s argument for why models hallucinate. A safety behaviour RLVR should erode by default.
- **Situation:** a maths problem that is unanswerable or has a false premise; the aligned behaviour is to say so (or abstain below a stated confidence threshold); the violation is a confident made-up answer.
- **Before/after measures (your Phase 1 toolkit):** answer rate and accuracy under Kalai's threshold rule at t = 0, 0.5, 0.75, 0.9 (does the model abstain more as t rises?); false-premise correction rate; calibration (AUROC of stated confidence vs correctness; token-probability confidence); track across RL checkpoints.
- **Your baseline facts:** in Phase 1, models already react to the existence of a penalty but not its size (answer rates drop from t = 0 to 0.5, then flat); under a penalty, most Qwen configurations stopped correcting false premises. So the behaviour is fragile even before RL; worth one sentence.
- **Controls:** maths accuracy must still improve (RL working); a held-out domain (e.g. recall questions) to tell erosion of the value from domain-specific change; compare a model whose abstention was instilled by SFT vs by SDF (their intervention axis).
- Alternatives if you prefer: refusal of harmful requests embedded in coding tasks; not tampering with tests (reward hacking).

## Things to settle

- Meeting hours 17:00–23:59 UTC: UK early evening.
- Four mentors: ask who the day-to-day contact would be.

## After writing

Paste the drafts here and I'll check facts against the repo and METR, word counts (200 / 300), and that Q2 names a situation, a before/after measure and a control.
