# Synapses: epic structure

Agreed 2026-11-22; revised 2026-12-20 to make mechanistic interpretability its own epic (Epic 3), moving it out of Epic 1 Phase 4 and renumbering the proposed epics. Synapses is organised around six epics, each answering one research question. This file sets their boundaries; detailed phases and timelines live in each epic's own plan, and for Epics 4 to 6 they are deliberately not fixed yet.

Epics are research questions, not time periods. A time-boxed stage of work (for example Dec 2026 – Jan 2027) can draw on several epics.

## The epics

| Epic | Research question | Status | Plan |
| ---- | ----------------- | ------ | ---- |
| 1. Representation learning | What structure do networks learn, and how do features emerge during training? | Paused (2026-11-03) | [`epic1_plan_12-07-2026.md`](epic1_plan_12-07-2026.md) |
| 2. Confidence and honesty | Does an LLM know what it knows, and communicate it faithfully? | Active (dissemination on hold, see below) | [`epic2_plan_03-11-2026.md`](epic2_plan_03-11-2026.md) |
| 3. Mechanistic interpretability | How do LLMs implement what they do, established causally? | Active from Dec 2026 | not yet |
| 4. Learning and behavioural alignment | How do training objectives shape representations, reasoning and behaviour? | Proposed | not yet |
| 5. Epistemics and reasoning | How do AI systems form, revise and justify beliefs? | Proposed | not yet |
| 6. AI ethics and societal epistemics | How does AI affect human knowledge, autonomy and society? | Exploratory | not yet |

```mermaid
flowchart LR
    E1["1. Representation<br/>learning"] -->|probes, SAEs| E3["3. Mechanistic<br/>interpretability"]
    E2["2. Confidence<br/>and honesty"] -->|questions to explain| E3
    E3 -->|causal evidence| E2
    E3 -->|tools for what training changes| E4["4. Learning and<br/>alignment"]
    E2 -->|LoRA results as a starting point| E4
    E2 -->|honesty vs belief formation| E5["5. Epistemics<br/>and reasoning"]
    E5 -->|AI-to-AI vs AI-to-human| E6["6. Ethics and<br/>societal epistemics"]
```

## Epic 1: Representation learning

- Phase 1: Variational autoencoders. Complete ([`RESULTS.md`](../experiments/epic1/phase1_vae/RESULTS.md)).
- Phase 2: Self-supervised learning. Partly complete: SimCLR, SimSiam and VICReg done; the comparison, I-JEPA and the close-out remain.
- Phase 3: Sparse autoencoders on Epic 1's own representations, and the longitudinal question of how features emerge across training checkpoints.

The original Phase 4 (mechanistic interpretability) moved to Epic 3.

## Epic 2: Confidence and honesty

- Phase 1: Confidence audit. Complete.
- Phase 1B: Internal-state probing. Complete.
- Phase 2: Apart AI x Epistemics sprint. Submitted 2026-11-16 ("Words in the model's mouth"); placed in the top 25% of 466 submissions.
- Phase 3: Dissemination. The lifeandtimes blog series on Phase 2. On hold until Apart's infohazard review finishes; until then, do not publish or promote the project or the repo externally.
- Phase 4: Replication and further validation. More runs per model, more prompt wordings, fine-tuning on Qwen3-8B, a "verify, then rate" test, the reviewers' points (ownership vs verification; whether reasoning traces actually verify; prior work at UncertaiNLP 2025).
- Phase 5: Sycophancy and honesty evaluations, including MASK.

## Epic 3: Mechanistic interpretability

Moving from probing (correlational: the information is there) to causal interpretability (what the model uses): activation patching, causal tracing, circuit analysis and interventions, on open-weights LLMs on the 4090. Candidate phases:

1. Causal tooling through reproduction of an established result (for example a truth direction with causal steering, or IOI in GPT-2 small).
2. A focused independent investigation. The leading candidate is the mechanism behind Epic 2's confidence gap: the probe reads answer correctness, yet P(True) does not use it.
3. Later: SAEs and feature-level analysis on LLMs, circuits.

Phases after the first investigation are not fixed.

## Epic 4: Learning and behavioural alignment

The previously deferred reinforcement-learning avenue. Candidate phases:

1. Foundations of reinforcement learning.
2. Policy gradients, actor-critic methods and PPO.
3. LLM post-training: SFT, RLHF and DPO.
4. Reasoning-oriented reinforcement learning.
5. How post-training changes internal representations and behaviour.

Phases 1 and 2 are learning phases: they build skill rather than findings. On the 4090, SFT and DPO with LoRA on 1.7B to 8B models are feasible, full RLHF with a reward model is marginal, and GRPO-style reasoning RL is feasible on small models with verifiable (for example maths) rewards. Natural starting points: the Epic 2 LoRA experiments, and the Phase 1B finding that base and instruct models look alike internally.

## Epic 5: Epistemics and reasoning

Beyond confidence and honesty, into how AI systems acquire and reason about knowledge. Candidate phases:

1. Belief formation and evidence integration.
2. Belief revision under conflicting evidence.
3. Faithfulness of reasoning and chain of thought.
4. Consistency and coherence of beliefs across contexts.
5. Collective epistemics and multi-agent deliberation.

## Epic 6: AI ethics and societal epistemics

A reading, thinking and writing epic to begin with, not an experimental one. Candidate areas: human epistemic dependence on AI; intellectual autonomy and agency; concentration of AI power; democratic oversight and transparency; competing visions of AGI and their societal implications. There is no need to force it into a technical project yet.

## Boundary rules

- **Epic 1 vs Epic 3.** Epic 1 studies representations learned by models it trains itself (small vision models, SAEs on their latents, emergence over training). Epic 3 studies how pretrained LLMs compute, with causal methods. SAEs on LLMs are Epic 3.
- **Epic 2 vs Epic 3.** When an Epic 2 finding needs a mechanism, the causal investigation lives in Epic 3 and cross-references Epic 2; behavioural and probe evidence stays in Epic 2.
- **Epic 2 vs Epic 5.** Epic 2 asks whether the model's *report* matches its internal state (metacognition, truthful communication). Epic 5 asks how that *state* is formed and changed.
  - MASK (stated vs actual belief) is Epic 2.
  - Sycophancy is split. Caving to social pushback while still holding the original belief is honesty, so Epic 2 Phase 5. Updating properly on genuine counter-evidence is belief revision, so Epic 5 Phase 2. Running both on the same items is a natural shared experiment.
  - Chain-of-thought faithfulness stays in Epic 5 (how reasoning produces beliefs), though it borders on Epic 2's "honesty about process". The sprint result that reasoning models do check the answer in their turn links the two.
- **Epic 3 vs Epic 4.** Epic 3 owns the causal tools; Epic 4 owns the question of what training changes. Epic 4 Phase 5 applies Epic 3's tools.
- **Epic 5 vs Epic 6.** AI-to-AI deliberation is Epic 5 (experimental). AI-to-human and society-level effects are Epic 6 (reading and writing).

## Outside the epics

- **External engagement** (SPAR, MATS, Apart, Anthropic and other research organisations) is a parallel career and collaboration track that can draw on any epic. Current priorities: MATS Summer 2027 (deadline 10 Jan 2027) and SPAR Spring 2027 (13 Jan 2027); further Apart sprints deprioritised. Planning for this track lives in [`external/`](external/), starting with the [SPAR research-domain exploration](external/spar_research_domains_22-12-2026.md), the [project ratings](external/spar_ratings_24-12-2026.md) and the [application plan](external/spar_application_plan_24-12-2026.md).
- **Evaluation infrastructure** (Inspect-based tasks, judges, gold sets) is shared tooling, built as each epic needs it, not a phase of any one epic. Reusable code goes in `src/synapses/` as usual.

## Open

- Detailed phases and timelines for Epics 4 to 6.
- Whether and when Epic 1 resumes.
