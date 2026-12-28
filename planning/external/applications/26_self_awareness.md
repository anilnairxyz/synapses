# #26 Understanding Self-Awareness in LLMs (Ackerman) — application notes

Notes for writing the application, not the answers. The selection answers must be in the applicant's own words (SPAR: "AI-written answers are not allowed").

- **Priority:** 9 (scale 1–100, lower = more compelling). Very close to heart; good mentorship, project definitions and hours; mentor in San Francisco (UK early-evening meetings), accepted as worth it; decent chances.
- **Project page:** https://sparai.org/projects/sp27/spar_project_01m9w2y054fczt773nhgnk1xea/
- **Mentor:** Christopher Ackerman (MATS Research; independent). Senior Research Manager at MATS; has mentored for SPAR and Sentient Futures, with mentored work at top conferences and workshops. PhD in Neuroscience, MS in CS/ML, BA in English Literature; formerly software engineering, data science and Quantitative User Researcher at Google. Site: https://cma1114.github.io/
- **Commitment:** 16+ hrs/week; Detailed Guidance (2+ hr/week/mentee) or Guidance (1+ hr/week/mentee); team of 4 fellows. No meeting hours listed. Mentor is in San Francisco (UTC−8; −7 in summer): his 9:00 is 17:00 UK, so weekly meetings will most likely fall in the UK early evening. Accepted as worth it for this project.
- **Tag:** "Fewer applications so far" (as of 2026-12-28).
- **Deadline:** 13 January 2027, end of day AoE (personal target: 3 January).

## What they want

**The agenda.** Self-awareness in AI: behavioural experiments on its *components* in LLMs, interpretability on how those components are implemented, conceptual frameworks, and human baselines. His definition: "the recognition of oneself as a distinct entity with one's own goals, interests, knowledge, and skills." Safety case: self-awareness gives motivation to pursue independent goals and an information asymmetry (privileged access to internal states makes models harder to predict and control); plus welfare implications.

**Project ideas (or propose your own in the area):**
1. Endogenous goals: further behavioural tests, or MI on the representations behind the sandbagging and externally cued effort increases in [Zhou & Ackerman 2026](https://arxiv.org/abs/2606.22974) (*When Preferences Fail to Become Incentives*: stated preferences don't change output quality; explicit exhortation does).
2. "Natural" (unsteered) introspection, behavioural and mechanistic. Background: [*Evidence for Limited Metacognition in LLMs*](https://arxiv.org/abs/2509.21545) (Ackerman 2025), his [LessWrong post on defining introspection](https://www.lesswrong.com/posts/wvbXvysfNyrG4qdoc/introspection-in-llms-a-proposal-for-how-to-think-about-it), and two SPAR mentee papers on underlying representations ([1](https://openreview.net/forum?id=tjKbwN8rjO), [2](https://openreview.net/forum?id=PZKmG0Lm2y)).
3. "Implicit awareness": self-models not available for "conscious" access; possibly behind the marker conditioning in his [latest paper](https://cma1114.github.io/papers/ackerman-2026-behavioral-conditioning-valence.pdf).
4. Persistent identity across contexts, e.g. pronoun use: when does the model identify with the part it plays vs itself as an AI?
5. Human studies (gold-standard metrics) and conceptual work (components of self-awareness, architecture-agnostic paradigms, how self-awareness could emerge from implicit self-models).

**The fellow's role.** Work autonomously with guidance; ownership ranges from implementing his ideas to proposing new projects. The fellow drives implementation, interpretation and writing in all cases.

**Must-haves.** Python, with *appropriate* use of coding agents; high familiarity with LLMs as a user and a solid understanding of transformers; some background or interest in psychology/cognitive science and concepts of self; experimental design a plus; communication and work ethic; AI safety motivation and a personal theory of change.

**The questions (500 words max each).** "I'm not looking for a 'right' or 'wrong' answer; I'm just interested in reasoning and evidence cited."

1. To what degree, if any, are current LLMs self-aware?
2. Critique [*Tell me about yourself: LLMs are aware of their learned behaviors*](https://arxiv.org/abs/2501.11120) (Betley, Bao, Soto, Sztyber-Betley, Chua, Evans; 2025).

## Why this fits unusually well

Ackerman's metacognition paper is close to Epic 2 Phase 1 in method: it avoids self-reports and tests whether models can *strategically use* knowledge of their internal states (their confidence in answering correctly; anticipating their own answers), and backs this with token-probability analysis suggesting an upstream internal signal. Phase 1 measured the same things from a different angle, and Phase 1B went inside the model. Read the paper before writing (it is also the obvious source of his vocabulary: "metacognition", "self-report" vs "strategic deployment").

| His paper | Your work (checked in the repo) |
|---|---|
| Models use confidence to decide whether to answer | Phase 1 Kalai threshold rule: models react to *a* penalty but not its size (answer rates drop from t = 0 to 0.5, then flat through 0.75 and 0.9) |
| Anticipating own answers / performance | Phase 1 method D (confidence stated *before* answering) vs A (after) |
| Token probabilities suggest an internal signal | Phase 1 method E; base model best calibrated by token probability (AUROC 0.98 recall, 0.99 computation) |
| Internal signal behind metacognition | Phase 1B: hidden-state probes read answer correctness, yet P(True) does not use it (the "confidence gap") |
| Post-training may shape metacognition | Phase 1B: base and instruct probes about the same; instruct models *state* near-certainty regardless of difficulty |
| Limited, context-dependent | Phase 1: recall vs perception is a category effect; stated confidence on perception carries no item-level signal |

## Q1 — points to cover

What it tests: reasoning and choice of evidence, not a verdict. 500 words allows a structured argument.

**A structure that suits his framing:**
- Decompose: self-awareness is not one thing. Use his own definition's parts (distinct entity; own goals; own knowledge; own skills) or a similar split: knowledge of own knowledge (metacognition), access to internal states (introspection), knowledge of own behavioural dispositions, a persistent self/identity, goals of one's own.
- Separate the evidence types: self-report vs behaviour that *uses* self-knowledge vs internal (probe/causal) evidence. Self-reports alone are weak (they can be learned descriptions of LLMs in general rather than of this model).
- Give a graded answer per component, with evidence for each.

**Evidence to weigh (verify each before citing):**
- Metacognition: Ackerman 2025 (limited, increasing in models since early 2024, low resolution, context-dependent, qualitatively unlike humans); Kadavath et al. 2022 (*Language Models (Mostly) Know What They Know*, P(True) / P(IK)).
- Behavioural self-awareness: Betley et al. 2025 (Q2's paper); Binder et al. 2024 (*Looking Inward*: models predict their own behaviour better than other models trained on it).
- Introspection: Anthropic's concept-injection work on introspective awareness (Lindsey, 2025): models sometimes detect injected concepts, unreliably. This is *steered* introspection; his interest is natural introspection.
- Situational awareness: e.g. the SAD benchmark (Laine et al. 2024).
- Identity: the Persona Selection Model (Anthropic, Feb 2026) bears on "persistent identity": whose self is it, the Assistant persona's or the network's? Links to his pronoun idea.
- Goals: Zhou & Ackerman 2026 (stated preferences don't act as incentives) is evidence against goals that are both self-known and motivating.

**Your own evidence (checked in the repo; it is direct and unusual):**
- *Knowledge without access:* Phase 1B probes read answer correctness from hidden states, yet the model's P(True) does not use it. The information is present; the self-report doesn't draw on it. That is a precise picture of limited introspective access.
- *The report can be connected:* Phase 2 LoRA (Qwen3-1.7B): training the "your answer" report on per-answer correctness raised computation from 0.57 to 0.97, above the probe's 0.90 (shuffled labels: no gain). Access can be trained, which says it was not there by default.
- *Ownership vs identity:* Phase 2 (Apart): without reasoning, models vouch for an answer placed in their own turn whether right or wrong (Qwen3-8B gives planted wrong answers 0.97–1.00); with reasoning they check. A failure to tell "what I said" from "what was put in my mouth" is directly relevant to self-recognition and identity. Reviewers' caveat: ownership vs verification not fully separated; say so.
- *Not acting on self-knowledge:* the Kalai result: models respond to the existence of a penalty, not its size, so they don't use their confidence strategically the way his paradigm asks.
- *Steering didn't move it:* E4B steering on Qwen3-8B shifted the report by about 0.00–0.02; use only if it fits, and be careful what it shows (one direction, one model).

**A defensible shape of answer (decide your own):** functional, partial self-knowledge in specific components (some metacognition, some knowledge of trained dispositions), weak and unreliable access to internal states, no stable self distinct from the persona being played, and little evidence of self-known goals that drive behaviour. Then one line on what would change your mind, and why it matters for safety (the information asymmetry he names).

## Q2 — points to cover

What it tests: critical reading. 500 words: probably one or two main critiques developed properly, a fair statement of what the paper shows, and what would fix it.

**What the paper does (from the abstract; read the paper for details):** fine-tunes models (incl. GPT-4o and Llama, check which) on datasets that *exhibit* a behaviour (risky economic choices; insecure code; also a game-playing goal, check) without describing it; the models then describe the behaviour ("The code I write is insecure"). Backdoors: models can sometimes say whether they have one without the trigger present, but cannot output the trigger by default. Framed as "behavioral self-awareness" useful for proactive disclosure.

**Candidate critiques (verify each against the paper before using it):**
- *Self-knowledge vs generalisation:* is describing the behaviour introspection, or the same trained disposition generalising to self-description prompts? A model fine-tuned to be risk-seeking may simply answer every question, including "describe yourself", in a risk-seeking voice. Look for how the paper separates these (e.g. its persona experiments, where the model distinguishes its own behaviour from another persona's).
- *Definition:* "behavioral self-awareness" is defined as articulating behaviours without in-context examples. Under Ackerman's own introspection framing (privileged access to internal states), this is self-knowledge by learned association, which an outside observer trained the same way could also acquire. Is there privileged access at all? (Compare Binder et al.)
- *Measurement:* mostly self-report, often multiple-choice or numeric scales; sensitivity to wording; strength of the effect relative to baselines; how many behaviours, how far the effects transfer.
- *Narrow, salient behaviours:* the trained behaviours are coherent and strongly marked (risk, insecure code). Would subtler or mixed dispositions be described? Natural (pretrained or RLHF) dispositions vs implanted ones?
- *Backdoor results:* asymmetry (can detect, cannot name the trigger without reversal training) suggests a different mechanism from introspection; what does that say about the main claim?
- *Safety framing:* proactive disclosure depends on reliability; a model that can describe its dispositions could also withhold the description.

**Strengths to acknowledge** (a fair critique is stronger): clean design (no descriptions in training data), many behaviours and evaluations, careful backdoor tests, open questions stated honestly.

**An extension or fix (one concrete suggestion):** e.g. a matched-observer control (a separate model trained only on the same outputs, asked to describe the fine-tuned model's behaviour); or probe/causal evidence that the self-description reads a representation of the trained behaviour (Phase 1B-style probing, then steering). This links Q2 to his idea 2 (mechanisms of natural introspection).

## Things to settle while writing

- Which project idea you'd pursue (not asked, but the form likely has a general "why" field): idea 2 (natural introspection, behavioural + mechanistic) is the most direct continuation of Epic 2 and the planned Epic 3 investigation (why P(True) doesn't use the correctness signal). Idea 4 (identity) connects to the Apart ownership result.
- Psychology/cognitive-science interest: he asks for it explicitly. Mention anything genuine (reading on metacognition, consciousness, the PSM, Epic 6 interests).
- "Appropriate use of coding agents": he names it; one honest line on how you use them (and verify their work) is worth having somewhere.
- Theory of change: he asks for a personal one. Prepare one or two sentences, reusable across applications.
- Meeting hours: San Francisco based; expect UK early-evening meetings (accepted).

## Before writing

- Read Ackerman 2025 (metacognition) and the LessWrong introspection post: Q1 will be read by the person who wrote them.
- Read Betley et al. 2025 in full for Q2; check every candidate critique against the text.
- General form fields (CV, background, links) are shared across applications.

## After writing

Paste the drafts here or in a sibling file and I'll check facts against the papers and the repo, word counts (500 each), and that the critique engages with what the paper actually does.
