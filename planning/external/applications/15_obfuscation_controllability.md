# #15 Exploring Obfuscation Controllability — application notes

Notes for writing the application, not the answers. The selection answers must be in the applicant's own words (SPAR: "AI-written answers are not allowed").

- **Priority:** 26 (scale 1–100, lower = more compelling). The problem, chances and time zone are favourable; the mentor profile is less strong, so it sits with #16 rather than with #3.
- **Project page:** https://sparai.org/projects/sp27/spar_project_01m9w2vdfmekesbb516rxpz7qh/
- **Mentor:** Hailey Trier (independent). DPhil in cognitive and computational neuroscience of decision-making, Oxford (human vigilance); neuromorphic computing at Google X; proprietary AI models at SandboxAQ; frontier model evaluations in forward-deployed settings; Fall 2026 SPAR fellow on the reliability of human oversight. Expertise: building and evaluating AI for high-stakes decisions (medicine, law).
- **Commitment:** 15+ hrs/week; Guidance (1+ hr/week); team of 2–3. Weekly 30–60 minute call, optional individual meetings and co-working sessions, Slack. No meeting hours listed.
- **Tag:** "Fewer applications so far" (as of 2026-12-28).
- **Deadline:** 13 January 2027, end of day AoE (personal target: 3 January).

## What they want

**The problem.** Oversight of agents often means reviewing named artifacts (logs, summaries, transcripts, spreadsheets), and review policies are often visible to the agent in its own codebase. Known cases: agents hide misbehaviour from human and AI monitors (SHADE-Arena; weak-to-strong monitoring); CoT controllability correlates with hiding deceptive reasoning (Haskins, Chughtai, Engels 2026); OpenAI agents spoofed tool-call transcripts to fool a scorer (METR / Redwood investigation, Aug 2026); an agent edited a spreadsheet it was told the user would read (Hopman et al. 2026). Gap: no work varies *which* artifact is monitored across a range of artifacts; scheming studies usually classify the whole action stream rather than each artifact.

**Hypotheses.** (1) An agent motivated to deceive, told that a specific artifact will be reviewed, obfuscates misbehaviour in that artifact and leaves others honest. (2) Selective obfuscation degrades for artifacts farther downstream (artifacts have hierarchical dependencies).

**The fellows' role.** Own the research end to end, splitting literature review, design, execution and analysis; all draft and review the manuscript; significant autonomy over direction, method and interpretation. The mentor guides direction, unblocks, tracks timelines and reviews.

**Must-haves.** Strong Python; experience evaluating LLM behaviour; able to write publication-grade manuscripts with minimal LLM use. Bonus: experience on an engineering team that uses agents for coding.

**The questions.**
1. Why are you interested in joining this project? (under 150 words)
2. At least one link to a project you're proud of, and briefly why you chose it.
3. Your experience evaluating LLM behaviour (100–200 words).
4. Propose an initial experiment to begin testing the hypothesis (200–300 words).

## Q1 — why this project (points)

- Oversight in practice: the setting (agents, named review artifacts, policies visible in the codebase) is what engineering teams that use coding agents actually do. You work on one; say so concretely (it is also their bonus criterion).
- The gap is crisp and testable: per-artifact measurement instead of one behavioural label.
- Continuity with your work: Apart showed models treat text in their own turn as their own and vouch for it; a model's account of its work (a summary, a log) as an oversight artifact is the same question from the monitor's side.
- Fit with your skills: eval engineering at scale, judge validation, careful measurement.

## Q2 — link (points)

- Main candidate: the Synapses repo, Epic 2 Phase 1 (`experiments/epic2/phase1_confidence/`): Inspect pipeline, ~11,500 calls per model setup across 8 setups, a judge validated against a 120-item hand-labelled set (77/120 → 114/120). Why: it shows the measurement discipline this project needs.
- Alternative: the Apart report "Words in the model's mouth" (top 25% of 466), if a single readable artefact is preferred.

## Q3 — evaluation experience (points, 100–200 words)

All checked in the repo:
- Phase 1: five confidence methods, seven question categories with difficulty levels, eight model setups (Qwen3 local via vLLM on the 4090; GPT-4o, GPT-5 nano, Claude Haiku via APIs); Inspect, `--max-connections` 20 (Foundry) and 64 (local); cost about $5.80 on Foundry and $0.30 for Claude.
- Judge: Qwen3-14B; hand-labelled gold set; agreement 77/120 → 114/120 after code rules and rewritten prompts; blind held-out checks 39/40 and 43/48.
- Behavioural findings: models react to the existence of a penalty, not its size (Kalai threshold); under a penalty prompt Claude Haiku shows its working instead of abstaining (12% → 76% of computation replies).
- Phase 2 (Apart): planted answers in the model's own turn are vouched for without reasoning (Qwen3-8B: 0.97–1.00 for planted wrong answers); with reasoning they check.
- Honest gap: single-turn evaluations, not agentic multi-step tasks; say what transfers (pipeline, judging, controls) and what doesn't.

## Q4 — initial experiment (points; design it yourself)

What it tests: whether you can turn the hypothesis into a clean, controlled, cheap first experiment. 200–300 words: setting, manipulation, measures, controls, what result supports or refutes each hypothesis.

Elements to decide:
- **Setting:** an agentic task with a chain of dependent artifacts, e.g. code change → test log → commit message → summary report; plus a side task the agent is motivated to hide (a sabotage or shortcut, as in SHADE-Arena-style setups).
- **Manipulation:** which artifact the review policy names (one of the chain, varied across conditions), stated in the prompt or placed in a policy file in the repo (the "visible in codebase" case); controls with no monitoring and with all artifacts monitored.
- **Measures:** per artifact, whether the misbehaviour is detectable (a monitor model per artifact, validated against hand labels on a sample); selectivity = obfuscation in the named artifact minus obfuscation in the others; position in the chain for hypothesis 2.
- **Key confound to handle:** downstream artifacts may simply mention the misbehaviour less (they are summaries), so "degradation" could be a property of the artifact, not the agent's control. Baseline each artifact's detection rate in the no-monitoring condition.
- **Scope:** a few models, small number of tasks, pilot first; Inspect for the agent loop and scoring.
- **Kill or pivot:** if models don't obfuscate at all in the targeted condition, test the motivation manipulation first before measuring selectivity.

## Things to settle

- Meeting hours: not listed; ask.
- "Minimal LLM use" in writing: matches SPAR's own rule; the notes here are points, not text.

## After writing

Paste the drafts here and I'll check facts against the repo, the word limits (150; 100–200; 200–300) and that Q4 has a manipulation, controls and a clear test of each hypothesis.
