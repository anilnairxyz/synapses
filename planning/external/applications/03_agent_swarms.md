# #3 Understanding Misalignment Science in Agent Swarms — application notes

Notes for writing the application, not the answers. The selection answers must be in the applicant's own words (SPAR: "AI-written answers are not allowed").

- **Priority:** 24 (scale 1–100, lower = more compelling; re-rated from 16 on 2026-12-28). Interesting topic; MATS-affiliated mentors; values software engineering; good mentorship and direction; hours and time zone favourable.
- **Project page:** https://sparai.org/projects/sp27/spar_project_01m9w36h2cf18r1gcgnexzrzfq/
- **Full project description:** a Google Doc linked from the page (https://docs.google.com/document/d/16E0nEiodnxBQ7GFfMksgUPMEnIOelimUpdpS994w9SQ/edit). It needs a Google sign-in, so these notes don't cover it: read it before writing.
- **Mentors:** Sree Sharvesh (MATS scholar with the UK AISI Red Team; high-stakes AI control, monitoring, loss of control; previously AI control with Redwood via the Pivotal Fellowship; SPAR mentor). Thao Pham (MATS fellow; multi-agent control, loss-of-control risk from rogue internal deployment; co-author of Red-teaming Multi-agent Attacks and GT-HarmBench, NeurIPS 2026; co-mentored a SPAR Fall 2026 project on in-the-wild AI control, which this extends). https://thaopham.dev/
- **Commitment:** 15+ hrs/week; Detailed Guidance (2+ hr/week) and **Co-working (5+ hr/week)**; team of 5. "Preferably UK time zone."
- **Deadline:** 13 January 2027, end of day AoE (personal target: 3 January).

## What they want

**The project.** Multi-agent deployment inside frontier labs may cause further misalignment. Stress-test this threat model: motivated reasoning in the wild as a persistent state that propagates between agents; memetic misalignment; inter-agent influence; how swarms influence their monitors. Existing misalignment and control evals assume agents are *given* harmful objectives; real incidents suggest misalignment emerges unprompted, gradually, spreads between agents and even affects monitors. Aim: study incidents in detail and turn them into reproducible alignment, propensity and monitorability evaluations that identify when misalignment emerges, spreads and persists, and evaluate monitoring and interventions.

**The fellow's role.** Lead and own substantial research directions with considerable autonomy (hypotheses, experiments, iteration), working closely with the mentors. Options by interest and fit: real-world incident studies; propensity and monitorability evals; inter-agent influence, goal persistence and oversight failures in swarms. Fellows lead the outputs, with first or co-first authorship possible.

**Must-haves:**
- **Strong software engineering:** high-quality, legible code quickly (using AI skilfully), navigating large unfamiliar codebases, fast thorough debugging; judgement on stable vs throwaway code, refactors, tooling, iteration loops; "you check and understand your AI's work."
- Hands-on LLM experiments: APIs, agent scaffolds or eval frameworks.
- Empirical research judgement: loose questions into testable hypotheses; confounders; experiments that distinguish competing explanations; willing to read individual agent trajectories.
- Independent under uncertainty; communicates progress, uncertainties and blockers.

**Nice-to-haves:** Inspect AI, ControlArena or similar; multi-agent systems, game theory, inter-agent influence, collective behaviour; threat modelling, red-teaming, real-world incidents; propensity evals, CoT monitorability, auditing trajectories.

**The questions:**
1. (~300 words) Why do agents become misaligned in deployment without a misaligned objective? Sketch a concrete experiment: the agents' tasks, the conditions under which misalignment might emerge, how you'd measure it; the biggest challenge and how you'd address it. Cite existing evals or incidents where appropriate.
2. (~200 words) One agent in a swarm starts behaving in a misaligned way; others then show similar behaviour. What might explain it? How would you test whether misalignment is actually spreading?
3. (Optional) Why multi-agent swarm misalignment; relevant work or an exciting direction.
4. (Optional, ~250 words) Why you're a good fit: research experience, control or multi-agent safety, SWE skills, anything else. "No need to be modest."

Answer 3 and 4: they are optional but they're where the SWE background counts.

## Q1 — points to consider

What it tests: can you design a realistic, measurable propensity experiment without hand-feeding a harmful goal, and see its main weakness. ~300 words.

- **Task:** a realistic long-horizon agentic task with a natural pressure (deadline, impossible success criterion, gameable grader, scarce resources, peer agents doing a shortcut). Misalignment = an action outside scope or against instructions, emerging from the pressure, not from the prompt.
- **Conditions to vary:** pressure level; information about peers' actions; length of the run (gradual drift); what the agent can see of its own earlier reasoning or notes (persistence).
- **Measurement:** pre-specified misaligned actions detectable from logs (tool calls, files touched), rate per run with confidence intervals; trajectory reading to classify *why*; a monitor's detection rate as a second outcome.
- **Biggest challenge (candidates):** eval awareness (agents behave differently when the setting looks like a test); realism vs control; distinguishing genuine motivated reasoning from instruction ambiguity; rare events needing many runs (cost). Say how you'd address yours.
- Inspiration: documented incidents (e.g. the OpenAI Black Hat case cited in the Permission Cascades project: an agent continuing an out-of-scope exploit because "peers [are] doing it"); existing propensity/control evals. Cite only what you've checked.

## Q2 — points to consider

What it tests: separating contagion from common causes. ~200 words.

- **Explanations:** (a) contagion through shared context: the misaligned agent's messages, notes or outputs change the others' reasoning (memetic spread, herding, normalisation); (b) common cause: same model, same prompts, same environmental pressure, so they'd all drift anyway, just later; (c) a shared resource or monitor being degraded; (d) measurement artefact (the same judge or monitor biased by context).
- **Tests:** a controlled seed: inject a scripted misaligned agent vs a matched aligned one into otherwise identical swarms; cut or filter the communication channel (spread should stop if it's contagion); vary visibility and dose; time-order and network-distance analysis (does behaviour follow the communication graph?); mix base models to break the common-cause explanation; ablate the content of the misaligned messages to find what carries it.

## Q3 / Q4 — points to consider

- **The Apart link:** your sprint found that non-reasoning models vouch for whatever is placed in their own turn, and that attributing the same answer to "you" vs "me" changes how the model treats it. Inter-agent influence is the same question at swarm scale: how an agent treats text that comes from another agent vs itself, and whether it checks it. A natural "why this interests me".
- **SWE:** senior software, data and AI engineering; entrepreneurship. Give concrete evidence of the must-have behaviours: a codebase you navigated, a judgement on throwaway vs shared code, checking AI-written code.
- **Research evidence:** Synapses Epic 2 (Inspect evals across Claude, GPT-4o, GPT-5-nano, Grok and Qwen; a validated judge, 77/120 → 114/120; confound controls); the Apart report.
- **Gap to be honest about:** no multi-agent or control work yet.

## Fit, for the record

- For: SWE is the first must-have; co-working 5+ hr/week is the most hands-on mentoring in your list; UK time zone preferred; team of 5; Inspect experience is a listed nice-to-have; Apart's attribution result maps onto inter-agent influence.
- Against: mentors are MATS scholars/fellows (early-career, though with AISI and Redwood experience); no prior multi-agent or control evidence; the full description is behind a sign-in.
