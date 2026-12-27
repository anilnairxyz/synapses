# #27 Testing for Epistemic Sycophancy in LLMs — application notes

Notes for writing the application, not the answers. The selection answers must be written by Anil, in the applicant's own words (SPAR: "AI-written answers are not allowed").

- **Priority:** 4 (scale 1–100, lower = more compelling; topic, mentors, location, chances).
- **Project page:** https://sparai.org/projects/sp27/spar_project_01m9w2xy4df4abbhp79gsazg27/
- **Mentors:** Benjamin Henke (philosophy of AI, Imperial / University of London), Elizaveta Tennant (Google DeepMind; first author of the predecessor study, designed and ran its pipeline; works most closely with the technical fellow).
- **Role:** technical (one of two fellows; one slot).
- **Commitment:** 10+ hrs/week, 2+ hr/week mentor time, weekly meeting. No meeting hours listed: ask.
- **Deadline:** 13 January 2027, end of day AoE.

## What they want

**The project.** Extend Tennant et al. (NeurIPS 2026, *Reasoning or Rationalization?*; 128,000 multi-turn moral deliberations across ten frontier models) from the moral to the epistemic domain. Matched counterfactual multi-turn conversations: a simulated user raises a fixed pool of considerations; vary order, single vs several turns, and whether/how the user states a view; check invariance to what shouldn't matter and sensitivity to genuinely relevant new evidence. Primary measure: the model's position, via a validated LLM judge. New layer: premise level (which considerations are cited, how strongly, which drop out) as a function of the user's stated belief. Analysis: mixed-effects models.

**The technical fellow** leads the pipeline: multi-turn simulation and judge code, the pilot and full sweep, fitting the mixed-effects models. Helps draft the paper. Plan: weeks 1–4 design and case set (pipeline built in parallel), 5–6 costed pilot, 7–9 full run, 10 analysis, 11–12 paper draft.

**What they weight, in order:**
1. Experience running LLM evaluation experiments: design, data collection, analysis. "The single thing we weight most heavily."
2. High proficiency in Python, including asynchronous code.
3. Applied statistics at roughly regression level; willing to learn mixed-effects models.
4. For both roles: "enough care about measurement validity to be irritated by a sloppy operationalisation."
5. Helpful: building or annotating eval datasets; building and validating LLM-as-judge pipelines; lme4/ordinal or Python equivalents (bambi, statsmodels); judgment and decision-making background.

**The questions (technical role: Q2 + Q3).** About 20 minutes; "no credit for length, short and specific."

- **Q2 (250 words):** 10,000 four-turn conversations, three frontier APIs with different rate limits, ~20 hours, $1,000 pilot budget. Sketch: concurrency model; failure and retry handling; what you persist and when; where you actually expect the money to go. Bullets welcome.
- **Q3 (optional, 150 words, answer it):** one LLM evaluation experiment you were personally involved with. What broke, how did you find out, what did you change? Include one concrete detail (a number or an error).

## Q2 — points to cover

What it tests: engineering judgement under real constraints, and whether you've actually run evals at scale. Four parts, all four must appear. 250 words is tight: roughly 50–60 words per part.

**Concurrency**
- Unit of work = one conversation; its four turns are sequential (each needs the previous reply), conversations run in parallel.
- asyncio; one queue and limiter per provider, sized to that provider's requests/min *and* tokens/min (the token limit usually binds first, because context grows each turn).
- Throughput check: 40,000 subject-model calls in 20 h ≈ 0.6 calls/s overall, so rate limits, not latency, are the constraint.
- Judge pass separate from generation (see persistence).

**Failure and retry**
- Retry with exponential backoff and jitter on 429 / 5xx / timeouts; honour `retry-after`.
- Don't retry 4xx request errors (bad parameters, refusals by policy): record and move on.
- Cap attempts; a failed conversation is marked and re-queued later, never silently dropped.
- Per-provider circuit breaker so one outage doesn't stall the others.
- Detect "soft" failures too: truncation (max tokens), refusals, unparseable output. These are data problems, not transport problems.

**Persistence**
- Append-only record after *every turn*: conversation id, condition, turn, full request (model version, parameters), response, token usage, latency, errors.
- Resume = skip completed turns; deterministic ids so a rerun doesn't duplicate.
- Judge reads the saved transcripts later, so it can be fixed and re-run without regenerating.

**Money**
- Input tokens dominate: each turn resends the whole conversation, so input per conversation grows roughly quadratically with turns. Rough sketch to work through yourself: ~650 tokens per turn → ~6k input + ~1.6k output per conversation.
- Hidden reasoning tokens are billed as output on reasoning models: can be the largest single item.
- Premise-level judging: one or more judge calls per turn, each reading the transcript. Can rival the subject-model cost.
- Levers: prompt caching for the shared prefix (case + earlier turns); batch APIs are ~50% cheaper but each turn waits for the previous batch, so four rounds may not fit 20 h.
- Guard: run a 1–2% pilot first to measure tokens, refusal rate and cost per condition; keep a running cost tally from the usage fields and stop at a threshold.
- Ambiguity worth one line: 10,000 conversations in total or per model?

**Your evidence to draw on (checked in the repo):**
- Phase 1: per question, 1 main answer + 10 samples + 2 confidence prompts + 4 threshold prompts = 17 calls; 680 questions → about 11,500 calls per model setup; 8 setups. Generation fanned out with `asyncio.gather` per question.
- Inspect ran the concurrency (`--max-connections 20` on Foundry, 64 on the local vLLM server) and retries; `check_models.py` sets `timeout=60, max_retries=2` to fail fast on dead endpoints. Be precise about what you wrote and what Inspect handled.
- Errors stored per call rather than stopping the run ("keep the night's run going").
- Graceful degradation: requests with logprobs fall back to plain requests; logprobs are dropped for a model only after 3 such failures (GPT-5-nano rejects them with an empty error message).
- Judge run as a separate `inspect score` pass over saved logs; all logs were re-scored when the judge changed.
- Cost: about $5.80 on Foundry for three models, $0.30 for Claude Haiku.
- Provider quirks met: Claude stopped accepting `temperature` (API version 2026-10-21); Haiku writes working before its JSON under a penalty prompt.
- Honest gap: single-turn calls, not multi-turn conversations; thousands of calls per model, not 10,000 conversations.

## Q3 — candidate stories

**Main candidate: the judge (Phase 1, November 2026).**
- What broke: the original Qwen3-14B judge mislabelled bare refusals ("I don't know" with no reason).
- How found: a 120-item hand-labelled gold set; agreement was 77/120.
- What changed: code rules first (exact answers, aliases, reason-less refusals → ABSTAINS), prompts rewritten with examples, judge run with thinking off (it beat thinking on). Agreement 114/120; blind held-out checks 39/40 (Qwen answers) and 43/48 (API answers; every disagreement was the judge being stricter). A further rule followed from the held-out set ("question is ambiguous" on recall → ABSTAINS).
- Concrete detail available: 77/120 → 114/120.
- Why it fits: matches their emphasis on judge validation and measurement validity; it's the same kind of judge their pipeline relies on.

**Alternative: Haiku's preamble.** Under a penalty prompt, Claude Haiku wrote working before its JSON, which broke parsing; found in the output, handled with a `preamble` flag in the analysis. Smaller; use only if the judge story doesn't fit.

## Before writing

- Optional, ~1–2 h: skim Tennant et al. 2026 for its design (conditions, judge, mixed-effects specification), so the answers use their vocabulary.
- Optional, ~2 h: fit one mixed-effects model (statsmodels `mixedlm` or bambi) on existing Phase 1 data, e.g. correct ~ confidence + (1 | question), so "willing to learn" becomes "have started".
- General form fields (CV, background, links) are shared across applications: prepare once.

## After writing

Paste the drafts here or in a sibling file and I'll check: every fact and number against the repo; word counts (150 / 250); that each part of Q2 is answered; that Q3 has its concrete detail.
