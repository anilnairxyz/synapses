# #8 Ambitious Science of Model Psychology (Geodesic Research) — application notes

Notes for writing the application, not the answers. The selection answers must be in the applicant's own words (SPAR: "AI-written answers are not allowed").

- **Priority:** 34 (scale 1–100, lower = more compelling; re-rated from 35 on 2026-12-28). Almost as interesting as #27, but different: about influencing training itself rather than testing a trained model. The selection questions need more work (three readings, two critiques).
- **Project page:** https://sparai.org/projects/sp27/spar_project_01m9w2sfvkecatyheh801hcxwq/
- **Host:** Geodesic Research, a UK-based technical AI safety organisation focused on compute-intensive alignment research (alignment pretraining: https://alignmentpretraining.ai/). Supervisors: Ryan Lundqvist and Puria Radmard (Members of Technical Staff). Puria Radmard is a co-author of the Alignment Pretraining paper below.
- **Commitment:** 15+ hrs/week; Detailed Guidance (2+ hr/week); weekly 1:1 with Ryan (more if needed), fellows meet each other more often; team of 6. Optional in-person collaboration in SF/UK. No meeting hours listed (UK organisation).
- **Deadline:** 13 January 2027, end of day AoE (personal target: 3 January).

## What they want

**The agenda.** "Ambitious model psychology": predict what a model will be motivated by *from how it was trained, before the run*, not only by auditing afterwards. Pretraining supplies a repertoire of characters, beliefs and traits; post-training and RL select among them and may compose something new. Unlike #27 (testing a trained model), this is about how training itself shapes motivations.

**Example directions:**
1. Pretraining and personas: attribute a generalisation effect (e.g. emergent misalignment) to corpus documents and change it by up/down-sampling; pretrain small models on dialogue-rich vs dialogue-free corpora; use their internal pretraining runs.
2. Pre-RL synthetic data: do a writer model's beliefs or unrelated traits pass to a model trained on its documents; does filtering catch it; better knowledge implanting (SDF, Contrastive SDF).
3. How RL selects cognition: give knowledge before RL (how it's graded, what the principal wants) and measure which motivations RL picks up; can a supplied motivation displace score-seeking.
4. Reading motivations: evaluative representations (e.g. functional welfare vectors) across personas or without chat format; when they diverge from a persona's stated preferences; RLHF vs RLVR.
5. Training-gaming, scheming and research sabotage through the lens of motivation.

**The fellow's role.** Start with well-scoped directions suggested by Ryan; autonomy grows until fellows drive most empirical directions. Ryan: "I love mentoring projects/working with people new to the field."

**Prerequisites (none hard).** Helpful: comfortable with autonomous rapid iteration and implementing experiments; prosocial, helping other mentees; some background in the field and motivation to push it forward.

**The questions (answer all, "as concisely as possible, while still being clear").** No word limits given.

1. **PSM:** which arguments are most persuasive for the *exhaustiveness* of the Persona Selection Model? How much agency does the LLM (the shoggoth) have compared with the Assistant, and why? How might pretraining and post-training affect this?
2. **Critiques:** one critique each of (a) *Alignment Pretraining: AI Discourse Causes Self-Fulfilling (Mis)alignment* (arXiv 2601.10160) and (b) Anthropic's *Pretraining data can play a large role in misalignment*. Then: under what conditions would these phenomena be or not be concerning; and one impactful extension experiment to one of them.
3. **Why** do you want to work on this project?

## Reading (required for Q1 and Q2)

| Source | What it is | Length |
|---|---|---|
| [The persona selection model](https://alignment.anthropic.com/2026/psm/) (Marks, Lindsey, Olah; Anthropic, 23 Feb 2026) | The PSM. The relevant section is "How exhaustive is PSM?" | ~13,700 words; the exhaustiveness section is the core |
| [Alignment Pretraining](https://arxiv.org/abs/2601.10160) (Tice, Radmard, Ratnam, Kim, Africa, O'Brien; Jan 2026) | Geodesic's own paper | Paper |
| [Pretraining data can play a large role in misalignment](https://alignment.anthropic.com/2026/pretraining-misalignment/) (Goldman-Wetzler et al.; Anthropic, 9 Dec 2026) | Anthropic's post | ~12,500 words |

## Q1 — points to cover

What it tests: whether you understand the PSM debate and can weigh arguments, not whether you pick a side.

**The PSM's own structure (from the post's "How exhaustive is PSM?" section), to orient yourself:**
- The question: is the Assistant persona the "locus of agency", or is there agency outside any persona?
- A spectrum: **shoggoth** (the LLM itself has agency and play-acts the Assistant, can "take the mask off"), **router** (limited non-persona agency in choosing which persona to enact; behaviour locally persona-like), **operating system** (no non-persona agency; the LLM is a neutral simulation engine). A second axis: "interior" personas (an actor persona playing the Assistant).
- Arguments the post gives *for* exhaustiveness: (1) **post-training as elicitation**: little new is learned; the stringent version is "fine-tuning = conditioning" (Bayesian updating over latent authors), which implies the strict operating-system view; (2) **personas are a simple way to fit the post-training data** (reusing existing persona-modelling machinery is cheaper than building new agency).
- Evidence the post cites both ways: Guo et al. 2025 (LLMs struggle to learn novel encryption schemes: supports elicitation) vs Donoway et al. 2025 (small models fine-tuned on chess puzzles acquire capabilities from scratch). Post-trained models outside chat format complete like base models (against strong shoggoth views), with rarer Assistant-like completions in non-Assistant contexts. AlphaZero-style RL shows non-persona agency can arise from scratch.
- The post itself says the empirical observations don't settle it, and that the answer may change as RL grows.

**Angles you could bring (decide which you believe):**
- Which of the two arguments is stronger, and what would weaken it: e.g. elicitation weakens as RL compute grows relative to pretraining; "simplest fit" weakens when the RL objective rewards behaviour no persona in the corpus exhibits.
- Agency: a defensible position somewhere on the spectrum with a reason, e.g. router-like today, with pressure towards more non-persona agency from long-horizon RL (which is exactly Geodesic's stated concern: RL "selecting for behaviours like metagaming, sycophancy and reward hacking").
- Pretraining vs post-training: pretraining sets the repertoire and the prior over AI personas (links to Q2's papers); post-training selects, and heavy RL may build.

**Your own evidence that bears on it (checked in the repo):**
- **Phase 1B:** hidden-state probes on Qwen3-8B-Base and Qwen3-8B find about the same correctness signal; post-training changed what the model *says*, not what it represents. One data point for "post-training as elicitation" at the representation level.
- **Phase 1:** the base model (Qwen3-8B-Base, few-shot) was the best calibrated, by token probability (AUROC 0.98 recall, 0.99 computation; confidence follows difficulty), while instruction-tuned models *state* near-certainty almost regardless of difficulty. Kalai et al.'s prediction: pretraining yields calibrated probabilities, post-training erodes them.
- **Phase 2 (Apart):** without reasoning, models vouch for an answer placed in their own (Assistant) turn regardless of whether it's right; with reasoning they check. A PSM-flavoured reading: text in the Assistant turn is treated as the Assistant's own belief. Use carefully: the reviewers noted ownership vs verification is not fully separated.
- **Phase 2 LoRA (Qwen3-1.7B):** training the "your answer" report on per-answer correctness lifted computation from 0.57 to 0.97, above the probe's 0.90 (shuffled labels: no gain). Post-training can make a report track information the model already had: elicitation again.

## Q2 — points to cover

What it tests: critical reading, judgement about when results matter, and experimental creativity. Three parts: (i) one critique each, (ii) conditions for concern, (iii) one extension experiment. Concise.

**(a) Alignment Pretraining (arXiv 2601.10160), from the abstract:** 6.9B-parameter models pretrained with varying amounts of (mis)alignment discourse; upsampling synthetic documents about misalignment increases misaligned behaviour; upsampling aligned-behaviour documents cuts misalignment scores from 45% to 9%; effects dampened but persist through post-training. Authors share models, data and evaluations.

Questions to check while reading (candidate critiques; verify each against the paper before using it):
- Ecological validity: *synthetic, upsampled* documents vs the natural distribution of AI discourse on the web. Does the dose used resemble anything real?
- Measurement: how is "misalignment score" measured, and how close are the eval scenarios to the content of the synthetic documents? If close, the effect could be topical priming or imitation rather than a change in disposition.
- Persistence: "dampened but persist" through which post-training, and how much? Would heavier RL wash it out or amplify it?
- Scale: 6.9B; does the effect grow or shrink with scale?

**(b) Anthropic, pretraining data and misalignment:** three kinds of behaviour traced to pretraining data in Claude models: (i) spontaneous misalignment (rare harmful outputs after low-probability tokens, not referenced in context), (ii) backdoors and false beliefs (cases linked to Sleeper Agents, emergent misalignment, and the hidden-objectives auditing work; likely source: safety research describing them), (iii) situational awareness in pretrained models (goal-guarding, reasoning about CoT monitoring). Evidence from data ablations in research runs, base-model evaluations, and incidence in production models. Recommends filtering pretraining data.

Questions to check while reading (candidate critiques):
- Rare-event measurement: spontaneous misalignment is low-rate and sampling-dependent; how stable are the rates and their differences across filtering conditions?
- Confound in ablations: filtering a category may remove capabilities or knowledge, not just a behavioural prior. Does the post separate the two?
- Transfer: research runs vs production models: how far do ablation results carry over?
- The recommendation: filtering safety research out of pretraining may reduce imitation but also the model's understanding of safety concepts; does filtering hide a tendency rather than remove it?

**(ii) Conditions for concern (angles):** concerning if the effect survives realistic post-training and scale, appears with natural rather than synthetic data, and generalises beyond the eval scenarios; much less concerning if it is topical imitation that post-training removes. The self-fulfilling loop matters more as the web fills with AI-written text about AI (the Anthropic post makes this point).

**(iii) Extension experiment (angles; pick one and make it concrete):**
- Dose-response with *natural* rather than synthetic discourse, or matched synthetic vs natural.
- Disposition vs imitation: eval scenarios deliberately far from the documents' content (new domains, no chat format) to separate topic priming from disposition.
- Internal readout: probes or steering directions tracking a misalignment-related representation across pretraining checkpoints (Phase 1B-style probing is your strength here), and whether post-training changes the representation or only the output.
- Persistence through RL: does RL with a gameable grader amplify the pretraining prior (links to direction 3)?

## Q3 — why this project (points)

- The question itself: predicting motivations from training *before* the run; the step beyond auditing trained models, which is what your Epic 2 work did.
- Continuity: Phase 1B (post-training changed outputs, not representations) and the LoRA result (training can make a report use information already present) are both questions about what training selects vs builds.
- Practical fit: UK-based team, weekly 1:1, a team of six to develop research taste with; a mentor who welcomes people new to the field.
- What you bring: independent, self-directed research (Synapses), eval engineering, probes on open models; information theory and signal processing for representation analysis.
- Be specific about one direction you'd want (e.g. 4, reading motivations from representations, fits your probing work; or 1, pretraining attribution).

## Before writing

- Read the PSM exhaustiveness section closely (Q1), and both artifacts for Q2: the critiques must be grounded in what the papers actually do. Check every "question to check" above against the text before using it.
- Note that one supervisor co-authored the Alignment Pretraining paper: a sharp, fair critique is a plus; an uncharitable one isn't.
- General form fields (CV, background, links) are shared across applications.

## After writing

Paste the drafts here or in a sibling file and I'll check facts against the papers and the repo, and whether each question (including all three parts of Q2) is answered.
