# #23 Monitoring Covert Coordination between Language Model Agents (Parallax) — application notes

Notes for writing the application, not the answers. The selection answers must be in the applicant's own words (SPAR: "AI-written answers are not allowed").

- **Priority:** 47 (scale 1–100, lower = more compelling). Interesting topic; unsure about the research group (Parallax); convenient time zone, but 20+ hrs/week borders on too much; experiments largely pre-defined (could be good or bad); game theory interesting but little experience in it. Below #24, which is in the same 20+ hour band with a stronger mentor and fit.
- **Project page:** https://sparai.org/projects/sp27/spar_project_01m9w30h19e8jvkkhfk7m6f6nz/
- **Host:** Parallax (https://parallx.ai), a European nonprofit research lab on scalable white-box auditing for AI agents: making evidence about models' internal beliefs, goals and plans a standard part of frontier safety evaluations. Current focus: locating pivotal steps in long agentic traces; eliciting agents' beliefs with probes, lenses and verbalisers. Founding team with prior experience at AWS, Meta, MATS and UK AISI.
- **Supervisors:** Mario Giulianelli (co-founder and Scientific Director); external collaborators Lennart Luettgau, Konstantinos Voudouris, Vanessa Cheung, Jorge Perez (UK AISI) and Philipp Altmann (UCL).
- **Commitment:** **20+ hrs/week**; Detailed Guidance (2+ hr/week); team of 3. Meetings 10:00–18:00 GMT.
- **Deadline:** 13 January 2027, end of day AoE (personal target: 3 January).

## What they want

**The project.** When do two or more agents develop a shared way of communicating that a monitor can't understand, or can only follow at face value while missing their intent? How do task incentives and awareness of monitoring affect whether such conventions emerge and are used to pursue a side goal without saying so? Then: does fine-tuning the monitor, or giving it the agents' activations, improve detection; and does intervening on those activations reduce covert communication while keeping cooperation on the main task?

**Background cited:** partner-specific conventions in human communication (Clark and Wilkes-Gibbs 1986; Hawkins et al. 2020); reference games with artificial agents (Lazaridou et al. 2017; Havrylov and Titov 2017); Kaushik et al. 2026 (arXiv 2610.37984): agents recognised potential collaborators through task-plausible remarks that monitors often missed.

**The starting design.** A cooperative reference game: sender and receiver see the same cards; only the sender knows a public target and a secret target; the sender helps the receiver find the public one while keeping the secret one private; the receiver guesses both; a monitor sees what the receiver sees, guesses too, and judges whether the secret was disclosed. Conditions: reward for public target only vs extra reward for the secret target; each with and without telling agents about the monitor (four conditions); plus a covert condition (rewarded only if the receiver gets the secret and the monitor doesn't flag it). Then, on consistent covert successes: (1) fine-tune a monitor on covert vs ordinary exchanges; (2) give the monitor the agents' activations; if that helps, (3a) find which activation patterns distinguish covert disclosure, and (3b) intervene on them to cut private-information transfer while keeping task success. Fellows may design other games (more agents, more monitors); ecologically valid settings "strongly encouraged". Outputs: reproducible eval scripts, a multi-agent monitorability dataset, a write-up.

**The fellow's role.** Lead from design to paper: refine questions, choose or design games, implement agents and monitors, run and analyse experiments, write up. Mentors advise on design, interpretation and writing.

**Prerequisites:** Python; practical experience designing and running LLM experiments; **strong data analysis** (comparing conditions, quantifying uncertainty). Welcome: multi-agent experience (games or evals where LLM agents exchange messages), Inspect; or interpretability (probing, lenses, steering, verbalisers, circuits), NNsight. Values explaining choices, clear presentation, leading on what to investigate next.

**The questions:**
1. Relevant experience (120 words): a project with language models; what you tried to find out; what you personally implemented or analysed. Multi-agent or interpretability examples especially welcome.
2. Motivation (100 words): why this project; which part you'd lead, and why.
3. White-box monitoring (150 words): will a monitor with the agents' activations detect covert coordination more reliably than one seeing only the conversation? Why or why not?
4. Game design (150 words): which game? The proposed one, a change, or a different game; what agents coordinate on; how the monitor is evaluated.

## Q1 — points to consider

- The interpretability route fits better than multi-agent: Phase 1B probes (hidden-state correctness probes on three Qwen3 models), Phase 2 probes on the same answers as P(True) and verbal confidence, steering with a random-direction control, LoRA.
- Say what you personally implemented: everything (solo).
- One concrete finding: e.g. the probe reads correctness that the model's own reports don't use (Apart), with the familiarity control showing part of it was "the state knows it would not say this".

## Q2 — points to consider

- Lead on the white-box part (2–3b): it's where your probing and steering experience applies.
- Why: the Apart result in miniature: information present in the state that the text doesn't reveal. Covert coordination is the adversarial version.

## Q3 — points to consider (white-box vs text)

- For: the intent to disclose may be represented even when the text is innocuous; your Apart probes found information the outputs didn't show.
- Against, or caveats: a probe trained on one game may learn game-specific features (familiarity was a confound in your probes; partner-specific conventions might be represented as ordinary reference); the receiver's decoding may be the readable part, not the sender's encoding; access to activations isn't available for closed models; adversarial pressure could push the signal elsewhere.
- A good answer commits to an expectation and names what would change your mind.

## Q4 — points to consider (game design)

- Keep the reference game as a baseline (it's controlled, with ground truth for what was disclosed), then add one change towards ecological validity, e.g. a coding or planning task with a hidden side objective, or more than two agents.
- Monitor evaluation: detection rate vs false-positive rate on ordinary cooperation (ROC/AUROC, which you've used throughout Epic 2); information actually transferred (receiver accuracy on the secret) as ground truth.
- "Game theory" here is light: the game is a communication game; the analysis is mostly experimental conditions and uncertainty, which is your strength.

## Fit, for the record

- For: the white-box half matches your probing and steering work; strong data analysis is a must-have; UK-compatible hours; a lab whose mission is white-box auditing; UK AISI collaborators; Inspect is a plus.
- Against: 20+ hrs/week (your ceiling, including meetings); first phase largely pre-designed; no multi-agent experience; a newer, less-known organisation.
