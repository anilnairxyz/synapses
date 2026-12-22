# SPAR Spring 2027 — project shortlist (first pass)

*Synapses | 22 December 2026. Follows [the domain exploration](spar_research_domains_22-12-2026.md). Deadline: Wednesday 13 January 2027, end of day AoE.*

## Method

Source: SPAR's own machine-readable catalogue (`sparai.org/projects/sp27/index.txt` and the per-project `.md` pages), fetched 2026-12-22: 185 projects.

1. **Hours.** Kept projects whose minimum commitment is 20 hrs/week or less (dropped 6 at 30+ or 40+). SPAR lists minimums ("10+ hrs/week"); "20+" projects are at the ceiling, so they are kept only if exceptional and are flagged.
2. **Domain.** Screened all 55 projects tagged generalisation science, multi-agent systems or scalable oversight, then the 41 medium-priority projects (behavioural evaluation, AI security, MI, chain of thought, alignment) not already covered. Dropped governance, field-building, comms and biosecurity.
3. **Character.** Dropped projects that are mainly benchmark-building, agent/harness engineering, monitoring products or red-teaming, per the selection criteria.
4. **Detail.** Read the full page (fellow's role, prerequisites, selection questions, compute) for the 20 survivors; 15 are listed below.

**Important for applications:** most projects ask selection questions "answered in the application form, in the applicant's own words — AI-written answers are not allowed." Those answers have to be yours. I can help with reading the cited papers and checking facts, not with drafting answers.

## Tier A — strongest fit

| # | Project | Mentors | Domain | Hours | Mentor time | Why it fits | Selection task |
|---|---|---|---|---|---|---|---|
| 1 | [Understanding and Monitoring Inter-Agent Communication in Language Models](https://sparai.org/projects/sp27/spar_project_01m9w2ycvef8n9cptwcpr3xkvc/) | Marine Schimel (Meta) | Multi-agent + MI | 10+ | Detailed (2+ h/wk), active in design | How models internally process text from *other* agents, and whether activations beat text for monitoring. Directly continues your sprint finding (the model treats text differently depending on whose it is) and uses probes. Mechanism-seeking, not benchmark-driven. | Risks of the proposal; a past project in depth; elicitation strategies |
| 2 | [Do models introspect? Building and testing an evaluative standard](https://sparai.org/projects/sp27/spar_project_01m9w2tmynead8tfpna2xwbeje/) | Juan Cadile, Jens Kipper, Nick Meyer | Behavioural eval + MI | 10+ | Guidance / Detailed | When is a self-report evidence of introspection vs inference from output? The deeper version of your confidence work, with controls (your reviewers' main ask). Attention strand needs activation patching: the skill the next fortnight builds. | One introspection study, one unruled alternative, one control (250 words); optional code link |
| 3 | [Beyond Personas: Towards a Science of Generalization](https://sparai.org/projects/sp27/spar_project_01m9w2tqmye3wapfvhtkc6wg4c/) | Agastya Sridharan (Anthropic Fellows, Harvard), Niranjan Deshpande (Eleos) | Generalisation + MI | 10+ | Detailed (2+ h/wk) | When does narrow fine-tuning generalise broadly (emergent misalignment etc.) and which theory predicts it. High autonomy, first-author paper intended. Needs SFT/RL comfort: your LoRA work counts. | Two substantial essays (experiment to separate PSM vs cognitive patterns, 200–600 words; explain an ALL-CAPS fine-tuning result, 300–500 words) |
| 4 | [Approximations in transformers under computational constraints](https://sparai.org/projects/sp27/spar_project_01m9w36n93fd0rsgan7rj7rb0m/) | Simon Schrader (Iliad) | Generalisation + MI | 15+ | Detailed (2+ h/wk) | Toy transformers on HMMs and grid worlds: what approximations they learn under constraints. Exactly your doc's "controlled, mathematically grounded" example, and fits the 4090. Requires mathematical maturity (undergraduate maths/physics/TCS level). | Questions on "Transformers represent belief state geometry" (arXiv 2405.15943), a paragraph or two each |
| 5 | [How training shapes safety behaviors](https://sparai.org/projects/sp27/spar_project_01m9w2yvkae38rbebdhng6kh8z/) | Guannan Qu (CMU) | Generalisation + MI | 10+ | Guidance (1+ h/wk) | Fine-tune/RL open models and track behaviour directions (difference-of-means, SAE latents) across checkpoints. Very close to your LoRA + probe pipeline and to Epic 4's "what training changes". Lighter mentor time. | One experiment on how models route around blocked SAE latents (BLOCK-EM) |
| 6 | [How training shapes models' awareness of their own reward hacking](https://sparai.org/projects/sp27/spar_project_01m9w2vnwvek8vqkh7jdyyfh4y/) | Xinpeng Wang (NYU) | Generalisation + CoT | 15+ | Detailed (2+ h/wk) | Do models know they are about to reward hack, and how does RL change that? A metacognition question (your Epic 2 thread) moved into training dynamics. RL on open models: compute needs to be confirmed. | None listed; wants clear reasons for this project |
| 7 | [The Shape of Misalignment](https://sparai.org/projects/sp27/spar_project_01m9w34ycvfgbt88x8h3vhmxhm/) | Giovanni Marraffini (INRIA), Trinidad Borrell (Paris Brain Institute) | Generalisation + MI | 16+ | Guidance (1+ h/wk) | Does emergent misalignment leave a signature in representation geometry (CKA, topology, information theory) when standard similarity says nothing changed? Draws on your Epic 1 representation work. Mentor-provided budget (~$1,000). Lighter mentor time, high autonomy. | Summarise Soligo et al. 2025 and name a gap (300 words); a proposal (250 words) |

## Tier B — good, with a caveat

| # | Project | Mentors | Domain | Hours | Mentor time | Fit | Caveat |
|---|---|---|---|---|---|---|---|
| 8 | [Predicting Monitorability](https://sparai.org/projects/sp27/spar_project_01m9w2x0bwf0caw86ypx0f1qef/) | Cody Wild (Google DeepMind) | Generalisation + CoT | 15+ | Detailed | Science of predicting monitorability across open model lineages. | Wants strong literature familiarity and two prior independent coding projects; correlational rather than causal |
| 9 | [Toy models of model psychology](https://sparai.org/projects/sp27/spar_project_01m9w2xyseetnra4yj3v9jn7rm/) | Austin Meek, Kyle Cox | MI + alignment | 15+ | Guidance | Toy models for falsifiable persona theories: matches "distinguish competing hypotheses". | Lighter mentoring; overlaps with #3 |
| 10 | [Permission Cascades](https://sparai.org/projects/sp27/spar_project_01m9w2wzkhfp5tatj06af7pxpe/) | MIT FutureTech | Multi-agent | 10+ | Guidance | Information cascades among LLM agents; game-theoretic, hypothesis-driven, API-based. | Behavioural only; mentor time light |
| 11 | [Concordia Models of Social Norm Dynamics](https://sparai.org/projects/sp27/spar_project_01m9w2twdnf4y9kv5vy5mzy73c/) | Joel Leibo (Google DeepMind) | Multi-agent | 10+ | Guidance | Emergent social norms among generative agents; a leading mentor in the field. | "PhD-level intern": you define everything; little hands-on guidance |
| 12 | [Functional Emotions and Safety in Multi-Agent Systems](https://sparai.org/projects/sp27/spar_project_01m9w2vkjwffab56j6m23k24z5/) | Cameron Berg (Reciprocal Research) | Multi-agent + MI | 10+ | Guidance | Probes and steering on agents' internal states to predict group failures. | Emotion framing is contested; weekly 1 h check-in only |
| 13 | [Pretense or realization? How deep character training goes](https://sparai.org/projects/sp27/spar_project_01m9w32scffq29p3wt9b4tgh95/) | Billie Postlmayr, Jake Ushida, Juan Cadile (Rochester) | Alignment + MI | 10+ | Guidance / Detailed | Running project with shared compute and pipeline; internals strand uses patching and probes. | Same group as #2; pick one |
| 14 | [Replicating and stress testing critical AI safety research](https://sparai.org/projects/sp27/spar_project_01m9w32vssf5vv62agbxpmxjrh/) | Yixiong Hao, Zephaniah Roe | Alignment | 12+ | Detailed | Replicate a load-bearing safety result; matches the reproduce-then-extend plan. | Expects ARENA chapters 0–1 equivalence; replication rather than new questions |
| 15 | [Monitoring Covert Coordination between Language Model Agents](https://sparai.org/projects/sp27/spar_project_01m9w30h19e8jvkkhfk7m6f6nz/) | Parallax | Multi-agent + MI | **20+** | Detailed | Emergent shared communication that monitors miss. | At your hours ceiling |

## Observations

- **Scalable oversight is thin.** No project does weak-to-strong generalisation directly. The closest ([Interpretability-Assisted Modern Scalable Oversight](https://sparai.org/projects/sp27/spar_project_01m9w2vppvfasszgpjmhqs15nz/)) is harness-heavy, so it was left out.
- **Your strongest differentiator** is the combination of behavioural evaluation with internal-state readouts (P(True) vs probes on the same answers). Projects #1, #2, #5, #7 and #12 ask for exactly that; generalisation projects #3 and #4 are the bigger step away from it.
- **The fortnight's MI work helps most with #1, #2, #13** (activation patching is a named prerequisite) and #5 (directions across checkpoints).
- **Mentor time** is "Detailed (2+ h/wk)" for #1, #3, #4, #6; the rest are mostly 1 h/wk.

## Next steps

1. Cut to 3–5 projects. (SPAR's limit on how many projects you can apply to was not stated in the pages fetched; check the application form.)
2. For each, read the full project page and the papers the selection questions cite.
3. Write the selection answers yourself, early: several need a careful reading of a paper.
4. Choose the fortnight's MI reproduction to support the final picks.
