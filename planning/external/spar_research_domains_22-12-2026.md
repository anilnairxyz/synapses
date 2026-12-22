# SPAR Spring 2027 — Research Domain Exploration

*Synapses | December 2026*

## 1. Objective

Identify promising research projects from the approximately 185 SPAR opportunities without anchoring the selection to previous Synapses work on representation learning, mechanistic interpretability or model epistemics.

[SPAR Spring 2027 project catalogue](https://sparai.org/projects/sp27/)

Initial constraints:

- **Time:** 10–20 hours per week.
- **Mentorship:** Meaningful intellectual engagement and hands-on research guidance.
- **Research:** Technical, empirical, hypothesis-driven work rather than governance, field-building, software engineering or routine benchmarking.
- **Compute:** A single RTX 4090, smaller open-weight models and frontier model APIs where appropriate.
- **Ambition:** Progress towards consequential, unresolved frontier research questions.

## 2. Research domains

The following is our working taxonomy, not an official or mutually exclusive SPAR classification.

| Domain | Fundamental research question | Priority | Assessment |
|---|---|---|---|
| AI welfare | Could AI systems have subjective experiences or morally relevant preferences? | Low | Fascinating but speculative; no validated ground truth for subjective experience, and extrapolation from small models is difficult. |
| Multi-agent systems | What emergent behaviours arise when intelligent agents interact? | High | Cooperation, competition, emergent communication, game theory and strategic interactions are accessible and potentially increasingly important. Avoid routine agent orchestration. |
| Automated safety research | Can AI automate or accelerate safety research? | Low | Risks becoming agent development, software engineering and prompt engineering rather than fundamental research. |
| AI security | Why do learned systems develop vulnerabilities, and how can they be made robust? | Medium | Retain adversarial robustness, backdoors and the geometry of vulnerabilities. Deprioritise exploit discovery and routine red-teaming. |
| AI control | How can potentially untrustworthy AI systems be deployed safely? | Low | Mostly system-level protocols and monitoring, somewhat orthogonal to our interests. Retain sandbagging and strategic capability concealment as cross-domain topics. |
| Scalable oversight | How can weaker supervisors reliably oversee stronger AI systems? | High | Weak-to-strong generalisation, process supervision and reward model generalisation raise fundamental questions about learning and supervision. Potentially important as models exceed human capabilities. |
| Behavioural evaluation | What cognitive properties and decision-making processes can be inferred from model behaviour? | Medium | Builds on the Apart Sprint, but future work must address deeper frontier questions and ideally incorporate causal tests. |
| Safety evaluations (Evals) | How can dangerous capabilities and behavioural propensities be reliably measured? | Low | Often application-oriented benchmark development. Retain fundamental questions about evaluation validity, awareness and strategic concealment. |
| Generalisation science | How and why do neural networks generalise beyond training data? | High | Strong scientific interest and compute fit. Inductive biases, compositional generalisation, grokking, in-context learning, emergence and training dynamics. |
| Misalignment science | How and why do learned objectives and behaviours diverge from intended ones? | Medium | Potentially interesting, but project-dependent. Retain goal misgeneralisation, emergent misalignment, learned objectives and strategic deception. Avoid overinterpreting behavioural evidence as proof of internal objectives. |
| Alignment | How can intended behaviour be learned and retained under distribution shift? | Medium | Focus on learning objectives, preference optimisation and the mechanisms of post-training. Avoid routine alignment-metric optimisation and training-recipe comparisons. |
| Mechanistic interpretability (MI) | What internal computational mechanisms explain neural network behaviour? | Medium | Scientifically interesting, but not necessarily the best fit as a standalone research objective. Particularly valuable as a methodology for investigating other domains. Avoid feature discovery without explanatory or predictive depth. |

## 3. Leading research directions

### Generalisation science

- Inductive biases arising from architecture, optimisation and training data.
- Emergence of algorithmic rather than memorisation-based solutions.
- Compositional and out-of-distribution generalisation.
- Training dynamics, grokking and in-context learning.
- Example: train small transformers on tasks admitting both memorisation and algorithmic solutions, and investigate what determines the solution learned.

### Multi-agent systems

- Emergent cooperation, competition and communication.
- Game-theoretic dynamics, information asymmetry and strategic behaviour.
- Collusion, deception and collective intelligence.
- Example: investigate whether agents in repeated economic games develop tacit coordination without explicit instructions to do so.

### Scalable oversight

- Weak-to-strong generalisation and knowledge elicitation.
- Process supervision and reward model generalisation.
- Emergence of capabilities beyond those of the supervising model.
- Example: train a stronger student on imperfect labels from a weaker teacher and investigate when and why the student surpasses the teacher.

## 4. Cross-cutting scientific interests

- How intelligence emerges, generalises, interacts and develops through learning.
- How optimisation determines the representations, algorithms and objectives acquired by neural networks.
- How models behave under distribution shifts, strategic incentives and imperfect supervision.
- Mechanistic interpretability, representation analysis and causal interventions as investigative tools rather than necessarily ends in themselves.
- Mathematically grounded, controlled experiments that distinguish competing hypotheses.

## 5. Lessons from previous research

The Apart Sprint project, *Words in the Model's Mouth*, combined behavioural evaluation with latent-state probing to investigate metacognition and the discrepancy between intrinsic and verbalised confidence.

Behavioural evaluation remains a viable direction, but another confidence audit or benchmark alone would not represent sufficient progression. Future investigations should address deeper frontier problems, such as situational awareness, reasoning faithfulness or strategic deception, with stronger explanatory and causal evidence where feasible.

Previous work on VAEs and self-supervised learning also provides useful methodological foundations, but should not dictate the next research question. MI is a tool we can bring to other domains, not an obligatory destination.

## 6. Project selection criteria

| Criterion | What to look for |
|---|---|
| Scientific depth | A clear unresolved question, competing hypotheses and informative experiments rather than implementation alone. |
| Frontier relevance | A consequential problem for understanding or supervising increasingly capable AI systems. |
| Feasibility | Scope compatible with 10–20 hours/week and available compute or mentor-provided resources. |
| Mentorship | Meaningful involvement in hypothesis formation, experimental design, interpretation and research feedback. |

## 7. Next steps

1. Screen the SPAR catalogue, prioritising generalisation science, multi-agent systems and scalable oversight.
2. Review promising projects in medium-priority domains, including interdisciplinary projects.
3. Deprioritise engineering-heavy, benchmark-only, governance and field-building projects.
4. Examine shortlisted projects for scientific depth, mentor involvement, compute requirements and time commitment.
5. Select the strongest opportunities and prepare applications.

**Decision principle:** Domain priorities are provisional, not hard exclusion rules. An exceptional medium- or low-priority project can outrank a mediocre high-priority project. The research question and methodology matter more than the domain label.

## Status

Domain-level exploration is complete. Project-level screening has not yet been performed. The priorities above are qualitative judgements from our discussion, not a quantitative ranking or verification of individual project availability, mentorship or compute requirements.
