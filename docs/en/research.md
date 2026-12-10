# Research questions and experimental design

[中文](../research.md) · [Research API](api-research.md) · [Research results](research-results.md) · [Carry-reset pilot](carry-study.md)

## 1. Scientific question

IntelligenceDynamics compares natural living systems with engineered adaptive systems under partial observability, environmental change, and resource constraints. Which measurable mechanisms let them retain information, allocate computation, and adapt their behavior?

The strong hypothesis is that principles sufficient for broad continual adaptation admit a relatively compact description. The weaker hypothesis is that there are recurring organizational families, even without a unique architecture: persistent state, conditional computation, circuit reuse, multiple timescales, and local plasticity.

Competing explanations include equally efficient but unrelated organizations; apparent convergence induced by shared tasks, optimizers, or metrics; and similarities so abstract, such as feedback or optimization, that they offer little predictive value. Experiments should distinguish these possibilities.

### Analytical concepts

- **State:** internal information affecting current action that cannot be recovered fully from the current observation.
- **Memory:** storage and updating that make past information available later.
- **Computation:** information processing and state transitions, measured in explicitly defined units.
- **Learning:** experience-dependent changes to behavior or update rules.
- **Control:** selection of actions, computational resources, update timing, and stopping conditions.

One dynamical system can implement state, memory, computation, learning, and control together, with `S[t+1] = F(S[t], O[t], A[t], M[t])` describing its evolution. Matched experiments determine whether conditional computation reduces recomputation and whether learning reduces future adaptation cost.

## 2. Systems, mechanism scales, and evidence

The comparators are natural living systems and engineered adaptive systems. In a natural living system, selection across generations shapes the perception, memory, and control rules available to individuals. In turn, individual actions and learning change the conditions for survival and reproduction, affecting the distribution of rules among descendants. Studying that coupling requires observations at both the individual and lineage levels.

| Mechanism scale | Independent unit and clock | Measurable question |
|---|---|---|
| Real-time control (`real_time_control`) | Individuals or agents with matched prehistory, measured in interactions or sampling ticks | With parameters fixed, how does changing live state affect the next decision and subsequent reward? |
| Individual learning (`individual_learning`) | Independent individuals or training seeds within a lifetime, measured in interactions or updates | Does allowing experience to update parameters improve performance over a specified window? |
| Intergenerational evolution (`intergenerational_evolution`) | Independent populations or lineages, measured in generations | When selection conditions change, how do inherited control rules or descendant performance change? |

Digital evolution models such as DAL can manipulate selection to test how control rules arise. Native DRQN/Foragax experiments can branch from one checkpoint to test how an engineered agent uses live state and updates parameters within a lifetime. Biological observations document organization and behavior in natural individuals, populations, and lineages. Anatomy, recorded activity, and controlled biological interventions support different inferences. Cross-system comparisons first align the scale, observable, unit, and time support, then assess whether interventions and evidence are comparable. Record imposed rules as design conditions.

## 3. Hypothesis matrix

| Hypothesis | Observable prediction and main test | Alternative or weakening condition | Mechanism scale |
|---|---|---|---|
| H1 Resource pressure promotes conditional computation | At matched capability, tighter budgets reduce active computation and increase state dependence | Architecture or regularization imposes sparsity; dense systems retain an equal or better frontier | Control, evolution |
| H2 Persistent state improves efficiency under partial observability | After controlling capacity and computation, state retention reduces replay and improves adaptation; intervene on state | Extra capacity explains the benefit; equally budgeted history windows match it | Control |
| H3 Continual adaptation promotes circuit reuse | Related contexts share functional subsets; targeted ablation changes the corresponding behavior | Reuse is imposed by search rewards or modules; non-reusing systems are equally efficient | Control, learning |
| H4 Multiple timescales have adaptive value | Activity, updating, and structural change separate measurably; timescale interventions affect recovery | Separation simply reflects fixed hyperparameters; single-timescale systems match performance | Control, learning, evolution |
| H5 Searching learning organization outperforms searching only fixed policies | With matched parameter, candidate-evaluation, and interaction budgets, learning mechanisms adapt faster to new instances | A smaller search space explains the advantage; direct policy search matches transfer | Learning, evolution |
| H6 External scaffolding can be removed progressively | Inferred state, local signals, or autonomous routing replace labels, dense rewards, or global updates while preserving capability | Hidden supervision remains; removal consistently fails across an adequate search range | Control, learning |
| H7 Error-related signals participate in resource allocation | Intervening on error, surprise, or uncertainty changes computation or updating and adaptation | Signals are incidental; equally effective systems do not require them | Control, learning |
| H8 Long-lifetime adaptation requires maintained plasticity | Late-life systems still learn standardized new perturbations; freezing updates causes reproducible adaptation changes | Static competence with bounded memory suffices; update magnitude is disconnected from learnability | Learning |
| H9 Convergence concerns dynamics and causal roles | Different implementations exhibit similar matched intervention responses rather than identical weights | Shared tasks induce representational similarity while causal responses differ | Compare within each scale |
| H10 Biological systems are one family of Pareto solutions | Some biological motifs recur artificially, while other details can be removed without harming the frontier | Relevant capability requires fine-grained biological reconstruction | Compare within each scale |
| H11 Sufficient principles may form a limited set of organizational families | Independent implementations form stable organizational clusters with corresponding causal signatures | Clusters depend on metric choice; there are no stable clusters or only one effective architecture | Compare within each scale |
| H12 Learning reduces future adaptation cost | Related recurring changes require fewer recovery interactions or operations while capability is maintained | Knowledge increases without lower recovery cost; changes themselves become easier | Learning |

Initial measurement priorities are persistent state, maintained plasticity, conditional computation, reuse, and timescales. Predictive coding, spiking networks, world models, and developmental topology are candidate implementation families for comparison.

## 4. Tasks and information boundaries

### Synthetic hidden-mapping task

The built-in observation contains only a discrete cue, and the action is binary. The current cue-to-correct-action mapping is hidden and may change at specified lifetime times. Feedback for action `t` arrives before action `t + delay + 1` and identifies the original action credit. Evaluation records include hidden state and immediate correctness; policies do not receive those fields.

Scenario banks contain stationary and switching conditions, with mirrored pairs sharing cue sequences and having opposite target mappings. Every deterministic fixed cue policy has mean accuracy 0.5 across a mirrored pair. Mirrored controls address initial-mapping preference; cross-task generalization is tested across diverse task distributions and independent external environments.

Inherited objects contain initial preferences and update-rule parameters. Value tables, outstanding credits, gate windows, and accumulators reset at each lifetime. Search uses training scenarios only. Random-control probabilities are calibrated on training data. Final evaluation scenarios are not used to select candidates or tune thresholds.

### Mechanism comparisons

Fixed, always-updating, instantaneous conditional, leaky-accumulator, persistence, buffered-persistence, and random-gating policies share the feedback interface. Persistence requires enough high-error events within a window. Buffered persistence additionally retains eligible earlier credits and commits them upon confirmation. Attribute updates to the originating feedback.

Isolated and burst corruption test individual erroneous feedback and temporally clustered errors. The rate parameter is an attempted-start probability; the realized fraction of flipped feedback is reported separately. When only isolated corruption enters training fitness, burst corruption can serve as a stress condition excluded from fitness.

## 5. Causal interventions and comparison units

### Matched branching

Generate the common history once, before a predetermined action boundary. Copy the environment, policy, random states, pending feedback, and counters, then verify copy identity. After intervention and before the next action, structural differences must be confined to declared fields.

- **Freeze updates:** retain learned values, exploration, and the action interface; change only whether later updates are allowed.
- **Reset a designated state once:** preserve parameters, optimizer, replay, randomness, and environment while changing that state.
- **Reset gate memory:** clear accumulated error, recent flags, and credits awaiting confirmation, while preserving values and feedback credits not yet delivered.

Treat gate-memory reset, recurrent-state reset, and disabling memory throughout continuation as distinct interventions. Record an intervention that changes no state as a no-op.

For late-life plasticity, compare continued and frozen learning over fixed continuation windows at predetermined ages: `P(t) = mean_reward_continued - mean_reward_frozen`. This difference measures the behavioral value of the learning path. Test learnability with comparable new perturbations, measuring learning speed and achievable performance. Record gradients, losses, and weight changes as process measurements.

### Event support and fixed-time support

An event response is the post-window mean minus the equal-width pre-window mean. If policies affect event occurrence, report event counts and timestamp overlap in each arm. Common-support analysis intersects eligible timestamps first, then applies one deterministic spacing rule to the shared set. With no selected common events, the common-support contrast is unidentified, and both arms' mean responses and their difference are missing. Report the eligible event count in each arm, the shared event count, and the selected event count separately.

Shared events may still be selected by treatment-induced behavior. Their contrast has a different estimand from a fixed-time effect. Fixed-time blocks do not condition on whether a post-intervention event occurred. State the direction of every contrast, retain both analyses, and do not replace a primary endpoint through post-outcome metric selection.

## 6. Shared measurements

| Layer | Quantities to report | Interpretation |
|---|---|---|
| Capability | Reward, success, or accuracy distributions; weakest conditions; lifetime trajectories | Preserve task-specific units |
| Adaptation | Recovery interactions, recovery-curve area, computation and updating during recovery | Specify reference level, window, and observation horizon in advance |
| Plasticity | Learning speed, achievable performance, and frozen controls for standardized perturbations at different ages | Distinguish forgetting from state construction |
| Computation | Active operations, full-activation opportunities, updates, routing, and recurrence overhead | Measure computation and energy consumption separately |
| Memory | Parameters, persistent state, replay, external history, and traffic | Separate storage capacity from access cost |
| Organization | Reuse, local and long-range relationships, routing conditionality, timescales, and perturbation responses | Compare causal roles using matched intervention responses |

Cross-system comparisons use Pareto frontiers over capability, adaptation, plasticity, computation, memory, and complexity. Search can use a prespecified scalar fitness, and evaluation reports its components separately.

## 7. Statistical analysis

1. Before final data generation, specify hypotheses, primary endpoints, effect directions, thresholds or equivalence margins, joint decisions, seed counts, observation duration, exclusions, and missing-data handling.
2. Engineering experiments use independent training or evolutionary seeds as inferential units. Biological sampling designs identify independent organisms or lineages. Timesteps, events, and branches from one run are dependent. Resampling and permutation procedures must respect this hierarchy.
3. Report every planned seed, paired contrasts, distributions, and suitable uncertainty intervals. Sign counts report contrast directions; significance tests follow the prespecified statistical model.
4. Separate exploratory and confirmatory data. Use exploratory data to select mechanisms, random-control probabilities, resource weights, and decision thresholds; use confirmation data to test prespecified hypotheses. Additional analyses specify their hypotheses and data roles.
5. No observation, unrecovered behavior, zero denominators, and an empty shared-event set have different meanings. Preserve their respective reasons and counts rather than replacing them with zero.
6. When no recovery meets the threshold, report the reference level, observation window, and available duration.
7. Record incomplete data, mismatched interventions, and information leakage separately. Retain complete data that do not support a hypothesis as scientific outcomes.

Multiple-hypothesis analyses should prespecify priorities and multiplicity handling. Environment, optimizer, architecture, budget, and reasonable metric variations test whether common tasks or measurements induce apparent convergence.

## 8. Study design

### Comparing systems

A single observation records the configuration, environment, trajectory, and phenomenon to replicate. Repeat within an implementation and environment using independent seeds and report every prespecified unit. To test robustness, vary the environment, resource budget, or implementation within a mechanism scale and report effects and failure conditions separately.

First estimate a within-system response using matched units and the same mechanism scale, clock, endpoint, and window. Compare independent study estimates across systems only when the intervention, measurement units, and support admit the same interpretation. A digital selection experiment addresses the origin of a rule. A within-agent perturbation addresses its behavioral effect. Observations in a lineage can test whether a proposed organization occurs in nature. Report which of these questions the evidence answers.

### Factorial follow-up from the common checkpoint (proposal)

In 0.1.1 the eight-seed mean reward difference was +0.021985 over the full continuation, with four positive and four negative signs. Over the first 1,024 steps it was +0.284912. Both arms continued learning. The proposed study branches each seed 25–32 four ways from its own `common-000150000`. Within each seed, preserve the checkpoint, environment, replay, optimizer, randomness, and pending action. Cross retaining or resetting the live carry once with allowing or freezing parameter updates. Frozen arms still collect replay and advance the interaction and action clocks. The first environment transition executes the action already selected at the checkpoint. The reset first affects the next policy decision.

The endpoint is mean reward per interaction over `[150000, 300000)`. Compute reset minus retain separately under frozen and continued learning, producing `D_freeze` and `D_continue`. The frozen contrast measures the closed-loop effect of changing live state with fixed parameters, including subsequent action-dependent environmental differences. The interaction `D_continue − D_freeze` estimates how allowing learning changes the reset effect. Record realized optimizer updates per arm. Describe the first 1,024 interactions and each fixed 25,000-step block separately as secondary windows.

For each contrast report all eight seed differences, their mean, positive, negative and zero counts, and the exact interval for the positive fraction. Reuse the existing learning-enabled arms only after a short replay matches the original schedule, rewards, and checkpoint provenance. Resolve missing cells, displaced boundaries, and unmatched histories before inference. Steps within a trajectory, recomputed interactions, and pilot seeds 23–24 add no independent units. Reusing the observed seeds makes this a mechanistic follow-up. A fresh confirmation would fix its seeds, primary contrast, and test direction before observing outcomes. Full native continuations require a separate run decision.

## 9. Academic sources

- **Forager, Tang et al., 2026.** A partially observable continual-RL environment with constant environment memory, including comparisons of plasticity and state construction. [Paper](https://arxiv.org/abs/2605.01131)
- **Nevo-CRL, Li et al., 2026.** A fixed-capacity network uses task-specific masks, neuron reuse, and recycling. Explicit task structure remains a condition to test separately. [ICML paper](https://proceedings.mlr.press/v306/li26gb.html)
- **Rank and Gradient, Wu et al., 2026.** Studies plasticity loss through NTK rank and gradient attenuation in nonstationary reinforcement learning. [ICLR paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2886558a03d11f95d4020a460fe4a390-Abstract-Conference.html)
- **Barriers for Learning, Joudaki et al., 2026.** Analyzes gradient dynamics trapped in invariant submanifolds, highlighting potential tension between static compression and continued plasticity. [ICLR paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/511c7fd69db9f1ce7492a57285975849-Abstract-Conference.html)
- **DiscoRL, Oh et al., 2025.** Meta-learns reinforcement-learning update rules from multi-environment experience and evaluates benchmarks excluded from discovery. [Nature paper](https://www.nature.com/articles/s41586-025-09761-x)
- **DAL, Arnold, Suzuki, Arita, and Yamazaki, 2024.** Evolves locally modulated updates integrating non-reward information in a two-dimensional navigation domain. [ALIFE paper](https://arxiv.org/abs/2404.12631)
- **HBL, Arnold, Suzuki, and Arita, 2026.** Studies transitions from reward-driven learning toward reduced reward dependence in navigation and quadruped locomotion. [Author abstract](https://pubmed.ncbi.nlm.nih.gov/42518295/)
- **Plasticity-rule meta-learning, Confavreux et al., 2025.** Evolution strategies search local rules in recurrent spiking networks; rule complexity and objective constraints affect search effectiveness. [PLOS paper](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1012910)
- **BANC, Bates et al., 2026.** A fly brain-and-cord reconstruction reveals local sensory–effector loops and long-range coordination; some visual structures are outside its reconstructed extent. [Nature paper](https://www.nature.com/articles/s41586-026-10735-w)
- **Spiking predictive coding survey, N’dri et al., 2026.** Organizes models by explicit error populations, membrane potentials, and implicit error encoding. [Journal review](https://www.sciencedirect.com/science/article/pii/S0893608025012523)
- **Hierarchical timescale hypothesis, Lee, Nemenman, and Levchenko, 2026.** A perspective proposing a cross-system account of layered organization and multiple timescales. [Cell Systems article](https://www.sciencedirect.com/science/article/pii/S2405471225003400)
- **Brain–AI convergence, Ohmae and Ohmae, 2026.** A comparative perspective on shared principles involving world models, prediction, and attention. [Patterns article](https://www.sciencedirect.com/science/article/pii/S2666389926001029)
- **Algorithmic-space convergence, Krauss et al., 2026.** A preprint comparing permutation-aligned weight structures of small static classification networks. [Preprint](https://arxiv.org/abs/2608.05985)
- **Flow-Lenia, Plantec et al., 2025.** Mass-conserving continuous cellular automata support localized complex patterns and evolutionary-activity measurements, providing a candidate ecological substrate. [Artificial Life paper](https://direct.mit.edu/artl/article/31/2/228/130572/Flow-Lenia-Emergent-Evolutionary-Dynamics-in-Mass)
