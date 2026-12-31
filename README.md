# PRA-Garden / PRA-Field 0.2a / PRA-Familiarity
## Learning constraints of persistent entities

A deliberately small continuation of PRA-Field 0.1 (https://github.com/guntisx/PRA_TextWorld). The objective is to separate transferable knowledge from familiarity with a particular independent entity and from its transient state. This is a research prototype, not a demonstration of general spatial intelligence.

### Run

* Colab: upload `PRA_Garden_0_2.ipynb`, choose Runtime → Run all. NumPy and Matplotlib are the only dependencies. CPU is enough. Results are printed and saved in `results/`.
* Local: `pip install -r requirements.txt` then `python pra_garden.py --out results --seeds 22 33 44`. The code runs finite-difference and geometric equivariance checks before the experiment. No external datasets or models.

### Core operation

For entity i, define persistent identity code e_i (two learned numbers), observed or inferred position p_i(t), and public context c(t) (two labeled station positions and a rhythmic scalar cue). The previous position supplies a temporal displacement. The shared neural relation computes three unconstrained scalar weights from the public cue and code. Its prediction is

```
w = MLP_theta(cue(t), e_i)
p_hat(t+1) = p(t) + w[0]*(p(t)-p(t-1))
                  + w[1]*(station_A(t)-p(t))
                  + w[2]*(station_B(t)-p(t))
```

Relative vectors make the operation translation and rotation equivariant; this is a designed architectural bias. The simulator's private trait values, transition coefficients, and hidden positions are not supplied to the model. Because the simulator itself uses attraction-like dynamics, the relation basis is especially well matched to this simulator. This is not a discovery of arbitrary physical laws.

Three scopes of optimization:

1. General knowledge: fit the shared MLP parameters and training-entity codes from visible consecutive position triples of 24 agents in 12 layouts. No unobserved values serve as labels.
2. Individual familiarity: freeze the shared MLP; infer two numbers per new agent from previously observed triples in calibration layouts. Replay the saved data for up to three days (a limited analogy to consolidation, not a model of sleep). No new observations are created.
3. Current reality: maintain position variables indexed by entity and time. Hold observed anchors fixed and optimize missing positions by reducing learned transition inconsistency in both temporal directions. A later observation may change the inferred past. Causal future rollouts are separate arrays and never become evidence.

An autoregressive rollout is only one possible query of this temporal field. There is no trained policy, action selection objective, or goal planning. This is a deterministic positional temporal field, not a NeRF renderer, and the full spacetime field with interactive entities remains future work.

### Evaluation protocol

Seed 11 was used for development: an unconstrained MLP forecast performed worse than last-seen position. That prompted the equivariant relative-vector operation. Results here are from three additional seeds 22, 33, 44; after seeing their first results we added strong comparison models and limited-observation comparisons (exploratory, not preregistered). Separate random streams generate data and initialize models. In each seed, 24 training agents and 12 unseen agents have different random private traits. Unseen agents are observed in up to three calibration days, then assessed in six independently generated new station layouts. Initial test positions at t=11,12 are identical across forecast methods; all predict t=13..24 without seeing those positions. Public future context is known. Mean Euclidean position error is averaged across steps, agents, layouts, and then seeds. Lower is better. The retrospective task includes two later anchors at t=25,26, so it is distinct from forecasting. Four/16-triple budgets take the first such measured consecutive triples per individual, not four/16 individual positions.

The simulator is continuous 2D with autonomous agents driven by persistent private preferences and responsiveness. There are no agent-agent interactions, walls, actual geometric occlusion, hidden needs, perception or planning yet. Missing observations are simulated by random omissions and contiguous blocks; IDs, positions when sensed, station labels/positions, and cue are supplied. There is no uncertainty distribution or learned identity recognition. The dynamics are deterministic; the environment is noise-free.

### Results (three additional seeds; mean error)

| Causal 12-step forecast | Error |
|---|---:|
| Last seen | 0.204373 |
| Constant velocity | 0.137749 |
| Separate population-only model | 0.114118 |
| Shared MLP, zero individual code | 0.291115 |
| Familiar after one calibration day | 0.019668 |
| Familiar after three calibration days | 0.018178 |
| Personalized ridge regression (3 days, same geometric basis) | 0.000892 |
| Deliberately swapped identity codes | 0.436959 |

| Limited calibration | Shared MLP + code | Personalized ridge |
|---|---:|---:|
| 4 triples | 0.135293 | 0.159659 |
| 16 triples | 0.027796 | 0.028888 |

Limited-data differences are small/inconsistent across seeds. Ridge is overwhelmingly stronger at full calibration; the shared approach does NOT establish neural superiority. The zero-code ablation is not a fair general model by itself (zero may be off the learned code manifold), which is why we also fit a separate population-only MLP. Mean forecast errors strongly depend on individual knowledge.

| Retrospective 12-step gap | Error |
|---|---:|
| Linear interpolation | 0.054506 |
| Learned population-only relaxation | 0.009969 |
| Learned familiar relaxation | 0.012327 |

The learned temporal constraint improves over interpolation, but personal codes do not improve the smoother relative to the population model here. No claim is made of superiority over a Kalman smoother, regression-based smoother, or other established system-identification approaches. `results/results.json` retains every seed's numbers, a fixed example trajectory, and labeled history. `results/results.png` visualizes forecasts and retrospective reconstruction.

### PiniTree and language

Barzdins et al., *Pini Language and PiniTree Ontology Editor: Annotation and Verbalisation for Atomised Journalism* (ESWC 2020): https://preprints.2020.eswc-conferences.org/posters_demos/paper_281.pdf (full free implementation at https://pinitree.com/ ). The paper describes unique identities for concrete links as well as items, provenance links into text, and a navigation history that can become a linear narrative. PRA-Garden includes a minimal deterministic History projection: each entity-position relation instance has a unique toy edge ID, time and observation/inference provenance. It renders a sequence in simple text. This is not learned language, arbitrary graph traversal, or proof that an LLM emerges as a PRA special case.

A future experiment could supply multiple verbalizations and sensory readings of the same event, infer a common persistent representation, then generate a verbalized query-conditioned walk through that representation. The interesting hypothesis is whether language is a serial observation and readout of an underlying learned reality, rather than a separate handcrafted knowledge graph or merely next-token prediction. Test on unseen paraphrases, omitted relations and independent goals. Do not equate fluent descriptions with verified physical understanding.

### Next experiment

Add a third independently moving entity, pairwise learned interactions and unknown temporary modes; replace direct identity labels with learned association and position masks with local sensor geometry. Compare shared/individual inference with strong state-space and symbolic baselines. Only then add interactive observer goals and language as another sensor/readout.
