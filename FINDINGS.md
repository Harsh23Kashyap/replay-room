# Replay Room — findings

## Result

Across128 authored stationary two-state/three-action bandit cases, retaining raw advantages and normalizing the pooled window changes the entropy readout. Pooled-minus-rollout exact one-step reward averages +0.006489973269687252. The prespecified seed-cluster bootstrap95% interval is [-0.0020088217924640983,0.015126850900393264], which includes zero. There are71casewins and57caselosses, no ties at1e-12. This does not establish a general improvement or support replacing the authors' benchmark configuration.

The importance-weighted pooled diagnostic has mean difference +0.014239489082517275 versus rollout normalization. This secondary result has no prespecified inferential interval and should not be treated as a validated improvement. Importance weights and effective sample sizes are retained for each cell. No empirical state/action cell is missing in this particular corpus; that does not guarantee coverage elsewhere.

## What was executed

128cases ×384transitions =49,152 authored transitions. Three arms per case execute384 isolated native update calls with a substituted CPU table model, and384 native replay buffers are populated and sampled. The unchanged native normalization expression defines the rollout arm. Exact conditional empirical means are the analytical least-squares targets; native one-step scores are saved separately and do not represent convergence. The native IPS-arm update remains unweighted and is deliberately labelled as such.

The independent scalar checker reconstructs behavior probabilities, true bandit advantage labels, normalization, per-cell targets and effective sample sizes, softmax probabilities, exact reward, native first-step scores/losses and the primary clustered interval. It does not independently train a CNN or validate the authors' full optimizer/environment stack. Fresh-run byte equality is recorded separately.

## Interpretation

A rollout-dependent affine transform becomes part of the retained label history. When sampling weights differ across actions and rounds, mixing those transforms need not be equivalent to one common scale. The paper already analyzes action-sampling mismatch and window staleness. This diagnostic adds an inspectable finite-sample example of normalization timing rather than claiming those concerns are newly discovered.

The environments are authored bandits with known reward functions and no critic error. Temperatures, record count and controls were frozen before scoring at b1b8ea1. There is no Atari ROM, MuJoCo training, long-horizon task, hardware evaluation or deployment benefit. The paper's original benchmark results remain author-reported. No outreach has been sent.
