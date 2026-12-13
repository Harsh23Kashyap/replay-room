# Replay normalization diagnostic — prospective protocol

Source: Peng, Gordon and Brantley, Policy as Data, arXiv2610.04638v1. Native Atari code fab78459f9a84f0d9d212858faed252d172dd543. This is an authored finite-bandit diagnostic of target construction, not an Atari training reproduction or a new RL algorithm.

Question: when the underlying reward function is stationary but behavior policies change, how do rollout-normalized labels and pooled-normalized labels change the tabular regression target and entropy readout?

Freeze 32 hash-seeded reward matrices, each with two states and three actions, four behavior rounds and 96 transitions per round. Cross each reward matrix with exploration mixtures 0.05, 0.2, 0.5, 0.8: 128 cases, 384 records per case. States are sampled uniformly; round behavior alternates between preferring low and high reward actions with state-specific permutations. Exact bandit advantages subtract each behavior policy's true expected reward. No critic noise or reward nonstationarity is added.

Arms on the identical sampled records:
1. Rollout normalization: native Atari expression (rollout sample mean/std +1e-8), then conditional empirical mean per state/action.
2. Pooled normalization control: retain raw advantages, standardize the entire identical retained window using sample std +1e-8, then conditional empirical mean. This is a diagnostic control, not a reproduction of MuJoCo's sampled-batch update.
3. Inverse-behavior weighted pooled control: same globally standardized labels, self-normalized 1/p_behavior weights within each state/action. Weights are not clipped; report their maximum and effective sample size. This is an exploratory diagnostic, not a proposed universal improvement.

Missing empirical state/action cells receive score zero in all arms and remain explicitly counted. Use temperature 0.005+0.6/5, the unchanged native schedule at round5. The policy is the softmax of each arm's scores/temperature. Evaluate exact one-step reward under uniform state occupancy; this is not a multi-step MDP value estimate. Also save action probabilities, scores, raw records, behavior probabilities, round moments, per-cell counts and coverage.

Primary estimand: paired pooled-minus-rollout exact expected reward, averaged over four exploration settings per reward seed, then mean over32seeds. Report wins/ties/losses at1e-12 and deterministic seed-cluster bootstrap95% percentile interval (10,000resamples, random seed2317). Secondary IPS contrast, coverage and distributional differences are descriptive. No outcome-based case deletion, temperature choice or retuning. An interval excluding zero applies only to this authored family.

Native execution: isolate the unchanged GPUReplayBuffer, update, compute_temperature_t and compute_kappa_t via AST, avoiding all top-level CUDA/Gym/EnvPool imports. Run the replay class on CPU for each arm and execute one native update with an explicitly substituted tabular score/value model and SGD lr0.1, vf_coef0, max_grad_norm1e9. This validates target plumbing and gradient arithmetic; it does not train the native CNN. All native buffers have capacity384; verify all stored slots against intended records and actual sample() return membership. Record each arm's native loss and scores after the update. The independent checker reconstructs sample moments, conditional weighted means, softmax rewards and the unclipped first-step gradient from scalar arithmetic.

Freeze inputs, runner, checker and native source before scoring. Preserve first failures. Repeat the same run in a fresh output directory and compare artifacts. A visual replay-audit application should expose all cases, all arms and unfavorable outcomes, export source-bound evidence and explain the gap between exact empirical target and one optimizer step. Do not imply funding/recruiting availability or send outreach.
