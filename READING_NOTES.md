# Kianté Brantley — reading notes

Paper: [Policy as Data](https://arxiv.org/abs/2610.04638), Peng, Gordon and Brantley, v1. Full extracted 48-page text read, including appendices; visual figure inspection remains pending. See PAPER_READ_COVERAGE.json for exact coverage and hashes.

The actor regresses historical advantage labels and reads the policy from a learned score through the entropy mirror map. The action-sampled replay Bayes target weights each action by historical joint occupancy; it differs from the state-density-weighted surrogate. The paper already derives this mismatch and already tests replay-window sensitivity. Neither observation alone is a new contribution.

The main finite-action guarantee requires learned-policy path stability, comparator coverage, bounded replay concentration, and fitting/critic error conditions. Those conditions are assumptions, not all verified properties of the benchmark runs. At fixed positive entropy floor, ordinary value convergence retains an entropy bias. The annealed unregularized statement additionally requires constants to remain uniformly bounded. Continuous MuJoCo and autotuned twin-Q are outside portions of the finite-action analysis.

The authors use different evaluation conventions for PPO, SAC and AAPDA. SAC best-within-budget returns are optimistic for both methods; do not compare those numbers across protocols. The reported aggregate bootstrap is conditional on the fixed task suite, and the authors explicitly warn about undercoverage. Atari capacity, clipping, GAE and optimization settings differ between actors; preserve the actual comparison rather than calling it perfectly controlled.

## Released Atari path

Pinned fab78459f9a84f0d9d212858faed252d172dd543. README, MIT license and all 621 lines of rda2c_atari_gae.py read. Other scripts and utility code remain unread. Full entrypoint requires CUDA/EnvPool and has not been run here.

The code normalizes the current rollout advantages using that rollout's mean and torch sample standard deviation before insertion into replay. Targets remain frozen while replay mixes rollouts. The prediction-clipped regression uses the maximum of original and clipped squared errors; this is a loss penalty, not a hard projection enforcing a bound on every fitted score. The native replay class accepts a device argument, so an isolated CPU test of its unchanged methods may be possible without claiming an Atari reproduction.

## Candidate extension — not registered or scored

Investigate how mixing separately normalized historical labels interacts with behavior action coverage and reward-scale changes. Compare the exact conditional replay target with an explicitly defined common-scale control; include an action-balanced reference and the paper's existing state-density target. Use a finite authored decision process with known values, preserve all unfavorable cases, and distinguish population-target algebra from finite-sample fitting and actual native method execution. Do not claim benchmark gains from an authored diagnostic. Select the final estimands, cases and controls only after checking the remaining relevant native path and visually inspecting the paper's figures; freeze inputs/runner/checker before scoring.

No admission, funding or recruiting availability has been established. The prospective PhD form/name-in-statement route is retained; no form or message was sent. Original 294 contacted professors remain excluded based on the owner's sheet and report; connected Gmail is not used.
