# Replay Room

A replay-label inspector related to **Policy as Data: Replay-Based Policy Dual Averaging via Advantage Regression**, by Nianli Peng, Geoffrey J. Gordon and Kianté Brantley.

[Open the inspector](https://harsh23kashyap.github.io/replay-room/) · [Paper](https://arxiv.org/abs/2610.04638v1) · [Findings](FINDINGS.md) · [Protocol](PROTOCOL.md)

The question is whether normalizing advantages separately for each rollout produces the same useful action scores as normalizing a retained window. On 128 authored stationary bandit cases, the pooled control wins 71 and loses 57. Its mean reward difference is +0.00649, with a seed-cluster interval of [−0.00201, +0.01513]. The interval includes zero. This does not establish a general improvement.

The application traces each retained rollout into a state/action target, compares three controls, exposes native one-step scores separately, and exports a review. Changing temperature is a user calculation, clearly separate from the saved experiment. All cases and losses remain available. Notes stay in the browser; nothing is submitted.

## What ran

49,152 authored transitions, 384 isolated native replay buffers and 384 native update calls. The unchanged source functions run on a substituted CPU tabular model. The analytical targets are empirical conditional means; the native update is one optimizer step, not convergence. This is not an Atari or MuJoCo training reproduction. [SOURCE.md](SOURCE.md) describes the exact boundary and [PAPER_READ_COVERAGE.json](PAPER_READ_COVERAGE.json) records the reading scope.

Inputs, runner and checker were frozen at b1b8ea1 before scoring. A scalar checker independently reconstructs labels, scores, policies, rewards, effective sample sizes and first-step arithmetic. Both fresh artifacts match the first run byte for byte. [FRESH_PROOF.json](FRESH_PROOF.json) and [EVIDENCE_SEAL.json](EVIDENCE_SEAL.json) retain the evidence.

## Check locally

```sh
python3 study/check.py results/first
python3 study/check.py results/fresh
python3 study/check_site.py
python3 study/check_manifest.py
node study/check_engine.mjs
python3 -m http.server 4561 --directory website
```

To reproduce native execution, create a Python 3.12 environment and install `REQUIREMENTS_LOCK.txt`. Run `python study/run.py results/another-fresh-run`, then the scalar checker on that new directory. The runner refuses an existing output directory. Preserve the first and fresh outputs rather than replacing them. Only the isolated native checks require PyTorch/NumPy; the saved-evidence validators use the standard library.

## Interface verification

The native browser checks cover every case choice, both outcome filters, state/action changes, temperature endpoints/reset, finite playback, offscreen stopping, notes/persistence/clearing, all disclosures, outcome navigation, actual downloaded JSON/CSV, keyboard entry/panning and real missing-data recovery. Phone 390px and tablet 800px were inspected. [LOCAL_QA.md](LOCAL_QA.md) records fixes and limitations, including outstanding manual accessibility work. No screen-reader speech or OS reduced-motion test is claimed.

The scientific results are independent of the presentation. CI checks their seals and the complete public data projection before publishing only `website/` through GitHub Pages.

Native source is MIT-licensed by Nianli Peng/RDA2C contributors and CleanRL developers; its notices remain in [vendor/LICENSE](vendor/LICENSE). This is an independent study, with no affiliation or endorsement implied. No outreach is sent by this repository.
