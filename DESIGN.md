# Replay Room — application design

## First screen

A dark aubergine instrument panel with warm paper labels and bright apricot marks. Georgia display type with Optima/Candara body, no external font dependency. Asymmetric opening: short research question and measured result on the left, a paired-difference strip on the right. Title: “Same history. Different labels.” Explain that the pooled control wins71andloses57 and its interval includes zero. One useful action: “Inspect a replay”. Link paper/repository in the masthead; no claims about availability or admissions.

The default page is short. The study rationale, controls, native execution and limitations are four progressive disclosures. No repetitive stat cards or decorative marketing copy. Finite user-triggered motion only; reduced-motion uses static stepping; leaving the viewport or hiding the document stops playback.

## Research application

A replay audit desk makes the normalization timing concrete. Every one of128cases must be reachable by native keyboard-operable case select and paired chart marks. Filter choices include all, pooled wins and pooled losses; empty state is explicit. State0/1 segmented controls change six action-value/probability charts. Three clearly named arms: rollout-normalized, pooled-normalized, importance-weighted pooled. Compare exact empirical target scores and policy probabilities, not native first-step output masquerading as a trained policy.

Four horizontal tape lanes represent the four retained rollouts. Count and raw-advantage moments come from saved inputs/results. Selecting a state/action exposes each round's count, raw mean, normalized mean and contribution to that cell's retained regression target. An animated four-step explanation moves each source contribution into the target; play/stop/next/reset are always available and the static result stays readable.

A temperature input starts at the frozen study value0.125. Moving it is explicitly labelled “Your calculation”, never substituted into the reported study finding. Reset restores the saved study temperature. Calculate exact bandit reward using each saved score matrix and the changed temperature. Native one-step table/loss lives in a disclosure, including the IPS arm's unweighted-native-step caveat.

A seed-cluster outcome chart summarizes all128paired differences and leaves losses visible. Its textual table is accessible separately. At390px use a vertically stacked inspector and legible horizontally pannable figure only where necessary, with visible hint and keyboard focus. At800px no document-level overflow.

## Useful handoff

Source-bound JSON export contains selected frozen case, all saved arms, source/protocol identifiers, optional local note and a separately tagged custom-temperature calculation. CSV export contains selected per-state/action scores, probabilities, exact reward and counts. Notes persist locally, can be cleared, and are inserted as text. No external submission or model call. If data fails to load, show a plain error and working Retry button.

The app is a diagnostic evidence-review tool. It does not claim to train a replacement actor, replay Atari footage, solve missing coverage or establish benchmark gains.

## Verification

Before publication: exact public projection/source equality, every128×3savedscore/probability/reward and native-step mapping, custom calculation oracle checks, case/state/arm/filter/temperature/reset/disclosures/play/step/notes/export/retry behavior in native browser, actual exported files compared with source, phone390/tablet800 screenshots, keyboard focus and chart panning, scoped axe with all manual gaps retained. Hash seals must pass unchanged; saved first and fresh scientific outputs must remain equal. Publish through GitHub Pages only after checks, verify exact commit/CI/actual artifact and hosted bytes, then native hosted task. Record first official performance response honestly, including quota failures. No emails.
