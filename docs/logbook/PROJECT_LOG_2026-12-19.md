# Project log, 19 December 2026

## State on return

`long-1` ended on 9 December at 20:17 with all seventeen adapters at step 300 and no member failed. The unattended chain then evaluated the last adapters (tag `final`) and those kept at step 25 (tag `early`), wrote the run report and the harvest ranking, and stopped on 10 December at 01:37 with `docs/harvest/long-1.yaml` uncommitted and no blind family opened. Nothing ran between then and today. GPUs 0 to 3 were free.

## Harvest and blind opening

1. `harvest rank` was run again and gave the same manifest byte for byte. It names m16 as harvested, then m10 and m12, and m02 as the early harvest.
2. The manifest was committed alone and pushed (`5321be6`).
3. `harvest blind` ran once, as one shard on GPU 0, from 01:12 to 02:39 host time: the base model, seventeen adapters at step 300 and m02 at step 25, eight samples on 48 problems, 7,296 attempts. The guard accepted the manifest and wrote one ledger row. The ledger row and a note in `blind-exposures.md` were committed and pushed (`71bbc65`).
4. The judge compared 3,745 pairs on GPU 3 in parallel (`configs/comparison/long-1.yaml`). The project used two cards at most.

## A defect in the method readings

`harvest method` stopped on its first travelling-salesman program. That family's canonical form of an answer took the minimum of the tour and raised on the empty tour, which a program holds before it has placed a city. The instrument's own guard catches type errors from answers of the wrong form, not this one. The function now returns an empty tour as it is, with a test over every family's canonical form (`3348499`). No score depends on canonical forms and no reading of that family existed before, so nothing measured earlier changed. The readings were started again and completed.

## Reader check of the judge

Six reader sub-agents labelled the judge's sample of 120 pairs, two readers per third, without access to the judge's verdicts. The two readings agree on 118 of 120 relations and on all 240 labels of whether a program has an improvement phase. Their notes are worded differently, but both are the same reader model, so this counts as one independent check. Against the judge: 88% agreement, kappa 0.82. Where the judge says different, 75 of the readers' 82 labels agree. The judge's "variant" is read as "same" in 14 of 62 labels.

## Results

They are in [findings/long-horizon-run.md](../findings/long-horizon-run.md). In brief:

- H1, gradual divergence: supported. The lineages' share of the variation in method grows from zero to 0.20 on training families and 0.38 on selection families.
- H2, spread and failure: supported. Selection scores span 0.18 to 0.38 around the base model's 0.23, and twelve members lose most of the black-box family.
- H3, harvest: supported with a modest effect. m16 minus the base model is +0.056 on the blind families, minus the median member +0.070, and the rank correlation of selection and blind scores is 0.55.
- H4, coherence: a member's method on training families predicts its method on unseen families (0.86 and 0.70), but adds nothing to its training score in explaining its blind score.
- H5, horizon: supported. The late harvest is 0.080 above the early one.
- The wide baseline matches the harvest (−0.002) and beats the best of four random members by 0.038.

## The phase instrument against the readers

The readers' labels of whether a program has an improvement phase were set against the instrument's readings of the same 240 program sides. They agree on 220 (92%), on families written in November and in December alike. The instrument's known blind spot shows on max-cut, where a search from an all-zero start counts as construction. The full comparison report is under `results/long-1/comparison/report/`. Its mechanical lineage figures from the eight-sample evaluations match the probes: 0.04 and 0.10 at step 25, 0.21 and 0.37 at step 300, on training and selection families.

## Follow-ups asked for by the owner

The owner asked for three things before any new long run: a diagnosis of m14 against m16 and the wide baseline, replications of the wide baseline, and a proposal for the next iteration.

- `configs/run/wide-replicas.yaml` repeats the wide baseline's course on the long run's stream and fixed problems under three other seeds, two at 5e-5 and one at 2.5e-5, as baselines only. It is being prepared and will train on GPUs 0, 1 and 3, one member per card. `scripts/roll_run.sh` replaces the ad-hoc helper that restarted the long run's workers every 40 steps.
- The harvest code refuses a run without ranked members. A developer sub-agent is extending `rank`, `blind` and `report` so that such a run goes through the same guard and ledger, and can be reported beside a reference run.
- An auditor sub-agent is reading the programs of m14, m16 and the wide baseline and splitting their gaps into validity and quality.
- To ground the proposal, a second developer is building a census of multi-turn refinement without training: the untrained 4B and 27B models get four turns per problem with sandbox feedback on practice instances. `configs/run/base-27b.yaml` prepares the 27B model on the same fixed problems.
- After the fact, on the long run's data: ranking members by their mean rank over the five usable selection families would have picked m10 (0.365 on blind, second of sixteen) and correlates with blind scores at 0.62, against 0.55 for the registered mean. m16 stays first when any one selection family but the black box is left out.

## Housekeeping

- `docs/summary.md` reports the run and its status.
- The long-run section of `docs/dev/ENGINE_NOTES.md` now records how the run was run, in place of instructions for a run in progress.
