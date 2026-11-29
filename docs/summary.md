# EvoTaste

EvoTaste tests whether the dynamics that make single-model reinforcement learning collapse — early lock-in and the self-reinforcement of whatever a model happened to sample — can be used across a population to grow models with a sharp, coherent and transferable reasoning style, here called Taste. Compute efficiency is not a goal: the population is allowed to be mostly mediocre if a few members turn out exceptional.

## How it works

Many copies of one small language model, each a low-rank adapter on a frozen Qwen3-1.7B, are trained independently in the same mixed environment of procedurally generated, automatically verified reasoning tasks. They never share data or weights.

1. **Seeding.** Each member is nudged toward a different starting bias. Some imitate solutions the base model wrote while following a reasoning habit (check every condition, work backwards, enumerate cases, and so on); the habit is described only to the base model, so the member absorbs it into its weights. Others differ only by random seed or by a random perturbation, and serve as controls.
2. **Amplification.** From then on every member learns only from its own attempts: a few attempts per problem, reinforced relative to each other, with nothing pulling it back toward the base model. Small differences compound.
3. **Tolerant culling.** A member is replaced only if it collapses — worse than the untrained model, or producing mostly unusable output. Weak but functioning members stay.
4. **Harvest.** At the end, members are ranked on task families none of them trained on, and the best is harvested.

## How the result is kept honest

Picking the best of many runs invites a lucky winner. The task families are therefore split, by a seeded draw, into training, selection and two sealed blind vaults, each blind vault also holding external benchmarks. The harvest ranking is committed before a vault is opened, the blind evaluator refuses to run otherwise, and every opening is logged. A vault is used once.

The harvested member is compared, on blind tasks, with the untrained model, with the median member, and with single models trained using the population's compute. Beyond accuracy, the project measures whether members can be told apart by how they reason on unfamiliar tasks, whether that signature strengthens over training, whether it predicts which unseen problems a member solves, and whether solutions become more economical.

The full protocol, including what would count as a refutation, is in [design/protocol.md](design/protocol.md). Progress and decisions are recorded in the [logbook](logbook/).

## Status

The first population run is complete and its harvest has been tested on the first blind vault; the full account is in [findings/main-run-1.md](findings/main-run-1.md).

The population did not produce a model with transferable Taste. All 36 members learned the same broad lesson from the shared reward — reason before answering — and the differences their seeding created were erased within tens of steps. Members did become individually recognisable (a classifier names the author of an answer to an unfamiliar problem 57% of the time, against 3% by chance), but by layout and notation rather than by the habit they were seeded with. Their differences on unseen tasks are real but modest, not heavy-tailed, and no larger for deliberately biased members than for members that differ only by random seed. The member harvested on the selection suite ranked 27th of 36 on the blind suite: its lead had come from keeping to the requested answer format, which the blind tasks do not reward.

Two findings stand on their own. Unconstrained training costs every model about ten points of answer-format compliance on unseen tasks that the untrained model has. And training longer does harm: three of three long single-model runs kept improving on their training tasks while losing one to six points on blind tasks between 120 and 480 steps, and the one that was continued collapsed. Beyond one short run, extra compute bought nothing on blind tasks, whether spent on a longer run or on a population.

## Round 2

The sections above describe Round 1. Round 2 keeps the paradigm and has so far run as small pilots; the account is in [findings/round-2-pilots.md](findings/round-2-pilots.md).

- **Environment.** Real datasets with automatic verification (math, unit-tested code, logic and science) replace the synthetic puzzles, filtered to problems the base model solves sometimes but not always; answers are verified by meaning. In this environment members lose no format compliance, differ in which problems they solve, and keep about half of a selection lead on unseen sources.
- **Seeding** ([design/round-2.md](design/round-2.md)). A bias distilled from an instruction survives training if it does not cost reward: small general dispositions persist, mechanical procedures that lower accuracy are gone within 30 steps.
- **Amplification** ([design/amplification.md](design/amplification.md)). Six rules meant to make a member's own deviation from the base model grow were tried. Those that succeed in moving a member away produce a sharp, inherited, lineage-specific manner, not a different way of reasoning, and cost accuracy in proportion. Pulling members back toward the base model is no remedy: it keeps more of what the base model already solved and learns less that is new.
- **A larger base model** ([findings/scale.md](findings/scale.md)). A model of 1.7 billion parameters might know only one way of solving a problem, which would leave a lineage nothing but manner to make its own. The same questions were put to Qwen3.8-27B. Size is not the missing ingredient: of its own accord a model sixteen times larger also solves a problem the same way every time, and where it can be made to produce another method, that method earns nothing more. Trained on the same problems, the 27B learned to write shorter answers and gained no accuracy, and rewarding a lineage's own direction again cost accuracy without changing method.
- **Open tasks** ([design/open-tasks.md](design/open-tasks.md)). On problems with one correct answer there is no variation of method to select from and no reward that could select it. Problems that ask for a program and are scored by the quality of its results have both: a model's own attempts differ in method in a quarter of cases and widely in score. A first training pilot on such tasks is running.

No population run has been made in Round 2 and the second blind vault, extended with new unseen sources, is still sealed.
