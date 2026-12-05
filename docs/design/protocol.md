# EvoTaste protocol: the long-horizon run

This document fixes what the long-horizon run is meant to decide and how, before any of it is trained. Values marked *tentative* may still be changed by a smoke run; they are frozen in the run's configuration when the run is prepared, and every change is recorded in the logbook. Nothing in the harvest rule or the blind comparisons may change after the first training step.

## Question

A copy of a model that learns for a long time only from its own attempts, with nothing pulling it back, should gradually come to work in its own way: what it happened to try and to be paid for shapes what it tries next. Most copies may stagnate, degrade or fail, and that is allowed. EvoTaste asks whether, among many such copies, the best one is a model worth having: better than the model they all started from on tasks none of them trained on, and better because of how it works.

Taste is used in an operational sense. A member has Taste if its way of solving problems is its own (more alike across its own solutions than across members), coherent (it shows on families of problems very different from each other, including families it never trained on), and consequential (it goes with its scores on those unseen families).

## Hypotheses and what would refute them

| | Claim | Refuted if |
|---|---|---|
| H1 Gradual divergence | Lineages come to differ in method, and the difference grows with training time. | At the end, the share of the variation in method that lies between lineages is no larger than when lineage labels are shuffled, or it does not grow over the horizon. |
| H2 Spread and failure | By the end, members differ in score on selection families by more than evaluation noise, with members on both sides of the base model. | The variance between members is within evaluation noise. |
| H3 Harvest | The member ranked first on selection families beats the base model and the median member on blind families, and selection and blind scores are correlated across members. | The harvested member's blind advantage is within noise of either, or the rank correlation is not above zero. |
| H4 Coherence | A member's method on training families predicts its method on selection and blind families, and method explains blind score beyond training score. | The rank correlations across members are not above zero, or method adds nothing to training score in explaining blind score. |
| H5 Horizon | The harvest at the full horizon beats, on blind families, the harvest made by the same rule early in the run. | The late harvest is within noise of the early one, or below it. |

A clean refutation is a result. H1 failing means long training does not individuate; H2, that it individuates without consequence; H3, that selection picks noise; H4, that what differs is not a way of working; H5, that the long horizon adds nothing a short run would not give.

## Units

A member is one low-rank adapter on a frozen base model, Qwen3-4B-Instruct-2507, trained only on its own attempts. Every member starts from the bare base model; members differ in their random seed and nothing else is done to make them differ, so that whatever bias a member ends with is its own. Members never exchange attempts, gradients or weights. The population is the set of members started; none is added or replaced.

## Tasks

The tasks are open tasks ([open-tasks.md](open-tasks.md)): a problem asks for a program, the program is run on hidden instances, and the reward is the quality of its results between 0 and 1. There are 24 families of problems, assigned by seeded draws made before their code was written to three roles:

| Role | Families | Used for |
|---|---|---|
| Training | 12 | Attempts and updates. Problems are generated afresh at every step, and all members see the same problems at a step. |
| Selection | 6 | Probes during the run, the harvest ranking, all development decisions. Never trained on. |
| Blind | 6 | Verification only. No model is run on them, and none sees their statements, until the harvest ranking is committed. |

Fixed problems of the training and selection families, with parameter settings the training stream never draws, serve as the probe set (run once per member at probe steps) and the evaluation set (run eight times per member at the harvest).

## Life of a member

At every step a member attempts 24 generated problems four times each (*tentative*), and is updated once on its own attempts by a policy gradient in which each attempt is weighted by its reward relative to the member's other attempts at the same problem. There is no penalty for moving away from the base model, no replay, no curriculum and no correction of any kind. The horizon is 300 steps (*tentative*), about 29,000 attempts per member. Half of the members train at a learning rate of 5e-5 and half at 2.5e-5 (*tentative*); the rate is a stratum in every analysis.

Every 25 steps each member is probed and its adapter is kept.

A member has failed when its probe score on the training families is below half the base model's at two consecutive probes, or when its training can no longer continue. A failed member stops training. It is neither rescued nor replaced, and it stays in the population, with its last adapter, in every statistic and in the harvest ranking.

## Baselines

- The untrained base model.
- The population itself: the median member, and the member that would be chosen by its score on the training families, which shows what choosing on unseen families adds.
- One wide member, which makes four times as many attempts at every problem for the same number of steps (*tentative*). It costs as much as four members and is set against the best of four members drawn at random from the population, averaged over draws. It is never ranked.

## Harvest rule

When every member has either completed the horizon or failed, each member's last adapter is run on the evaluation set. Members are ranked by mean score over the problems of the selection families. The first is the harvested member; the first three are reported with it.

The same rule applied to the adapters kept at step 25 gives the early harvest of H5.

If the run cannot be completed, the harvest step is the last probe step every member that has not failed has reached, decided before any evaluation of that step is looked at.

## Blind protocol

The blind evaluator refuses to run unless a harvest manifest naming the members, their steps and their adapters is committed, and it appends every invocation to a ledger in the repository. The blind families are opened once, for the comparisons below, on every member's last adapter, the early harvest, the wide member and the base model, and are then spent.

Comparisons on the blind families, each with a paired bootstrap interval over problems:

1. The harvested member against the base model, the median member, the member chosen by training score, and the wide member.
2. Across members, the rank correlation between selection and blind scores, and the share of the harvested member's lead on selection families that it keeps on blind families.
3. The best of four random members against the wide member.
4. The late harvest against the early harvest.

## How method is measured

Because an attempt is a program, part of its method can be read mechanically: whether it only constructs an answer or goes on to improve it, by which kind of search, and whether that improvement changed the answer on the hidden instances. A judge model compares pairs of programs for the same problem and names their approaches; independent readers check a sample of its verdicts.

At every probe step, for every member: score and share of valid programs by role, answer length, distance from the base model, and the mechanical reading of method. Across members at every probe step: how much of the variation in each feature of method lies between lineages, against lineage labels shuffled within problems. At the harvest, on the evaluation attempts: the judge's comparison of each member with the base model, with other members and with itself.

Validity is reported separately everywhere, so that learning to write a program that runs is not mistaken for learning to solve better.

## What earlier rounds established

The design rests on three earlier results, reported in [findings](../findings/). On problems with one correct answer a model solves a problem the same way every time, at every size tried, so training on its own attempts has only manner to work with. Rules that push a member along its own direction amplify that manner at the cost of accuracy. On open tasks a model's own attempts differ in method in about a quarter of pairs and widely in reward, and in a first pilot of 40 steps the lineages had begun to differ in whether they improve their answers.
