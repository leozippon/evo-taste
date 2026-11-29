# A larger base model

Every result up to 27 November came from a model of 1.7 billion parameters, and carried the caveat that so small a model may know only one way of solving a problem, leaving a lineage nothing but manner to make its own. This page reports what changed when the same questions were put to Qwen3.8-27B, with a 4B model in between. It gives the results up to 29 November 2026; the design is in [design/scale.md](../design/scale.md).

The short answer: size does not supply the missing ingredient. Left to itself, a model sixteen times larger solves a problem the same way every time, exactly as the small one does. What size adds is the ability to produce another method when asked, mostly in code, and that other method is not a better one. On problems with one correct answer the method belongs to the problem, and training on a model's own attempts has no variation of method to work with at any size we can run.

## One method per problem, at every size

The three models each attempted the same 1,800 training problems eight times. A judge model compared pairs of correct solutions, and independent readers checked 280 of its verdicts by hand. The judge turned out generous: readers confirm fewer than half of the differences it reports, and never find a different method where it reported the same one. Both counts are given.

| How often do two correct solutions use different methods | 1.7B | 4B | 27B |
|---|---|---|---|
| Two attempts by one model, by the judge | 1.9% | 1.8% | 2.6% |
| The same, as readers would count it | about 1% | about 1% | about 1.5% |
| A second solution requested by a different method, by the judge | 2.1% | 16.8% | 27.2% |
| The same, as readers would count it | about 1% | about 9% | about 13% |

- **Spontaneous variation is absent and does not grow.** On the problems where both the smallest and the largest model have two correct attempts, the share is 2.0% against 2.1%. Code is the only domain with a visible rise, to about 5%.
- **Different models use the same method too.** When the 1.7B and the 27B both solve a problem, the judge finds a different method in 6.6% of cases, readers in about 3%.
- **What grows with size is latent.** Shown one of its own correct solutions and asked for a different method, the 1.7B repeats itself, often changing only the comments in a program; the 27B delivers a really different correct method for something between an eighth and a quarter of problems, most of them code. Asked instead to name three approaches before solving, it reaches two different correct solutions for a third to a half of code problems and for about a tenth of math and logic problems, and the first approach it names is its default one in 84% of math problems.
- **A solution that says it is different usually is not.** The readers' most frequent remark is that an answer announces "a genuinely different method" and then carries out the same computation in other words.

## Another method is not a better one

- **Solving by an approach the model named itself is slightly worse than solving plainly**: by 2 points for the 4B and 3 for the 27B, and by 6 to 7 points on problems they have mastered.
- **After a failure, a different method does not rescue.** On problems where a model's attempt had failed, a fresh plain attempt succeeds 16 to 25% of the time; asked for a different method after being shown the failed attempt, 8 to 15%.
- **Being shown one's own failed attempt is harmful in itself.** Asked simply to try again after seeing it, with the neutral remark that it may or may not be correct, each of the three models loses 12 points against a fresh attempt. The model follows its failed attempt.
- **Correct answers are the typical ones.** Among a model's attempts at one problem, the correct ones are those the model itself finds more probable, at every size; for the larger models most of this is that long answers are both less typical and less often right.

## Training the 27B

The 27B is trained in its official 8-bit form, sampler on one card and trainer on a second, at about six minutes per member and step ([design/scale.md](../design/scale.md)). With thinking disabled it deliberates in the open and at length: a fifth of its math answers reach the limit of 4,096 tokens, and half of the problems it never solves are ones on which it runs out of room.

Four lineages started from the bare 27B were trained plainly for 12 steps.

- **The first thing training teaches is to finish.** Answers shrank to between a quarter and two thirds of their length and the share cut off fell from 7 to 8% to under 1% in three lineages of four.
- **Accuracy did not move**: on a fixed probe set it changed by +0.5, +0.2, −0.2 and −2.7 points, within the noise of the probe.
- **Distance from the base model grew fast**: to between 0.13 and 0.35 nats per token in 12 steps, most of it in the last three, where the 1.7B took 90 steps to reach 0.17.

Each lineage was then cloned into plain training and into the reward that favours the member's own direction, for 12 more steps at a third of the learning rate, and all eight clones were compared with the base model on 941 problems from the selection suite.

- **Training brought no accuracy.** The plainly trained clones are 0.9 points below the base model (interval −2.5 to +0.8). Their answers are two to three times shorter and almost never cut off. Where the base model had been losing answers to the token limit they gained (math +3, code +5); where it had not they lost (logic −4), and the lineage that shortened most lost 6 points.
- **A lineage's own direction is still a cost.** Against its plain sibling, the clone rewarded for its own direction moved further from the base model in all four lineages (by a third) and was 1.2 points less accurate (interval −2.9 to +0.8; lower in three lineages of four, and in all four on held-out problems of the training sources). This is the 1.7B result on a smaller scale, from a run a quarter as long.
- **Method did not move.** A trained member's correct answer uses a different method from the base model's in 3% of cases, against a floor of 2% between two answers of the base model itself, and the two arms do not differ. What the own-direction reward did change is that twice as many of its members' answers state a result without deriving it.

## What this says about the thesis

- **The caveat is answered, against the thesis.** The reason every amplification rule on the small model amplified manner was not the model's size. Manner is what varies between a model's attempts; method does not, at 1.7B, 4B or 27B.
- **Where a second method exists it has no reward to grow on.** On problems with one correct answer every correct method is paid the same, the default method is the more reliable one, and the alternative does not solve what the default fails. A preference among methods can drift but cannot be selected for.
- **The thesis needs tasks on which the method is a free choice with consequences**: open problems without a single right answer, scored by the quality of the result. A first census of such tasks found what single-answer problems lack: a model's own attempts differ in method in a quarter to three in ten pairs, they differ widely in score, and the method is part of the reason ([design/open-tasks.md](../design/open-tasks.md)).

## Caveats

- Method is judged by a model and checked by readers on samples; the judge's figures are upper bounds and the reader-scaled ones rest on a few dozen confirmed pairs per kind.
- All models ran with thinking disabled, as in all of this project's training. What a model does inside a hidden reasoning phase was not measured.
- Three task domains with single correct answers: math, unit-tested code, and multiple-choice or verdict logic.
- The training result is four lineages for 24 steps, with a learning rate that turned out too high for the first half; the comparison of the two arms cannot reach conventional significance across four lineages.
- Nothing here has been tested on the blind vault.

## Where the evidence is

The logbook for 28 and 29 November holds all figures, the reader checks and the incidents; the build specifications are in the developer notes.
