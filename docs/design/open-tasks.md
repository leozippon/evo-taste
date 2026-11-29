# Open tasks

A proposed third environment. Rounds 1 and 2 trained on problems with one correct answer. This document gives the reason for leaving them, what an open task is, and the first pilot. Nothing here has been trained yet.

## Why

The project looks for Taste: a way of reasoning that a lineage settles on, that differs from lineage to lineage, and that carries over to unfamiliar tasks. On problems with one correct answer the evidence of Round 2 and of the larger-model stage closes that road ([findings/round-2-pilots.md](../findings/round-2-pilots.md), [findings/scale.md](../findings/scale.md)):

- A model solves such a problem the same way every time, at 1.7B, 4B and 27B alike. What varies between its attempts is manner, and manner is all that any amplification rule amplified.
- Where a second method can be induced, it earns nothing: every correct method is paid the same, and the default one is the more reliable.

So on these problems there is neither variation of method to select from nor a reward that could select it. Both are properties of the tasks, not of the models or of the training rule.

## What an open task is

A problem that asks for a program and has no single correct answer. The program is run on hidden instances and scored between 0 and 1 by the quality of what it returns; any valid program earns something and better ones earn more. The first families are heuristic optimisation problems: packing, covering, cutting, scheduling, clustering, network design, search under a budget. Each family has a generator, so problems and instances are unlimited, a strict validity check, and a score normalised between a trivial valid answer and a strong reference.

A census of the untrained 4B and 27B models on 64 such problems found what single-answer problems lack:

| | Single-answer problems | Open tasks |
|---|---|---|
| Two attempts by one model use different methods | about 1% | a quarter to three in ten |
| Attempts at one problem differ in reward | right or wrong | widely: best of eight 0.64 to 0.80 against a mean of 0.40 |
| A different method earns a different reward | no | yes for the 4B; unclear for the 27B |
| Two models use different methods | 3 to 7% | about half |

The difference that matters most is not specific to a problem: whether a program stops at a simple construction rule or goes on to improve its answer by search. Most attempts stop; those that go on score higher where the improvement works, and it often does not work. A habit of that kind is a candidate for Taste in the project's sense, because it is a choice of method, it is rewarded, and it means something on a family of problems the model has never seen.

## What stays and what changes

The paradigm is unchanged: members train independently on their own attempts, nothing pulls them back to the base model, weak members are tolerated, and the best are harvested on tasks none of them trained on, behind a blind line. The engine, the update rules and the instruments of Round 2 carry over.

What changes is the task and the reward. The reward is graded, so two valid programs for one problem are told apart. A member trains on some families, is compared on others, and a third group of families is held back from every model for the blind test: four families were set aside by a seeded draw before any of their code was written.

Because an attempt is a program, method can be read mechanically as well as by a judge: which construction, whether there is an improvement phase, of which kind, and whether it does anything.

## First pilot

The 4B model, which trains on a single card at a few minutes per member and step. Six lineages from the bare model under plain training, on five of the eight open families, compared on the other three.

1. **Does training raise the score, and does the gain carry to families not trained on?** This is the condition for anything else.
2. **Do lineages come to differ in method**, in particular in whether and how they improve an answer, and does a lineage's habit show on the unseen families?
3. **Is the habit inherited?** Clones of a lineage against unrelated lineages.
4. **Does the reward that favours a member's own direction now amplify method**, where on single-answer problems it amplified manner?

If the first two hold, a population run on open tasks is the test the thesis has been waiting for, and the task families have to be multiplied first: eight are enough for a pilot and too few to harvest on.

## Limits known in advance

- All families so far are heuristic optimisation. Taste there may be one habit, improving after constructing, that every lineage learns; that would be ability, not Taste, and the pilot will show it as lineages converging.
- The 27B loses a quarter of its attempts to the token limit on these tasks, so its first lesson would again be to finish.
- Scores depend on a time limit, which is enforced in processor time; a program close to the limit can still be late on a loaded machine.
