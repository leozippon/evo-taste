# Project log, 29 November 2026

## Approaches census

The last inference-only measurement of the method census (`evotaste/approaches.py`; report `results/method/method-2/approaches/analysis/report.txt`). 600 of the 1,800 items, drawn by domain only (math 300, code 180, logic 120). Each model is shown the plain problem, asked to name up to three different methods without solving, and then solves the problem by each named approach, one sample each; no solution is ever shown. The judge is the same as in the method census, so its "different" is generous by about the same factor (readers confirmed 38% overall, 53% in code); the reader sample of this stage has not been labelled.

| | 1.7B | 4B | 27B |
|---|---|---|---|
| Approaches named per problem | 3.0 | 3.0 | 2.9 |
| Accuracy by a named approach, against plain attempts | 0.409 against 0.400 | 0.669 against 0.692 | 0.697 against 0.731 |
| Difference | +1.0 (−1.1 to +3.2) | −2.3 (−3.9 to −0.6) | −3.4 (−5.2 to −1.9) |
| Problems with two correct guided solutions judged different | 2.5% | 9.7% | 24.2% |
| — math | 1.3% | 4.7% | 14.3% |
| — code | 5.6% | 23.9% | 49.4% |
| — logic | 0.8% | 0.8% | 10.8% |
| Guided solutions that mention having been told an approach | 1.6% | 15% | 30% |

- For the 27B the first approach it names is the method of its plain attempt in 84% of math problems, 69% of code problems and 96% of logic problems: the default method is what it thinks of first.
- Solving by a named approach costs the larger models 2 to 3 points on average, 6 to 7 on problems they have mastered (some named approaches do not work), and gains nothing reliable on their sweet-spot problems (+4, interval −2 to +10, for the 27B).
- Really different correct solutions to one problem can be had from the 27B for about half of the code problems by the judge's count, perhaps a quarter by a reader's, and for few math and logic problems (14% and 11% by the judge, a third of that by a reader).
- Without a solution shown, 70% of the 27B's guided solutions read as ordinary answers, against 19% of its alternatives in the smoke run.

Together with the method census and the rescue census, the inference-side picture at three sizes is complete:

1. Of its own accord a model solves a problem the same way each time: two correct attempts differ in method in 1 to 3% of cases at 1.7B, 4B and 27B alike.
2. Models sixteen-fold apart in size use the same method more than nine times in ten.
3. Size adds the ability to produce another method when asked. At 27B it exists for about half of code problems and for a small minority of math and logic problems.
4. Another method is not a better one: solving by a self-named approach is slightly less accurate than the default, and after a failed attempt a different method does no better than a fresh plain attempt.
5. Being shown one's own failed attempt costs 12 points at every size.

For the thesis this means that training on a model's own attempts has no variation of method to select from, whatever the size up to 27B; that the variation of method which can be induced lives in code; and that inducing it has no accuracy to gain on these problems, where every correct method earns the same reward.

## Pilot G, phase 1

The four parents reached step 12 between 00:30 and 01:30. The base model's evaluation for the method comparison (`g24base`, 941 selection items, two samples) was started on GPUs 2 and 7 at 00:44, in the gap before phase 2.
