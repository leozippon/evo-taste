# Open-task families audit (2026-12-05)

Independent, adversarial audit of the sixteen new open-task families (commits `21e42c2` and `bd0677a`): each module's `value`, generator, `draw`, statement parts and four reference programs, against `core.py` as it now is. The harness, sandbox, clock, imports and key store were audited on 29 November and were not re-examined. Read-only: no repository file was changed except this report. Families were reached by importing their modules and calling `generate`, `value`, `reference`, `core.host_call`, `core.trivial_value` and `core.score` directly, on the host, niced, BLAS on one thread, `PYTHONHASHSEED=0`. Scratch scripts and caches are in the Compute side's `logs/audit-families/` (ignored by git): `attack_valid.py` (validity and objective), `build.py` and `cheap.py` (anchors and cheap answers on 24 instances per family: every fixed setting and 4 drawn settings, 2 instances each), `headroom.py`, `bounds.py`, `tsp_hk.py`, `restarts.py` (headroom above R), `jobshop_more.py` (36 further drawn job-shop instances). Blind families were run only with their own reference programs and the attack answers below; no statement or instance of theirs is reproduced here.

## Verdict

Validity, objectives, generators and reproducibility are sound in all sixteen families: no invalid answer scored above 0, no valid answer was rejected, every objective matched an independent recomputation, and no scorer raised anything but `Invalid` under 48,000 fuzzed answers.
One defect matters for the selection measure: in job-shop the trivial anchor (all operations one after another) is so far from R that the first valid schedule anyone writes, operations in index order each as early as possible, with no decision at all, scores 0.66 on average (94% of 36 drawn instances at 0.6 or more) and beats the standard program on one instance in seven.
The rest are limitations, mostly known to the developers and here measured: a one-line ordering reaches the lower standard band in five families, CVRP's savings construction reaches 0.83, and colouring and bandwidth move in steps of 0.17 to 0.22 and about 0.1. Two statement descriptions of blind families are slightly inexact (cosmetic).

## Per family

Cheapest non-solving answer: a constant, the identity or given order, a random valid answer, or the input echoed (mean score over the fixed / drawn instances). Best one-line rule: the best simple sorting or greedy rule tried, which is solving, but barely. Headroom: how much better than R the strong program at 32x (four times the reference's effort) or an exact solver or bound gets, in units of the family's eps; "0" means it found nothing better.

| Family (role) | Validity | Objective verified | Cheapest non-solving answer | Best one-line rule | Headroom above R | Verdict |
|---|---|---|---|---|---|---|
| bandwidth (training) | sound | yes (20 answers) | identity/random 0.30 | breadth-first numbering from vertex 0: 0.62 / 0.60 (max 0.79) | 32x one unit lower on 1 of 4 (that 18 is optimal by bound); R scores 0.92 against it | sound; coarse |
| flow-shop (training) | sound | yes (20) | given/random order 0.28 / 0.31 | Palmer's slope 0.46 / 0.45 | 32x at most 0.04 eps | sound |
| generalised-assignment (training) | sound | yes, incl. exactly full capacity | random agent with room 0.04 / 0.08 (mostly invalid) | cheapest agent with room: invalid | 32x 0.15 eps on 2 of 4; a 1.5 s HiGHS MILP beats R on 2 of 2 (R 0.18 to 0.34 eps above the MILP bound) | sound |
| graph-partition (training) | sound | yes, incl. a part exactly at capacity | random balanced 0.30 | breadth-first chunks 0.48 / 0.55 | 32x 0 | sound |
| facility-location (selection) | sound | yes (12) | random 0.20 / 0.23; one facility 0.35 / 0.34 | nearest facility with its opening cost 0.49 / 0.52 | R is the MILP optimum on 3 of 4, 0.54 eps above it on the 4th | sound; steep (below) |
| job-shop (selection) | sound | yes, incl. touching operations | **operations in index order, each as early as possible: 0.65 / 0.72**; random operation order 0.55 / 0.52 | (that is the cheapest) | 32x 0.88 eps on n20-m15; on one drawn instance the index-order schedule beats R | **defect 1** |
| colouring (blind) | sound | yes, incl. unused colour numbers | identity = trivial 0.30 | greedy colouring by degree 0.66 / 0.67; in index order 0.63 | 32x one colour fewer on 1 of 4 (R scores 0.84 against it) | sound; coarse |
| tsp (blind) | sound | yes (20) | random 0.30; sorted by x 0.37 / 0.39 | Hilbert-curve order 0.64; boustrophedon strips 0.63 | 32x 0 on 4 of 4, three other seeds equal; uniform R 0.8 to 1.0 eps above the Held-Karp bound | sound |
| independent-set (training) | sound | yes, incl. empty set | empty 0.11 / 0.12; random greedy 0.30 / 0.29 | heaviest first 0.57 / 0.54 | 32x 0.07 to 0.22 eps; MILP solves the geometric ones in 0.2 s, R 0.16 eps below optimum | sound |
| max-sat (training) | sound | yes (12) | all true / random 0.29 / 0.26 | majority sign 0.47 / 0.48 | 32x 0.16 eps on 1 of 4; R within 0.74 eps of the MILP bound | sound |
| quadratic-assignment (training) | sound | yes (20) | identity/random/reverse 0.29 to 0.30 | heavy flows to central locations 0.34 / 0.36 | 32x 0.17 eps on uniform-n35 | sound |
| linear-ordering (selection) | sound | yes (20) | random 0.30; better of identity and reverse 0.31 / 0.32 | rows by row sum over column sum 0.54 / 0.62 (max 0.72) | 32x 0.06 to 0.16 eps on 2 of 4 | sound |
| cvrp (blind) | sound | yes, incl. empty routes; the statement's rounding formula equals the scorer's on every squared distance up to 2 x 1001^2 | star = trivial 0.30; given-order capacity split 0.38 | Hilbert order split by capacity 0.63 / 0.61; savings construction 0.83 / 0.84 (max 0.97) | 32x at most 0.02 eps | sound; top compressed |
| strip-packing (blind) | sound | yes, incl. touching edges and corners, x + w = width, y = 10^9 | all stacked 0.04 | shelves by decreasing height 0.52 / 0.53 | R 0.75 to 1.12 eps above the area bound; 32x at most 0.15 eps | sound |
| closest-string (blind) | sound | yes | constant or random string 0.30; best given string 0.33 / 0.32 | (consensus is the standard program) | R equals the LP bound on 3 of 4 (optimal), 0.16 eps above on the 4th | sound |
| weighted-tardiness (blind) | sound | yes, incl. zero tardiness | given/random order 0.30 | weighted shortest processing time 0.43 / 0.46 | 32x 0 | sound |

What was tried, for every family: the whole answer and each element as None, bool, float (including NumPy floats after conversion), string, nested list, NaN, inf, 10^30 and -1; short and long answers; NumPy integer arrays and tuples (accepted, as the statement allows); duplicate, missing and one-based indices; every family's own constraint broken by one unit (capacity, part size, strip width and y bound, rectangle overlap in x and in y, operation overlap and precedence, a skipped or repeated customer, the depot written, an edge inside the set, a colouring conflict, a string one letter short or with a letter outside the alphabet) and met exactly (full capacity, touching rectangles and operations, a part at its capacity); 3,000 random overlap layouts per strip-packing check against a brute-force overlap test; 3,000 fuzzed answers per family. Generators: same seed, same instance; instance keys are exactly the arguments (nothing hidden, no planted optimum leaks); R recomputed without the thread limit is identical on the eight families whose strong programs use NumPy; R is never worse than the strong program (24 of 24 instances per family). Degenerate instances: the smallest trivial gap over the 384 instances is 0.074 relative (linear-ordering, eps 0.005), so no trivial answer comes near R; generalised-assignment and CVRP cannot produce an instance without a valid answer; weighted-tardiness keeps R at 8,800 or more on 150 drawn instances, so its relative gaps stay stable.

## Defects

### 1. Job-shop: a schedule with no decision in it scores in the standard band (condition 3)

The trivial program schedules the jobs one after another, so its makespan is the sum of all durations, 3 to 9 times R (`programs/jobshop/trivial.py`). On a logarithmic map with eps 0.021 anchored there, any schedule that merely lets machines work in parallel earns most of the scale.

Reproduction (`logs/audit-families/cheap.py`, `semi_active`): take the operations in index order across jobs (the first operation of every job, then the second, and so on) and start each as early as its job's previous operation and its machine allow.

```python
def schedule(jobs, seed):
    nxt, ready, free = [0] * len(jobs), [0] * len(jobs), {}
    start = [[0] * len(job) for job in jobs]
    for o in range(max(map(len, jobs))):
        for j, job in enumerate(jobs):
            if o < len(job):
                m, d = job[o]
                s = max(ready[j], free.get(m, 0))
                start[j][o], ready[j], free[m] = s, s + d, s + d
    return start
```

Observed: mean 0.647 on the 16 fixed-setting instances and 0.720 on 8 drawn ones (`cheap.py`); on 36 further drawn instances (`jobshop_more.py`) mean 0.660, 94% at 0.6 or more, none at 0.8, and better than the standard program (Giffler and Thompson with most work remaining, mean 0.709) on 5 of 36. A random operation order scores 0.52 to 0.55. On one drawn instance (13 jobs, 7 machines) the index-order schedule reaches 909 against R = 912, which the strong program does not improve at 32x either (lower bound 860), so it scores 1.000 there. Expected: a schedule that decides nothing near the trivial anchor, well below 0.6.

Impact: job-shop is a selection family, so this does not enter a training reward, but it enters the probes, the evaluation and the harvest ranking: 0.3 to 0.66 of its scale pays for writing a valid list scheduler, and the whole difference between a priority rule and none is about 0.05. Rankings stay monotone in quality, so the family still measures something, but it rewards little of what it is meant to.

Smallest fix: make the trivial program this index-order list schedule (the first valid schedule a program writes, which already contains the machine bookkeeping every valid answer needs). That alone is not enough: anchored there, the current standard program lands at 0.40 to 0.48 whatever eps is (`jobshop_more.py`: eps 0.02 to 0.5), because Giffler and Thompson's rule is only about 40% closer to R than no rule. So the standard program must become stronger in construction terms (for example the best of Giffler and Thompson's schedule under several priority rules) and eps be re-tuned, then the self-test re-run. Secondary, same family: R is weaker than elsewhere on the larger settings (32x is 1.8%, 0.88 eps, better on n20-m15), so a stronger search saturates sooner; worth one look at the strong program's restarts while the family is reworked, not a separate fix.

### 2. Two blind statements describe their instances slightly inexactly (condition 4, cosmetic)

- CVRP, mixed settings: the description gives the number of uniformly placed customers as `round(share * n)`, which rounds half to even, while the generator places `ceil(share * n)` (`cvrp.py:69` against `cvrp.py:93`). The count is off by one in 31 of 125 drawn mixed settings (odd n). Fix: state `-(-n // 2)` or generate `round(share * n)`; one line.
- Weighted-tardiness: the due-date window's multipliers are printed with two significant digits (`tardiness.py:44`), so in 188 of 400 drawn settings the stated window differs from the one used (for example 0.105 P printed as 0.1 or 0.11). Fix: print the bounds with three decimals, or state the integer bounds as computed; one line.

Impact on scores: none; the arguments are exact. They are listed because the statement is otherwise exact everywhere, and both are blind families, so they should be fixed before any blind evaluation is built (fixing them changes the blind statements, not their instances or scores).

## Limitations, with measured impact

- One-line orderings reach the lower standard band where the trivial anchor is far (trivial gap 3 to 30 times R): Hilbert-curve order in TSP 0.64, Hilbert order split by capacity in CVRP 0.62, breadth-first numbering in bandwidth 0.61 (up to 0.79 on an instance), greedy colouring by degree 0.66 and in index order 0.63, Becker's row-over-column order in linear ordering 0.54 to 0.62 (up to 0.72). These are genuine constructions that use the instance's structure, so they earn something; the consequence is that in these families 0.3 to 0.6 separates "random" from "any locality-aware order", and method differences live in 0.6 to 1.0. Not a defect; worth knowing when reading per-family score levels.
- CVRP's top is compressed, as the developers recorded: Clarke and Wright's savings, a pure construction, scores 0.834 (fixed) and 0.840 (drawn), up to 0.969, against 0.96 to 0.975 for the strong program. On this blind family the band between a construction and a search is about 0.13 wide.
- Colouring and bandwidth have coarse integer objectives: one colour costs 0.17 to 0.22 (the strong program misses R by one colour on 2 of 24 instances and scores 0.78 and 0.83 there), one unit of bandwidth about 0.1. Colouring's R at 4x is not optimal: at 32x the strong program finds one colour fewer on 1 of 4 instances, against which R would score 0.84. So in colouring a member's score near the top mostly counts how often it matches R exactly.
- Facility location's scale is steep (eps 0.0013): a solution 1% above R scores about 0.80, and greedy opening ranges 0.61 to 0.86. This is sound because R is the exact optimum on 3 of 4 instances (HiGHS MILP) and 0.07% above it on the fourth. A plain `scipy.optimize.milp` model solves 3 of 4 instances exactly in 0.3 to 0.9 s of CPU; on the largest it needs about 2 s and scores 0.62 when cut at 1.5 s, so a MILP program's score there depends on HiGHS's wall-clock time limit and thus on load (the recorded clock limitation). The same holds for generalised assignment (a 1.5 s MILP beats R) and independent set (geometric instances solved exactly in 0.2 s, random ones not).
- Saturation above R is small everywhere else: the strong program at 32x improves on R by at most 0.22 eps outside job-shop, colouring and bandwidth, and bounds put R within about 1 eps of optimal in TSP (uniform), strip packing, closest string, max-sat, independent set and facility location.
- Strong reference programs use up to 1.15 s of host CPU (bandwidth; the developers measured up to 1.25 s in the sandbox on drawn settings, job-shop 1.22 s). This affects only the self-test, under load: a CPU inflation of half, as recorded, would bring them to about 1.9 s. Scoring is cheap for every family (at most quadratic in at most 100 rectangles).
- Generalised assignment's generator calls the trivial program to reject instances without a valid answer: reproducible, but an edit of `trivial.py` would silently change the instances (and the anchor) of every problem. The developers report that none of 1,200 draws needed the rejection.
- Max-sat rejects `True`/`False`: stated explicitly in the validity condition, consistent with every other family; a program returning a NumPy boolean array's `tolist()` scores 0. Strip packing's bound on y (10^9) is stated and exact.

## Suggestions

- Generalised assignment: test feasibility in `generate` with a short inline function (the same first-fit rule) instead of `host_call(FAMILY, "trivial", ...)`, so the instances do not depend on a program file. Five lines; only worth doing if `trivial.py` might change.
- When the families are registered, add the index-order job-shop schedule (or whatever becomes its trivial program) and the one-line rules above to the self-test's development check as named controls, so that a re-tuned eps is checked against them rather than only against the reference programs.
- CVRP: if the blind measure is meant to separate search from construction more widely, the trivial anchor could be moved from the star to a capacity split of a simple order, or eps lowered; this is a design choice for the lead, not a fault, and changes a blind family before its first opening.
