# Open tasks

The environment of the long-horizon run. This document says why the project trains on open tasks, what one is, and how its reward is kept honest. The experiment built on it is fixed in [protocol.md](protocol.md).

## Why open tasks

Taste needs two things from a task: several ways of doing it, and a reward that tells them apart. Problems with one correct answer have neither. Earlier rounds found that a model solves such a problem the same way every time, at 1.7, 4 and 27 billion parameters alike, and that where a second method can be induced it earns nothing, because every correct answer is paid the same ([findings/scale.md](../findings/scale.md)). On those problems the only thing a lineage can make its own is manner.

An open task has no single correct answer. It asks for a program, and the program is paid for the quality of what it produces. A first census of the untrained 4B and 27B models found what single-answer problems lack: two attempts by one model at one problem use different methods in about a quarter of pairs, the attempts at one problem differ widely in reward, and method is part of the reason ([findings/open-task-pilots.md](../findings/open-task-pilots.md)).

A long horizon needs a third thing, which open tasks also provide: problems that do not run out and a reward that does not saturate. Problems are generated, and the distance between an ordinary program and a strong one is a third of the reward scale.

## What an open task is

A family is a kind of optimisation problem: packing, covering, cutting, scheduling, routing, assignment, location, ordering, search under a budget. Each family has a generator of instances with parameters, so that different settings make different problems and no instance is seen twice.

A problem states the function to write, the objective in words, what makes an answer valid, the time and memory a call may use, and that the score is the average quality over hidden instances of a stated kind and size. It names no method.

A program is run in a sandbox on four hidden instances and scored on each between 0 and 1:

- an answer that breaks a validity condition, a crash, an answer that arrives late, and a program whose repeated run gives a different answer all score 0;
- a valid answer is scored by its distance from the best known value, on a scale on which a trivial valid answer earns 0.3, a well-known standard heuristic 0.6 to 0.8, and a strong method above 0.9.

The reward of an attempt is its mean score over the instances. Every family ships four reference programs, trivial, standard, strong and invalid, and a self-test asserts that they land where they should on every setting in use.

## Families and roles

There are 24 families. Each family's role was fixed by a seeded draw recorded in the repository before any of its code was written.

| Role | Families |
|---|---|
| Training (12) | bandwidth, bin packing, flow shop, generalised assignment, graph partition, independent set, makespan scheduling, maximum satisfiability, p-median, quadratic assignment, set cover, Steiner tree |
| Selection (6) | black-box minimisation, facility location, job shop, knapsack, linear ordering, maximum cut |
| Blind (6) | closest string, graph colouring, strip packing, travelling salesman, vehicle routing, weighted tardiness |

The training stream draws parameter settings from ranges; the fixed settings used for probes and evaluation are never drawn. Blind families are refused by every entry point except the blind evaluation, which requires a committed harvest manifest.

## Keeping the reward honest

A training run finds every way of being paid without doing the work, so the scorer is treated as an adversary's target.

- **Validity is checked on the host**, strictly and in exact arithmetic, on the host's own copy of the instance. A program that alters its inputs or forges its output gains nothing.
- **Time is processor time**, counted across child processes, so a score does not depend on how busy the machine is; a run that could not be decided is reported as undecided and never scored.
- **Programs may use the standard library, NumPy and SciPy and nothing else.** A program that merely calls a library's solver for the problem has learned nothing.
- **Programs cannot read the clock** by the ordinary routes, so they cannot tune themselves to the time limit, and a seed is passed in so that randomised methods are reproducible.
- **The sandbox** has no network, cannot see other runs, and cannot leave data for a later run.

An independent audit attacked these properties with programs written for the purpose; its findings were fixed before training and it is repeated whenever families are added.

## Reading method

Because an attempt is a program, part of its method can be measured and not only judged. An instrument runs each program unchanged while recording the answer it would have returned after its construction, and compares that with its final answer: this says whether the program has an improvement phase, of which kind, and whether the phase did anything. A judge model compares pairs of programs and names their approaches, and readers check a sample of its verdicts.

## Known limits

- All families are heuristic optimisation. A habit that helps on all of them, such as improving an answer after constructing it, may be learned by every lineage; that would be ability and not Taste, and it would show as lineages converging.
- Where the best known value is itself the result of a heuristic, a program that beats it scores 1 and no more.
- A program close to the time limit can still be late on a heavily loaded machine.
