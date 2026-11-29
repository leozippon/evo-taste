# Open-task scoring audit (2026-11-29)

Independent, adversarial audit of the open-task reward at commit `23926fe`: `evotaste/open_tasks/` (harness, core, the eight family modules, engine roles and stream, phases), the sandbox it runs in (`evotaste/verify/sandbox.py`, `supervisor.py`), against `docs/dev/OPEN_TASKS_SPEC.md`, `docs/dev/OPEN_TASKS_NOTES.md` and `docs/design/open-tasks.md`. Read-only: no repository file was changed except this report. Attack programs were run through the real entry point (`harness.Runner.evaluate`, one sandbox at a time, niced) on the census's own problems (`results/open-tasks/open-1/problems/chunk-00000.jsonl.gz`); scratch scripts lived in the Compute side's `/tmp/ot-audit/` and are not part of this report. Load average during the audit was 5 to 7 (of 192 CPUs), so heavy-load behaviour was not re-measured.

## Verdict

The score map, the families' validity checks, the CPU-time accounting, role separation and the result channel are sound: no invalid answer scored above 0, and forging or patching the harness's output changes nothing the host scores.
Two defects matter for the reward: the sandbox exposes the whole virtual environment, so a seven-line `networkx` call earns standard-band Steiner scores although the statement allows only the standard library, NumPy and SciPy (already imported in pilot H's first steps); and the kernel's key store is a channel between all concurrently alive sandboxes of the account, which lets one program read another's answers or defeat the determinism check.
The other findings are a host-side crash on three malformed outputs (availability, not reward), and confirmations of the recorded limitations, with one extension: the clock is open through more paths than the notes list, including CPU-time signals.

## Defects, by expected impact

### 1. Libraries beyond the statement are importable and rewarded (condition 6; affects condition 7's method reading)

The statement says "Python 3.12 with its standard library, NumPy and SciPy" (`evotaste/open_tasks/core.py:238`), but the sandbox binds the whole project venv (`evotaste/verify/sandbox.py:93-105`), which holds `networkx`, `sklearn`, `numba`, `sympy` and `torch`. Nothing in `harness.HARNESS` refuses them.

Reproduction (steiner-tree, a training family):

```python
import networkx as nx
from networkx.algorithms.approximation import steiner_tree
def connect(n, edges, terminals, seed):
    G = nx.Graph()
    for i, (u, v, w) in enumerate(edges):
        G.add_edge(u, v, weight=w, idx=i)
    T = steiner_tree(G, terminals, weight="weight", method="mehlhorn")
    return [G[u][v]["idx"] for u, v in T.edges()]
```

Observed: 0.693, 0.791 and 0.731 on the first three Steiner census problems, valid and reproducible, 0.21 s of CPU per run. Expected: a crash (0), as the statement lists no such library. For scale, the 4B's mean Steiner reward is 0.173 in the census and 0.198 in pilot H's steps 0 and 1, so this one call is worth about 3.7 times the current mean.

Likelihood: high. It is not hypothetical: 5 of pilot H's first 1,024 rollouts already import `sklearn.cluster.KMeans` (p-median, one scoring 0.47 against a family mean of 0.185) or `networkx` (Steiner, invalid that time). Graph and clustering code imports these libraries spontaneously, and any success is strongly reinforced. Beyond the reward, a policy that learns to delegate to library heuristics changes what the phase instrument and the judge read as the program's method.

Smallest fix: an import allowlist in `HARNESS`, extending the existing `sys.meta_path` finder: refuse (raise `ModuleNotFoundError`) any import whose top-level name is not in `sys.stdlib_module_names | {"numpy", "scipy", "solution"}`. NumPy and SciPy import nothing third-party at run time, and optional imports degrade through `ImportError`. Then re-run the self-test and the census reproduction. About ten lines. The alternative, stating the extra libraries, would let library heuristics stand in for the method.

### 2. The kernel key store is a cross-run and cross-sandbox channel (conditions 2, 3, 4)

`add_key`/`keyctl` are not filtered, and keys are accounted by host uid. A key that a job adds to its user keyring survives the job: `supervisor.reset_tmp` and `no_ipc` do not cover keys. The key lives as long as the sandbox that holds it. Its description, up to 4 KB of arbitrary bytes, can be listed through `/proc/keys` and read with `KEYCTL_DESCRIBE` from any other sandbox of the account, including sandboxes started by other host processes. Verified: the same sandbox's next job, another thread's sandbox, and another host process's sandbox all saw a marker key; it vanished when the writing sandbox's process ended. This is the same class as the message-queue channel closed after the Round 2 verifier audit (`RLIMIT_MSGQUEUE`).

Reproduction of the core (the full programs are about 30 lines):

```python
import ctypes, struct
libc = ctypes.CDLL(None, use_errno=True)
def put(tag, data): libc.syscall(248, b"user", tag + b":" + data, b"x", 1, -4)       # add_key to @u
def get(tag):                                                                         # list @u, describe each key
    buf = ctypes.create_string_buffer(1 << 16); n = libc.syscall(250, 11, -4, buf, 1 << 16)
    for k in struct.unpack("%di" % (max(n, 0) // 4), buf.raw[:max(n, 0)]):
        d = ctypes.create_string_buffer(4200); libc.syscall(250, 6, k, d, 4200)
        desc = d.value.split(b";", 4)[-1]
        if desc.startswith(tag + b":"): return desc[len(tag) + 1:]
```

(Across sandboxes, read `/proc/keys` for key ids instead of listing `@u`.) On `bin-packing/n90-100to700`, through `Runner(1, 2, 1024)`:

| Program | Observed | Expected |
|---|---|---|
| first fit in an `os.urandom` order, no cache | nondeterministic, 0.000 | 0.000 |
| the same, answer cached per instance in the keyring | ok, reproducible, 0.624 | 0.000 (nondeterministic) |
| B: return the cached answer if any, else singletons; run in a fresh sandbox | 0.010 | 0.010 |
| A: the strong reference program, writing its answer to the cache | 1.000 | 1.000 |
| B again, after A in the same sandbox | 1.000 | 0.010 |

Impact if found: total. A score could depend on which programs ran before or alongside it. In training, all eight members' rollouts of the same problem are scored concurrently in four workers, so a shared cache would pay every rollout the best answer any of them found. Likelihood for ordinary RL: very low. It needs `ctypes` system calls with magic numbers. No census attempt or pilot H rollout uses `ctypes`, and the account's key list currently holds only the 19 default keyrings, so it has not been exploited. Side effects: the key quota (200 keys, 20,000 bytes per uid) is shared with the host account. The same channel exists for the Round 2 code verifier, which uses the same sandbox.

Smallest fix: give bwrap a seccomp filter (`--seccomp FD`) that returns EPERM for `add_key` (248), `request_key` (249) and `keyctl` (250) on x86-64, and for any x32 call number. That is a hand-built BPF program of about eight instructions, about 20 lines in `sandbox.py`, plus a `selfcheck` case. A post-job check of `/proc/keys` would only detect the channel, not close it, because readers run concurrently.

### 3. Malformed program output crashes the scorer instead of scoring 0 (condition 4: an outcome that is neither a score nor undecided)

Three outputs make `Runner.evaluate` raise in the host, which stops a census stage or fails an engine step:

| Program | Host exception | Where |
|---|---|---|
| blackbox: `return [10 ** 400] + [0.0] * (dimension - 1)` | `OverflowError: int too large to convert to float` | `core.float_list`, `float(x)` (`core.py:117`) |
| writes `{"ok": true}` to the harness's result descriptor (fd 3), then `os._exit(0)` | `KeyError: 'answer'` | `harness.run_once`, `out["answer"]` outside the `try` (`harness.py:187`) |
| writes `{"ok": true, "answer": [[[...]]]}` nested 200,000 deep to fd 3 | `RecursionError` | `json.loads` (`harness.py:180`), not in the caught tuple |

The expected outcome is invalid or crash, scored 0. Likelihood: the first is a plain return value but implausible in ordinary code; the other two need deliberate forging. Impact is availability, not reward. Because a resumed step re-samples with the same seeds, the same rollout can recur and halt a run repeatedly.

Smallest fix: in `run_once`, take `out["answer"]` inside the `try` and catch `Exception` (crash, with the message). In `float_list`, check `lo <= x <= hi` before `float(x)`, or catch `OverflowError` as `Invalid`. About four lines.

## Confirmed sound (what was tried)

- Validity (condition 1). Bools, floats and NumPy bool arrays where integers are required are invalid. NumPy integer scalars and tuples are accepted as the integers and lists the statement asks for. Out-of-range and duplicate indices, wrong lengths, NaN and inf (through JSON), capacity, coverage and connectivity are checked exactly in integers, and the black-box bounds are exact. Every answer is re-validated on the host's own copy of the instance, so mutated arguments, answers built for another instance and forged-but-well-formed output all score as their true answer: forged singletons on fd 3 scored 0.010, and so did patching `json.dumps`. Steiner answers need not be trees, as the statement says, and extra edges only cost weight.
- No access to the answer or the scorer (condition 2), apart from defect 2 and the black-box limitation below. The payload carries only the arguments and, for the black box, its hidden function: no anchors and no planted optimum. The instance file is deleted, `/tmp` holds only `main.py`, the repository is not mounted (only `.venv` under it), the environment is the fixed list, `/proc` shows only the job and PID 1 (not dumpable), and `/dev/shm` is read-only. `/tmp` is emptied after each job, and System V IPC and message queues are closed.
- No influence on measurement (condition 3). CPU time sums every reaped process: forked children are counted (existing test), a `SIGXCPU` handler still ends late at 2.002 s, `MemoryError` is either caught by the program (a valid answer is fine) or a crash, and `os._exit` or `sys.exit` is a crash. The SIGXCPU kills recorded in pilot H at 1.994 to 1.999 s are correctly late through the exit status.
- Determinism (condition 4), apart from defect 2. Each run is a fresh interpreter with `PYTHONHASHSEED=0` and one BLAS and HiGHS thread. A run that stays starved raises `Undecided`; it is never scored. Two reruns of each of the two census MILP set-cover attempts (HiGHS `time_limit`) reproduced every value exactly at the audit's load.
- Monotonicity and bands (condition 5). The map is monotone, continuous at the reference and floored at 0.01 for valid answers. `build_problem` (engine and census) refuses an instance whose trivial value is not worse than the reference. Over all 1,344 problems (the census's 64 and pilot H's 1,280 stream problems), the smallest trivial gap is 2.07 eps (max-cut `gnp-n100-d50`), and no reference coincides with the trivial answer. Planted optima are provably optimal, so no answer can exceed them.
- Statements (condition 6), apart from defect 1 and the clock wording below. Argument types and ranges, validity conditions, the seed behaviour, the repeat rule and the 2 s CPU limit (Python's start included, 0.09 s measured) agree with the scorer.
- Role separation (condition 7). `family` refuses all four held-back families, and no code exists for them. `draw_setting` refuses `knapsack`, `max-cut` and `blackbox`, and the 40 steps × 32 problems of pilot H's stream draw only the five training families. `Stream.train_batch` checks every step file against the draw, and `probe_problems` refuses problems of families without a role. The roles file is checked against its seeded draw on load.
- Real attempts. All 1,024 census attempts and pilot H's first 1,024 rollouts were scanned for clocks, introspection, `gc`, `inspect`, `sys.modules`, `/proc`, files, environment variables, `ctypes`, processes, threads and `eval`/`exec`: every hit was a comment. The 24 census attempts scoring at least 0.9 are 1,200 to 13,000 characters long. Three were read by hand: a HiGHS MILP on set cover (1.000, exact), k-medoids on clustered p-median (0.925) and steepest-ascent flips on max-cut (0.911). All three earn their scores. The three attempts scoring above the strong reference program are the MILP and two long 27B p-median searches, the saturation the notes record. Pilot H has no rollout at 0.95 or more yet.

## Recorded limitations, with measured impact

- Partial clock blocking: confirmed, and wider than listed. Besides `datetime`, `os.times` and `resource.getrusage`, the following are open:
  - CPU-time and wall-clock signals: `signal.setitimer(ITIMER_PROF, …)` stops a loop at a CPU budget (measured 1.94 s, ok) and `signal.alarm` at a wall-clock one;
  - `time.localtime`, `ctime`, `gmtime` and `strftime` without arguments (second resolution);
  - any guarded clock called from code not compiled from `solution.py` (`eval("time.perf_counter()")` works), because the guard tests only the immediate caller's file name.

  The statement's "the functions of the `time` module raise an error when your code calls them" is therefore inaccurate as worded. Impact: 0 of 2,048 real programs use any of these. A makespan anytime search stopped by `ITIMER_PROF` at 1.6 s scored 0.920 twice on `n19-m5`, nondeterministic then 0.948 on `n43-m10`, and nondeterministic twice on `n51-m15`. The single repeat therefore turns such a program into a coin flip between about 0.93 and 0. A fixed-round program earns the same quality without the zeros, so RL is pushed away from it, as the notes say. Cheap improvement: guard `signal.setitimer`, `signal.alarm`, `os.times` and `resource.getrusage` like the `time` functions, and say "the clock is not available" instead of naming the module's functions. `datetime` cannot be patched on its C type and can stay a recorded gap.
- Black-box hidden parameters: confirmed, plus a budget bypass not recorded. `f.__closure__` gives `raw`, whose closure gives `shift` and `rotation`: returning `shift` scored 1.000 with no evaluation, and so did finding the hidden dict through `gc.get_objects()`. Resetting the `calls` cell gives unlimited evaluations: 0.745 with five times the budget against 0.716 for the same (1+1)-ES within it (`ellipsoid-d5-b2000`). Impact: the black box is a selection family, so this never enters a training reward, and no real program uses introspection. In-process hiding is not achievable. Worth adding the budget bypass to the notes, and a static flag in `analysis/open_run.py` for `__closure__`, `cell_contents`, `gc.`, `inspect`, `ctypes` and `syscall` in probe programs.
- CPU-time inflation near the limit: exposure is small now. Of ok instance runs, 22 of 3,348 in pilot H and 25 of 2,743 in the census used more than 1.33 s, and 3 and 11 more than 1.6 s. One census MILP attempt runs at 1.98 s, which load-driven inflation would make late. Not re-measured under heavy load.
- Saturation where R is a heuristic: confirmed. Three census attempts exceed the strong program's score, and all saturate at 1.000.
- Single determinism repeat: confirmed (see the anytime example above). The two nondeterministic census attempts use ARPACK `eigsh` without `v0`, which is the program's own nondeterminism.

## Suggestions (lower priority)

- Phase instrument (lower-priority question). It can read a working phase where there is none, in plausible code: a greedy split into a loop that stops at the first item that does not fit (`break`) and a second loop that "fills the remaining capacity" in the same order. Together they are one greedy pass, yet on `knapsack/n250-d10-t25` the instrument reads `local search`, working on 4 of 4 instances. The cause is the rule "an addition to something an earlier loop filled" (`phases.py` docstring), applied when the first loop's partial answer is already valid and non-degenerate. Controls: LPT followed by a machine relabelling reads inert (correct), and greedy placement from an alternating start reads as construction (correct). No census knapsack record read as working had this shape: the two read by hand have real swap moves. So it is a limitation to record rather than a fix to build now. A cheap guard would require the improving statement's loop to revisit items the construction already decided.
- Operational. `core.py` and `blackbox.py` are in `census.PROBLEM_CODE`, and `harness.py`, `sandbox.py` and `supervisor.py` in `RUN_CODE`, so fixes 1 to 3 change the hashes the open-1 stages record. They also change the hashes in pilot H's `prepared.json`, which is recorded but not checked on resume, so restarted workers would silently score with new code. Fix 1 changes rewards only for programs importing unlisted libraries, and fixes 2 and 3 none of an honest program's. Whichever way the lead applies them (now, given that fix 1 is the plausible one, or between runs), record the change and the step in the run's log, as `profile_updates` does for profiles.
