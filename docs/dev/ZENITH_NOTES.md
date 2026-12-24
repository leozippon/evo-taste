# Zenith notes

Internal notes on running EvoTaste on the Zenith GPU platform as low-priority batch jobs: what the platform gives, how the code, the environment and the weights get there, how programs are sandboxed without namespaces, and the procedure. Everything goes through `compute zenith ...` on the Compute side, and the platform wrapper's own rules (`~/compute/zgca-zenith/README.md`) are binding. The facts were verified on 21 December 2026 against API 4.25.0.

## The platform

| | Development machine | Job |
|---|---|---|
| GPU | A100-SXM4 80 GB, driver 535.129.03 (CUDA 12.2) | the same offerings, 1, 2 or 4 cards |
| Image | `pytorch:2.9.1-cu13.0.3-py3.12-ubuntu24.04` (preset) | the same image |
| Host | 112 CPUs (Xeon Platinum 8362), 227 GB RAM, kernel 5.4 | 128 CPUs, the same kernel |
| User | root, no namespaces, no CAP_SYS_ADMIN | the same: root, `CapEff 00000000a80425fb`, `Seccomp 2`, `unshare` refused |
| Storage | `/personal_fast_storage` (ours), `/public_fast_storage`, `/public-dataset` (read-only) | personal storage and `/public-dataset` mounted |
| Memory disks | `/dev/shm` a 159 GB tmpfs, `/` a 20 GB overlay | `/dev/shm` a 172 GB tmpfs, `/` an overlay with 926 GB free |
| Cost | one card-hour per hour from the weekly 168 | low priority: free |

Neither `/` nor `/dev/shm` survives the container. `/personal_fast_storage` has a hard 100 GiB quota shared with the account's other projects. Writing beyond it fails with errno 122, and `df` does not show it. Everything of this project lives under `/personal_fast_storage/evo-taste/`, and nothing is ever written to `/public_fast_storage`.

A CUDA 13 build of torch sees the GPU only with the image's forward-compatibility libraries first: `LD_LIBRARY_PATH=/usr/local/cuda-13.0/compat`. The machine reaches the PyPI mirrors of Aliyun, Tencent, Huawei Cloud, SJTU and BFSU, the platform's own mirror (`mirrors.ivolces.com`, which lacks most of `uv.lock`'s recent releases), `modelscope.cn`, `hf-mirror.com` and npmmirror. It does not reach pypi.org, files.pythonhosted.org, GitHub or download.pytorch.org. SSH sessions to the machine drop now and then, more often while it downloads, so long work runs in tmux there.

## Machines and sessions

Personal storage can be reached only through a running development machine. We have two. One is the A100 setup machine, at one card-hour per hour. The other, since 24 December, is `evotaste-sync`, a CPU machine of the C3A offering with 8 vCPUs and 16 GB, at 0.1 card-hour per hour. It mounts personal storage too and serves copies and storage measures. A low-priority job uses no card-hours, but a running machine always does.

`zenith.py machine NAME --offering ID --hours H` creates a machine. `new_machine.sh NAME OFFERING HOURS` does the same and also runs its first session.
- The tool checks the offering's admission every 15 minutes. That route is read-only and needs no idempotency key.
- On the first `allowed`, it creates the machine once, with `storage_mode: auto` and the standard class.
- The ledger records the creation before it is sent. The tool refuses a name the ledger already records.

The C3A offering answered `blocked` (`insufficient_cpu_capacity`) at 51 checks between 22:48 UTC on 23 December and 10:26 on 24 December. A creation sent without a check at 22:45 was refused before dispatch with HTTP 409. At 10:41 the check answered `allowed`, and the creation settled within 10 s. After that, the machine list did not show the new machine for more than a minute, so the tool reads the ID from the instance record that the operation links to. The machine runs from its creation and was `RUNNING` 3.5 minutes later, so `new_machine.sh` arms the stop timer at once. Its first session records our jobs at the creation and ten minutes later, measures personal storage and stops the machine.

Every session goes through `session.sh`. It first arms a stop timer, a detached process that stops the machine 45 minutes later whatever happens to the session. Then it starts the machine, runs the work and stops the machine. It cancels the timer only once it sees the machine stopped. Sessions so far took 5 to 25 minutes, of which about 2.5 to start the machine and 3 to stop it.

Whether a running machine gets our low-priority jobs stopped is still open. These are the sessions held while a job of ours was running:

| Session | Stops of our jobs |
|---|---|
| A100, 11:50 to 12:05 on 23 December | one, at 12:02 |
| A100, from 19:49:55 on 23 December | one, 54 s after the start |
| A100, 02:12 to 02:34 on 24 December | none |
| CPU machine, created 10:41 on 24 December | one, 6.5 minutes after the creation, during the job's weights fetch |

Between 02:34 and 10:41 on 24 December no machine ran, yet the platform stopped 21 of our jobs, about one every 23 minutes. So these four sessions cannot separate a session's effect from that rate. A session is never opened while a job of ours is in a probe, since a stopped probe starts again from nothing.

## Layout on personal storage

| Path | What | Made by |
|---|---|---|
| `code/<revision>/` | one directory per deployed commit: its tracked files and `REVISION` (its full hash) | `scripts/zenith/zenith.py deploy` |
| `tools/uv/` | uv 0.13.7 | `scripts/zenith/setup_env.sh` |
| `models-cache/<model>/` | some or all files of a model's manifest, within a job's cache budget | `scripts/zenith/weights.py top-up` |
| `python/` | uv-managed CPython 3.12.16 | `setup_env.sh` |
| `venv/` | the environment of `uv.lock` | `setup_env.sh` |
| `jobs/<time>-<host>/` | a job's standard output and error and exit status, and `engine.log` | `scripts/zenith/job.sh`, `engine.sh` |
| `runs/`, `results/`, `logs/` | the engine's runs, results and logs (`EVOTASTE_RUNS`, `EVOTASTE_RESULTS`, `EVOTASTE_LOGS`) | the engine |

On 21 December the project held 9.4 GiB (10,054,860,177 bytes): the environment 9.23 GiB, the interpreter 0.10 GiB, uv 0.04 GiB and the code 2 MB. A deployed revision takes about 3 MB. Most of the environment is the lock's CUDA stack: the NVIDIA libraries 3.5 GiB, torch 1.1 GiB, Triton 0.9 GiB, FlashInfer 0.6 GiB, vLLM 0.5 GiB and CUTLASS DSL 0.5 GiB. Its compiled bytecode is 0.53 GiB. Removing it would save that much, but every new container would then compile the code again at each import. The account's other projects used 76,454,729,216 bytes (71.2 GiB) at 14:05 UTC that day. That leaves 19.4 GiB of the 100 GiB quota if their use has not changed since. On 22 December, after the switch to one directory per revision, the project held 10,056,173,197 bytes. `df` on the mount shows the whole shared file system (4.5 PB), not the quota, so free space is known only from the other projects' `du`, which only the user may run.

On 22 December, after another project's abandoned partial download (9.15 GiB) was removed with the user's consent, the account used 74.0 GiB (79,469,097,270 bytes) and 26.0 GiB were free. That holds no whole 27B copy (28.8 GiB) beside the members' states, so the weights are cached only in part (see Weights). A member of the 27B holds 2.8 GB of resumable state (adapter 0.93, optimizer 1.87), its kept bf16 adapters about 0.47 GB each, and its records tens of MB, until they are exported. While a step commits, its new checkpoint stands beside the old one, so a member briefly needs 2.8 GB more. About five members (13 GiB of states) plus run outputs and logs is the practical limit.

## Environment

`scripts/zenith/setup_env.sh`, run on the machine from a deployed revision, installs uv with pip, the interpreter with `uv python install` from npmmirror's copy of python-build-standalone, and then the lock's packages: `uv export --frozen` writes the lock as hashed requirements and `uv pip sync --require-hashes` installs exactly those files from the Aliyun mirror. `uv sync --frozen` cannot be used, because it fetches every wheel from the URL recorded in the lock, on files.pythonhosted.org. The project itself is not installed, and its code is imported from `code/`. The uv cache lives in `/dev/shm` and is removed afterwards, so personal storage holds no cache. Every revision uses the one environment, so a revision whose `uv.lock` differs needs `setup_env.sh` run again, and that is done only while no job of ours runs.

`scripts/zenith/env.sh` is sourced before every command. It does these things:

- It sets the CUDA 13 compatibility path and `CUDA_HOME`, and keeps compiled kernels and other caches in `/dev/shm`.
- It sets the offline and hash-seed variables of `scripts/env.sh` and the OpenBLAS kernel `OPENBLAS_CORETYPE=Haswell`, the value of the constant in `evotaste/sandbox/host.py` that the sandbox gives every program.
- It sets `EVOTASTE_SANDBOX=chroot` and the import path of its own revision's tree.
- It sets the engine's places (`evotaste/paths.py`): runs, results and logs under our directory on personal storage, shared by every revision.
- It sets the model store `EVOTASTE_MODELS` (default `/dev/shm/models`) and `ZENITH_MODEL_SOURCE` (default `modelscope`). A job's request can set either of these to use another copy (see Weights).
- It activates the environment.

## Sandbox without namespaces

bwrap cannot run here: every `unshare` fails, there is no CAP_SYS_ADMIN and no Landlock (kernel 5.4). The process is root with CAP_SYS_CHROOT, CAP_SETUID, CAP_SETGID and CAP_MKNOD, and seccomp filters can be stacked. `EVOTASTE_SANDBOX=chroot` selects a second way to make sandboxes (`evotaste/sandbox/chroot.py`). It is never a fallback, and a process that selects it without being root stops at its first sandbox.

A sandbox is a slot: its own uid and gid (1500000 + slot, owning nothing outside the slot's `/tmp`) and its own root tree, held through a lock file while the sandbox lives, up to 64 on a machine. The trees are hard-linked copies of one template on the container's root file system (`/var/lib/evotaste-sandbox`), built on first use: the interpreter's directory, the venv's links and `pyvenv.cfg`, NumPy and SciPy with their compiled modules and bundled libraries, the system libraries ldd finds for them, the device nodes null, zero, full, random and urandom, and `/tmp` owned by the slot's uid, the only writable place. There is no `/proc`, `/etc`, `/sys`, repository, personal or public storage inside.

The supervisor runs as root outside the tree, a child subreaper, under `setpriv --pdeathsig KILL`. Each job's process chroots into the slot, drops to the slot's uid and gid with no supplementary groups, dies with the supervisor, sets no_new_privs and installs a seccomp filter before its interpreter starts. The filter refuses the bwrap filter's calls (kernel keys, x32) and also `socket` (no network namespace of its own), every System V IPC call and `mq_open` (no IPC namespace of its own) and every i386 call. After the job every process of the uid is killed and reaped, then `/tmp` is emptied without following links. The supervisor writes job files only into an empty `/tmp` of a uid without processes, and refuses links. When the host kills a supervisor it kills the uid's processes too, and a slot taken over from a process that died is cleared before its first job.

Limits, timeouts and answers are those of the bwrap sandbox, and `harness.SCORING` stays 4. The job bootstrap is the same, and so are the CPU, address-space, file-size and wall-clock limits and the blocked clocks. A job gets the same 31 tasks of its own (bwrap counts the supervisor among the 32). A program could notice these differences:

- There is no `/proc` (bwrap mounts its own).
- No binaries of `/usr` and no packages besides NumPy and SciPy are on disk. The harness refuses those imports either way.
- `socket` and System V IPC are refused rather than confined.
- The total size of `/tmp` has no cap. bwrap's tmpfs holds 64 MiB. Here only the 8 MiB limit per file and the time limits bound what a job can write before `/tmp` is emptied, on the container's 20 GB root file system.

Verified on the machine as root on 21 December. The chroot tests (`tests/test_sandbox_chroot.py`, eleven) pass. They cover what a program sees, writes refused outside its `/tmp` (personal and public storage included), links planted in `/tmp`, no network or shared IPC, the limits and blocked clocks, killing a hanging program with everything it started, a slot taken over from a dead process, no signal or trace of the supervisor or the host, and concurrent slots. Locally as a user, the two negative tests (chroot selected without root, an unknown way) and the unchanged bwrap tests pass. The platform's own seccomp filter kills an x32 call (SIGSYS) before ours can refuse it.

The four reference programs of 159 development-seed problems (one draw of every family) got the same statuses under chroot on the machine as under bwrap locally. Rewards differ in the last bits on 4 of 636 attempts and instance values on 16, all blackbox. The same programs run without any sandbox on the machine give exactly the chroot values, so the cause is the CPU (Xeon there, EPYC here), not the sandbox.

## Weights

Our 27B is Hugging Face `Qwen/Qwen3.8-27B-FP8` at revision `017b9c7a`, as its local download records. The published `/public-dataset/Models/Qwen/Qwen3.5-27B-FP8` is another model (Qwen3.5, eleven shards and a different configuration). No weight file is in common, and of its thirteen other files only the vocabulary, the merges and two preprocessor configurations are ours. `/public-dataset` holds no Qwen3.8-27B.

ModelScope publishes `Qwen/Qwen3.8-27B-FP8` without credentials, with a SHA-256 per file. Its 76 weight, configuration and tokenizer files have the same hashes as ours. It differs in `chat_template.jinja`, `tokenizer_config.json`, `README.md`, `LICENSE` and `.gitattributes`, and adds `configuration.json`. Its chat template wraps assistant turns in `{% generation %}` markers, and its tokenizer configuration carries a `response_template` instead of an embedded chat template. By hand, the machine fetched it with eight parallel connections in about an hour (3,622 s, while the environment was downloading too), and ten of the 82 files had to be fetched again after connection resets. `hf-mirror.com` gives about 110 KB/s.

Every job works on a copy of 28.8 GiB in `/dev/shm`, put there at its start from the model cache on personal storage as far as the cache goes, and fetched for the rest (see below). `configs/weights/Qwen3.8-27B-FP8/` holds the manifest `SHA256SUMS` of a working copy: 79 of our 81 files with their SHA-256. `README.md` and `.gitattributes` are left out of the manifest and of the copy, because no loader reads them. The directory also holds our chat template and tokenizer configuration, the two differing files that affect behaviour. It also holds our `LICENSE` (Apache 2.0), which allows redistribution and asks that a copy of the licence go with it.

`scripts/zenith/weights.py ensure MODEL` makes `$EVOTASTE_MODELS/MODEL` match the manifest:

- Every file of the manifest must be there with its SHA-256, and no other file may be.
- With `ZENITH_MODEL_SOURCE=modelscope`, it fetches each missing or differing file. Files the repository holds come from it. The others come from ModelScope without credentials, eight at a time, with curl's retries for reset connections. Each download is written aside and kept only once its SHA-256 matches, with three attempts per file.
- With `none`, it changes nothing. This is for a published copy on the read-only disk, or a copy on personal storage.
- A copy that already matches is only verified, which reads every file.
- It exits non-zero unless the whole copy matches, and `engine.sh` then does not start the work.

With `ZENITH_MODEL_CACHE_GIB` in a job's request, `<home>/models-cache/MODEL/` keeps some or all of the manifest's files. Without the variable, no job reads or writes the cache.

- Before verifying, `ensure` copies the files the cache holds into the copy. A cached file that then fails its SHA-256 is fetched again like any differing file, and it is removed from the cache.
- Once `ensure` has succeeded, `engine.sh` starts `weights.py top-up MODEL` beside the work, with its output in `cache.log` of the job's output directory. It adds files of the verified copy to the cache, largest first, while the cache stays within the budget. Each file is written aside and renamed, so a job stopped midway leaves no partial file in the cache.
- One job at a time tops up, holding the lock directory `.lock` in the cache, and a job that finds the lock skips the top-up. A lock that has not been refreshed for an hour belongs to a stopped job and is taken over, and its holder removes what a stopped job left aside.

Jobs request a budget of 10.5 GiB, which leaves room for the members' states. With a budget of 31 GiB the cache holds the whole model. On 22 December the setup machine filled the cache at commit `88f1c7a` through `ensure` and `top-up` with a budget of 10 GiB:

- The fetch of all 79 files took 62.5 min, and curl retried 11 connection resets.
- The top-up took 9.7 s for 26 files, 10,729,940,378 bytes (9.99 GiB), about 1.1 GB/s into GPFS. It writes without fsync, so a file that reads back wrong later is caught by the seed's hash check.
- The cache then held `outside.safetensors` (6.0 GB), `mtp.safetensors`, 11 of the 64 layer files and the 13 small files, so a job fetched the other 18.8 GiB.
- All 26 cached files read back with the manifest's SHA-256 in 10.4 s.

On 23 December `outside.safetensors` was removed from the cache to free space and jobs ran with a budget of 5 GiB, and a top-up added one layer file. At 10.5 GiB the next top-up adds `outside.safetensors` back (10.35 GiB of files), and nothing else fits.

The fetch is limited by the platform's download rate, not by the tool. On 23 December, on the setup machine, 30 s of byte ranges of `outside.safetensors` gave 4.1 MB/s with one connection and 12.4 to 12.6 MB/s in total with 8, 16 or 32 connections. The tool's eight connections already reach that limit. A large file fetched last runs alone on one connection and slows the whole fetch. Jobs fetched the 52 layer files the cache lacked (20.2 GB) in 32 to 40 min on 22 December. Without `outside.safetensors` in the cache (25.8 GB to fetch), they took 56 to 64 min, because that file, last in alphabetical order, ran alone at about 4 MB/s at the end.

To use another copy without a code change, a job's request sets `EVOTASTE_MODELS` and `ZENITH_MODEL_SOURCE=none` (`--env` of `zenith.py submit` and `members.py`).

## Jobs

`scripts/zenith/zenith.py` drives jobs from the Compute side. Its `body()` is the one definition of a job's request: a name starting `evotaste-`, the entrypoint `bash <home>/code/<revision>/scripts/zenith/job.sh COMMAND...`, zone 5, the preset image, `execution_class: low_priority`, one replica and the published datasets disk (`/public-dataset`, read-only). Storage fields are left out, because the explicit mount flags are refused for API tokens, and the platform's default then mounts personal storage. The settings a submission gives with `--env` go on the entrypoint as `env NAME=VALUE... bash ...`, because the request's `envs` field accepted `ZENITH_MODEL_CACHE_GIB=10` but the job's command never saw it. On 22 December p2's job at `88f1c7a` verified its weights at 15:12 UTC and never started the top-up (no `cache.log`), and p1's job at 18:10 fetched all 79 files while the 26 cached files were in place. Yet every job so far has run with the card setting `CUDA_VISIBLE_DEVICES=0`, which also came only in `envs`, so the platform either sets the card itself or passes only some names, and we do not know which. No `project_id` is sent, so the job is personal and free.

```
python3 scripts/zenith/zenith.py deploy [COMMIT]
python3 scripts/zenith/zenith.py submit NAME --revision REV --max-jobs N [--gpus 1|2] [--env NAME=VALUE]... -- COMMAND...
python3 scripts/zenith/zenith.py revisions
python3 scripts/zenith/zenith.py remove REV
python3 scripts/zenith/zenith.py show ID | logs ID | wait ID | cancel ID
```

`deploy` exports a commit (`git archive`, never the working tree) into `<home>/code/<revision>/`, a directory of its own named by the full hash, with the hash in `REVISION`, where the engine reads it as the revision that runs. Every job names the revision it runs in its entrypoint, so a job keeps its code when another revision is deployed beside it. The ledger `logs/zenith/ledger.jsonl` on the Compute side records every deploy and every submission with its revision, and `submit` refuses a revision that was never deployed. `revisions` lists every deployed revision with the jobs of ours on it whose last job has not succeeded. With the machine running, `remove` deletes an old revision's tree and records that in the ledger, so `submit` refuses the revision until it is deployed again. It refuses a revision on which `revisions` lists a job of ours, since that member would be resubmitted there. A revision takes about 3 MB.

`submit` refuses while `--max-jobs` jobs of ours hold or wait for a card. Those are the listed `evotaste-` jobs that have not ended, plus the submissions the platform has not created yet, which its job list does not show. It runs the platform's pre-check, which reserves nothing, and submits only when the answer is `allowed`. Every submission goes into the ledger before it is sent, with its idempotency key and request. A submission whose answer was lost is sent again with the same key and request, by the next `submit`, which settles every submission of ours, or by the supervisor of its members (`members.py`, below), which settles only its own. The platform then returns the same receipt and never a second job. The job's ID is the ID of its creation operation.

A low-priority submission first waits in the platform's own queue, where it is not yet a job. There `show` prints the operation's `submission_state` and `queue_reason`, and `wait` follows the operation until the job exists before handing over to `compute wait zenith`. `logs` prints the platform's last 1,000 lines. `job.sh` keeps a job's whole standard output, error and exit status in `<home>/jobs/<time>-<host>/`. `cancel` asks the platform to stop the job, which keeps its logs and storage. It refuses any job whose name lacks the `evotaste-` prefix, and it records the cancellation in the ledger before sending it, so a cancel whose answer was lost still counts. Running `cancel` again sends the same request with the same idempotency key.

### Engine commands in jobs

A one-card job's request sets `CUDA_VISIBLE_DEVICES=0`, its only card, since the engine starts a server only on one pinned GPU. A two-card job's command pins each of its processes itself.

`scripts/zenith/engine.sh RUN COMMAND...` runs an engine command in a job, through `job.sh`:

1. It asks the engine for the run's model (`python -m evotaste.worker describe RUN`).
2. It puts that model's weights in place with `weights.py ensure`, and stops if they do not match.
3. It runs the command. The command's whole output goes to `engine.log` in the job's output directory. Standard output, which is what the platform's job log shows, gets only lines the command marks `summary: `, the worker's step commits (`member <id> committed step <T> of <N>`), the command line and the exit status.

### Members as jobs

```
python3 scripts/zenith/members.py RUN --members m00,m01,... --revision REV --max-jobs N [--max-failures 3] [--env NAME=VALUE]...
python3 scripts/zenith/members.py RUN --shards N --revision REV --max-jobs N [--max-failures 3] [--env NAME=VALUE]... -- EVALUATION-ARGS...
```

This keeps one low-priority one-card job per member alive until the member is done. Member M is the job `evotaste-RUN-M`, running `python -m evotaste.worker run RUN --member M` through `engine.sh`. Every job the supervisor submits runs `--revision`, and the ledger records each job's revision. During a run whose environment is fixed, its supervisor is always started with that run's revision. With `--shards N`, the members are the shards of an evaluation: shard i is the job `evotaste-RUN-shard<i>`, running `python -m evotaste.evaluate run RUN EVALUATION-ARGS --shard i/N` through `engine.sh`. An evaluation resumes by chunks, so a stopped or failed shard is submitted again like a member. It is one OS process that reads the platform's job list every minute, so it is run in the background and waited for. It acts on how each member's last job ended:

| Job status | Meaning | What happens |
|---|---|---|
| `SUCCEEDED` | the worker exited 0: the member is done, or ended by the run's own rules | never submitted again |
| `FAILED` | the worker exited non-zero, our fault | submitted again, until `--max-failures` failures in a row, then left with a message |
| `STOPPED` | stopped by the platform | submitted again, after a wait if it was stopped quickly (below) |
| no job: the creation failed with an HTTP status of 500 or more | the platform's fault | submitted again, as a quick stop after zero seconds (below) |
| any other end, or a creation that failed with another status or none recorded | unknown | left with a message for a person to look at, never retried |

The end states in the table were all seen on our own jobs (see Jobs observed so far below). A low-priority job the platform stops reports `STOPPED` / `Stopped` (status / raw state) with no message, first seen on 22 December. If a stop ever reports another state, the member is left for a look, and the state is added to `ENDS` in `members.py` and here. On 23 December two queued requests ended `FAILED` with HTTP status 503 at 13:56:57 and 13:57:10 UTC, while the queue said low-priority scheduling was paused. No job was created. The ledger records each settled creation's HTTP status and end time (the operation's `http_status` and `completed_at`).

A job whose cancellation the ledger records (`zenith.py cancel`) is never submitted again. Unless it ended `SUCCEEDED`, its member is left, whatever the job's end. A member whose submission the platform's pre-check refuses is left with the refusal until the supervisor is started again, and the other members carry on.

With `--stand-in`, each member's job runs `scripts/zenith/standin.sh` instead of the worker. The stand-in prints three step commits and exits 0, and a member whose id ends in `-fails-once` exits 3 on its first job. It exercises jobs, the supervisor and resubmission on the platform without a model.

A stop by the platform after less than 10 minutes of running (from the job's creation to its end, in the platform's list) is a quick stop, and so is a creation the platform failed with a status of 500 or more, from the operation's end. After the first quick stop in a row, the member's next job waits 10 minutes from that stop, then 20, 40 and at most 60 minutes after each further one. A job that ran 10 minutes or more, whatever its end, resets the count, and a stop after a longer run is submitted again at once. The supervisor takes the count and the times from the job list and the ledger, so a restarted supervisor keeps the same wait, and it logs each wait once when it starts. On 22 December the platform started a resubmitted job within two minutes and stopped it within two more, so without a wait the supervisors went round a tight loop (see Jobs observed so far).

Members are placed in the order given. It submits a job only while fewer than `--max-jobs` of its own members have a job that holds or waits for a card, or wait after quick stops, whatever the low-priority share. So a member in its wait keeps its place, and the next member in order does not start in it. Another supervisor's members do not count, so the cards we hold at most are the sum of the supervisors' `--max-jobs`. A job held beyond the share can be stopped by the platform, but only a waiting job learns from its queue reason that the share has grown, and with the weights cache a stop costs less than an hour. It logs every waiting job's queue reason when it changes, and the share a reason reports.

Everything the supervisor knows comes from the platform and the ledger, so it can be stopped and started again at any time. A poll ends at its first failed call to the platform, so nothing is submitted on a failed read. The supervisor never gives up on failed calls, since it runs unattended for days and the platform has outages. After ten failed polls in a row it polls every five minutes instead of every minute. It logs the first failure, the switch to five minutes, a line every hour while the failures last, and the recovery. It exits when no member has anything left to wait for. The exit status is 0 when all are done, else 1 with each other member's reason. A run's name must not be reused, because the ledger would count the old run's jobs as its own.

### What can be seen without a machine

Through the platform's interface, without a running machine, these can be seen:

- every job's status, the provider's raw state and message, and its creation and end times;
- a queued submission's queue reason;
- a job's log, the last 1,000 lines at most, when log reads are not paused. They were paused for some hours on 21 December. The platform returns the newest line first, each with a sequence number, and `zenith.py logs` prints them in order. `engine.sh` keeps the workers' step commits there, one line per step.

These cannot be seen without a machine, because personal storage is reachable only through one:

- the job's own output files (`<home>/jobs/`) and exit status;
- the engine's logs, records and state;
- why a job failed, when its log is unreadable.

### Export and prune

```
python3 scripts/zenith/export.py RUN --members m00,m01,... --revision REV [--prune]
```

This needs the machine running and runs there in the deployed tree of `REV`. On the machine, the engine lists each member's files in three classes (`worker files`):

- what resumes the member, which this tool never copies or removes;
- the records and probes the worker never reads again, which are copied and, with `--prune`, removed;
- the adapters kept for later evaluation, which are copied and kept.

Every copied file is hashed on the machine. The files are copied with `compute zenith dev copy` into `$EVOTASTE_RUNS/RUN` on the Compute side, and hashed again there. A record is removed only when its copy has the machine's SHA-256, and only if the file on the machine still has that hash and is still listed as a record at the moment of removal. The project's use of personal storage is reported before and after. The account's total use cannot be measured without reading other projects' directories, so only ours is reported. An interrupted export removes nothing and is simply run again. A file whose copy differs is reported, kept and makes the exit status 1.

### Jobs observed so far

The first smoke job (`bash scripts/zenith/smoke.sh`, one A100) was submitted at 16:17:43 UTC on 21 December. It waited 1 h 50 min in the platform's queue, and the platform created it at 18:07:46. The queue reasons alternated between these:

- The queue serves standard jobs and reserved capacity first.
- The fair share of low-priority jobs in this zone is 0 cards, and no idle capacity can be borrowed.
- The current share is 3 cards, waiting for a reclaimable whole job or idle capacity.

The job ended `FAILED` at 18:12:48, with the provider's message that its one instance ended abnormally. Both log routes answered "Training log reads temporarily paused". The job's output in `<home>/jobs/`, read later through the machine, showed exit 127 from `job.sh`: `--gpus` was not found as a command. With the option after the job's name, as the usage showed, `submit` had passed its own option into the job's command. The tool now splits its arguments from the job's command at the first `--`, with a test. The failure proved that a job mounts personal storage and runs our wrapper from it.

The second smoke job, submitted with the fixed tool at 18:25 UTC, waited 1 h 43 min, was created at 20:08 and ended `SUCCEEDED` at 20:17 (raw state `Completed`, message "all pods(1) are succeeded"). Its output verified the job column of the table above: the same root and capabilities as the machine, the same driver and compatibility directory, and the mounts. In the job, the chroot sandbox's tests passed (11 passed, 1 skipped, the non-root one), the knapsack self-test gave 8 problems with 0 failing, the GPU check passed, and the vLLM server loaded in 250 s and generated. The platform's log route answered again.

The stand-in exercise (`members.py standin-1221 --members m00,m01-fails-once --max-jobs 2 --stand-in`) ran beside the readiness job, so the cap let one stand-in run at a time. `m00` ended `SUCCEEDED`. The first job of `m01-fails-once` exited 3 and ended `FAILED` / `Failed` with the message "worker-0 共 1 实例异常结束，详情请查看对应实例的失败信息和日志。" (one instance of worker-0 ended abnormally). The supervisor submitted it again, as failure 1 of 3, and the second job ended `SUCCEEDED`. The supervisor then exited 0 with both members done. The platform's log of each job held exactly the stand-in's step commits.

The readiness job (`readiness.sh`, commit `cf2b0ce`) ran from 21:09 to 22:17 UTC and ended `SUCCEEDED`:

- Weights: `weights.py` fetched the 79 files of the manifest from ModelScope into `/dev/shm` and verified them in 3,732 s (62 min), while the CPUs ran the comparison.
- Generation: the vLLM server of the 27B from the fetched copy loaded in 275.5 s, held 42,869 MiB of the card, and answered 8 conversations with 1,821 tokens in 6.0 s.
- Comparison under the pinned kernel: the reference values and the reference programs' statuses, values and scores of 272 problems of 34 families (training, selection and the 16 families without a role, never a blind one) were identical to the Compute side's. That held for the programs scored in the chroot sandbox on the Xeon too. It built in 647 s with 32 processes and scored in 273 s.
- Comparison without the pin: OpenBLAS picked the `SkylakeX` kernel on the Xeon. Circle packing's reference values then differed in 48 of 96 numbers, by up to 5.38 (0.88 %). The other 33 families were identical. So the pin `OPENBLAS_CORETYPE=Haswell` is what makes circle packing agree between the two machines.

A job passed through these states, as status / raw state / message:

| Status | Raw state | Message |
|---|---|---|
| `PENDING` | `Waiting` | none |
| `PROVISIONING` | `Deploying` | "0/1 个任务实例完成部署，请继续等待部署完成。" (0 of 1 instances deployed) |
| `RUNNING` | `Running` | "1 个实例皆在运行中。" (the 1 instance is running) |
| `SUCCEEDED` | `Completed` | "all pods(1) are succeeded" |
| `FAILED` | `Failed` | "worker-0 共 1 实例异常结束，详情请查看对应实例的失败信息和日志。" |
| `STOPPED` | `Stopped` | none (stopped by the platform) |

Queue waits of one-card low-priority jobs, from submission to the job's first state:

| Job | Submitted (UTC, 21 December) | Waited |
|---|---|---|
| first smoke | 16:17:43 | 1 h 50 min |
| second smoke | 18:25 | 1 h 43 min |
| readiness | 21:03:43 | about 4 min |
| stand-in `m00` | 21:05:57 | about 3 min |
| stand-in `m01-fails-once`, first job | 21:12:21 | about 9 min |
| stand-in `m01-fails-once`, second job | 21:25:02 | about 2 min |
| machine comparison (22 December) | 02:49:13 | 2 min |
| pilot's first job | 03:22:09 | 13 min |
| gate's census job, first | 04:07:53 | 22 s |
| gate's census job, second | 04:15:19 | 5 min |
| pilot's first job, again | 05:14:46 | 22 min |
| gate's shard 0 | 08:22:51 | 42 min |

In the evening, the queue reasons gave the low-priority share of the zone as 2 or 3 cards, changing from minute to minute:

- "低优任务在本资源区的当前份额为 2 卡（或 3 卡），等待可回收的整任务或空闲资源": the current share is 2 (or 3) cards, waiting for a reclaimable whole job or idle capacity.
- "低优任务在本资源区的公平份额为 2 卡，当前无可借用的空闲资源": the fair share is 2 cards, and no idle capacity can be borrowed.
- "低优任务在本资源区的当前份额为 2 卡，等待核验超额任务或出现空闲资源": the current share is 2 cards, waiting for over-quota jobs to be checked or for idle capacity.

The share is the zone's, for every low-priority job, not ours alone. Two of our jobs ran at once that evening.

On 22 December a creation operation was first `CLAIMED`, then `RUNNING` with these queue reasons:

- "已进入平台队列，等待派发，尚未提交到云端": in the platform's queue, waiting to be dispatched, not yet sent to the provider.
- "云端任务清单在分页期间发生变化，等待重新采集后调度": the provider's job list changed while it was being read page by page, so scheduling waits for it to be read again.
- "同队列优先保障标准任务和预留容量，低优任务等待调度": the queue serves standard jobs and reserved capacity first, and low-priority jobs wait.
- "同队列标准训练正在等待 GPU，暂停低优训练调度": standard training jobs of the queue are waiting for GPUs, so low-priority scheduling is paused.
- "同队列标准开发机正在等待 GPU，暂停训练派发": standard development machines of the queue are waiting for GPUs, so training dispatch is paused.
- "同队列开发机正在等待 GPU，暂停低优训练调度": development machines of the queue are waiting for GPUs, so low-priority scheduling is paused.
- "云端调度快照已过期，等待重新采集后调度": the provider's scheduling snapshot has expired, so scheduling waits for it to be read again.

That morning the share was 1 card, briefly 2. We held 2 cards at once, and the platform stopped the second of them, the gate's first census job, 5.5 minutes after it started: `STOPPED` / `Stopped` with no message, during its weights fetch. The queue reasons speak of waiting for reclaimable whole jobs, so a job held beyond the share can be stopped. Stops also come within the share: at 09:08 the platform stopped the gate's shard 0, again `STOPPED` / `Stopped` with no message, 3 minutes after it started and while it was the only card we held. A stop during the weights fetch costs that fetch, up to an hour.

In the afternoon, with the supervisors holding up to two cards each and the queue reporting a share of 2 to 3 cards, every job that ran as our second card beside the pilot's p1 was stopped within minutes, during its weights step, `STOPPED` / `Stopped` with no message. Times are from creation to end, UTC:

| Job | Created | Ended | Ran |
|---|---|---|---|
| shard 0 | 13:19:08 | 13:25:15 | 367 s |
| shard 1 | 13:42:29 | 13:44:15 | 106 s |
| shard 0 | 13:49:28 | 13:51:09 | 101 s |
| shard 1 | 13:53:45 | 13:56:18 | 153 s |

Each was submitted again within seconds and created again within two to seven minutes. Our setup machine, a standard instance, ran from 13:31 for the cache fill, and the queue reasons say standard jobs and reserved capacity come first. This led to the wait after quick stops (see Members as jobs).

The pilot's first job (`prepare.sh`, commit `a5362f4`) first failed at its base probe's server start, because one-card jobs were not yet pinned to their card. Run again with the pin, it took 2 h 44 min: the weights 63 min, with 13 connection resets that curl retried; the base probe of 144 episodes 61 min, of which 341 s were the server's start; and the consistency check on one member's untrained first step 32 min, of which 396 s were the server's start, 13 min generation and 12 min the trainer's pass. The trainer uses PyTorch's slower reference convolution, since `causal_conv1d` is not in the lock. Building the run's problems took 18 min on 32 processes: 144 fixed problems in 5 min and 30 stream steps in 13 min.

The pilot's run on the platform was prepared before the roles file existed, so its fixed set and probes cover 18 families, the 12 training and the 6 selection families of that time, 144 episodes a probe. The local 4B twin covers 24. Members probe the run's own recorded choice, so the run is consistent in itself. Its members run at commit `1422172`, which reads the run prepared at `a5362f4`.

The machine comparison of 22 December (`compare.sh`, commit `628f7c6`, every family with a role on that day and the six blind ones through the self-test's seal) ran 20 minutes and ended `SUCCEEDED`. The reference values and the reference programs' statuses, values and scores of 336 problems of 42 families were identical on the Xeon and the Compute side: 12 training, 6 selection, 18 without a role and 6 blind, 13,440 numbers. It built in 786 s and scored in 349 s on 32 processes. The job then removed both files.

The interface does not say what happens to a low-priority job that is stopped for capacity (API 4.25.0, `openapi.json`, read without testing). The description of `createTrainingJob` says only that the low-priority class "follow[s] the console on Volcengine" (zone 5's provider), and that no native `queue_id`, `priority`, `preemptible`, `flavor_id` or storage overrides are accepted. `CreateTrainingJobRequest` has no restart or retry field, and `max_runtime_seconds` was removed. `TrainingJob.status` is a free string ("last observed unified status") beside the provider's `raw_state` and `state_message`, with no list of values. The wrapper's `compute wait` (`~/compute/lib/wait.py`) counts `stopped`, `preempted`, `killed` and `terminated` as failed ends, and `recovering` and `restarting` as still active. So a job cannot be given a restart policy, and a stopped job must be taken as ended. Whatever it did not save to personal storage is lost, and it is submitted again to resume.

No time limit shows in how long jobs held their cards before the platform stopped them. The times varied widely:
- Through 23 December, with two or three jobs of ours at once, the four longest held their cards for 12.8, 11.8, 10.8 and 10.8 hours.
- From 02:11 to 10:47 UTC on 24 December, with four jobs of ours holding or waiting, the platform stopped 24 of them. 22 had held their card less than 1.8 hours, the other two 3.5 and 4.0 hours.

Each new job spends about 35 minutes on its weights before it trains, and a member's step-0 probe takes about 73 minutes after that. So in those 8.6 hours the four members committed 9 steps in all, and one never finished its first probe. At 10:56 our total was cut to two jobs. This tests whether holding more than the low-priority share, which the queue gave as 3 or 4 cards then, is what gets our jobs stopped.

## GPU check

`scripts/zenith/gpu_check.py` measured the existing engine on the machine's one A100 on 21 December. It used our weights in `/dev/shm` with the `Qwen3.8-27B-FP8` profile and the CUDA 13 compatibility path, with nothing else on the card.

The vLLM server, as the profile sets it up (8 GiB KV cache, about 108,700 tokens), needs 39.6 GiB of the card. Its first start in a fresh container took about 5 minutes, about 3 of them compiling. Later starts took 95 to 226 s, using the compilation cache in `/dev/shm`. Reading the weights from `/dev/shm` took 11 to 13 s of that. A 36 GiB KV cache (490,000 tokens) brings the server to 67.6 GiB. Each server answered 96 conversations of one 74-token prompt with up to 6,144 tokens each:

| KV cache | Answer tokens | Reached 6,144 | Seconds | Tokens per second |
|---|---|---|---|---|
| 8 GiB | 562,775 | 67 of 96 | 695 | 810 |
| 36 GiB | 557,881 | 74 of 96 | 419 | 1,331 |

The trainer, with the profile's FP8 loader and LoRA, loaded in 23 to 37 s and then held 28.3 GiB (33.9 GB on the card). It made one update on one row at a time. The table gives the time once the kernels were compiled. In a fresh container, the first update of each new length took longer while Triton compiled them (the first 4,096-token row took 135 s, and the first rows of the other lengths took 34 to 57 s).

| Row tokens | Update seconds | Peak allocated GiB | Card MiB at peak |
|---|---|---|---|
| 4,096 | 8.0 | 36.5 | 39,461 |
| 10,240 | 13.4 | 41.9 | 45,071 |
| 16,384 | 21.8 | 47.2 | 51,095 |
| 24,576 | 32.9 | 58.4 | 61,855 |
| 28,672 | 36.7 | 63.1 | 67,735 |

The trainer takes 28,672-token rows on a card of its own, with about 14 GiB to spare. The transformers library reports that it runs the gated-delta layers' causal convolution in its slower PyTorch reference code, because `causal_conv1d` is not in the lock.

The server and the trainer cannot share one 80 GB card. With the server at the profile's settings (39.6 GiB) and the trainer loaded (about 39 GiB), the card is full, and every update ran out of memory, the 4,096-token row included. One card per member therefore needs the server to give its memory back while the trainer works, for example by stopping (a later start takes 95 s or more). Two cards per member keep the server and trainer each on their own card, with room for a larger KV cache.

## Procedure

1. Commit, then deploy from the Compute side with the machine running: `ZGCA_INSTANCE=<machine> python3 scripts/zenith/zenith.py deploy [COMMIT]`. Personal storage is reachable only through a machine: the platform's object-storage routes serve buckets, not these files. With the machine stopped, one session starts it, deploys and stops it again: `ZGCA_INSTANCE=<machine> bash -c 'source scripts/zenith/session.sh && session python3 scripts/zenith/zenith.py deploy COMMIT'`.
2. When `uv.lock` changes, while no job of ours runs, on the machine in tmux: `bash <home>/code/<revision>/scripts/zenith/setup_env.sh` (about 15 minutes from the Aliyun mirror).
3. On the machine, `source <home>/code/<revision>/scripts/zenith/env.sh` before any command, and run long work in tmux.
4. Submit a single job with `zenith.py submit NAME --revision REV --max-jobs N -- COMMAND...` (for example `bash scripts/zenith/smoke.sh`). Follow it with `wait`, `logs` and `show`, and read its output in `<home>/jobs/` through a machine.
5. Start a run with its first job: `zenith.py submit prepare-RUN --revision REV --max-jobs N -- bash scripts/zenith/engine.sh RUN bash scripts/zenith/prepare.sh RUN MEMBER`. It fetches the weights, prepares the run, and measures the consistency check on MEMBER's untrained first step. The check's measures appear as a `summary: check` line in the job's log, and the whole check stays in `check.json` in the job's output.
6. Train a run's members with `members.py RUN --members ... --revision REV --max-jobs N`, as a background process on the Compute side. The platform's job log shows each member's step commits.
   A census run such as the usability gate starts with `zenith.py submit census-RUN --revision REV --max-jobs 1 -- bash scripts/zenith/engine.sh RUN bash scripts/zenith/census.sh RUN`. It fetches the weights, since the run's tokenizer is read, builds the problems and runs the self-test's reference programs on exactly the families those problems hold. Its shards start only after it has succeeded: `members.py RUN --shards 2 --revision REV --max-jobs 2 -- --adapters base --episodes 8`.
7. With the machine running, `export.py RUN --members ... --revision REV --prune` brings the records, probes and kept adapters to the Compute side and frees personal storage.
8. `ZGCA_INSTANCE=<machine> bash scripts/zenith/fetch_members.sh RUN MEMBERS [ENDED]` copies a training run's records and kept adapters here in one session that always stops the machine. It removes each kept adapter there once its copy matches by SHA-256, and the resume checkpoints of each ENDED member that is done or whose last job we cancelled, has no job holding or waiting for a card and has no kept adapter left there. It ends with the free space of personal storage.
9. `ZGCA_INSTANCE=<machine> bash scripts/zenith/fetch_evaluation.sh RUN TAG` copies an evaluation's results here the same way and removes nothing there.
10. Cancel any job that hangs with `zenith.py cancel ID`.
11. Open sessions (steps 1, 8 and 9, or `session WORK` after sourcing `session.sh`) as rarely as possible, and only while no job of ours is in a probe. The jobs' logs show each step commit, and a member probes during the step after each probe step.
12. A new machine, with the user's consent only: `bash scripts/zenith/new_machine.sh NAME OFFERING HOURS` (see Machines and sessions).

To check that the platform computes the same problems as the Compute side, `scripts/zenith/equivalence.py compute [--blind]` writes the reference values and the reference programs' scores of every fixed problem of every family, the blind ones only with `--blind` through the self-test's seal (their own reference programs, no candidate program and no model). `compare` compares two such files by family. `scripts/zenith/compare.sh BASE_JSON`, as a job, computes them under the pinned kernel with `--blind` and compares them with the Compute side's file. Then it removes both files, so that no copy of the blind families' values is kept.
