# Infrastructure notes

Internal notes on what the engine stands on: the environment, the model store, how vLLM serves many LoRA adapters next to a PyTorch/PEFT trainer on an L20 (46 GB), the 27B on two cards, the sandbox that runs model-written programs, and the pitfalls found along the way. The engine itself is in `docs/dev/ENGINE_NOTES.md`, the tasks in `docs/dev/OPEN_TASKS_NOTES.md`. Measurements carry their dates; those made with development scripts that left the repository on 5 December 2026 are at the tag `before-cleanup-2026-12-05`.

## Environment

Activate with `source scripts/env.sh` from any directory. It activates `.venv`, exports the variables in `.env` (tokens; mode 0600, never committed), and sets `HF_HOME` and `UV_CACHE_DIR` under `/Data2/lzp` (the home disk is nearly full), the roots of runs, results, logs, models and the adapter hand-off (`EVOTASTE_*`, `docs/dev/ENGINE_NOTES.md`, "On-disk layout"), `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, `VLLM_NO_USAGE_STATS=1`, `PYTHONHASHSEED=0` (problems are built under it, as programs run under it in the sandbox) and `CUDA_HOME=/usr/local/cuda-13.2` with its `bin` first on `PATH` (see Pitfalls). Rebuild the venv with `uv sync` after sourcing; `pyproject.toml` pins `vllm==0.34.0` and `flash-linear-attention==0.6.0` and lets vLLM constrain torch and transformers, and `uv.lock` pins everything else.

**Models** are directories of the machine's shared model store, `EVOTASTE_MODELS=/Data/public`, each named as `configs/models.yaml` names the model: `/Data/public/Qwen3-4B-Instruct-2507` and `/Data/public/Qwen3.8-27B-FP8`. Nothing is downloaded at run time: the engine checks that the directory holds a model before it loads anything, loads tokenizers and weights with `local_files_only`, and the environment is offline. The Hugging Face cache under `/Data2/lzp/hf-home` is shared with other projects and holds nothing this code reads.

| Component | Version |
|---|---|
| Python | 3.12.16 (uv-managed; vLLM's reference version) |
| torch | 2.14.0+cu130 (pinned by vLLM) |
| vLLM | 0.34.0 |
| FlashInfer | 0.7.3 |
| transformers | 5.22.2 (vLLM requires <5.23) |
| peft / accelerate | 0.22.0 / 1.16.0 |
| numpy / scipy / threadpoolctl | 2.3.5 / 1.18.1 / 3.8.0 |
| flash-linear-attention / fla-core | 0.6.0 / 0.6.0 |
| NVIDIA driver | 595.58.03 (CUDA 13.2) |

The trainer's Gated DeltaNet layers (the 27B) run on flash-linear-attention's chunked kernels, which transformers uses whenever the package is importable; without it they fall back to a pure-torch recurrence with a warning. On the 27B's 8-bit trainer they made an update 1.39 times faster at the same peak memory, with unchanged agreement with the sampler (28 November). vLLM does not use them.

The sandbox binds the whole virtual environment read-only, so the libraries a program could import are those of `uv.lock`; the harness lets only the standard library, NumPy and SciPy through. A test asserts that the libraries its import cases name (networkx, numba, sympy, torch, yaml) are really installed, so that those cases keep meaning something.

The machine has 192 CPUs shared with other users and sessions; this account's processes share a quota of 32 CPUs (the cgroup's `cpu.max`), and when their demand exceeds it every process of the account is throttled, the owner's other sessions included. A process limits itself: 8 sandbox runs at a time (`sandbox.WORKERS`), 8 problem builders unless `--builders` says otherwise, 4 torch CPU threads in a worker, 4 in the tests (with torch's default of one thread per core, two test processes stall one another for minutes).

What the quota gives was measured on 5 December, with the other sessions using 6.5 CPUs: the same 640 sandbox runs took 21.9 s with 8 sandbox threads, 11.4 s with 16 and 8.0 s with 24, with the same CPU seconds per run (125 s in all, 1.09 s at most) and the same scores to the last digit. A sandbox thread costs about 1.5 CPUs with its host side, so 16 threads bring the account to 26 CPUs and 24 to the quota, where 56% of the scheduler's periods were throttled. So about 16 sandbox threads or builders in all is what the account has room for beside the other sessions, and more only slows everything. Eight sandbox threads per worker stay: three workers scoring at once are already at that, and scoring is a few percent of a step. A builder is one process and one CPU: 16 when nothing else of ours runs, 8 beside a training worker.

## vLLM server

`sampler.Server` runs, per command that generates:

```bash
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True vllm serve <model directory> --host 127.0.0.1 --port <free port> \
  --kv-cache-memory-bytes <kv_cache> --gpu-memory-utilization <f> --max-model-len 8192 \
  --generation-config vllm --enable-prompt-tokens-details \
  --enable-lora --max-lora-rank <rank> --max-loras <n> --max-cpu-loras <max(64, 2n)> \
  --max-num-seqs <n> --max-num-batched-tokens <n> <the profile's server_args>
```

The judge's server has no adapter flags. The server is started in its own session with a parent-death signal, so it dies with the command that owns it, even one killed with SIGKILL; when it exits while starting, the error raised carries the error lines of its log.

`--kv-cache-memory-bytes` reserves a fixed KV budget and skips memory profiling, which makes the footprint predictable next to a trainer. It does not exempt the server from vLLM's startup check that free memory is at least `gpu_memory_utilization` × card (default 0.92), so the profile gives about the server's real footprint as the fraction; with a fixed KV budget the value is used only for that check. `--generation-config vllm` stops vLLM from applying the checkpoint's `generation_config.json` sampling defaults (`top_k`, `top_p`) to every request. `--max-loras` is the number of adapters that can share one batch; `--max-cpu-loras` is the LRU cache of loaded adapters; a request for one adapter more than the slots waits until a slot frees.

The first start on a fresh machine takes about 6 minutes (torch.compile, a 3-minute FlashInfer JIT build, CUDA-graph capture); later starts take 1 to 4 minutes. The 4B's server with a 12 GiB cache (87,000 tokens), 512 sequences and 8 adapter slots holds 25.5 GiB (22 November); beside it the trainer peaked at 12.5 GiB allocated on pilot H's steps, 39.6 of 46 GB in use on the card. On answers of thousands of tokens generation is bound by the cache, not by compute: lower `--gpu-memory-utilization` with a smaller `--kv-cache`, or vLLM's startup check fails beside a co-tenant. With 17 adapter slots (`--max-loras 17`, one worker for the long run's whole population; 5 December) the server took 105 s to start the first time and 55 s after, and holds about 2.3 GiB more; the card then stands at 37.4 GB while generating and 44.0 of 46.1 GB at the largest update, with another user's 2.7 GB on it. Requests of several samples share their prompt's cache blocks, so a step's rollouts run 80 to 130 sequences at a time (1,000 to 2,000 tokens per second) where a probe's single answers run 50 to 58 (900 to 1,300).

## LoRA hot reload

Every adapter version is saved to a new directory and loaded under a new name (`POST /v1/load_lora_adapter`), new requests go to the new name, and the previous name is unloaded. This never changes the weights under a request that is running, and it keeps the prefix cache correct, because vLLM keys prefix-cache blocks by (base tokens, adapter name, adapter path). Never reuse a path for changed weights: tested on 22 November, a request then still gets KV computed with the old weights for every cached 64-token block of its prompt, silently; and overwriting the files without a reload call changes nothing, because vLLM holds the loaded weights in memory. Hand-off versions are written in bf16 under the hand-off root (`EVOTASTE_HANDOFF`, `/dev/shm/evotaste/` here) (saving a 4B adapter takes 1.4–2.0 s there, 3–11 s on disk; loading 0.2–1.6 s).

## Prompts and sampling

Prompts are built with the tokenizer's chat template and sent as token ids to `/v1/completions`, so the trainer scores exactly the ids the server saw. The 4B's template has no think tags and ignores `enable_thinking`; the 27B's writes an empty think block under `enable_thinking=False`, which is part of the prompt.

A request is `{"model": <adapter version or base model>, "prompt": ids, "n": k, "temperature": 1.0, "top_p": 1.0, "max_tokens": ..., "seed": ..., "logprobs": 0, "return_token_ids": true}`. Each choice carries `token_ids` (the sampled completion, including the final end-of-turn id when `finish_reason` is `stop`; the trainer scores that token too) and `logprobs.token_logprobs` (log-probability of each sampled token under the full softmax, which equals the sampling distribution only at temperature 1 with no truncation). vLLM gives the k-th of n samples seed + k and draws by seed and position, but its bf16 numerics depend on batch composition, so a rerun reproduces samples only approximately. The judge's requests are greedy with `structured_outputs: {"json": schema}`.

The client admits at most 512 requests at a time through a semaphore in front of a 512-connection pool: httpx's default pool of 100 silently caps concurrency, an unlimited pool fails at the 1,024 open-file limit, and requests queued inside httpx's pool cost time quadratic in the queue. A stage that keeps two chunks in flight raises its open-file limit. A request whose connection fails at the transport level is resent up to three times; timeouts and HTTP errors are never retried.

## Trainer and sampler

The trainer re-scores what the sampler generated before every update (`docs/dev/ENGINE_NOTES.md`, the consistency check, with the limits and what they separate). The numerics behind the noise floor, for the 4B (22 November, a random adapter, 64 sequences of 300 tokens): vLLM against the bf16 trainer 0.0113 per token (mean signed difference +0.0008), against an fp32 reference 0.0086, bf16 against fp32 0.0100; with the adapter disabled on one side 0.083. vLLM is as close to the fp32 reference as the bf16 trainer is, and the control shows that the adapter is applied. The small positive mean is expected: tokens drawn from vLLM's distribution are on average ones vLLM scores slightly higher than an independent bf16 evaluation.

Greedy text equality is not a test of which weights are served: in bf16, near-ties flip between a cold prefill and a prefix-cached one. Compare teacher-forced log-probabilities.

## The 27B on two cards

Measured in November with the two-card worker, server on one card and trainer on the other. That worker is gone with the move to one member per card (at the tag `single-attempt-engine-2026-12-21`); the measurements stand.

The FP8 weights take 27.9 GiB on an L20 with `--language-model-only` (the vision tower is not loaded). The cache is shared by attention tokens and the DeltaNet states: a running sequence holds 3 state blocks (48 DeltaNet layers, 16 per block) plus one attention block per page of tokens, and the recurrent state, not the attention cache, bounds concurrency; `max_num_seqs` must not exceed the number of state blocks (vLLM refuses at start). With prefix caching on, vLLM also keeps a state checkpoint per page; prompts here share little, so the 27B runs with `--no-enable-prefix-caching`. The DeltaNet state is kept in bfloat16 (`--mamba-ssm-cache-dtype bfloat16`), which leaves sampler–trainer agreement unchanged.

With a fixed cache budget vLLM skips its memory profiling, so the cache decides the room left for activations: at 9 GiB the server ran out of memory during a probe beside another user's 2.7 GB process, so the profile gives 8 GiB (41.9 GB on the card with 40 to 55 sequences running); `--kv-cache 9G` suits a card without a co-tenant. On answers of thousands of tokens 8 GiB holds about 109,000 tokens, some 36 full-length sequences, far below `max_num_seqs` 128.

The trainer keeps the weights in 8-bit storage on the second card (`docs/dev/ENGINE_NOTES.md`, "FP8 storage") and peaks at 37.6 GiB allocated and 40 GiB reserved during an update, 31.9 GiB while only scoring. Generation time grows with the number of members almost in proportion, because one member's rollouts already fill the sequences the cache can run; a two-card worker therefore overlaps one member's generation with another's update and is bound by the sampler. Two members per worker match the server's two adapter slots. A supervised 27B run lists card pairs in `logs/<name>/gpus` and sets `need-free-mib` to 42000; an evaluation shard and the judge need one such card.

## The sandbox

Model-written programs run in `evotaste/sandbox/`: `host.py` starts and talks to sandboxes, `supervisor.py` runs inside one.

A sandbox is a long-lived bwrap instance, started as `setpriv --pdeathsig KILL bwrap ...` in its own session. Its root is empty except for read-only binds of `/usr` (with the merged-usr symlinks), the project's virtual environment, the directory of uv-managed interpreters its `python` links to and the supervisor script, a fresh `/proc`, bwrap's minimal `/dev`, and a 64 MiB tmpfs at `/tmp`, the only writable place. The repository, `.env`, home directories, `/etc`, other users' data, host `/tmp` and host sockets do not exist inside; a bind that would expose the repository root or a home directory as a whole is refused. All namespaces are unshared (network: only a private loopback), the environment is replaced by a fixed one (`HOME=/tmp`, UTF-8, `PYTHONHASHSEED=0`, one BLAS thread, the OpenBLAS kernel pinned to Haswell on every machine), and capabilities are dropped. A seccomp filter makes `add_key`, `request_key` and `keyctl` fail and refuses every x32 call: the kernel keeps keys per host user, outside every namespace, so a key one job added could be read by later jobs and by every other sandbox of the account.

Sandboxes are reused because bwrap's setup is serialized by the kernel machine-wide: about 30 starts per second here, about 6 under other users' load. PID 1 of each sandbox is the supervisor (standard library only), which receives jobs over a pipe and runs them one at a time. For each job it writes the files read-only into the empty `/tmp` and starts a fresh interpreter under hard limits the job cannot raise: the address space, CPU time, 8 MiB per file (which also caps stdout and stderr), 32 processes plus threads, no core dumps and no POSIX message queue bytes. When the interpreter exits, or the wall clock runs out, the supervisor kills every other process in the namespace and reaps them, answers with the job's CPU time (all its processes), then empties `/tmp` and says whether that worked. It is not dumpable and installs no signal handlers, so a job can neither trace it nor signal it.

Only the CPU-time limit decides that a program took too long, because CPU time does not depend on the machine's load. A job killed at its CPU limit exits with status 152 (128 + SIGXCPU), or 137 after ignoring it. The wall clock, 20 times the limit, stops programs that sleep or block. If the job's main process had waited on a run queue for at least a quarter of its wall-clock time, it was starved: the run decides nothing and is repeated in a fresh sandbox, up to three attempts, after which the result is undecided. Otherwise it slept or blocked, and that is a decided timeout.

A sandbox is discarded and replaced when a job ran out of wall clock, died of a signal, left a process behind, left a System V IPC object, or `/tmp` could not be emptied, whenever the supervisor answers late, malformed or not at all, and when it is found dead as a job is due for it. The host then kills bwrap's process group; the supervisor dies with it, and with the namespace's init the kernel kills everything left in it. A new sandbox has 60 s to report ready, and its setup never counts against a job.

**One pool.** Each thread that runs jobs keeps its own sandbox. `sandbox.pool()` is the process's one set of such threads, 8 of them, started on first use and kept for the life of the process; the scorer and the phase instrument submit every run to it, so a process never holds more than 8 sandboxes whoever asks. A sandbox dies with the thread that started it (the parent-death signal names the thread) and with the process, however it ends. There are no other pools of helper processes.

## Stages

`evotaste/stages.py` is the one mechanism for work that is made in pieces and must survive a kill: an evaluation, the comparison's pairs, phase readings and judge verdicts. A stage is a directory with `manifest.json` (its settings, the number of jobs and the jobs per chunk) and one `chunk-CCCCC.jsonl.gz` per chunk, written atomically. Opening a stage under other settings than its manifest's is refused with the names of the keys that differ, and so is reading it. `run_chunks` keeps two chunks in flight, the next generating while one is scored, and appends a line per chunk to `timing.jsonl`.

## Pitfalls

- FlashInfer JIT-compiles its sampling kernels on the first vLLM start with whatever `nvcc` it finds. The default `PATH` has CUDA 12.8's, whose build linked a second CUDA runtime into a process that runs torch's CUDA 13 runtime; `scripts/env.sh` therefore points `CUDA_HOME` and `PATH` at `/usr/local/cuda-13.2`. The JIT cache is `~/.cache/flashinfer/` and vLLM's torch.compile cache `~/.cache/vllm/` (shared with this user's other projects).
- `--gpu-memory-utilization` alone sizes the KV cache from memory measured during startup; when another job allocated memory on the card in that window, vLLM attributed it to itself and died. The fixed KV budget avoids this, but the startup free-memory check remains.
- Other users' and the owner's jobs land on a card after vLLM has started. Co-tenancy halves throughput and causes out-of-memory errors in the trainer, which the worker retries; check `nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv` before trusting any timing.
- The prefix cache is keyed by adapter name and path, not content (LoRA hot reload).
- PEFT keeps LoRA weights in fp32, so a checkpoint's adapter for all linear layers at rank 32 is 264 MB for the 4B; vLLM casts the weights to bf16 on load.
- A process started from a thread dies when that thread ends, if it asked for a parent-death signal. The worker therefore keeps one sampler thread for its whole life, and sandboxes belong to the pool's threads, which live as long as the process.
- `pgrep -f`/`pkill -f` patterns that also appear in your own shell command match the shell itself; stop processes by the PID saved at launch.
