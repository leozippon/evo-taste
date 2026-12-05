# Engine notes

Internal notes on the training engine as it now is: how a run is prepared, trained, probed, resumed and evaluated, what its files hold, and what it costs. The experiment it serves is fixed in `docs/design/protocol.md`. The tasks, the scorer and the instruments that read method are in `docs/dev/OPEN_TASKS_NOTES.md`; vLLM, the trainer's recipes, the sandbox and the machine are in `docs/dev/INFRA_NOTES.md`. The code before the clean-up of 5 December 2026 is at the tag `before-cleanup-2026-12-05`.

## Layout of the code

| Module | Role |
|---|---|
| `evotaste/config.py` | the run config schema and the model profiles |
| `evotaste/worker.py` | the commands `prepare`, `run` and `adopt`; a worker's loop over its members |
| `evotaste/member.py` | a member's life: start, step, consistency check, probe, checkpoint, resume; the attempt record and its summary |
| `evotaste/trainer.py`, `evotaste/fp8.py` | the policy: scoring and the update on a frozen base model, in bf16 or 8-bit storage |
| `evotaste/sampler.py` | the vLLM server, seeded generation, adapter versions |
| `evotaste/evaluate.py` | evaluation of adapters on the fixed problems |
| `evotaste/stages.py` | resumable stages: a manifest and chunk files (evaluation, the judge) |
| `evotaste/prompts.py`, `seeds.py`, `records.py`, `cli.py` | the prompt, seeds, file helpers, logging and the code's revision |
| `evotaste/sandbox/` | sandboxed execution of programs |
| `evotaste/open_tasks/` | families, roles, problems, the harness, the self-test |
| `evotaste/method/` | the phase instrument, the method comparison and its report, the run report |

## Commands

All commands run from the repository root after `source scripts/env.sh`, with the GPUs pinned by `CUDA_VISIBLE_DEVICES`. A command that generates text starts its own vLLM server (1 to 4 minutes with warm compile caches) and stops it on exit; the server also dies if its parent is killed.

| Step | Command | Cards |
|---|---|---|
| Prepare a run | `python -m evotaste.worker prepare configs/run/<name>.yaml [server overrides]` | one, after the problems are built on CPU |
| Run or resume a worker | `python -m evotaste.worker run runs/<name> --members m00,m01 [--checkpoint-every N] [--sequential] [server overrides]` | as the profile's `cards` |
| Record a move to later code | `python -m evotaste.worker adopt runs/<name> --reason "..."` | none |
| Evaluate | `python -m evotaste.evaluate run runs/<name> --adapters base,m00@300,population@300 --samples 8 [--shard i/n] [--tag T] [--chunk 32] [server overrides]` | one per shard |
| A run at a glance | `python -m evotaste.method.run_report runs/<name>` | none |

Server overrides are `--kv-cache SIZE`, `--max-loras N` and `--gpu-memory-utilization F`: they replace the run's server settings for one process and change memory footprint and speed, never results. Resuming is the same `run` command again. The method comparison's commands are in `docs/dev/OPEN_TASKS_NOTES.md`.

## Launching on the shared machine

Other users start jobs on every card without warning, so no card stays exclusive. Two scripts handle this; each runs from the repository root after `source scripts/env.sh` and keeps its log and control files in `logs/<name>/`.

- `scripts/supervise_run.sh runs/<name>` is the way to train. It keeps every member list of a run alive: on each pass it starts a list that has unfinished members and no live worker on one of the allowed cards with enough free memory, and so restarts workers killed by a co-tenant, elsewhere if need be. It reads, on every pass, `lists` (one comma-separated member list per line, one worker each), `gpus` (the cards the run may use; for a model whose profile needs two cards, pairs written as one entry such as `2,7`, server on the first), `worker-args` (extra `worker run` arguments), `need-free-mib` (default 40000) and `upgrade-after` (touch it to have every older worker stopped right after its next checkpoint and restarted on the current code and arguments, losing no steps). It refuses to start without `lists` and `gpus`, and never takes a card that is not listed. Stop it with SIGTERM; workers keep running.
- `GPUS="1 2 3" scripts/run_eval.sh runs/<name> <tag> <adapters> <samples> <shards>` runs one evaluation as shards, one per card of the required allow-list `GPUS` with at least `NEED_FREE_MIB` free (default 21000) that hosts none of our workers or shards; a shard that dies is started again (up to 6 attempts) and makes only the chunks still missing. `SERVER_ARGS` adds server overrides.

Every command writes whatever ends it to its own log before it exits: the traceback of an exception (`terminated by an exception`, or `exiting: <message>` for a refusal), or `received SIGTERM` and `stopped by …` for a deliberate stop. Keep stderr (the scripts append it to `stderr-gpu<g>.log`), since a failure before logging starts can only appear there.

## Run configuration

A run config is YAML; unknown keys, missing required keys and wrongly typed values are errors. `prepare` freezes it into `runs/<name>/config.yaml` with the model's profile written into it as `profile`, and every later command reads only that copy. `configs/run/smoke.yaml` is a complete small example.

| Key | Default | Meaning |
|---|---|---|
| `name` | required | run directory `runs/<name>/` and log directory `logs/<name>/` |
| `model` | required | the name of a model profile in `configs/models.yaml` |
| `seed` | required | the training stream |
| `fixed_seed` | required | the fixed problems of probes and evaluation; runs with one fixed seed share them |
| `training.steps`, `.problems`, `.lr` | required | updates, problems per step, learning rate |
| `training.rollouts`, `.max_tokens` | 4, 4096 | attempts per problem (at least 2); sampling is always at temperature 1, top-p 1 |
| `training.length.free`, `.slope` | 2048, 0.25 | the length deduction of the return (below) |
| `probes.every`, `.max_tokens` | required, 4096 | probe and keep the adapter every E steps and after the last step; the token limit is also evaluation's |
| `members` | required | list of `{id, seed, overrides?}` |
| `server.*` | the profile's | `kv_cache`, `gpu_memory_utilization`, `max_num_seqs`, `max_num_batched_tokens`, `max_loras` |
| `lora.rank`, `.alpha` | 32, 64 | LoRA on every module the profile's `lora_targets` names |
| `trainer.token_budget`, `.shared_prefix` | the profile's | padded tokens per micro-batch, and whether a problem's attempts share one copy of its prompt |
| `trainer.grad_checkpointing`, `.max_grad_norm`, `.weight_decay` | true, 1.0, 0.0 | AdamW (betas 0.9/0.999, eps 1e-8) with gradient clipping |
| `trainer.check_tokens`, `.check_rollouts` | 3000, 8 | minimum completion tokens and rollouts re-scored by the trainer before every update |

A member id uses letters, digits, `_` and `-`, and is not `base` or `population`. `seed` gives the LoRA initialisation and every sampling seed; seeds must be distinct within a run, since two members with one seed would share their initialisation and draw with common random numbers. `overrides` replaces keys of `training` for one member (`length` is merged key by key): the protocol's second learning rate is `overrides: {lr: 2.5e-5}`, and a member that takes more problems per step, `overrides: {problems: 96}`, sees the other members' problems first and then its own. Nothing else distinguishes members.

A run cannot be extended or changed after it is prepared: the population is the set of members started.

## Model profiles

Everything that depends on the base model is one entry of `configs/models.yaml`, selected by the run's `model`; the engine refuses a model without one. `path` is an absolute directory of the machine's model store. Nothing is fetched from a hub: a missing directory stops the command, and `scripts/env.sh` puts the Hugging Face libraries offline.

| Key | Meaning |
|---|---|
| `path` | the directory of the weights and the tokenizer; also the server's name of the base model |
| `lora_targets` | module names the adapter wraps |
| `packed_rows` | whether completions can share a row behind one prompt; needs a 4D attention mask, which linear-attention layers do not take |
| `adapter_prefix` | the server's name of the decoder layers in adapter keys |
| `loader` | the trainer's frozen weights: `standard` (bf16) or `fp8` (8-bit storage) |
| `thinking_switch` | whether the chat template honours `enable_thinking=False` (else it is a model without thinking) |
| `cards` | 1: sampler and trainer share a card; 2: the server on the first visible card, the trainer on the second |
| `server_args`, `server` | `vllm serve` flags beyond the engine's own, and the default server settings |
| `token_budget`, `allocator` | the trainer's default token budget, and its CUDA allocator settings or null |
| `check` | the limits of the consistency check: `token_mean_abs`, `seq_abs_per_token`, and the parts added per nat of the member's deviation, `token_mean_abs_per_deviation`, `seq_abs_per_token_per_deviation` (default 0) |

There are two profiles. `Qwen/Qwen3-4B-Instruct-2507` is a standard bf16 model on one card whose template has no thinking at all; it is the model of the long-horizon run. `Qwen3.8-27B-FP8` is the official FP8 checkpoint, a hybrid of 48 Gated DeltaNet and 16 full-attention layers: its adapter also wraps the five DeltaNet projections (twelve names, 234M parameters at rank 32), its rows cannot be packed, its trainer keeps the weights in 8-bit storage on a second card with a token budget of 4,096 and expandable allocator segments, and its server runs with `--language-model-only --no-enable-prefix-caching --mamba-ssm-cache-dtype bfloat16`. It is also the judge of the method comparison.

**Prompts.** A prompt is one system sentence and the problem, through the model's chat template with thinking disabled (`prompts.prompt_ids`). `Run` refuses a template that does not do what `thinking_switch` says: with a switch, the prompt must end with the empty think block that `enable_thinking=False` writes; without one, it must hold no think tag.

**Adapter files.** PEFT names a LoRA tensor `base_model.model.model.layers.<i>.…`; the trainer writes and reads adapter files with the profile's `adapter_prefix` in place of `model.layers.`. The 27B's vLLM model is the multimodal `Qwen3_5ForConditionalGeneration`, whose text layers are `model.language_model.layers.`, while the trainer's transformers model is the text-only `Qwen3_5ForCausalLM`. Checkpoints are written in the server's naming, so vLLM serves them as they are.

**FP8 storage.** With `loader: fp8` (`evotaste/fp8.py`) the trainer builds transformers' causal LM on the meta device and replaces every Linear whose weight the checkpoint stores in block-128 e4m3 by an `FP8Linear`, which keeps the e4m3 weight and its bf16 block scales on the card and expands them to bf16 at every use, in the forward pass and again in the backward pass (the weights are frozen, so only the input gradient is formed). Both factors and their product are exact in bf16, so the expanded weight is the checkpoint's weight rounded once. Loading refuses a checkpoint that is not block-128 e4m3, a checkpoint tensor without a place in the model, a shape or dtype mismatch, a quantised weight without a Linear to hold it, and any model parameter or buffer left unset.

**Two cards.** With `cards: 2` the worker needs exactly two visible GPUs: vLLM is started on the first, and the trainer uses the second; with any other number of visible GPUs it refuses, and so does a one-card profile with other than one. `prepare` and `evaluate` need only one card. A two-card worker overlaps its members' steps: one member's rollouts are generated and scored on the server's card while another member is checked, updated and published on the trainer's card, and the members take turns. A member's step is prepared, with requests against its latest published adapter and its own seeds, only after its previous update is done, so every member's records, probes and adapters are those the sequential worker writes (a test compares them file by file). When a member is due for a probe or has finished, the steps in flight are completed and the worker probes. `worker run --sequential` generates all members' rollouts together and then updates them in turn, as a one-card worker always does.

## A member's life

**Start.** A member's LoRA tensors are drawn from its seed with B = 0, so it starts as the base model. It is probed at step 0, which writes its first checkpoint.

**A step.** The member's batch is the first `training.problems` problems of its step of the run's training stream (`docs/dev/OPEN_TASKS_NOTES.md`): the same problems for every member. It attempts each `rollouts` times through its current adapter; attempt k of problem j at step t is sampled with seed `stable_seed("rollout", member seed, t, j) + k`. Every attempt is scored in the sandbox, and its reward is its program's mean score over the hidden instances, 0 for every failure.

**The update.** An attempt's return is its reward less a length deduction, `return = reward − slope · clip((tokens − free) / (max_tokens − free), 0, 1)`, with `tokens` the sampled ids (end-of-turn included): nothing up to 2,048 tokens and 0.25 at the limit. Its weight is its return relative to the member's other attempts at the same problem, `(return − mean) / 0.5`; a problem whose attempts all have the same return gives exactly zero. One AdamW step with gradient clipping minimises

    −Σ_{i: wᵢ≠0} wᵢ Σₜ log π(yᵢₜ) / Σ_{i: wᵢ≠0} |yᵢ|

over the step's attempts. There is no other term: nothing pulls a member toward the base model, toward its past or toward other members. The fixed scale sets no step size by itself (the update is one AdamW step); what it fixes is the relative weight of problems, so that two valid programs 0.01 apart stay a small signal next to a valid program against a crashed one.

The trainer scores exactly the sampled token ids behind exactly the prompt ids sent to vLLM; on GPU its LoRA matmuls run in bf16 like vLLM's, over fp32 master weights. Rows hold a prompt once followed by as many of its completions as fit in `token_budget`, with a mask that lets each completion see only the prompt and itself; a completion that does not fit starts a new row. Output projections run only at completion positions, in chunks of 1,024 positions recomputed in the backward pass. Each adapter version is saved in bf16 to a new directory under `/dev/shm/evotaste/<run>/<pid>/` and loaded under a new name `<member>@<pid>-<counter>`; the previous version is then unloaded and its directory removed, so no request can be served by a stale version.

**The consistency check.** Before every update the worker re-scores part of the step's attempts with the trainer and compares with vLLM's log-probabilities: the first attempt at each problem, then the second at each, and so on, until at least `check_tokens` completion tokens and `check_rollouts` attempts are covered. The sample fails if the per-token mean |Δ| exceeds the profile's `check.token_mean_abs` plus `check.token_mean_abs_per_deviation` times the member's |deviation| on the same attempts, or Σ|ΔΣ| / Σ tokens exceeds `check.seq_abs_per_token` plus `check.seq_abs_per_token_per_deviation` times it; a failed sample is repeated once on all attempts of the step, and only a failure there stops the worker with `ConsistencyError`. A wrong, stale or swapped adapter shifts every token, while an isolated bf16 near-tie token cannot fail the check.

| Model | Limits | Right adapter | Base model sampled in place of the adapter |
|---|---|---|---|
| Qwen3-4B-Instruct-2507 | 0.03, 0.004 | 0.011–0.019, 0.0010–0.0020 on the check's samples; whole batches at most 0.016, 0.0015 | after 2, 3 and 4 updates (deviation 0.0023, 0.0050, 0.0095): 0.024, 0.0030; 0.035, 0.0061; 0.049, 0.011 |
| Qwen3.8-27B-FP8 | 0.03 + 0.04 d, 0.003 + 0.025 d | 0.009–0.013, 0.0007–0.0012 near the base model; at deviations of 0.11 to 0.41 the summed gap is the noise floor plus 0.7% of d | 1.1 to 1.4 times \|d\| |

These were measured on single-answer problems in November. The 4B's limits are absolute and were calibrated on members within 0.01 nats per token of the base model; pilot H's members reached 0.10 to 0.27 in forty steps without a failure, but a run of hundreds of steps goes further (Known limitations).

The base model scores the same attempts too, so every update's history line records the member's deviation on its own attempts (`check.deviation`, nats per token): the mean log-ratio of the member that sampled them to the adapter-free model.

**Probes and kept adapters.** Every `probes.every` steps and after its last step a member answers the run's fixed problems once (seed `stable_seed("probe", member seed, step, problem index)`), the answers are scored and summarised, and the checkpoint of that step keeps its adapter for evaluation. A probe's summary gives the mean score and the share of valid programs, overall, by role and by family, the share cut off at the token limit and the mean length. One sample per problem leaves a sampling error of about 0.03 on a mean over 64 problems; comparisons that need less take `evaluate run` with several samples.

Members are never corrected, culled or replaced. A member's course ends when it has made its steps; a rule for members that fail is part of the protocol and not yet in the code.

## Resilience

Killing a worker at any point and starting the same command again resumes every member from its last checkpoint: a test kills a worker at every generation of a run and compares what the resumed run leaves, file by file, with an uninterrupted one. Checkpoints are written at every probe and, with `--checkpoint-every N` (default `probes.every`), as light checkpoints without a probe every N steps, so a death costs at most N steps. `state.json` is rewritten only after a checkpoint is complete and is the resume point: on restart, history lines and rollout files of later steps, probe files after it and unfinished checkpoint directories are deleted. Resume restores the fp32 adapter and the optimizer state exactly and stops if a checkpoint after updates lacks its `optimizer.pt`, rather than silently restarting AdamW. A member without a checkpoint starts from scratch. Several workers can share a run directory with disjoint `--members` lists; an exclusive lock per member (`runs/<name>/locks/<id>.lock`) makes a second worker on the same member exit at once.

A CUDA out-of-memory error in the trainer (a co-tenant took memory on the card) is retried from clean state every 100 s, up to 10 attempts. A retry computes exactly the update an uninterrupted run would have: the member's weights and a private copy of its optimizer state are copied into the trainer and back only when an update has completed. An error inside vLLM, a consistency failure and a sandbox run that stays undecided end the worker at once, and the supervisor starts it again from its checkpoint. A worker limits its torch CPU threads to 4.

## Evaluation

`evaluate run` evaluates adapters named as `base`, a member (its last checkpoint), `<member>@<step>` (the adapter kept at a probe step) or `population@S` (every member at step S), each on every fixed problem `--samples` times. An attempt's seed is `stable_seed("eval", adapter content hash or "base", problem id)`, the same in every shard and under any label of the same adapter. The base model is the adapter-free member: its evaluation is the reference of every comparison.

An evaluation is a stage (`evotaste/stages.py`) under `runs/<name>/eval/<tag>/` (default tag `x<samples>`): its jobs are the (adapter, problem) pairs in order, in chunks of `--chunk` pairs (default 32). Two chunks are in flight, the next one generating while one is scored, and a chunk is written atomically once all its records are scored. A killed evaluation therefore loses at most the chunks in flight, the same command resumes it, and `--shard i/n` takes the chunks whose index is i mod n. The manifest holds the SHA-256 of the fixed problems, the scoring version, every adapter's content hash, the sample count and the token limit: a tag is one such grid, and anything else under the same tag is refused. The process that finds every chunk present writes `summary.json`.

## What a run records about its code, and what refuses to mix

- **The revision** of the code is recorded wherever something is made: in `prepared.json`, in every worker's and evaluation's log, in every adoption. With uncommitted changes it ends in `-dirty` and the diff is kept as `logs/<name>/uncommitted-<hash>.patch`. It is for reconstruction and is never compared.
- **The scoring version** (`open_tasks.harness.SCORING`, an integer) says what a score means. It is bumped by hand with every change that can alter the score of a program or the problems built from a seed: the harness, the sandbox, the score map and validity helpers, a family's generator, scorer, reference value, or trivial and strong programs, which anchor its scores. A run records it when it is prepared and an evaluation in its manifest. `worker` and `evaluate` refuse a run whose version is not the code's, and nothing reads an evaluation of another version. The run report reads a run's probes as they are: after an adoption, the earlier probes were scored under the earlier version, and `prepared.json` says when the run moved.
- **Adoption.** `worker adopt runs/<name> --reason "..."` is the one way a prepared run moves: it takes over the current scoring version and, from the model's current profile, the consistency limits and the settings of memory and speed (`check`, `server`, `token_budget`, `allocator`; any other difference of profile is refused), and appends what changed, with old and new values, the time, the revision and the reason, to `prepared.json` (`adopted`). The run's problems on disk stay as they were built. Workers keep what they started with until they are restarted (the supervisor's `upgrade-after` restarts them at a checkpoint).
- **Stages** (an evaluation, the comparison's pairs, phase readings and judge verdicts) hold a manifest of their settings and of the content hashes of what they read. A stage is continued, and read, only under the very same settings.

No file pins a hash of source code: a change that does not alter scores needs no ceremony, and one that does is one bumped integer and, for a run in flight, one recorded command.

## On-disk layout

```
runs/<name>/
  config.yaml                          the frozen config, with the model's profile
  prepared.json                        {time, revision, scoring, adopted?: [{time, revision, reason, changed}]}
  problems/fixed.jsonl.gz              the fixed problems: probes and evaluation
  problems/stream/step_TTTTTT.jsonl.gz the problems of step T
  base/probe.jsonl.gz, probe_summary.json   the base model's probe (the summary is written last: the run is prepared)
  members/<id>/
    state.json, history.jsonl
    rollouts/step_TTTTTT.jsonl.gz      the attempts of step T (0-based)
    probes/step_SSSSSS.jsonl.gz        the probe after S updates
    checkpoints/step_SSSSSS/           adapter_config.json, adapter_model.safetensors (fp32), optimizer.pt
  eval/<tag>/                          manifest.json, chunk-CCCCC.jsonl.gz, timing.jsonl, summary.json
  locks/<id>.lock
logs/<name>/                           one log per command, vllm-*.log, stderr-gpu<g>.log, uncommitted-<hash>.patch,
                                       and the scripts' control and log files
results/<name>/                        reports and the comparison's stages (docs/dev/OPEN_TASKS_NOTES.md)
```

The checkpoints of probe steps keep their adapter, a PEFT directory vLLM can load (264 MB for the 4B at rank 32); a light checkpoint is deleted once a newer checkpoint is committed. Only the newest checkpoint keeps `optimizer.pt`. Until a stopped run is resumed, records past its `state.json` step remain on disk, so anything that reads a live run must filter by it (the run report reads the probes listed in `state.json`). Nothing under `runs/`, `logs/` or `results/` is in git. Gzipped record files carry no timestamp: the same records give the same bytes.

## Record schemas

An *attempt record* has the problem's `problem` (its id), `family` and `role`; the sample's `text`, `completion_tokens` (sampled ids, end-of-turn included), `finish_reason` (`stop` or `length`) and `logprob` (vLLM's summed log-probability of the sampled ids); and the harness's record of its program: `program` (as run; null when none was found or the answer was cut off), `status` (`ok`, `cut off`, `no program`, `crash`, `late`, `invalid`, `nondeterministic`), `valid` (status `ok`), `reward`, `reproducible`, `instances` (per hidden instance `status, value, score, cpu_s, error`) and `repeat` (`status, cpu_s, error` of the first instance's second run). The question is not repeated in records: it is the problem's, in the run's problem files.

| File | One record per | Fields besides the attempt record |
|---|---|---|
| `rollouts/step_T.jsonl.gz` | attempt | `step`, `position` (the problem's index in the batch), `attempt`, `return`, `weight` |
| `probes/step_S.jsonl.gz`, `base/probe.jsonl.gz` | probe answer | `step` (null for the base model) |
| `eval/<tag>/chunk-*.jsonl.gz` | sample | `adapter` (the label), `adapter_sha256` (null for the base model), `sample` |

`history.jsonl`, one line per update: `step`, `time`, `version` (the adapter version published after the update), `reward` and `return` (means over attempts), `valid` (share), `reward_by_family`, `completion_tokens`, `truncated`, `groups` (problems with a non-zero weight), `problems`, the trainer's statistics (`loss`, `grad_norm` before clipping, `sequences` and `tokens` in the loss, `micro_batches`, `update_s`, and on GPU `peak_alloc_gib`), `check` (`rollouts, tokens` re-scored, `token_mean_abs, seq_mean_abs, seq_abs_per_token`, `deviation`, and `first_attempt` with the failed sample's statistics when the check was repeated on the whole batch) and `timing` (`generate_s`: wall time of the generation shared by `batch_members` members; `score_s, check_s, update_s, publish_s, write_s`: this member's own; `publish`: `save_s, load_s, unload_s, cleanup_s`).

`state.json`: `id`, `seed`, `status` (`new`: no checkpoint; `active`; `done`), `step` (updates done at the last checkpoint) and `probes` (the probe summaries up to it). A probe summary, the base model's `probe_summary.json` and each label's entry of an evaluation's `summary.json` hold `n`, `score`, `valid`, `score_by_role`, `valid_by_role`, `score_by_family`, `truncated` and `completion_tokens` (`member.summarize`), with `step` and `time` for a probe and `adapter_sha256` for an evaluation label. `summary.json` also repeats the manifest's settings.

## Measured costs

None of the figures below was measured after the clean-up; they are from the same components before it and are the planning basis until the end-to-end check replaces them.

The 4B on one L20, open tasks, 32 problems × 4 attempts at 4,096 tokens (pilot H's smoke run and first steps, 29 November):

| Stage | Cost |
|---|---|
| building problems on 8 processes | the 64 fixed problems of 8 families about 45 s; a step of 32 stream problems about 35 s (280 CPU seconds) |
| generation, two members' 256 rollouts together | 290–315 s; the 12 GiB cache holds 87,000 tokens, so generation is bound by it |
| scoring a member's 128 attempts | 7–31 s (0.87 CPU seconds per attempt); 16 to 24 s with four workers scoring at once |
| consistency check | 4–8 s |
| update | 83–235 s (87,000 to 256,000 completion tokens); trainer peak 12.5 GiB allocated |
| card | 39.6 of 46 GB in use |
| a step of a two-member worker | 11 to 12 minutes |
| a probe of 64 problems | about a minute of generation and 10 s of scoring |

At a learning rate of 2e-4 the first update moved a member 0.014 nats per token and flipped its style; at 5e-5 pilot H's members reached 0.04 to 0.10 after 19 updates and 0.10 to 0.27 after 40. Answers shrank from about 1,400 tokens to 200 to 835 over the pilot, and a step's cost with them.

The 27B on two L20s, 24 problems × 4 at 4,096 tokens (28 and 29 November, single-answer problems): server start 85 s; one member's 96 rollouts 259 s at 470 tokens per second; an update 140–265 s at 285–330 completion tokens per second; overlapped, a member-step every 5.7 to 6.2 minutes, bound by the sampler. The server card holds 41.9 GB with an 8 GiB cache; the trainer card peaks at 37.6 GiB allocated. On open tasks the 27B's answers average 2,330 tokens and 28% are cut off, so a step costs about twice that.

## End-to-end check on one card

After any change to the engine, and before a run is trusted, this exercises the whole path on the 4B on one card `<g>` (`configs/run/smoke.yaml`: two members, four steps of 12 problems × 4, probes at steps 0, 2 and 4; about 40 minutes of card time):

```
source scripts/env.sh
CUDA_VISIBLE_DEVICES=<g> python -m evotaste.worker prepare configs/run/smoke.yaml      # problems on CPU (about 2 minutes), then the base probe
CUDA_VISIBLE_DEVICES=<g> python -m evotaste.worker run runs/smoke --members s1,s2 --checkpoint-every 1 &
# when logs/smoke/worker-s1-s2-*.log shows "step: s1@2, s2@2", kill it hard and resume:
kill -KILL %1
CUDA_VISIBLE_DEVICES=<g> python -m evotaste.worker run runs/smoke --members s1,s2 --checkpoint-every 1
python -m evotaste.method.run_report runs/smoke
CUDA_VISIBLE_DEVICES=<g> python -m evotaste.evaluate run runs/smoke --adapters base,population@4 --samples 2 --tag e4
```

What to check: the resumed worker logs `s1 resumed from …/step_000002` or a later checkpoint and finishes with both members `done`; every history line has a `check` within the profile's limits and a `deviation` that grows from 0; rollout records hold programs with per-instance scores, and some weights are non-zero; the run report lists the base model and both members at steps 0, 2 and 4 by role; the evaluation writes `runs/smoke/eval/e4/summary.json` with three labels of 128 records each. Killing the evaluation and running it again must make only the missing chunks. The judge and the comparison's stages are checked with `configs/comparison/example.yaml` (`docs/dev/OPEN_TASKS_NOTES.md`); the judge needs a card with 42 GB free.

## Known limitations

- The update is the plain on-policy policy gradient, with no importance correction for the remaining sampler–trainer mismatch (about 0.006 nats per token with the bf16 LoRA path).
- The 4B's consistency limits are absolute. A correctly served adapter's gap grows with its deviation (on the 27B by about 0.7% of it, summed), so a member that moves several tenths of a nat per token from the base model may fail the check without any fault, as a 27B member did at 0.41 before that profile's limits were made to grow with the deviation. Measuring the 4B's gap at large deviations and giving its profile the parts per deviation (`worker adopt` then moves a run onto them) is needed before a run of hundreds of steps.
- A failure that repeats (a consistency error, an attempt that stays undecided) is retried by the supervisor without end, and it stops every member of its worker. The protocol's rule for members that fail is not implemented yet.
- The consistency check cannot tell two consecutive versions of an adapter apart; stale weights are excluded by the version naming, not by the check.
- Sampling is seeded, but vLLM's numerics depend on batch composition, so a resumed step or a rerun reproduces samples only approximately.
- Shared-prefix rows are padded to the longest row of their micro-batch.
- A worker with more members than `server.max_loras` still works, but generation for the extra adapters queues; an evaluation of many adapters loads them all in one server, which serves `max_loras` of them at a time.
- The scoring version is bumped by hand. A change of scoring code that forgets it is caught only by the revision recorded next to every record.
- The whole training stream is built at prepare time, at about a CPU-second per problem and step for the cheap families and several for those whose reference is a long search: hundreds of steps take hours on 8 processes.
- Commands use paths relative to the repository root and must be started there.
