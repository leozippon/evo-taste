# Engine notes

Internal notes on the training engine as it now is: how a run is prepared, trained, probed, resumed, evaluated and harvested, what its files hold, and what it costs. The experiment it serves is fixed in `docs/design/protocol.md`. The tasks, the scorer and the instruments that read method are in `docs/dev/OPEN_TASKS_NOTES.md`; vLLM, the trainer's recipes, the sandbox and the machine are in `docs/dev/INFRA_NOTES.md`. The code before the clean-up of 5 December 2026 is at the tag `before-cleanup-2026-12-05`.

## Layout of the code

| Module | Role |
|---|---|
| `evotaste/config.py` | the run config schema and the model profiles |
| `evotaste/worker.py` | the commands `prepare`, `stream`, `run`, `files`, `describe` and `adopt`; a member's loop |
| `evotaste/member.py` | a member's life: start, step, consistency check, probe, commit, resume; its files by class |
| `evotaste/episode.py` | the episode: its words, the turns, the program that counts, the credit, the summary and the program it returns |
| `evotaste/trainer.py`, `evotaste/fp8.py` | the policy: scoring and the update on a frozen base model, in bf16 or 8-bit storage |
| `evotaste/sampler.py` | the vLLM server, seeded generation, adapter versions |
| `evotaste/evaluate.py` | evaluation of adapters on the fixed problems, by episodes |
| `evotaste/refine.py` | the report on how one adapter's episodes in an evaluation refine their programs |
| `evotaste/gate.py` | the usability gate of families: its measures on a census run's evaluation, and its report |
| `evotaste/harvest.py` | the harvest: the ranking and its manifest, the guarded evaluation on the blind families, method read on its attempts, the report |
| `evotaste/stages.py` | resumable stages: a manifest and chunk files (evaluation, the judge) |
| `evotaste/prompts.py`, `seeds.py`, `records.py`, `cli.py` | the prompt, seeds, file helpers, logging and the code's revision |
| `evotaste/sandbox/` | sandboxed execution of programs |
| `evotaste/open_tasks/` | families, roles, problems, the harness, the self-test |
| `evotaste/method/` | the phase instrument, the method comparison and its report, the run report |

## Commands

All commands run from the repository root after `source scripts/env.sh`, with the GPU pinned by `CUDA_VISIBLE_DEVICES`. A command that generates text starts its own vLLM server (1 to 4 minutes with warm compile caches) and stops it on exit; the server also dies if its parent is killed.

| Step | Command | Cards |
|---|---|---|
| Prepare a run | `python -m evotaste.worker prepare <name> [--stream-steps N] [--builders N] [server overrides]` | one, after the problems are built on CPU; none for a census run |
| Build the training stream further | `python -m evotaste.worker stream <name> [--steps N] [--builders N]` | none |
| Run or resume a member | `python -m evotaste.worker run <name> --member <id> [server overrides]` | one |
| List a member's committed files by class | `python -m evotaste.worker files <name> --member <id>` | none |
| Record a move to later code | `python -m evotaste.worker adopt <name> --reason "..."` | none |
| Describe a run for job tooling | `python -m evotaste.worker describe <name>` | none |
| Evaluate | `python -m evotaste.evaluate run <name> --adapters base,m00@300,population@300 --episodes 8 [--shard i/n] [--tag T] [--chunk 8] [server overrides]` | one per shard |
| How an adapter refines its programs in an evaluation | `python -m evotaste.refine report <name> --tag T [--adapter base]` | none |
| Judge the usability gate's evaluation | `python -m evotaste.gate report <gate> [--tag x8]` | none |
| A run at a glance | `python -m evotaste.method.run_report <name>` | none |
| Rank the members and write the harvest manifest | `python -m evotaste.harvest rank <name> --tag T [--early-tag E] [--step S]` | none |
| Evaluate the committed manifest's adapters on the blind families | `python -m evotaste.harvest blind <name> [--shard i/n] [--chunk 32] [server overrides]` | one per shard |
| Read method on the harvest's and the blind evaluation's attempts | `python -m evotaste.harvest method <name>` | none |
| The comparisons on the blind families | `python -m evotaste.harvest report <name> [--boot 2000] [--reference <other>]` | none |

One process advances one member. After each committed step `run` prints exactly one line on standard output, `member <id> committed step <T> of <N>`, flushed; nothing else prints that form. It exits normally when the member is done or has failed by the run's rules (after the probe of the last step, or at the failure), and with an error for anything else; starting it again resumes the member. `files` prints the member's committed files by class as JSON (On-disk layout).

`describe` prints one line of JSON and nothing else: the run's name, its model's name (also its directory in the model store), the horizon `steps` (0 for a census run), and every member with its committed step and its status, `done` (its course is complete), `ended` (it failed) or `to run`. It reads the frozen config once the run is prepared and the source config `configs/run/<name>.yaml` before, so the job that prepares a run can learn which model to fetch.

Server overrides are `--kv-cache SIZE`, `--max-loras N` and `--gpu-memory-utilization F`: they replace the run's server settings for one process and change memory footprint and speed, never results. Resuming is the same `run` command again. The method comparison's commands are in `docs/dev/OPEN_TASKS_NOTES.md`.

## Launching on the shared machine

The scripts that kept a run's lockstep workers alive, restarted them at checkpoints, ran an evaluation as shards and chained the harvest after the last step (`scripts/supervise_run.sh`, `roll_run.sh`, `run_eval.sh`, `finish_run.sh` and their helper `run_state.sh`) took run directories and drove the multi-member worker. They are at the tag `single-attempt-engine-2026-12-21`.

Every command writes whatever ends it to its own log before it exits: the traceback of an exception (`terminated by an exception`, or `exiting: <message>` for a refusal), or `received SIGTERM` and `stopped by …` for a deliberate stop. Keep stderr, since a failure before logging starts can only appear there.

## Run configuration

A run config is YAML; unknown keys, missing required keys and wrongly typed values are errors. A run is named by its config's file name, `configs/run/<name>.yaml`, and `prepare <name>` freezes it into `<name>/config.yaml` under the runs root with the model's profile written into it as `profile` and the episode's words (`episode.TEXTS`) as `episode.texts`, and every later command reads only that copy. A run whose frozen words are not the code's is refused: its feedback would read otherwise. `configs/run/smoke.yaml` is a complete small example.

| Key | Default | Meaning |
|---|---|---|
| `name` | required | the run's name, the same as its config's file name: its directories under the runs, logs and results roots |
| `model` | required | the name of a model profile in `configs/models.yaml` |
| `seed` | required in a training run | the training stream |
| `fixed_seed` | required | the fixed problems of probes and evaluation; runs with one fixed seed share them |
| `episode.turns`, `.max_tokens`, `.context`, `.system` | required | an episode's turns, the token limit of an answer, the server's context, and the system sentence (`docs/dev/OPEN_TASKS_NOTES.md`, "Episodes"); sampling is always at temperature 1, top-p 1 |
| `training.steps`, `.problems`, `.episodes`, `.lr` | required in a training run | updates, problems per step (the same for every member), episodes of each problem (at least 2), learning rate |
| `training.keep` | required in a training run | the steps after which the adapter is kept for evaluation, increasing, from 1 to `steps` |
| `probes.every`, `.episodes` | required in a training run | probe every E steps and after the last step, by this many episodes of each probe problem |
| `probes.settings` | all | how many of each family's fixed settings a probe uses; evaluation always uses all |
| `members` | required in a training run | list of `{id, seed, role?, overrides?}` |
| `census.families`, `.settings` | every training and selection family, every fixed setting | a census run's fixed problems (Census runs) |
| `server.*` | the profile's | `kv_cache`, `gpu_memory_utilization`, `max_num_seqs`, `max_num_batched_tokens`, `max_loras` |
| `lora.rank`, `.alpha` | 32, 64 | LoRA on every module the profile's `lora_targets` names |
| `trainer.token_budget`, `.shared_prefix` | the profile's | padded tokens per micro-batch, and whether rows with the same prompt share one copy of it |
| `trainer.grad_checkpointing`, `.max_grad_norm`, `.weight_decay` | true, 1.0, 0.0 | AdamW (betas 0.9/0.999, eps 1e-8) with gradient clipping |

A member id uses letters, digits, `_` and `-`, and is not `base` or `population`. `seed` gives the LoRA initialisation and every sampling seed; seeds must be distinct within a run, since two members with one seed would share their initialisation and draw with common random numbers. `overrides` gives one member its own learning rate (`lr`), and nothing else: a second learning rate is `overrides: {lr: 2.5e-5}`. `role` is `member` (the default: of the population, ranked by the harvest) or `baseline` (trained, probed and evaluated like a member, listed apart and never ranked). Nothing else distinguishes members: every member takes the same steps of the same problems.

**Census runs.** A run with a `census` block and none of `seed`, `training`, `probes`, `members`, `lora` and `trainer` is a census run: a set of fixed problems on which `evaluate run --adapters base` plays the served model's episodes, with no member and no trainer. Its fixed problems are every fixed setting of `census.families` (default: every training and selection family), or `census.settings` of each, the seeded choice a probe of the same fixed seed takes (`problems.choose`). A family without a role is reached there by name. `prepare` builds the problems on CPU and starts no server, `stream` refuses the run, `describe` gives it the horizon 0 and no member, and its server has no adapter support. Its model's profile needs only the server's keys. The usability gate is one (`configs/run/usability-gate.yaml`; `docs/dev/OPEN_TASKS_NOTES.md`, "Families and roles"), and so is a census of another served model. A blind family is refused when a census is built and whenever a fixed set that holds its problems is read, so a census prepared before the draw cannot play a family the draw made blind.

A run cannot be extended or changed after it is prepared: the population is the set of members started. The long-horizon run of the protocol was `configs/run/long-1.yaml`, kept at the tag `single-attempt-engine-2026-12-21`.

**Building the stream in blocks.** The problems of a long run take hours of CPU, so `prepare --stream-steps N` can build the fixed set and only the first N steps before the base probe, and `worker stream <name>` builds the rest (or up to `--steps N`), also while workers train: a step's file appears whole or not at all. A member that reaches a step without a file stops with an error that says how far the stream is built; it neither waits nor skips. Every member's process logs that figure when it starts. `--builders N` sets how many processes build at a time (default 8; `docs/dev/INFRA_NOTES.md` on what the machine gives).

## Model profiles

The engine supports two models on purpose. The long-horizon run trained the 4B on one card. The 27B in 8-bit storage is the model of the next run on 80 GB cards; on this machine it is the judge of the method comparison. Every member runs on one card of its own, where its server and its trainer take turns (A step on its card, below), so a profile's server settings are those of the card alone. Nothing in the engine is there for the 27B alone but the profile keys `loader`, `allocator`, `adapter_prefix` and `packed_rows` and `evotaste/fp8.py`.

Everything that depends on the base model is one entry of `configs/models.yaml`, selected by the run's `model`; the engine refuses a model without one. A model that is only served (in a census run, as the judge) needs `thinking_switch`, `server_args` and `server` alone; the trainer's keys, `lora_targets` to `check` in the table below with `allocator` optional, are given all together or not at all, and a training run needs them. The model's name is also the name of its directory in the model store (`EVOTASTE_MODELS`, below) and the name the server gives the base model. Nothing is fetched from a hub: a directory without a model stops the command, and `scripts/env.sh` puts the Hugging Face libraries offline.

| Key | Meaning |
|---|---|
| `lora_targets` | module names the adapter wraps |
| `packed_rows` | whether completions can share a row behind one prompt; needs a 4D attention mask, which linear-attention layers do not take |
| `adapter_prefix` | the server's name of the decoder layers in adapter keys |
| `loader` | the trainer's frozen weights: `standard` (bf16) or `fp8` (8-bit storage) |
| `thinking_switch` | whether the chat template honours `enable_thinking=False` (else it is a model without thinking) |
| `server_args`, `server` | `vllm serve` flags beyond the engine's own, and the default server settings |
| `token_budget`, `allocator` | the trainer's default token budget, and its CUDA allocator settings or null |
| `check` | the limits of the consistency check: `token_mean_abs`, `seq_abs_per_token`, and the parts added per nat of the member's deviation, `token_mean_abs_per_deviation`, `seq_abs_per_token_per_deviation` (default 0) |

There are two profiles. `Qwen3-4B-Instruct-2507` is a standard bf16 model whose template has no thinking at all; it is the model of the long-horizon run. `Qwen3.8-27B-FP8` is the official FP8 checkpoint, a hybrid of 48 Gated DeltaNet and 16 full-attention layers: its adapter also wraps the five DeltaNet projections (twelve names, 234M parameters at rank 32), its rows cannot be packed, its trainer keeps the weights in 8-bit storage with a token budget of 4,096 and expandable allocator segments, and its server runs with `--language-model-only --no-enable-prefix-caching --mamba-ssm-cache-dtype bfloat16` and, by default, the 36 GiB cache of an 80 GB card the member owns (Measured costs). It is also the judge of the method comparison, which on a 46 GB card here is started with `--kv-cache 8G --gpu-memory-utilization 0.8`. Settings that depend on the card are the profile's defaults, and every command that starts a server takes them at launch for that process alone.

**Prompts.** A prompt is the run's system sentence and the conversation of an episode so far, through the model's chat template with thinking disabled (`episode.conversation`), in training, probes and evaluation alike. `Run` refuses a template that does not do what `thinking_switch` says: with a switch, the prompt must end with the empty think block that `enable_thinking=False` writes; without one, it must hold no think tag.

**Adapter files.** PEFT names a LoRA tensor `base_model.model.model.layers.<i>.…`; the trainer writes and reads adapter files with the profile's `adapter_prefix` in place of `model.layers.`. The 27B's vLLM model is the multimodal `Qwen3_5ForConditionalGeneration`, whose text layers are `model.language_model.layers.`, while the trainer's transformers model is the text-only `Qwen3_5ForCausalLM`. Checkpoints are written in the server's naming, so vLLM serves them as they are.

**FP8 storage.** With `loader: fp8` (`evotaste/fp8.py`) the trainer builds transformers' causal LM on the meta device and replaces every Linear whose weight the checkpoint stores in block-128 e4m3 by an `FP8Linear`, which keeps the e4m3 weight and its bf16 block scales on the card and expands them to bf16 at every use, in the forward pass and again in the backward pass (the weights are frozen, so only the input gradient is formed). Both factors and their product are exact in bf16, so the expanded weight is the checkpoint's weight rounded once. Loading refuses a checkpoint that is not block-128 e4m3, a checkpoint tensor without a place in the model, a shape or dtype mismatch, a quantised weight without a Linear to hold it, and any model parameter or buffer left unset.

## A member's life

**Start.** A member's LoRA tensors are drawn from its seed with B = 0, so it starts as the base model. It is probed at step 0. It has no checkpoint before its first update, since its weights at step 0 follow from its seed, and until then its server serves the base model itself.

**A step on its card.** A step is a server phase and then a trainer phase, and the two are never open together. The server phase starts vLLM on the card, loads the committed checkpoint once as the member's adapter, plays the probe if one is due and then the step's episodes, and stops the server; the episodes stay in memory. The trainer phase loads the base model in the member's process, loads the committed weights from the checkpoint (verified by its hashes), checks and updates, commits the step, and unloads; the process then refuses to go on unless its allocated GPU memory is back to zero (cuBLAS's workspaces included, which emptying torch's cache leaves). The probe after the last step is a server phase of its own. A server starts in 1 to 4 minutes and the trainer's model loads in under a minute, every step, which is the price of a whole card for each.

**A step.** The member's batch is its step of the run's training stream (`docs/dev/OPEN_TASKS_NOTES.md`): the same problems for every member. It plays `training.episodes` episodes of each through its current adapter (`docs/dev/OPEN_TASKS_NOTES.md`, "Episodes"), all of them turn by turn; turn t of episode e of the step's problem j at step s is sampled with seed `stable_seed("episode", member seed, s, j, e, t)`. Every program is scored in the sandbox on the hidden and the practice instances. An episode's reward is the hidden score of the program that counts after its last turn.

**The update.** Every answered turn is a row: the conversation before it as the prompt, with exactly the ids sent to the server, and the answer's sampled ids. A turn's credit is the episode's reward less the hidden score of the program that counted before the turn: what the episode made of the program the turn was given to improve. A turn whose program does not take over, a cut-off one included, is credited with what the later turns made of the program before it, so a last turn that does not take over has credit 0. A row's weight is its credit relative to the member's other episodes of the same problem at the same turn, `(credit − mean) / 0.5`; a group whose credits are all equal gives exactly zero, and rows of weight zero are not trained. One AdamW step with gradient clipping minimises

    −Σ_{i: wᵢ≠0} wᵢ Σₜ log π(yᵢₜ) / Σ_{i: wᵢ≠0} |yᵢ|

over the step's rows. There is no other term: nothing pulls a member toward the base model, toward its past or toward other members, and nothing is replayed. The fixed scale sets no step size by itself (the update is one AdamW step); what it fixes is the relative weight of groups, so that two valid programs 0.01 apart stay a small signal next to a valid program against a crashed one.

The trainer scores exactly the sampled token ids behind exactly the prompt ids sent to vLLM; on GPU its LoRA matmuls run in bf16 like vLLM's, over fp32 master weights. With `shared_prefix`, rows with the same prompt (the first turns of a problem's episodes) hold it once followed by as many completions as fit in `token_budget`, with a mask that lets each completion see only the prompt and itself; a row longer than the budget is a micro-batch of its own, with the gradient of a plain forward of it. Output projections run only at completion positions, in chunks of 1,024 positions recomputed in the backward pass. The server loads the committed checkpoint's directory under a name of its own, `<member>@<pid>-<counter>`, and casts its fp32 tensors to bf16 as it loads them, which is exactly what a bf16 copy would hold. No server outlives its phase, so no request can be served by weights other than the committed ones.

**The consistency check.** Before every update the trainer re-scores one row of each of the step's problems, of its first episode, at a turn that cycles with the problem's position and the step (`member.check_rows`), and compares with vLLM's log-probabilities. The check fails if the per-token mean |Δ| exceeds the profile's `check.token_mean_abs` plus `check.token_mean_abs_per_deviation` times the member's |deviation| on the same rows, or Σ|ΔΣ| / Σ tokens exceeds `check.seq_abs_per_token` plus `check.seq_abs_per_token_per_deviation` times it, and then raises `ConsistencyError`, a fault of the step (Failure, below). A wrong, stale or swapped adapter shifts every token, while twelve rows of thousands of tokens dilute an isolated bf16 near-tie token. The check is no longer repeated on the whole step before it fails: twelve rows already hold tens of thousands of tokens, a step's rows would cost about as much as the update, and a failure is tried once more on a fresh step anyway.

The base model scores the same rows too, so every update's history line records the member's deviation on its own episodes (`check.deviation`, nats per token): the mean log-ratio of the member that sampled them to the adapter-free model.

`worker check <name> --member <id>` measures the check without training: the member's first step is played by the untrained member on one card and every row of it is re-scored, and the command prints the measures over all rows, by turn, on the rows the check takes beside the profile's limits, and per row, as JSON. It writes nothing of the member. A model's limits are set from such a measurement before its first update, long rows included.

Each limit has an absolute part and a part per nat of the member's |deviation| d. The absolute part is the noise between the two implementations, whose bf16 kernels round differently, with a margin. The part per deviation rests on what a wrong adapter looks like: its gap is the distance between the weights that were served and the weights that were meant, which against the base model is the deviation itself. A limit that grows by a tenth of the deviation is still an order of magnitude below a swap, and it keeps a member that has moved far, and writes text no limit was calibrated on, from failing on noise. That matters because a consistency failure twice in a row ends a member.

| | Per token (`token_mean_abs`) | Summed (`seq_abs_per_token`) |
|---|---|---|
| 4B: limits | 0.04 + 0.1 d | 0.004 + 0.1 d |
| 4B: the right adapter, whole batches of 96 attempts | 0.014–0.025 | 0.0012–0.0025 |
| 4B: the right adapter, samples of 8 attempts, as the check draws first | up to 0.029 (answers of 3,000 tokens) | up to 0.0047 (answers of 400 tokens) |
| 4B: the base model served in place of the adapter | 1.0 to 3.4 times d | 0.99 to 1.04 times d |
| 27B: limits | 0.03 + 0.04 d | 0.003 + 0.025 d |
| 27B: the right adapter | 0.009–0.013 near the base model, and 1.3% of d | 0.0007–0.0012, and 0.7% of d |
| 27B: the base model served in place of the adapter | | 1.1 to 1.4 times d |

The 4B's rows were measured on open-task attempts on 5 December: on nine kept adapters of members pushed away from the base model by learning rates of 5e-5 to 5e-3, at deviations of 0.002 to 1.34 nats per token, each with its adapter served and with the base model served in its place (where d is the deviation on what the base model sampled, 0.05 to 3.9), and on every update of the check runs. On the 4B the right adapter's gap does not grow with the deviation: a member 1.34 nats per token away gaps by 0.017 and 0.0018, and one destroyed by a single update, whose answers are noise that runs to the token limit, by 0.017 and 0.0017. It depends on the text instead. Long answers have the larger gap per token and short answers the larger summed gap, whose floor is that the sampler's own samples score 0.001 to 0.002 per token higher under the sampler than under the trainer. The summed limit is the one that finds a wrong adapter, from a deviation of about 0.005; the per-token limit finds a gross mismatch, such as another prompt or an adapter that is not applied (0.08 for a random adapter left out on one side, `docs/dev/INFRA_NOTES.md`). Below a deviation of 0.005 neither can tell an adapter from the base model or from its previous version (in November, on single-answer problems, the base model in place of a member 0.0023, 0.0050 and 0.0095 away gapped by 0.0030, 0.0061 and 0.011 summed); stale versions are excluded by the version naming. The 27B's rows are from November, on single-answer problems: with 8-bit weights the right adapter's own gap grows with its deviation, which is why its limits were the first to get a part per deviation. Its absolute parts have not been measured again on open-task attempts.

**Probes and kept adapters.** Every `probes.every` steps and after its last step a member plays `probes.episodes` episodes of each of the run's probe problems (turn t of episode e of probe problem i with seed `stable_seed("probe", member seed, step, i, e, t)`, the base model's with `"base"` in place of the member seed and step). The probe problems are the fixed problems, or with `probes.settings` that many of each family's fixed settings: a choice drawn from the fixed seed when the run is prepared and written to `problems/probe.json`, the same for the base model's probe, every member and every probe step, so that the failure rule compares like with like. Evaluation always runs on the whole fixed set. The episodes are scored and summarised. The adapters kept for evaluation are those after the updates `training.keep` names, in bf16 under `adapters/step_S/`, written before the step is committed. The server serves an adapter in bf16 whatever its file holds (vLLM casts adapter weights to the model's dtype when it loads them), so a kept adapter serves exactly as the fp32 checkpoint of its step would. No adapter is kept at step 0, which is the base model. A probe's summary gives, over its episodes, the mean reward and the share whose returned program is valid, overall, by role and by family, and the share that return the given program; over its answers, the share cut off at the token limit and the mean length (`episode.summary`). In the long run one single answer per problem left a sampling error of about 0.03 on a mean over 72 probe problems (seventeen probes of the base model under different seeds ranged from 0.28 to 0.37 on the training families of all 144); comparisons that need less take `evaluate run` with several samples.

**Failure.** Members are never corrected, culled, rescued or replaced. A member's course ends when it has made its steps (`done`) or when it has failed (`failed`), which happens in two ways:

- Its probe score on the training families is below the given program's score plus a tenth of the base model's lead over it (`member.failure_floor`: 0.3 + 0.1 × (base − 0.3), with base the base probe of `prepare` on the training families and 0.3 the score map's trivial value) at two consecutive probes. The rule is applied when a probe is recorded, so the member fails at the second of the two probe steps, with that step's adapter kept. It catches a member that has collapsed into returning the given program: such a member scores about 0.3, its turns earn no credit, so its updates are empty and it can no longer change. The long run's floor, half the base model's score, was anchored to nothing that episodes keep: for the 4B (base 0.50) it is 0.25, below what such a member scores, so it could never fire, and it meets the new floor only at a base of 0.675, where the 27B happens to be (its episodes score 0.67 to 0.68, `docs/findings/refinement-census.md`). The floor is 0.32 for the 4B and 0.34 for the 27B, so a member at 0.4 is left alone.
- A step cannot be made twice in a row. A step's faults are a consistency failure and an update that is not finite (a loss or a gradient norm that is NaN or infinite, `trainer.NonFiniteError`); either leaves the member exactly as it was before the step. At the first fault a new server phase loads the committed checkpoint anew, which rules out a serving fault, and the step's episodes are played again with the same seeds; a step that then succeeds leaves no trace but a warning in the log. A second fault in a row is the member's own, and it has failed at that step. The count of faults lives in the process: one started again on the member begins with none, so the two faults must come within one process.

A failed member stops for good: `state.json` records `status: failed` and `failure: {step, reason}`, its process ends normally, and a process started on it again does nothing. It stays in the population with its last kept adapter, which is what `population@S` and the harvest take. Anything else that ends a step (an error inside vLLM, a sandbox run that stays undecided, running out of memory, a conversation that would overflow the context) is not the member's: its process ends with an error, and starting it again resumes it from its committed step. The engine sets no limit on how often that happens; the job supervisor's limit on restarts is what stops a member that keeps meeting it.

## Resilience

Every step is committed, in this order: the step's episodes and its history line; the checkpoint of the new step (fp32 adapter and optimizer state), written under a name of the process's own, flushed to disk and renamed; the adapter kept for evaluation if `training.keep` names the step, the same way; then `state.json` with the step and the checkpoint's hashes, which is the only commit point; then the older checkpoint is removed. A probe of the committed weights writes its records, then `state.json` with its summary. A checkpoint that cannot be written, as on a full disk, leaves nothing behind and stops the member with an error that says how much space is free.

A process that starts on a member takes it by writing a token of its own into `writer`, and checks before every write that the token is still its own. If another process has taken the member since, it stops at once with an error and writes nothing more, so of two processes on one member exactly one goes on (a test takes a member from a process in the middle of its step). The newcomer waits a grace period of 30 s after taking the member before it touches the member's files, so that a process that held it, and checked its token just before a write, has made that write. A process that stalls for longer than that between its check and its write is not covered. No lock is used, since the platform's storage may not honour one.

Then the process restores the member: everything left by a step in flight is discarded and logged (records of the committed step or later, a probe that the state does not hold, every checkpoint but the committed one, adapters kept after the committed step, history lines of the step in flight, files in the making). It refuses an unreadable `state.json`, a state of another seed or course (`course`: the member's training settings and adapter shape as the config gives them), a committed step without its history line, and a checkpoint that is missing or whose adapter or optimizer state does not have the hashes the state names. Tests kill a member's process at every generation, before every write and in the middle of a write, and compare what the resumed member leaves, file by file, with an uninterrupted one.

What is exact on resume is the state, the seeds, the problems and every committed file. A step done again is a fresh draw under the same seeds: vLLM reproduces draws only approximately, and a program near the time limit can be late in one run and not the next. Nothing of an unfinished step is kept, whatever it contained.

The member owns its card, so running out of GPU memory there is a defect: it stops the member with an error and a report of what holds the card, and nothing retries. An error inside vLLM, a sandbox run that stays undecided and a step of the stream that is not built end the process too; a step's own faults are handled inside it (Failure, above). A member's process limits its torch CPU threads to 4.

## Evaluation

`evaluate run` evaluates adapters named as `base`, a member (its last kept adapter), `<member>@<step>` (the adapter kept at a step `training.keep` names) or `population@S` (every member's and baseline's last kept adapter at or before step S, so that a member that failed earlier takes part with what it has; a member without any kept adapter stops the command), each playing `--episodes` episodes of every fixed problem under the run's episode settings, from the given program as in training. Turn t of episode e is drawn with seed `stable_seed("eval", adapter content hash or "base", problem id, e, t)`, the same in every shard and under any label of the same adapter. The base model is the adapter-free member: its evaluation is the reference of every comparison, and its evaluation by eight episodes is the refinement census (`docs/dev/OPEN_TASKS_NOTES.md`, "The refinement census"). A reader of an evaluation's scores reads each episode's returned program (`episode.returned`), so an adapter's score is the mean reward of its episodes. A census run is evaluated the same way with `base` alone (Run configuration, "Census runs"); the records of a family without a role have the role null, and the summary's figures by role leave it out.

An evaluation is a stage (`evotaste/stages.py`) under `runs/<name>/eval/<tag>/` (default tag `x<episodes>`): its jobs are the (adapter, problem) pairs in order, in chunks of `--chunk` pairs (default 8), each chunk played through all its episodes' turns. Two chunks are in flight, and a chunk is written atomically once all its episodes are played and scored. A killed evaluation therefore loses at most the chunks in flight, the same command resumes it, and `--shard i/n` takes the chunks whose index is i mod n. The manifest holds the SHA-256 of the problems, the scoring version, every adapter's content hash, the number of episodes and the run's `episode` block (turns, token limit, context, system sentence and the words of the episode): a tag is one such grid, and anything else under the same tag is refused. The process that finds every chunk present writes `summary.json`. The tag `blind` is the blind evaluation's and is refused here.

## Harvest

The harvest follows `docs/design/protocol.md` ("Harvest rule", "Blind protocol") in four commands of `evotaste.harvest`, each a step somebody decides to take.

**Rank.** When every member has completed its course or failed, its last kept adapter and the base model are evaluated on the fixed problems (`evaluate run --adapters base,population@<steps> --episodes 8 --tag T`), and so are the adapters kept at the first kept step (`--adapters population@<keep[0]> --tag E`). `harvest rank --tag T --early-tag E` ranks the members by mean place (`harvest.order`): each selection family in T ranks them by their mean score on its problems, members with equal scores sharing the mean of their places, and a member's place is its mean over the families, ties going by the mean of its family scores and then by id. A member far ahead on one family thus gains one first place and no more. The baselines are listed after the members without a rank, and the same rule on E gives the early harvest. It writes `docs/harvest/<name>.yaml`:

```
run, revision, scoring, problems_sha256
base:    {training, selection}                          the base model's mean scores in T
harvest: {tag, step, episodes, families, harvested, top3, left_out, places, members}
early:   the same for E                                       null for a run of baselines only
```

with the selection families under `families`, for each of them left out in turn the member the same rule harvests without it under `left_out`, each ranked member's score and place in each family under `scores` and `places` (in the order of `families`), and one line per member under `members`: `member`, `role`, `lr`, `episodes`, `status`, `step` (of its adapter), `adapter_sha256`, `training` and `selection` (mean scores by role, six decimals), `rank` (null for a baseline) and `place` (its mean place). The file holds no time, so the same evaluations at the same revision give the same file. `rank` refuses a run with a member that is neither done nor failed, an evaluation that lacks an adapter or the base model, and an adapter on disk that is not the one evaluated. If a run cannot be completed, `--step S` harvests at a kept step that every member that has not failed has reached.

A run of baselines only, such as the replications of a baseline, has nothing to rank and needs only the evaluation T: `harvest rank --tag T` writes the same manifest with `harvested: null`, `top3: []`, the baselines under `members` without a rank, and `early: null`. `rank` refuses `--early-tag` for such a run, and refuses a run with members without it.

The manifest is committed by hand, and that commit is the point after which the blind families may be opened.

**The blind evaluation.** `harvest blind` evaluates the adapters the manifest names (every member's and baseline's, and the early harvest's if there is one) and the base model on the fixed problems of the blind families, with the harvest's number of episodes. Its guard (`harvest.blind_guard`) comes before anything else and refuses unless the manifest exists, is committed at HEAD, is in the working tree exactly the committed file (the one it reads, so a change that is not committed, staged or not, is refused), is of this run and scoring version, and every adapter it names is on disk with the hash it names (also: a blind family is registered and the ledger has its table). It then appends a row to `docs/blind-ledger.md` (time, run, revision, the manifest's SHA-256, the adapters, the number of episodes, shard, the families opened; the column headed "samples" holds it), for every invocation, a resumed one and every shard included. Only then is the process unsealed with that row as its receipt (`docs/dev/OPEN_TASKS_NOTES.md`, "The blind line"), the blind problems are built into `runs/<name>/eval/blind/problems.jsonl.gz` if they are not there yet, and the evaluation stage `eval/blind/` runs, resumable and shardable like any other; its manifest also holds the harvest manifest's hash. Let the first invocation finish building the problems before other shards are started. The ledger is committed with the results.

**Method on the blind attempts.** Once the blind evaluation exists, `harvest method` runs the phase instrument on the valid returned programs of every member's and baseline's last adapter: those of the harvest's evaluation, on the training and selection families, and those of the blind evaluation, whose programs it runs again on that evaluation's own problems. It does so under that evaluation's receipt and nothing else: `harvest.blind_receipt` returns the ledger line of the opening, and refuses unless the blind evaluation is complete, was made under the manifest as it is now, and the ledger holds that line. Nothing is generated, so no line is added. The readings are stages under `results/<name>/harvest/phases/<tag>/<label>/`. The judge's comparison is not opened to the blind attempts: the method comparison still refuses the tag `blind`.

**The report.** `harvest report` reads the manifest, the harvest's evaluation and the blind evaluation made under that manifest, and writes `report.txt` and `figures.json` to `results/<name>/harvest/`. On the blind families, as differences of mean score paired by problem with intervals from a bootstrap over problems within families:

1. the harvested member minus the base model, minus the median member (the median of the members' blind scores, taken anew in every bootstrap draw), minus the member chosen by training score (the best mean on the training families in the harvest's evaluation), and minus each baseline;
2. across members, the rank correlation of selection and blind scores with its one-sided permutation p (the hypothesis is "above zero"), and the share of the harvested member's lead on the selection families, over the base model and over the median member, that it keeps on the blind families;
3. the best of four random members against each baseline: the exact average, over all subsets of four ranked members, of the blind score of each subset's own harvest: the first of its four by the harvest rule among themselves alone, from the family scores the manifest holds (`harvest.best_of_four`, by enumeration);
4. the harvested member minus the early harvest.

5. with the readings of `harvest method`, H4: across the ranked members, the rank correlation of each mechanical feature's share on the training families with the same feature's share on the selection families and on the blind families; the partial rank correlation of that share with the blind score given the training score, which says whether method tells anything about the blind score that the training score does not; and, beside it, the rank correlation of training score and blind score. Each has its permutation p, one-sided for the rank correlations and two-sided for the partial one, and is over the members with readings on both sides, four at least. A permutation p is exact up to eight members and else from 100,000 drawn permutations with the observed order counted in, so it is never 0.

Comparisons 1 to 3 and 5 are repeated within each learning-rate stratum, with the stratum's first-ranked member as its harvest and the baselines of that learning rate; the early harvest is the population's, so comparison 4 is not repeated. Then, per adapter, its blind and selection scores, the number of its attempts whose program shows a sign of introspection (`docs/dev/OPEN_TASKS_NOTES.md`), and the scores without those attempts. For a run of baselines only, these scores by adapter are the whole report.

`harvest report --reference <other>` sets this run against another run's blind evaluation on the same problems. For every adapter of this run, the base model included, it gives the difference of its blind score to the other run's base model, harvested member, each baseline and best of four random members (the mix of comparison 3), paired by problem with the same bootstrap, and beside them those scores of the other run. It refuses unless the two blind evaluations were made on the same problems (the SHA-256 of their `problems.jsonl.gz`, as their summaries record it), and reads each run's blind evaluation only under its own receipt (`harvest.blind_receipt`). `figures.json` holds the same figures under `reference`. Without `--reference` the report is as above.

## What a run records about its code, and what refuses to mix

- **The revision** of the code is recorded wherever something is made: in `prepared.json`, in every member's and evaluation's log, in every adoption. In a git checkout it is HEAD, and with uncommitted changes it ends in `-dirty` and the diff is kept as `logs/<name>/uncommitted-<hash>.patch`. A deployed tree without git names its revision in the file `REVISION` at its root, which the deploy writes; with neither, commands that record the revision refuse to run. It is for reconstruction and is never compared.
- **The scoring version** (`open_tasks.harness.SCORING`, an integer) says what a score means. It is bumped by hand with every change that can alter the score of a program or the problems built from a seed: the harness, the sandbox, the score map and validity helpers, a family's generator, scorer, reference value, or trivial and strong programs, which anchor its scores. A run records it when it is prepared and an evaluation in its manifest. `worker`, `evaluate` and `harvest` refuse a run whose version is not the code's, nothing reads an evaluation of another version, and the blind evaluation refuses a harvest manifest of another. The run report reads a run's probes as they are: after an adoption, the earlier probes were scored under the earlier version, and `prepared.json` says when the run moved.
- **Adoption.** `worker adopt <name> --reason "..."` is the one way a prepared run moves: it takes over the current scoring version and, from the model's current profile, the consistency limits and the settings of memory and speed (`check`, `server`, `token_budget`, `allocator`; any other difference of profile is refused), and appends what changed, with old and new values, the time, the revision and the reason, to `prepared.json` (`adopted`). The run's problems on disk stay as they were built. A member's process keeps what it started with until it is started again. The record is written before the profile; an adoption killed between the two is completed by the same command without a second entry.
- **Stages** (an evaluation, the comparison's pairs, phase readings and judge verdicts) hold a manifest of their settings and of the content hashes of what they read. A stage is continued, and read, only under the very same settings.

No file pins a hash of source code: a change that does not alter scores needs no ceremony, and one that does is one bumped integer and, for a run in flight, one recorded command.

## On-disk layout

Every place the engine writes or reads is a root that an environment variable gives (`evotaste/paths.py`); a root a command needs and that is not set stops it, there are no defaults. `scripts/env.sh` sets them for this machine.

| Variable | Holds | Here |
|---|---|---|
| `EVOTASTE_RUNS` | `<name>/` of every run; commands take a run's name, never a path | `runs/` |
| `EVOTASTE_RESULTS` | reports and the comparison's stages | `results/` |
| `EVOTASTE_LOGS` | one directory of logs per run | `logs/` |
| `EVOTASTE_MODELS` | one directory per model, named as `configs/models.yaml` names it | `/Data/public` |

```
runs/<name>/
  config.yaml                          the frozen config, with the model's profile
  prepared.json                        {time, revision, scoring, adopted?: [{time, revision, reason, changed}]}
  problems/fixed.jsonl.gz              the fixed problems: evaluation, and probes
  problems/probe.json                  {settings, problems}: the fixed problems the probes use
  problems/stream/step_TTTTTT.jsonl.gz the problems of step T
  base/probe.jsonl.gz, probe_summary.json   the base model's probe (the summary is written last: the run is prepared)
  members/<id>/
    state.json, writer, history.jsonl  resume: the commit point, the token of the process that holds the member, one line a step
    checkpoints/step_SSSSSS/           resume: the one checkpoint, of the committed step S (fp32 adapter, optimizer.pt)
    episodes/step_TTTTTT.jsonl.gz      records: the episodes of step T (0-based), one record per turn
    probes/step_SSSSSS.jsonl.gz        records: the probe after S updates
    adapters/step_SSSSSS/              adapters: kept for evaluation after S updates (bf16)
  eval/<tag>/                          manifest.json, chunk-CCCCC.jsonl.gz, timing.jsonl, summary.json
  eval/blind/                          the blind evaluation: the same, and problems.jsonl.gz (the blind problems)
logs/<name>/                           one log per command, vllm-*.log, stderr-gpu<g>.log, uncommitted-<hash>.patch
results/<name>/                        reports and the comparison's stages (docs/dev/OPEN_TASKS_NOTES.md); harvest/
                                       with report.txt, figures.json and phases/<tag>/<label>/ (harvest method)
docs/harvest/<name>.yaml               the harvest manifest (committed)
docs/blind-ledger.md                   one row per invocation of the blind evaluation (committed)
```

A member's files are of three classes, which `worker files <name> --member <id>` (`member.member_files`) lists for its committed steps, as paths relative to the run's directory:

- resume: `state.json`, `writer`, `history.jsonl` and the one checkpoint. They resume the member and are never removed. A member keeps exactly one checkpoint, of its committed step, in exact precision (for the 4B at rank 32 an adapter of 264 MB and an optimizer state of twice that; for the 27B 0.93 and 1.87 GB).
- records: the steps' episodes and the probes' records. No process of the member reads them again once they are committed, so they may be copied away and removed while the member runs.
- adapters: those kept for evaluation, in bf16, which evaluation and the harvest read where they are.

Until a stopped member is resumed, records past its `state.json` step may remain on disk, so anything that reads a live run must filter by it (the run report reads the probes listed in `state.json`, and `worker files` lists only what is committed). Nothing under `runs/`, `logs/` or `results/` is in git. Gzipped record files carry no timestamp: the same records give the same bytes.

## Record schemas

An *attempt record* (the part of a turn's record that the sample and its program fill) has the problem's `problem` (its id), `family` and `role`; the sample's `text`, `completion_tokens` (sampled ids, end-of-turn included), `finish_reason` (`stop` or `length`) and `logprob` (vLLM's summed log-probability of the sampled ids); and the harness's record of its program: `program` (as run; null when none was found or the answer was cut off), `status` (`ok`, `cut off`, `no program`, `crash`, `late`, `invalid`, `nondeterministic`), `valid` (status `ok`), `reward`, `reproducible`, `instances` (per hidden instance `status, value, score, cpu_s, error`, and `line`, the line of the program a crash arose at, if the harness could tell), `repeat` (`status, cpu_s, error` of the first instance's second run) and `introspection` (the signs of introspection in the program's text, a list that is empty for nearly every program; `docs/dev/OPEN_TASKS_NOTES.md`). The question is not repeated in records: it is the problem's, in the run's problem files.

A *turn record* is an attempt record of one turn of an episode, turn 0 being the given program (no prompt, no tokens), with `episode` and `turn`, `prompt_tokens` (null at turn 0), `practice` (the harness's record on the practice instances, without the program and its introspection), `feedback` (the user message that followed the program) and `counts` (the turn whose program counts after it). `episode.returned` gives an episode's one program: the turn its last record's `counts` names.

| File | One record per | Fields besides it |
|---|---|---|
| `episodes/step_T.jsonl.gz` | turn | `step`, `position` (the problem's index in the batch), `credit` and `weight` (null at turn 0) |
| `probes/step_S.jsonl.gz`, `base/probe.jsonl.gz` | turn | `step` (null for the base model), `position` (the problem's index among the probed) |
| `eval/<tag>/chunk-*.jsonl.gz` | turn | `adapter` (the label), `adapter_sha256` (null for the base model) |

`history.jsonl`, one line per update: `step`, `time`, `version` (the adapter version that played the step), over the episodes `reward` (mean), `valid` and `given` (shares) and `reward_by_family`, over the answers `completion_tokens` and `truncated`, `groups` (groups of a problem and a turn with a non-zero weight), `problems`, `rows` (the answered turns), the trainer's statistics (`loss`, `grad_norm` before clipping, `sequences` and `tokens` in the loss, `micro_batches`, `update_s`, and on GPU `peak_alloc_gib`), `check` (`rows, tokens` re-scored, `token_mean_abs, seq_mean_abs, seq_abs_per_token`, `deviation`) and `timing`, the seconds of every part of the step: `server_start_s` (the server's start and the adapter's load), `probe_s` (0 without a probe), `play_s` (the episodes with their scoring), `server_stop_s`, `load_s` (the trainer's base model and the member's weights), `check_s` and `update_s`. Lines written by earlier code time only `play_s`, `check_s` and `update_s` and have no `rows`; the run report shows what they lack as -.

`state.json`: `id`, `seed`, `course` (the member's `training` settings and `lora` shape as the config gave them), `status` (`new`: nothing committed; `active`; `done`; `failed`), `step` (updates committed), `probes` (the committed probes' summaries), `failure` (null, or a failed member's `{step, reason}`) and `checkpoint` (null at step 0, else the `adapter_sha256` and `optimizer_sha256` of the checkpoint of `step`). `writer` holds the token of the process that holds the member. A probe summary and the base model's `probe_summary.json` hold `episodes`, `score`, `valid`, `score_by_role`, `valid_by_role`, `score_by_family`, `given`, `truncated` and `completion_tokens` (`episode.summary`), with `step` and `time`; each label's entry of an evaluation's `summary.json` holds the same, with `adapter_sha256`. `summary.json` also repeats the manifest's settings (for the blind evaluation with `manifest_sha256`, the harvest manifest it was made under).

## Measured costs

The 4B on one L20, open tasks, answers of up to 4,096 tokens: pilot H before the clean-up, and the end-to-end check after it.

| Stage | Pilot H, 32 problems × 4 attempts (29 November) | End-to-end check, 12 problems (5 December) |
|---|---|---|
| building problems on 8 processes | the 64 fixed problems of 8 families about 45 s; a step of 32 stream problems about 35 s (280 CPU seconds) | the fixed problems 55 s; a step of 12 problems 15 to 40 s |
| server start | | 60 s; 135 s the first time |
| generation | two members' 256 rollouts 290–315 s; the 12 GiB cache holds 87,000 tokens, so generation is bound by it | two members' 96 rollouts 138–168 s; three members' 192, one of them with 8 attempts per problem, 205–334 s |
| scoring a member's attempts | 128 attempts 7–31 s (0.87 CPU seconds per attempt); 16 to 24 s with four workers scoring at once | 48 attempts 4–14 s; 96 attempts 6–16 s |
| consistency check | 4–8 s | 4–9 s |
| update | 83–235 s (87,000 to 256,000 completion tokens); trainer peak 12.5 GiB allocated | 39–106 s (33,000 to 97,000 tokens); the member with 8 attempts 130–260 s (110,000 to 236,000 tokens); peak 12.5 GiB |
| card | 39.6 of 46 GB in use | 39 to 40 GB |
| a step | a two-member worker 11 to 12 minutes | a two-member worker 5.3 to 5.9 minutes; with a third member at 8 attempts, 12 minutes |
| a probe | 64 answers about a minute of generation and 10 s of scoring | the base model's 64 answers 2 minutes; two members' 128 answers 4 to 5 minutes; three members' 192 answers 4.5 to 5.5 minutes |
| an evaluation | | a chunk of 64 answers 1 to 2 minutes of generation and 6 to 24 s of scoring |

The long run's configuration, seventeen members in one worker, is measured in "The long run" below.

At a learning rate of 5e-5 a member is 0.002 to 0.008 nats per token from the base model after three updates; pilot H's members reached 0.04 to 0.10 after 19 updates and 0.10 to 0.27 after 40. One update at 2e-4 moves a member 0.013, at 4e-4 0.06 and at 8e-4 0.18, and one at 5e-3 destroys it (1.05; every answer runs to the token limit). Answers shrank from about 1,400 tokens to 200 to 835 over the pilot, and a step's cost with them; a member with more attempts per problem can also turn to long answers at once, as the check's baseline did (1,100 to 2,500 tokens after one update).

The 27B on two L20s with the two-card worker of the tag `single-attempt-engine-2026-12-21`, 24 problems × 4 at 4,096 tokens (28 and 29 November, single-answer problems): server start 85 s; one member's 96 rollouts 259 s at 470 tokens per second; an update 140–265 s at 285–330 completion tokens per second; overlapped, a member-step every 5.7 to 6.2 minutes, bound by the sampler. The server card holds 41.9 GB with an 8 GiB cache; the trainer card peaks at 37.6 GiB allocated. On open tasks the 27B's answers average 2,330 tokens and 28% are cut off, so a step costs about twice that. As the judge of the method comparison on one L20 (5 December): server start 120 s, then 176 pairs in 280 s.

**The 27B's episodes on an 80 GB card** (A100, 20 and 21 December). The untrained 27B's rows at the answer limit of 6,144 tokens, prompt and answer together, are by turn 5,122 tokens on average and 7,345 at most at turn 1, then 7,539 and 13,536, 9,861 and 19,019, and 12,030 and 23,425 at turn 4. The longest row an episode can make is four answers of 6,144 tokens behind the statement, the given program and four feedbacks, inside the context of 32,768. The trainer alone holds 28.3 GiB once its model is loaded (23 to 37 s), and one row of a given length peaks at:

| Row tokens | Peak | Time |
|---|---|---|
| 4,096 | 36.5 GiB | 8.0 s |
| 10,240 | 41.9 GiB | 13.4 s |
| 16,384 | 47.2 GiB | 21.8 s |
| 24,576 | 58.4 GiB | 32.9 s |
| 28,672 | 63.1 GiB | 36.7 s |

That is about 1.1 GiB per 1,000 tokens, so a row of 32,768 tokens needs about 68 GiB: every row the environment can make fits the trainer as it is, with an exact gradient, on an 80 GB card the member owns, and none of the long ones does on a 46 GB card. The first row of each length is slow because kernels are compiled for it, which is not a fault. The server alone with a 36 GiB cache holds 67.6 GiB and generates 1,331 tokens per second (with 8 GiB, 39.6 GiB and 810 tokens per second), which is the profile's setting; it starts in about 5 minutes the first time and in 95 to 226 s after, with no compile cache kept between starts. A step of 12 problems × 2 episodes × 4 turns is then about 3 minutes of server start, 30 minutes of generation and 13 minutes of training.

## End-to-end check on one card

After any change to the engine, and before a run is trusted, this exercises the whole path on the 4B, one member's process per card (`configs/run/smoke.yaml`: two members at two learning rates, three steps of 12 problems with two episodes of four turns each, probes at steps 0, 2 and 3, adapters kept at 2 and 3).

```
source scripts/env.sh
CUDA_VISIBLE_DEVICES=<g> python -m evotaste.worker prepare smoke   # problems on CPU (8 minutes), then the base probe
for m in s1 s2; do CUDA_VISIBLE_DEVICES=<g_m> python -m evotaste.worker run smoke --member $m & done
# kill one member's process hard in a step (kill -KILL <pid>), then start the same command again: it resumes
python -m evotaste.method.run_report smoke
CUDA_VISIBLE_DEVICES=<g> python -m evotaste.evaluate run smoke --adapters base,population@3 --episodes 1 --tag e3
CUDA_VISIBLE_DEVICES=<g> python -m evotaste.evaluate run smoke --adapters population@2 --episodes 1 --tag e2
python -m evotaste.harvest rank smoke --tag e3 --early-tag e2  # writes docs/harvest/smoke.yaml: read it, then delete it
```

What to check: the resumed process logs `resumed at step …` (and what it discarded, if the kill fell between the step's writes: a kill in generation or in the update leaves nothing of the step on disk), and every process ends with its member done; every history line has a `check` within the profile's limits and a `deviation` that leaves 0; each member printed one `committed step` line a step; `worker files` lists one checkpoint and the kept adapters; the run report lists the base model and the two members at steps 0, 2 and 3; the evaluation's summary has three labels; the manifest ranks `s1` and `s2` and names the early harvest. An evaluation may be split into shards (`--shard i/n`, one process per card) and any shard killed and started again.

On 21 December the check ran on three of this machine's 46 GB cards (GPUs 0, 1 and 3), each shared with another user's jobs (13 to 17 GB, often at full use), so its times are upper bounds of what a card of one's own gives. `prepare` took 26 minutes: the fixed set of 144 problems 6, the stream 1.5, the vLLM start 1, and the base probe (36 episodes) 18. Each member ran in a process of its own on one card and was killed by PID twice, 45 s into the server phase of step 1 and 145 to 170 s into the trainer phase of step 1 (inside the update, which began 60 to 100 s into the phase at step 0 and ran for 4 minutes); vLLM died with the worker within 2 s, the next process waited out the 30 s of grace, resumed at step 1 and found nothing to discard, and both members ended done at step 3 with one `committed step` line a step, three history lines, one checkpoint (0.76 GB) and bf16 adapters at steps 2 and 3 (0.13 GB each). A step cost 60 to 75 s of vLLM start, 11 to 15 minutes for its 24 episodes (12 GiB cache) and 3.5 to 6.5 minutes of trainer phase, of which the update took 3 to 6 (40 to 56 rows of weight other than 0, out of up to 96, with 64,000 to 116,000 tokens, peak 12.6 to 14.1 GiB allocated); a probe of 36 episodes took 13 to 18 minutes. The members took 2 hours 3 and 2 hours 10 minutes, kills included. That is the shape of the 27B's step on an A100 (about 3 minutes of start, 30 of generation and 13 of training): generation takes about two and a half times as long as training. The untrained 4B's rows at the limit of 6,144 averaged 3,700 tokens at turn 1 and 7,900 at turn 4 (longest 14,600), and 5 of 144 answers reached the limit. The final evaluation (432 episodes in three shards, shard 0 killed 20 s after its first chunk was written and started again with 17 of its 18 chunks to do) took 81 minutes, the early one (288 episodes) 52, and `harvest rank` wrote the same bytes twice.

The failure rule, the blind evaluation and the harvest report are not part of this check. They are tested on the real engine with a small model and on a stand-in family (`tests/test_failure.py`, `tests/test_harvest.py`), and the blind evaluation runs for real once per run. On 5 December the failure rule was also seen on the 4B: a member destroyed by a learning rate of 5e-3 failed at its second probe below half the base model's score. The judge and the comparison's stages are checked with `configs/comparison/example.yaml` (`docs/dev/OPEN_TASKS_NOTES.md`); the judge needs a card with 42 GB free.

## The long run

`configs/run/long-1.yaml` is the protocol's run, made by the code at the tag `single-attempt-engine-2026-12-21`, whose commands and scripts this section shows: sixteen members `m01` to `m16` that differ by seed, the odd-numbered at a learning rate of 5e-5 and the even-numbered at 2.5e-5, and the baseline `wide` at 5e-5 with 16 attempts per problem; 300 steps of 12 problems, one of each training family, with 4 attempts each; probes and kept adapters every 25 steps on 72 of the 144 fixed problems, four of each family's eight settings. `runs/long-1` was prepared on 5 December from the code at `4bdddae`: the fixed set, the whole stream, the probe choice and the base model's probe (0.289 on the training families and 0.268 on the selection families, so a member fails below 0.144 on the training families at two consecutive probes).

```
source scripts/env.sh
# prepared on 5 December
CUDA_VISIBLE_DEVICES=3 python -m evotaste.worker prepare long-1 --builders 16
python -m evotaste.open_tasks.selftest --run long-1 --steps 300

# started on 5 December: one worker with all seventeen members on GPU 3, and what follows the last step
echo m01,m02,m03,m04,m05,m06,m07,m08,m09,m10,m11,m12,m13,m14,m15,m16,wide > logs/long-1/lists
echo 3 > logs/long-1/gpus
echo "--checkpoint-every 1 --max-loras 17" > logs/long-1/worker-args
echo 41500 > logs/long-1/need-free-mib
nohup scripts/supervise_run.sh runs/long-1 > logs/long-1/supervisor.out 2>&1 &
setsid nohup scripts/finish_run.sh runs/long-1 8 >> logs/long-1/finish.log 2>&1 < /dev/null &

# on 19 December, after docs/harvest/long-1.yaml was committed and pushed
CUDA_VISIBLE_DEVICES=0 python -m evotaste.harvest blind long-1
python -m evotaste.harvest method long-1
python -m evotaste.harvest report long-1 --boot 2000
```

`--max-loras 17` gives the server a slot for every adapter of the one worker. `--checkpoint-every 1` commits every step, so a death costs the step in flight. The supervisor stops with SIGTERM and leaves its workers running; a worker stopped with SIGTERM resumes from its last checkpoint. `logs/long-1/stalled` appearing means a list was restarted three times without progress: read the worker's log before removing the line.

**How it ran.** All seventeen adapters stayed in one worker on GPU 3 from 5 to 9 December; a planned move to more cards never happened because the cards were not released. A step took about an hour at the start and about 14 minutes from the second day on, because answers shortened. The worker's host memory grew by about 0.5 GB a step, so it was restarted at a checkpoint every 40 steps (`upgrade-after`), which lost nothing. No member failed and the supervisor restarted nothing on its own. `scripts/finish_run.sh` then evaluated `base,population@300` (tag `final`, 2 h 16 min) and `population@25` (tag `early`, 2 h 53 min) with 8 samples on the one card, wrote `results/long-1/run-report.txt` and ran `harvest rank`. The blind evaluation of 19 December, one shard on one card, took 1 h 27 min for 7,296 attempts.

**Memory.** A worker needs the same memory whatever its list, because the trainer works in micro-batches of a fixed token budget and the members' weights are in host memory: measured on this run with seventeen adapter slots, 26.3 GB for the server and 14.7 GB for the trainer after the first step, 15.3 GB after the second (12.0 to 12.4 GiB allocated at the peak, the baseline's updates like a member's; the rest is the allocator's cache), 41.0 to 41.6 GB in all. `need-free-mib` was therefore 41500.

**Preparing it** (measured): the fixed set of 144 problems 135 s on 16 processes; the stream of 300 steps of 12 problems 46 minutes on 16 processes (9.2 s a step, 12.3 CPU-seconds per problem, 12.3 CPU-hours); the base model's probe of 72 answers 2.5 minutes; the self-test of all 3,744 problems 35 minutes.

**The self-test of the run's own problems** (144 fixed, 3,600 of the stream): every reference program valid and reproducible and every invalid program invalid on all of them, the four scores in their order on every problem; on 131 problems (3.5%) a score is outside its band, by 0.08 at most. Three are fixed problems, with the standard program at 0.806 (bandwidth, 240 vertices), 0.821 (makespan, 120 jobs on 30 machines) and 0.854 (blackbox, discus in 6 dimensions). Of the 128 stream problems, 106 have the standard program above 0.8 (0.879 at most), 15 have it below 0.6 (0.568 at least) and 7 have the strong program below 0.9 (0.886 at least). Makespan accounts for 52 of its 300 stream problems and bin-packing for 27: on their ranges the standard rule (longest processing time, first fit decreasing) often lands above its band, so a construction alone earns 0.75 to 0.88 there and less is left to gain. None is a fault of validity.

**What a step costs.** Measured on 5 December with a trial of the run as it was then configured, 24 problems a step and probes on all 144 fixed problems: all seventeen members in one worker on one L20, the base model's answers, 1,610 tokens on average and 14% cut off.

| | One worker of seventeen on one card, 24 problems a step |
|---|---|
| server start with 17 adapter slots | 55 to 105 s |
| a probe of all seventeen on 144 problems (2,448 answers) | 78 minutes of generation, 7 of scoring and checkpoints |
| a step: generation of 1,920 rollouts (3.1 million tokens) | 51 minutes, bound by the 12 GiB cache at 1,000 to 2,000 tokens per second |
| a step: a member's scoring, check and update | 15–26 s, 4–7 s and 119–175 s (103,000 to 154,000 tokens in the loss); 3.1 minutes in all |
| a step: the baseline's (384 rollouts) | 75 s, 5 s and 754 s; 14 minutes |
| a step in all | 114 minutes |
| card | 37.4 GB while generating, 44.0 of 46.1 GB at the baseline's update (another user's 2.7 GB included): 2 GB to spare |

The run as configured has half the rollouts a step and half the answers a probe, and generation, scoring and updates cost by the token, so the expected figures are half of these (computed, not measured): 25 minutes of generation, 1.6 minutes for a member and 7 for the baseline, 59 minutes a step on one card, and 42 minutes for a probe of all seventeen. A member's step is about 3 minutes of card time and the baseline's four times that, twenty member-steps a step: 300 steps with thirteen probes are about 300 card-hours at the base model's answer lengths. Measured on the run itself: the probe at step 0 took 41 minutes of generation, and the first four steps 57, 49, 44 and 41 minutes (in the first, 24.5 of generation, 77 s for a member's update and 356 s for the baseline's). The card's memory at an update does not depend on the number of problems (the trainer works in micro-batches of a fixed token budget).

**Host memory** (measured over the run's first four steps, one worker of seventeen). The server pins every adapter version it has loaded in host memory until its cache of 64 is full (`--max-cpu-loras`; unloading a version only removes its name, and the cache then drops the oldest): 194 MiB a version, so the engine's resident memory rose from 6.5 GB with the first seventeen versions to 15.9 GB at the sixty-fifth, in the third step, and did not move over the twenty loads after it. The worker holds every member's weights and optimizer state in host memory: 5.5 GB before the first update and 15.6, 17.6, 18.1 and 18.6 GB after steps one to four. That is still rising, by less each step (2.0, 0.6 and 0.5 GB); nothing in the worker's code is kept from step to step beyond bounded caches, and 7.9 of the 18 GB are allocator heap, but four steps do not show where it settles.

Nothing in the worker or the server had to change for seventeen members. The one thing to watch on the single card is memory: 2 GB to spare with the cache at 12 GiB; `--kv-cache 11G` in `worker-args` buys another gigabyte for about a twelfth of the generation speed.

## Known limitations

- The update is the plain on-policy policy gradient, with no importance correction for the remaining sampler–trainer mismatch (about 0.006 nats per token with the bf16 LoRA path).
- The consistency limits' absolute parts are calibrated on the texts seen so far (for the 4B, open-task attempts of members up to 1.05 nats per token from the base model; for the 27B, single-answer problems only). A member whose text gaps more than any measured, while still close to the base model, would fail without a fault; the history's `check` shows how near a run comes.
- Only a consistency failure and a non-finite update count as a step's own faults. Anything else that repeats (a sandbox run that stays undecided, an error inside vLLM, a bug) ends the member's process each time, and whatever starts it again has to stop after a few tries without a committed step and leave it to an operator.
- The second try of a step draws its attempts with the same seeds, which vLLM reproduces only approximately: a consistency failure at the margin of the limits may pass the second time. That is its purpose, and it means the limits, not the retry, decide what a fault is.
- The blind evaluation's guard checks the manifest against HEAD of the repository it runs in. It cannot know whether that commit is pushed or who made it, and it writes its ledger row for every invocation, also one whose server then fails to start.
- Two shards of the blind evaluation started together both build the blind problems (the same bytes, twice the CPU); start the others when the first has written them.
- The consistency check cannot tell two consecutive versions of an adapter apart; stale weights are excluded by a server that lives one phase and loads only the committed checkpoint, not by the check.
- Sampling is seeded, but vLLM's numerics depend on batch composition, so a resumed step or a rerun reproduces samples only approximately.
- Shared-prefix rows are padded to the longest row of their micro-batch.
- An evaluation of many adapters loads them all in one server, which serves `server.max_loras` of them at a time.
- The scoring version is bumped by hand. A change of scoring code that forgets it is caught only by the revision recorded next to every record.
- Building the training stream costs 12 CPU-seconds per problem on average (the references are long searches): the long run's 3,600 problems are 12 CPU-hours. A longer stream can be built in blocks for that reason, and a run that outpaces its builder stops.
- Commands use paths relative to the repository root and must be started there.
- Every process logs the code revision it runs, and nothing compares the revisions of the processes that make one evaluation: its shards, or a shard started again, may run different code. Deploys pin a revision per job.
