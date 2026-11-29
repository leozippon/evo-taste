# Scale notes

Internal current-state notes for the code of the larger-model stage. The design is `docs/design/scale.md`, the build specification `docs/dev/SCALE_SPEC.md`; the feasibility scout's measurements (forms of the 27B, memory, throughput) are in `docs/dev/SCALE_SCOUT.md`. It covers WP-M, the method census, and WP-S, the training engine on the 27B (last section).

## Method census: code and commands

| File | Role |
|---|---|
| `evotaste/method.py` | the stages, their manifests, prompts, pairs, judge parsing, the reader sample |
| `configs/method.yaml` | subject models and their servers, item draw, sample counts, seeds, and the instrument's texts: the alternatives prompt and the judge's prompt and definitions |
| `evotaste/analysis/method.py` | the report: accuracy, method variation, method on request, cross-model pairs, judge quality, typicality |
| `tests/test_method.py` | item draw, pairs, judge parsing, construct profiles, typicality statistics (about 5 s once the parts cache exists) |

All commands run from the repository root after `source scripts/env.sh`. A stage that generates needs one card (`CUDA_VISIBLE_DEVICES=<g>`, or two with tensor parallelism in the model's server arguments) with the model's `need_free_mib` free; it starts and stops its own vLLM server. `--limit N` runs on the first N items of the draw, under `results/method/<name>-limitN/`; give it to every stage.

| Stage | Command |
|---|---|
| Item draw | `python -m evotaste.method items configs/method.yaml` |
| Attempts | `CUDA_VISIBLE_DEVICES=<g> python -m evotaste.method attempts configs/method.yaml --model <label> [--shard i/n]` |
| Alternatives | `CUDA_VISIBLE_DEVICES=<g> python -m evotaste.method alternatives configs/method.yaml --model <label> [--shard i/n]` |
| Pairs | `python -m evotaste.method pairs configs/method.yaml` |
| Judge | `CUDA_VISIBLE_DEVICES=<g> python -m evotaste.method judge configs/method.yaml [--shard i/n]` |
| Analysis | `python -m evotaste.analysis.method results/method/<name> [--out DIR] [--labels FILE ...] [--boot 1000]` |

Attempts of both models are independent and can run side by side; alternatives need the same model's attempts, pairs need every model's attempts and alternatives, the judge needs the pairs. Shards of one stage split its chunks by index modulo n and may run on several cards at once; the last judge process to find every chunk present writes the reader sample. `--kv-cache` and `--gpu-memory-utilization` override the config's server settings for one process (memory and speed only), and `--attach URL` uses a running server of the stage's model (development).

## Stages and files

Everything is under `results/method/<name>/` (outside git):

| Path | Content |
|---|---|
| `items.tsv`, `items.json` | the draw: uid, domain, source, the 1.7B census's passes and samples; its manifest |
| `attempts/<label>/`, `alternatives/<label>/` | `manifest.json`, `chunk-NNNNN.jsonl.gz`, `timing.jsonl` |
| `pairs.jsonl.gz`, `pairs.json` | the pairs to judge; manifest |
| `judge/` | `manifest.json`, chunks, timing |
| `reader-sample.jsonl`, `reader-key.jsonl`, `reader-instructions.txt` | the pairs for independent readers, the key, and what the readers are told |
| `logs/` | the vLLM server logs |
| `analysis/` | `report.txt`, `figures.json`, `pairs.csv` |

A manifest holds the settings a stage's records depend on (for a generation stage the model's label, weights and server arguments, and the stage's section of the config, chunk size included, and for the two stages that score answers the verifier's `RULES_VERSION`; for the judge its whole section, its own server arguments included) and the SHA-256 of the manifests of the stages it reads, so a change anywhere upstream changes every manifest below it. A stage refuses to continue, and a downstream stage to read, records whose manifest is not the one the current config gives; the analysis checks that the recorded upstream hashes are those on disk. Memory and speed settings (`kv_cache`, `gpu_memory_utilization`, `max_num_seqs`, `max_num_batched_tokens`, `max_model_len`) are left out. The config's `name` is in no manifest, so a census directory can be copied under another name and a stage rerun there with other settings (see the smoke run below for a second judge on the same pairs). Verifier processes run whatever verifier code is on disk, so every stage also saves `git diff HEAD` at launch when the working tree is dirty (`logs/method-<name>/uncommitted-<sha>.patch`); records scored while the verifier is being edited can be traced, though only a bumped `RULES_VERSION` makes the manifests refuse them.

Records of attempts and alternatives have the census record shape (`census.sample_records`: part, uid, family, domain, kind, wrapper, context, variant, sample, text, completion_tokens, finish_reason and every `Score` field) plus `model`, `logprob_sum` and `logprob_mean` (the sampled tokens' log-probabilities under the full softmax, end-of-turn token included), and for alternatives `reference`, the attempt shown. A pair is `{id, kind, uid, domain, a, b, of}` with sides `{model, stage, sample}`; a judge record adds `judge`, `prompt_tokens`, `truncated_a/b`, `replies` (text, tokens, finish reason of each reply), `completion_tokens`, `parsed`, `thought`, `approach_a`, `approach_b`, `relation` (all three None when unparsed).

## Design

**Items.** Only the train part is read: tasks come from `Suites.items(source, "train")`, a census row naming any other uid stops the draw, and every later stage checks each uid of `items.tsv` against the train part again. Within each cell of domain and census stratum the target is split over the sources in proportion to their items (largest remainder), each source's share drawn by a seeded sample; the drawn items are then put in a seeded order, so that `--limit N` is a small random sample of the draw (the first 60 hold 35 math, 16 code and 9 logic items, every cell represented). Proportional allocation makes the math frontier 62% DeepScaleR (186 of 300) and the math sweet spot 38%, because those are where the 1.7B fails; code is KodCode alone.

**Subject prompts.** Attempts use the training prompt, `tasks.prompt_ids` (the one-sentence system prompt, thinking disabled). Before generating, a stage refuses a template that neither ends the prompt with the empty think block under `enable_thinking=False` (Qwen3 and the Qwen3.5-family template of the 27B do) nor is one without thinking (the 4B Instruct template ignores the flag and opens no think block), and refuses to write a chunk in which more than 1% of the samples contain `<think>` or `</think>`: a model may now and then write a literal think tag in a visible answer (one 27B sample in a chunk of 2,048 did, and stopped the first version of this check, which refused any), so such a sample is kept with `think_tag: true` and scored as written, and the analysis reports their count per model (none of the 1.7B census's 220,896 samples had one). Sampling is as in training: temperature 1, top-p 1, no top-k (`--generation-config vllm` keeps the 27B's recommended top-k 20 and top-p 0.95 out).

**Alternatives.** One user turn, under the same system prompt: the problem, "Here is a correct solution to this problem:" and the model's first correct attempt (lowest sample index with reward 1) between `<solution>` tags, the request for a different method, and the item's own answer instruction last, as in every training prompt. A multi-turn form (the attempt as the model's own previous turn) was not used because the two templates render earlier assistant turns differently (Qwen3 drops the think block, the Qwen3.5 template keeps an empty one), and the shown solution is not said to be the model's own. The request defines method as the design does and names no particular technique; its text is `alternatives.prompt` in the config. Alternatives are verified by the item's normal verifier.

**Pairs.** Spontaneous pairs are disjoint (an item with two or three correct attempts gives one pair, with four or more two), so that an item's two pairs are independent draws of its method variation. The requested pair is the reference and the first correct alternative; the cross pair takes the first correct attempt of each model, which, the samples being exchangeable, is a uniformly random correct one. The side shown first is a seeded coin flip per pair; a repeat shows its pair's sides swapped.

**Judge.** Greedy decoding through vLLM's structured outputs (xgrammar), constrained to a JSON object with exactly `approach_a`, `derives_a`, `approach_b`, `derives_b` (approaches at most 160 characters; the prompt asks for at most 15 words) and `relation` in that order, so the approaches are named before the verdict and a well-formed reply is guaranteed unless it is cut off. After each approach the judge gives `derives_a` / `derives_b`: whether that solution derives its answer by the method named, as opposed to guessing, asserting it, or reaching it after an abandoned or contradicted computation (the definition is `judge.derives`, shown to the judge and the readers); the analysis reports the share of non-deriving solutions and computes every method figure both on all pairs and on pairs where both sides derive. vLLM 0.34 supports this on the completions endpoint; its request model accepts the request body and xgrammar compiles the schema against the 27B's tokenizer, accepting a well-formed verdict and rejecting misordered keys (checked offline, no GPU). The reply is still parsed strictly (exactly these keys in this order, non-empty approaches, a known relation; nothing stripped or repaired, so a fenced or prefixed object is unparsed). A reply that does not parse is asked for once more with twice the token budget, because the only way a constrained greedy reply fails is being cut off, and repeating the same greedy request would repeat it; if that fails too the pair is recorded as unparsed. The judge sees the problem as the solvers saw it (with its answer instruction) and the two solutions verbatim, labelled only A and B; a solution longer than `solution_tokens` (1,500) keeps its first two thirds and its last third of that budget, with a marker giving the number of tokens left out.

Thinking is off by default (`judge.thinking: false`): the verdict object already makes the judge state both approaches first, and with thinking at the template's default effort (`xhigh`) the judge would generate thousands of tokens per pair over some 8,000 pairs. `thinking: low | medium | xhigh` renders the prompt with `enable_thinking=True` and that `reasoning_effort` and needs `--reasoning-parser qwen3` in `judge.args` (the config refuses otherwise), so that the JSON constraint starts after `</think>`; `thought` records whether the reasoning was non-empty. `judge.args` are server flags added for the judge's server only, so that a judge setting never changes the subject model's manifests.

**Judge budget.** With the 1.7B's correct answers as solutions, judge prompts are 960 tokens on average for code, 1,720 for logic and 1,900 for math (at most 3,750), and 9.5% of the 1.7B's correct math answers, 1.9% of logic and none of code are longer than the budget. Prompts therefore stay below 4,000 tokens; with 256 reply tokens (512 on the retry) a context of 8,192 would do, and the configured 16,384 (needed for alternatives prompts, which hold a whole attempt: up to 4,400 tokens on the drawn items, plus 4,096 new tokens) leaves room for longer 27B answers or a thinking judge.

**Mechanical comparison on code.** The construct profile of a program (the verifier's extracted program) is a set: recursion, for and while loops, comprehensions, sorting, hashing containers, heap, deque, bisect, itertools, regex, math, string methods, index scanning (`for` over `range(len(...))` or a subscripting `while`), early return, and loop nesting depth (1, 2, 3 or more). A pair's distance is the Jaccard distance of the two sets; the analysis reports its Spearman correlation with the verdict (same < variant < different) and its mean per verdict. It is a cross-check with its own notion of method: the judge prompt counts a library routine in place of hand-written code as a variant, which the profile may count as a change of constructs.

**Analysis.** Every interval resamples items within the draw's cells, and shares of pairs are ratios of item sums (pair-weighted, the pairs of an item resampled together). Accuracies over a domain or overall are for the designed sample, which over-represents the 1.7B's frontier and sweet spot; read them by cell. Typicality is the per-token mean log-probability of an attempt: on items with correct and wrong attempts, the within-item standardised difference (mean of correct − mean of wrong, over the SD of the item's samples), accuracy by within-item tercile (sizes 3, 3, 2 of 8), the share of all correct answers in the least typical tercile against its chance value 3/8, and all of these again after removing a within-item slope on log length fitted per domain over all items (the slope is held fixed in the bootstrap). Cut-off attempts stay in as wrong answers.

## Rescues

`python -m evotaste.rescues configs/rescues.yaml --model <label>` and `python -m evotaste.analysis.rescues results/method/<run>` (`evotaste/rescues.py`, `evotaste/analysis/rescues.py`, `tests/test_rescues.py`) ask whether a different method solves what a model's own attempt failed, against simply trying again. It reads a finished attempts stage of the run named in `configs/rescues.yaml` and writes `results/method/<run>/rescues/<label>/`, chained to the attempts by a manifest like the method census's stages (it is a separate module so that `method.py` and its config stay untouched while `method-2` runs).

For every item one of the model's attempts is designated by a seeded draw made before looking at any outcome; the item qualifies when that attempt is wrong and was not cut off, and at most 600 qualifying items are kept by a seeded draw. Both prompted conditions show the designated attempt as "an attempted solution to this problem, which may or may not be correct", 2 samples each: `different` asks in the alternatives stage's own words (read from the method config) for a genuinely different method, `again` asks to solve the problem again, carefully and in full; the item's answer instruction comes last and the normal verifier scores. The third condition, a plain resample, is the pass rate of the model's other attempts on the item. That estimate is unbiased only because qualification depends on the designated attempt alone: showing the first wrong attempt of an item selected for having one, or capping by the model's own stratum, selects on the other attempts, which then hold all of the item's successes, so their pass rate overestimates a fresh attempt by a factor of up to 8/7 (0.57 against 0.50 at a 50% pass rate; with eight attempts no estimator can correct this, since the target needs a ninth draw). A simulation in the tests shows both the bias of that rule and the absence of bias here. For the same reason the analysis compares `again` with the resample overall, by domain and by census stratum, and by the model's own stratum (which selects on the attempts) compares only `different` with `again`.

From the smoke's selection rates (40 of 60 items for the 1.7B, 8 of 60 for the 27B): the 1.7B and the 4B reach the cap, 600 items and 2,400 samples each, about 2.2 M generated and 1.5 M prompt tokens (15 to 20 minutes on an L20); the 27B about 240 items and 960 samples, about 1.4 M generated tokens (about an hour). In `method-2` a third chain (`logs/chain-rescues.sh`) runs them in the gaps of the main chains and stops its own process, to resume later, whenever a main-chain stage for its card is ready; it ends with `RESCUES-DONE` or `RESCUES-FAILED <stage>` in `chain.log`.

## Approaches

`python -m evotaste.approaches propose | solve | judge configs/approaches.yaml --model <label>`, `... reader configs/approaches.yaml` and `python -m evotaste.analysis.approaches configs/approaches.yaml` (`evotaste/approaches.py`, `evotaste/analysis/approaches.py`, `tests/test_approaches.py`) ask the method question without showing any solution, so that the answers stand on their own: a reader of the smoke's 27B alternatives found 81% of them announcing that they were alternatives or referring to the solution shown, and only 18 of 91 correct ones a different method. Outputs go to `results/method/<run>/approaches/<stage>/<label>/`, chained by manifests to the run's items and attempts and to the run's judge settings; a separate module and config, so that `method-2` cannot notice it.

The items are 600 of the run's 1,800 (math 300, code 180, logic 120), a seeded draw by domain alone, the same for every model, so that guided accuracy can be compared with the item's plain pass rate without bias. `propose` gives the plain problem and asks, in the definition of method of the alternatives request (checked to be the same text), for up to three genuinely different methods in one sentence each, without solving; the reply is constrained to a JSON list of one to three strings and sampled as in training. `solve` gives the plain problem, "Solve it by the following approach: ..." and the answer instruction, one sample per approach. `judge` runs the run's judge (definitions and derive flags included) on every pair of an item's correct guided solutions and on each against the model's first correct plain attempt. The analysis reports approaches per item, guided against plain accuracy and length, the shares of items with a deriving pair judged different among guided solutions and against the plain attempt, how often the first proposed approach is the plain attempt's method, and a lexical stand-alone screen (guided solutions that say they were given an approach or refer to another solution), with examples; `reader` draws 120 judged pairs for independent readers (`approaches/reader-*.jsonl`).

In `method-2` the chain `logs/chain-approaches.sh` starts once the rescue chain has ended: the 27B's propose and solve on GPU 7, the 1.7B's and 4B's on GPU 2, then the judge stages on whichever card is free, the reader sample and the analysis, ending with `APPROACHES-DONE` (`APPROACHES-FAILED <stage>` after a second failure). Creating `logs/approaches.stop` makes a running stage write its chunks in flight and exit (status 3); the chain then logs `APPROACHES-STOPPED` and releases the cards; a later restart resumes from the finished chunks. Expected on one L20 each: 27B propose about 5 minutes, solve about 65 (about 1,800 solutions, 2.3 M tokens), judge about an hour (about 2,700 pairs); the 1.7B about 10 minutes for propose and solve and 20 for its judge; the 4B about 25 and 50.

## Method comparison of members

`python -m evotaste.method_eval pairs | judge | reader configs/method-eval/<name>.yaml` and `python -m evotaste.analysis.method_eval configs/method-eval/<name>.yaml [--labels ...]` (`evotaste/method_eval.py`, `evotaste/analysis/method_eval.py`, `tests/test_method_eval.py`) ask whether a training run's members solve problems by another method than the base model, or than one another, from their evaluation records alone (no generation). The config names the run, the selection evaluation tags and the labels read from each (a label from one tag only), the base model's label, and each member's lineage and arm, from which the kinds of pair follow: `member-base` (a member's correct answer against a correct answer of the base model on the item), `sibling` (two members of one lineage in different arms), `cousin` (two members of one arm in different lineages) and `base-base` (the base model's two correct answers on one item, the floor; it needs an evaluation of the base model with two samples). Only real-data selection items are used; a unit gets at most `cap` items (300 per member and kind, and for base-base; 100 per pair of cousins, of which a member has three), spread over the domains as evenly as availability allows, drawn seeded. The judge is the method census's (the plain 27B, never an adapter, with its prompt, definitions and derive flags). Records are read only from `runs/<run>/eval/selection/<tag>/` of complete evaluations; every record must be of the selection suite and every uid of the open selection part. The analysis gives the shares judged different and variant or different by kind and arm, on all pairs and on pairs where both sides derive, each kind against the base-base floor on shared items, and member-base of one arm against the other within lineages; with reader labels, agreement and reader-calibrated shares. Dry run on pilot C's records (`f90` with three parents' `-fro` and `-pln` clones as arms, the base model from `null4`): 3,600 pairs drawn, every judge prompt built, and the analysis run on fabricated verdicts.

For pilot G (`configs/method-eval/pilot-g.yaml`) the evaluation must give the base model its own tag with two samples on the same items (an evaluation tag has one number of samples for all its adapters), and the clones' labels must be the ones the config names (`g1-pln@24`, ...). With 23 selection sources at 40 items each, at most about 5,100 pairs: 2,400 member-base, 1,200 sibling, 1,200 cousin, 300 base-base; about 1.5 to 2 hours of judging on one card, or half that in two shards.

## Reader calibration

`python -m evotaste.analysis.method results/method/<run> --labels <files>` reports, from reader labels of the judge's reader sample, per kind of pair and judge verdict the readers' labels and the share confirming the judge, and the headline rates calibrated by the readers: the share of each judge verdict among a set of pairs times the readers' rate of `different` (or of `variant or different`) for that verdict, pooled over kinds, summed; its interval resamples the items and, independently, the labelled pairs (a pair labelled twice counts once, with the mean of its labels). On `method-2` (five readers, 160 pairs) the judge's `same` is confirmed every time and its `variant` and `different` are mostly read as `same` or `variant`, so the calibrated rates are lower: different on request 12.6% [8.1, 16.8] for the 27B and 8.2% for the 4B, against the judge's 27.2% and 16.8%; spontaneous about 1 to 1.5% for every model. The same functions serve the method comparison of members.

## Serving the 27B

The FP8 weights take 27.9 GiB on an L20 (vLLM's "model loading" line, with `--language-model-only` so that the vision tower is not loaded), which leaves about 10 GiB of cache beside another user's resident 2.7 GB process. The cache is shared by attention tokens and the DeltaNet states: vLLM makes one page size for both, so a running sequence holds 3 state blocks (48 DeltaNet layers, 16 per block) plus one attention block per page of tokens, and the recurrent state, not the attention cache, bounds concurrency. With prefix caching on, vLLM puts the DeltaNet layers in its "align" mode, which also keeps a state checkpoint per page; our prompts share little, so the 27B runs with `--no-enable-prefix-caching`. No LoRA support is enabled (the method census serves no adapters). `max_num_seqs` must not exceed the number of state blocks (vLLM refuses at start).

The census serves the 27B as the training engine's profile does (`configs/models.yaml`): the DeltaNet state in bfloat16 (`--mamba-ssm-cache-dtype bfloat16`; the model's config asks for float32), which the scout found to leave sampler–trainer log-probability agreement unchanged, so that the census is taken under the conditions members train in; 9G of cache and 128 sequence slots. Measured on GPU 7 (28 November):

| State | Cache | Page (attention tokens) | Running sequences | Tokens/s | Where |
|---|---|---|---|---|---|
| float32 | 10G | 832 | 37–40 | 400–490 (434 over a whole job) | smoke, `results/method/_dev/serve27b.py` and the smoke's attempts (415) |
| bfloat16 | 9G | 448 | 40–73 | 440–710, 592 on average over the first 3 minutes | the full run |

The server is ready in 1–2.5 minutes. No sample contained a think tag. The 27B's answers are longer than the 1.7B's: 1,590–1,640 tokens on average for math (7–10% cut off at 4,096), 835–920 for logic, 510–540 for code (it explains around its program; the 1.7B writes the program alone, about 120). The model ships one multi-token-prediction layer that vLLM can use for speculative decoding; whether its log-probabilities and sampling stay exact at temperature 1 was not checked.

## Changes to shared code

- `census.run_chunks` is the census's pipelined chunk loop (two chunks in flight, atomic chunk files, the refusal of chunks whose verifier processes died, timing lines), now a function the census and the method census both call; `census.sample_records` is the record builder. The census's behaviour and its tests are unchanged.
- `sampler.Server` takes `max_lora_rank=None` (no adapter support), `max_model_len` (default 8,192 as before) and `extra_args` (further `vllm serve` flags); `sampler.Request` takes `temperature` (default 1) and `json_schema` (structured outputs). Engine calls are unchanged.
- `tasks.strata_rows` (formerly `_strata_rows`) is public.

## Spec points settled here

- "Up to 2 pairs of distinct correct attempts": disjoint pairs, so three correct attempts give one pair (above).
- "Retried once": with twice the token budget, since a greedy retry of the same request returns the same reply.
- "Refuses to mix records under different configs": per-stage manifests chained by hash, as described; the census itself has no such hash, only its strata-table check.
- `items.tsv` also has the census's `samples` column, so the file states its strata.
- The judge stage also writes `reader-instructions.txt`, generated from the judge's own method definitions and relations, so readers and judge read the same text.

## Dry run (28 November, no GPU)

- `tests/test_method.py`: 21 passed; `tests/test_census.py` and `tests/test_sampler.py` pass after the refactor.
- The full draw on the real census (`results/method/_dev/draw/`): exactly the targets per cell, all from the train part.
- Prompts for every drawn item on both templates (`results/method/_dev/prompts.py`, examples in `prompts.txt`): attempt prompts 120 (math) to 230 (code) tokens at the median; alternatives prompts up to 4,418 tokens; the lengths of judge prompts above.
- End to end on synthetic records (`results/method/_dev/synth/`: 82 items, the 1.7B's census answers as attempts and alternatives of both labels, fake log-probabilities and verdicts): the attempts and alternatives stages build and check every prompt and stop with nothing to generate, pairs are drawn (366: 180 spontaneous, 94 requested, 62 cross, 30 repeats), the judge stage builds every judge prompt and writes the reader sample, and the analysis runs with two fake label files. Changing the alternatives prompt made the alternatives stage, pairs and judge refuse; removing a judge chunk made the analysis refuse.

## Smoke run (28 November, GPU 7)

`results/method/method-1-limit60`: 60 items (`--limit 60`), the 1.7B and the 27B (float32 state, 10G), verifier rules `2026-11-28.literal-forms`; scratch scripts in `results/method/_dev/` (`smoke.sh`, `compare_judges.py`). Two earlier attempts were refused by the manifests when the verifier rules changed under them (`audit-2` → `final-form` → `literal-forms`), as intended. Every figure of the analysis is populated; with 60 items the intervals are wide.

| Stage | Work | Time | Rate |
|---|---|---|---|
| 1.7B attempts | 480 samples, 330,168 tokens | 98 s | 3,370 tokens/s |
| 1.7B alternatives | 41 items, 82 samples, 48,358 tokens | 32 s | 1,510 tokens/s (one short chunk) |
| 27B attempts | 480 samples, 594,351 tokens | 1,433 s | 415 tokens/s (float32 state) |
| 27B alternatives | 51 items, 102 samples, 139,457 tokens | 607 s | 230 tokens/s (prompts hold long attempts) |
| Judge, no thinking | 444 pairs, 1,960 prompt and 56 reply tokens each | 620 s | 1.40 s per pair |
| Judge, thinking low | 444 pairs, 1,980 prompt and 448 reply tokens each | 1,341 s | 3.02 s per pair |

Pairs: 158 spontaneous, 90 requested, 38 cross, and all 158 spontaneous pairs repeated swapped. Accuracy of the 27B on the 1.7B's frontier items 0.52 (the 1.7B's own: 0.04), compliance 0.94 against 0.996 because 7% of its answers are cut off at 4,096 tokens.

**The two judges.** On the 285 non-repeat pairs both parsed they agree on 91.6% (kappa 0.76); the thinking judge is the more conservative (19 pairs variant → same, 6 different → variant, against 2 and 3 the other way). Swapped repeats agree 95.6% (kappa 0.78) without thinking and 94.3% (kappa 0.67) with it; thinking left one pair unparsed after 3 retries (reasoning past 2,048 tokens). On code the no-thinking verdicts follow the construct distance (Spearman 0.70; mean distance 0.06 for same, 0.50 for variant, 0.63 for different).

**Reading 26 pairs** (`results/method/_dev/read26.txt`, disagreements first): both judges are right on the clear cases (forward against backward chaining, geometry against coordinates and Vieta, two pointers against prefix arrays, manual parsing against a regular expression, reworded copies as same). Thinking was better on 5 (input validation or the order of checks read as variant by the other judge; an accumulator recursion called different; a complement detour the other judge misdescribed), worse on 3 (a hash set against repeated `list.index` search called a variant; an assumption method against an equation, and on the dev pairs a matrix-identity step against a direct ratio, called same). The same reduction counted two ways (a linear Diophantine equation against partitions, on one problem) was called different for one model's pair and variant for the other's by each judge, in opposite directions: the variant/different boundary is the noisy one. Three definitions caused trouble and were revised in the config: the code text listed recursion against an explicit loop as different, which the judges rightly ignored for one algorithm written both ways (now a variant, with hash set against linear search and two pointers against prefix arrays as the examples of different); the logic and math texts named checking or eliminating options as a method, which made exhaustiveness read as method (now: going through the options after deriving the answer is checking; trying the options instead of deriving it is different). The revised definitions affect only the judge stage; they are yet to be run on the smoke pairs, where they should move some logic and code pairs from variant to same.

## Full run (method-2)

Three subjects (1.7B, 4B Instruct, 27B with the 16-bit state), the 27B as judge, cross pairs (1.7B, 27B) and (4B, 27B). The 27B attempts run in two shards of 29 chunks (64 items each):

```
CUDA_VISIBLE_DEVICES=<g> setsid nohup python -m evotaste.method attempts configs/method.yaml --model 27b --shard <i>/2 \
  > results/method/method-2/logs/attempts-27b-shard<i>of2.out 2>&1 < /dev/null &
```

The rest of the run is driven by two unattended chains under `results/method/method-2/logs/` (outside git; `chain_lib.sh`, `chain-gpu7.sh`, `chain-gpu2.sh`, `chain_util.py`), which log every stage start, end and wait to `chain.log` and stop with `METHOD-2-FAILED <stage>` when a stage fails twice (a failed stage is retried once after 60 s; resumable stages lose nothing); a `METHOD-2-RESTARTED` line supersedes earlier failures, which stay in the log. Before each server start a chain waits for its model's free memory and never touches other processes. GPU 7, after its attempts shard: 1.7B and 4B attempts and alternatives, then `pairs` (this chain alone runs it), judge shard 0 of 2, and the analysis once both judge shards are complete, ending with `METHOD-2-DONE`. GPU 2 starts only on the go-file `gpu2.go`: an optional re-judge of the smoke pairs under the current judge settings (dev script, output under `results/method/_dev/`), 27B attempts shard 1 of 2, 27B alternatives once both shards are done, and judge shard 1 of 2 once the pairs exist.

Projected from the smoke's per-item lengths and rates on one L20: 27B attempts about 16.6 M tokens, 7.8 GPU-hours at 590 tokens/s (the first minutes of the full run averaged 592 with 57 sequences running; 650–710 at the start, about 440 once the sequences are long); 27B alternatives about 4 M tokens, 3 hours; 1.7B attempts and alternatives about 1.2 hours; 4B (about 2,000 tokens/s, lengths not yet measured) about 2 hours; the judge about 14,000 pairs (three subjects), 4 to 5.5 hours without thinking and about twice that with it.

## Known limitations

- A correct-scored answer need not derive its answer: in the smoke a 1.7B attempt computed 1,000, found it among no options and boxed 220, and another reached True through a premise that does not hold. A lexical search finds such signs in about 4% of both models' correct non-code answers, mostly AQuA multiple choice (where some answer keys are themselves odd). The judge is told that both solutions are correct and has no way to say otherwise, so its verdicts on these pairs compare attempted approaches.
- Some KodCode problems prescribe the method ("reverse a list using recursion"), which bounds the variation that code can show; MMLU-Pro and ARC questions are often recall, where a line of argument is thin.
- Cut-off attempts count as wrong in the typicality statistics; a repetition loop is highly probable per token, which works against the hypothesis that correct answers are the typical ones; the length adjustment removes only a linear trend in log length.
- The construct profile is coarse and lexical (an import counts as use; a nested function's returns count for its parent).

## The engine on the 27B (WP-S)

The training engine runs Qwen3.8-27B in its official FP8 form through the model profile `Qwen3.8-27B-FP8` in `configs/models.yaml`. What a profile holds, how a prepared run keeps it, the 8-bit trainer and the consistency limits are described in `docs/dev/ENGINE_NOTES.md` ("Model profiles"); this section is about operating the 27B. Every mechanism (seeding, the update rules, the taste-shaped reward, revisits, clones, probes, evaluation, deviation) is the 1.7B's code; a run config names `model: Qwen3.8-27B-FP8` and leaves `trainer.shared_prefix` unset.

### Commands

| Step | Command |
|---|---|
| Prepare (one card) | `CUDA_VISIBLE_DEVICES=<g> python -m evotaste.worker prepare configs/run/<name>.yaml` |
| Worker (two cards: server, trainer) | `CUDA_VISIBLE_DEVICES=<a>,<b> python -m evotaste.worker run runs/<name> --members m1,m2 --checkpoint-every 1` |
| Supervised workers | `logs/<name>/gpus` holding pairs such as `0,6`, `need-free-mib` 42000, then `scripts/supervise_run.sh runs/<name>` |
| Evaluation (one card per shard) | `CUDA_VISIBLE_DEVICES=<g> python -m evotaste.evaluate run runs/<name> --suite selection --adapters … --per-family N [--shard i/n]`, or `SERVER_ARGS= NEED_FREE_MIB=42000 scripts/run_eval.sh …` |
| Deviation (one card) | `CUDA_VISIBLE_DEVICES=<g> python -m evotaste.evaluate deviation runs/<name> --items 20` |
| Census (one card) | a census config with `model: Qwen3.8-27B-FP8`, `need_free_mib: 42000` and `server: {max_loras: 1}` (the profile's other settings) |

`prepare` answers the probe set once plainly and once per context of the run's contexts file, about 11 minutes each: 37 minutes with two contexts, about 2.5 hours with the full file of twelve. A census smoke test (18 items × 8 samples, `--limit 2`) generated 147k tokens in 260 s through the profile's server.

### Cards, memory and costs

The server card holds the FP8 weights, two adapter slots, 8 GiB of cache shared by attention tokens and the recurrent states, and CUDA graphs: 41.9 GB with 40 to 55 sequences running. With a fixed cache budget vLLM skips its memory profiling, so the cache decides the room left for activations: at 9 GiB the server ran out of memory during a probe beside another user's 2.7 GB process (28 November, the acceptance run's first attempt), while 9 GiB on a card without such a process ran 55 to 80 sequences; the profile therefore gives 8 GiB, and `--kv-cache 9G` suits a card without a co-tenant. The trainer card peaks at 37.6 GiB allocated and 40 GiB reserved during an update (31.9 GiB while only scoring). Costs measured on one card with sampler and trainer in turn, 24 prompts × 4 at 4,096 tokens, answers of 990 to 1,560 tokens on average:

| Stage | Time |
|---|---|
| server start | 85 s with warm compile caches |
| one member's generation (96 rollouts) | 259 s (122k tokens, 470 tokens/s) |
| two members' generation together (192 rollouts) | 532 s (247k tokens, 465 tokens/s) |
| three members' generation together (288 rollouts, two adapter slots) | 653 s (369k tokens, 565 tokens/s) |
| consistency check (8 rollouts, about 10k tokens, by the member and the base model) | about 20 s |
| forward-only scoring (the taste-shaped reward's two passes over the correct rollouts) | about 1,100 tokens/s per pass |
| update | 140–265 s (44–91k tokens in the loss) |
| saving and loading an adapter (234M parameters in bf16) | about 3 s and 1 s |
| probe (357 items, one member) | about 11 minutes |

The update runs at 285–330 completion tokens per second with flash-linear-attention's kernels for the DeltaNet layers, 1.4 times the pure-torch fallback (`docs/dev/INFRA_NOTES.md`).

### Drift per step and the learning rate

The same unseeded member (lineage seed 31) was trained on the same prompts by each model: the shared stream of run seed 2026, 24 prompts × 4 at 4,096 tokens, the centred rule, learning rate 1e-4. Deviation is the mean over the member's own 96 rollouts of log p_member − log p_base per token, the measure of `evaluate deviation` on training answers; accuracy is the batch's training reward, with the base model's on the same prompts in brackets where it was measured.

| Updates | 1.7B deviation | 1.7B accuracy | 4B deviation | 4B accuracy | 27B deviation | 27B accuracy |
|---|---|---|---|---|---|---|
| 0 | 0 | 0.38 (0.41) | 0 | 0.81 (0.83) | 0 | 0.84 |
| 1 | 0.0015 | 0.51 (0.49) | 0.0008 | 0.73 (0.74) | 0.0005 | 0.72 |
| 2 | 0.0094 | 0.40 (0.44) | 0.0023 | 0.75 (0.79) | 0.0012 | 0.84 |
| 3 | 0.0214 | 0.35 (0.37) | 0.0050 | 0.70 (0.70) | 0.0032 | 0.73 |
| 4 | 0.0284 | 0.48 (0.47) | 0.0095 | 0.89 (0.89) | 0.0036 | 0.92 (0.86) |
| 5 | 0.0309 | 0.42 (0.35) | 0.0084 | 0.71 (0.79) | 0.0044 | 0.78 (0.72) |

At this learning rate the 27B moves about seven times less per update than the 1.7B and half as much as the 4B, and no model's batch accuracy leaves the base model's by more than the noise of 96 rollouts. For scale, pilot C's unseeded 1.7B members (48 prompts × 4) had moved 0.14–0.16 nats per token on probe answers by step 15 and 0.25–0.26 by step 30. At learning rate 3e-4 (the acceptance run's `u3`, deviation from the check's eight rollouts) the 27B moved 0.0054, 0.016, 0.027, 0.044 and 0.070 after updates 1 to 5, and 0.072 on 20 probe items after 6: as fast as the 1.7B at 1e-4 over the first three updates, then faster, growing about 1.6-fold per update. Its batch accuracy (0.81, 0.71, 0.79, 0.70, 0.82, 0.77) stayed within that of its 1e-4 siblings and of the base model on the same batches, its rollouts were cut off as often as its siblings' on the same batches, and on the probe set its answers shortened from 1,091 to 838 tokens on average with 7.3% then 3.4% cut off, its accuracy 0.689 then 0.661 (one sample of 357 items: a standard error of about 0.025). Pilot G uses 3e-4.

### How many members a worker carries

Generation time grows with the number of members almost in proportion: one member's step (96 rollouts) already fills the 40 to 80 sequences the recurrent-state cache can run, so two members together take 2.05 times one member's time and three 2.5 times, the third gaining only from the shared tail of long answers (with three adapters and two slots, vLLM takes the third in turn). An update takes about 4 to 5 minutes with the check. Done in turn, generation and updates make the two cards wait on each other, and a member's step costs about 8 to 9 minutes of a two-card worker at 24 × 4 (about twice that at 48 × 4), whatever the number of members. A two-card worker therefore overlaps one member's generation and scoring with another member's update (`docs/dev/ENGINE_NOTES.md`, "Two cards"), which needs at least two members; `--sequential` turns it off. Measured on GPUs 1 and 5 with an 8 GiB cache: three members in turn made 7.3 member-steps per hour (one joint generation of 288 rollouts in 887 s, then three updates); overlapped, three or four members made 9.7 per hour including the pipeline's start and about 10 in steady state, a member-step every 5.7 to 6.2 minutes, which is the generation's own time (one member's 96 rollouts in 300 to 380 s) while the trainer's part (200 to 300 s, 500 s with the taste-shaped reward) fits inside it. The pair is thus bound by the sampler. Two members per worker match the server's two adapter slots at a 9 GiB cache; more fit only by queueing adapters or by a smaller cache (fewer running sequences), and add nothing to a pair's rate.

### Acceptance run (28 November)

`runs/wps-accept27` on GPUs 1 and 5 with an 8 GiB cache (scratch scripts and raw figures in `logs/wp-s/` on the compute side): `u1` and `u2` unseeded at 1e-4 for 3 steps of 24 × 4, `u3` unseeded at 3e-4 for 6, `d1` seeded by two distillation updates of 8 prompts (KL 0.0082 then 0.0046, 38 and 52 s, peak 35.5 GiB); step 0 sequential, the worker killed with SIGKILL while `u1`'s step 1 was recorded but not checkpointed, the run extended by `u1-own` (taste +0.25 from `u1` at the clonable step 1, appended after `u1` had passed it), and resumed with the overlap. The resumed worker discarded `u1`'s uncommitted step, resumed the three members from their step-1 checkpoints and started the clone; every update passed the consistency check (0.009–0.015 per token, 0.0006–0.0016 summed). With the base model served in place of a member's adapter, on that member's next batch, the check failed for `u3` after 6 updates (whole batch 0.159, 0.082), `u1-own` after 3 (0.032, 0.0061) and `u1` after 3 (0.025, 0.0032, at the summed limit's margin, as its deviation of 0.0032 predicted), and passed with the adapter served. Probes: `u1` 0.754 → 0.729, `u2` 0.771 → 0.736, `u1-own` 0.722 → 0.765, `u3` 0.689 → 0.661, `d1` 0.679 after distillation. Selection evaluation of `u1` and `u2` on 44 items (one per family and source) in two shards, one per card, 6.5 minutes: macro 0.565 and 0.652. Deviation on 20 probe items: `u1`@3 0.0019, `u2`@3 0.0011, `u1-own`@3 0.0052, `u3`@6 0.072, `d1`@0 0.0056. The first attempt, at the profile's 9 GiB, ended when vLLM ran out of memory during the step-0 probe (above).

Rollouts were cut off at 4,096 tokens in 4 to 13% of a batch, the same for every member at a given step, so the batch decides it at these learning rates; 15 to 25% ran past the 2,048 free tokens and paid 0.02 to 0.04 of return on average. Math answers averaged 1,750 to 2,140 tokens with up to 30% cut off. Only 5 to 12 of a batch's 24 prompts had any advantage, the 1.7B's stream being mostly solved by the 27B; the taste-shaped clone gave 22 or 23 of 24 groups an advantage, its score's spread within groups was 0.0018 and 0.0031 nats per token (the 1.7B's at step 45: 0.03–0.04), and scoring its 75–80 eligible rollouts by member and base model took 134–156 s, 40% of its 350 s update, which itself covered three times as many rollouts as a plain member's.

### Pilot G

`configs/run/pilot-g.yaml` (WP-G in the build specification): four unseeded lineages `g1`–`g4` at learning rate 3e-4, 24 × 4, probes at 0, 12 and 24, clonable at 12, on the strata of the method census's 27B attempts. The table `results/census/method-2-27b/strata.tsv` counts passes of `correct_any` over the 8 attempts of each of the 1,800 items (rules `2026-11-28.literal-forms`, provenance in `provenance.json` there; 8 items would change stratum if the reward were counted instead), SHA-256 `ba5d559e…`. The stream's own mix cannot draw these strata (logic sources with a handful of sweet items), so the run sets `stream: {sweet: 0.55, frontier: 0.20, mastered: 0.25}`: every step holds 13 or 14 sweet, 4 or 5 frontier and 6 mastered items, 10 to 15 math, 7 to 10 code and 1 to 6 logic; over 24 steps 317 sweet items (math 134, code 136, logic 47), 115 frontier (math 91, code 8, logic 16) and 144 mastered, no item twice.

Phase 1 runs on GPUs 1 and 5 under the supervisor (`logs/pilot-g/`: `lists` `g1,g2,g3,g4`, `gpus` `1,5`, `worker-args` `--checkpoint-every 1`, `need-free-mib` 41000). Phase 2, once the parents have committed step 12, on two pairs with both arms of a lineage on one pair:

```
# uncomment the eight clone lines at the end of configs/run/pilot-g.yaml, then (no GPU needed):
python -m evotaste.worker prepare configs/run/pilot-g.yaml
printf 'g1-pln,g1-own,g2-pln,g2-own\ng3-pln,g3-own,g4-pln,g4-own\n' > logs/pilot-g/lists
echo '1,5 2,7' > logs/pilot-g/gpus        # the running supervisor starts both workers on its next pass
```

**Incident, 29 November: the consistency limit stopped `g1-pln`.** The worker of `g1-pln, g1-own, g2-pln, g2-own` (GPUs 1 and 5) died at 01:57 and again at 02:09 with `ConsistencyError` at `g1-pln`'s step 13: on all 96 rollouts the summed gap was 0.0032 and 0.0037 against the 27B's limit of 0.003, at a deviation of 0.41 (the per-token gap, 0.017, was within its limit), and the supervisor restarted it each time. The restart served the adapter afresh from the step-13 checkpoint, so a stale version from the overlapped pipeline was excluded; the list was taken out of `lists` and the worker stopped (its members committed at step 13). On the idle pair, five adapters were served as a worker publishes them and scored on 48 rollouts each (`logs/wp-s/diag_gap.py`): `g2`@12, `g4`@12, `g1`@12, `g1-own`@13 and `g1-pln`@13 at deviations 0.106, 0.155, 0.373, 0.366 and 0.406 gapped by 0.00091, 0.00113, 0.00253, 0.00245 and 0.00295 summed (0.68–0.86% of the deviation, the ratio not rising with it) and 0.011–0.015 per token, mostly as a positive bias of the sampler on its own samples (0.5–0.9% of each rollout's deviation), the same in both arms and the parent; serving the base model in place of an adapter had given 1.1–1.4 times the deviation. The limits now grow with the deviation, 0.03 + 0.04 d per token and 0.003 + 0.025 d summed (`docs/dev/ENGINE_NOTES.md`; commit 7017a3f), and `worker reprofile runs/pilot-g` wrote them into the frozen config at 02:35, recorded with the old values and the reason in `runs/pilot-g/prepared.json`; nothing else of the run changed. Touching `logs/pilot-g/upgrade-after` had the supervisor restart the `g3`/`g4` worker (GPUs 2 and 7) at its next checkpoint on the new limits, and the restored list restarted the other worker at 02:36.

**Incident, 29 November: the `g3`/`g4` worker died at its step-24 probe.** At 05:04, after 545 s of probe generation for `g3-pln` and `g3-own`, the probe's scoring raised `BrokenPipeError` sending a job to a verifier process. The supervisor's restarts from the step-23 checkpoints died the same way at 05:25 and 05:44, until the list was taken out of `lists` and the fourth restart stopped (backup in `logs/pilot-g/lists.bak`; all four members committed at step 23). Each worker had resumed after the step-12 probe, so its first scoring, of rollouts, ran in the overlapped pipeline's sampler thread, which started the verifier pool's processes. Their parent-death signal fires when the starting thread ends, not the process. The pipeline created a new sampler thread at each call, so draining it for the probe ended that thread and the kernel killed the idle processes; the pool then wrote to their closed pipes. Phase 1 escaped because its step-0 probe scored in the main thread first. Two defects, two fixes: the worker now keeps one sampler thread for its whole life, and both process pools (the verifier's and the procedural scorer's) replace a process found dead when a job is due for it. Tests cover a pool whose processes were started from a thread that has ended, an idle process killed from outside, and one sampler thread through every probe and clone-point drain (seven threads before the fix). The vLLM server's own parent-death signal is not exposed, since every server is started from the main thread.

### Known limitations

- A probe costs 11 to 15 minutes of sampler time per member on the 27B (15 with an 8 GiB cache; four members' step-0 probes took 59 minutes), and every member probes at its start and its end; the trainer card waits meanwhile.
- The consistency check catches a swapped adapter only after about three updates at learning rate 1e-4 (`docs/dev/ENGINE_NOTES.md`).
- `scripts/queue_workers.sh` starts one-card workers only; the supervisor takes pairs.
