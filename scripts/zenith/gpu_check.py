"""GPU check of the existing engine on one card (a Zenith A100 80 GB): the vLLM server and the trainer of a model
profile, as the engine runs them, with the weights of the model store (paths.model) or at --model-dir.

  python scripts/zenith/gpu_check.py [--model Qwen3.8-27B-FP8] [--model-dir DIR] [--steps server,trainer,together]

server: start the server as the profile configures it (one adapter rank, the profile's KV cache) and with a KV cache
of --kv-cache, time each start to ready, read the card's memory, and time --conversations answers of up to
--max-tokens tokens at once. trainer: load the trainer and make one update on a single row of each --rows length
(prompt plus answer), timing it and reading its peak memory. together: the server with the profile's settings and the
trainer on the same card, one update of each length beside it. Prints one JSON line per measurement and writes them
to --out.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
import subprocess
import time
from pathlib import Path

import torch

from evotaste import paths
from evotaste.config import Lora, Trainer, load_profile
from evotaste.episode import conversation
from evotaste.sampler import Request, Sampler, Server
from evotaste.trainer import Policy, Sequence

PROMPT = ("Write a Python program that solves large instances of the capacitated vehicle routing problem as well as "
          "it can within two seconds of CPU time. Think it through first, then give the complete program.")


def card_mib() -> int:
    card = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", card],
                         capture_output=True, text=True, check=True).stdout
    return int(out.split()[0])


class Report:
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, **row) -> None:
        line = json.dumps(row)
        print(line, flush=True)
        with open(self.path, "a") as f:
            f.write(line + "\n")


def serve(model: str, model_dir: Path, profile, kv_cache: str, log: Path) -> tuple[Server, float]:
    server = Server(model_dir, model, dataclasses.replace(profile.server, kv_cache=kv_cache), Lora().rank, log,
                    max_model_len=8192, extra_args=profile.server_args)
    t0 = time.time()
    server.start()
    server.wait_ready()
    return server, time.time() - t0


def generate(server: Server, conversations: int, max_tokens: int) -> dict:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(server.model, local_files_only=True)
    prompt = conversation(tokenizer, [{"role": "user", "content": PROMPT}])
    sampler = Sampler(server.url, server.name, "gpu-check")
    try:
        t0 = time.time()
        out = sampler.generate([Request(server.name, prompt, 1, max_tokens, seed=k) for k in range(conversations)])
        seconds = time.time() - t0
    finally:
        sampler.close()
    lengths = [len(s[0].token_ids) for s in out]
    return {"conversations": conversations, "prompt_tokens": len(prompt), "answer_tokens": sum(lengths),
            "mean_answer": round(sum(lengths) / len(lengths)), "at_limit": sum(n >= max_tokens for n in lengths),
            "seconds": round(seconds, 1), "tokens_per_s": round(sum(lengths) / seconds, 1)}


def train_rows(policy: Policy, rows: list[int], report: Report, step: str) -> None:
    member = policy.new_member(0)
    rng = random.Random(0)
    for n in rows:
        prompt = [rng.randrange(1000, 100000) for _ in range(512)]
        seq = Sequence(prompt, [rng.randrange(1000, 100000) for _ in range(n - len(prompt))], weight=1.0)
        try:
            stats = policy.update(member, [seq], lr=1e-6)
            report(step=step, row_tokens=n, update_s=stats["update_s"], peak_alloc_gib=stats["peak_alloc_gib"],
                   peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 2), card_mib=card_mib())
        except torch.OutOfMemoryError as e:
            report(step=step, row_tokens=n, error=f"out of memory: {str(e).splitlines()[0]}", card_mib=card_mib())
            policy.release_memory()
        torch.cuda.reset_peak_memory_stats()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen3.8-27B-FP8", help="the profile in configs/models.yaml")
    ap.add_argument("--model-dir", type=Path, help="the weights (default: the model store's directory of --model)")
    ap.add_argument("--steps", default="server,trainer,together")
    ap.add_argument("--kv-cache", default="36G", help="the larger KV cache of the server step")
    ap.add_argument("--conversations", type=int, default=96)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--rows", default="4096,10240,16384,24576,28672")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    profile, model_dir = load_profile(args.model), args.model_dir or paths.model(args.model)
    steps, rows = args.steps.split(","), [int(n) for n in args.rows.split(",")]
    report = Report(args.out)
    log = args.out.with_suffix(".vllm.log")
    report(step="card", idle_mib=card_mib(), torch=torch.__version__, cuda=torch.version.cuda,
           device=torch.cuda.get_device_name(0))
    if "server" in steps:
        for kv in dict.fromkeys((profile.server.kv_cache, args.kv_cache)):
            server, load_s = serve(args.model, model_dir, profile, kv, log)
            try:
                report(step="server", kv_cache=kv, load_s=round(load_s, 1), card_mib=card_mib(),
                       **generate(server, args.conversations, args.max_tokens))
            finally:
                server.stop()
    trainer_cfg = Trainer(token_budget=max(rows), shared_prefix=False)
    if "trainer" in steps:
        t0 = time.time()
        policy = Policy(profile, Lora(), trainer_cfg, path=model_dir)
        report(step="trainer", load_s=round(time.time() - t0, 1), card_mib=card_mib(),
               alloc_gib=round(torch.cuda.memory_allocated() / 2**30, 2))
        train_rows(policy, rows, report, "trainer")
        del policy
        torch.cuda.empty_cache()
    if "together" in steps:
        server, load_s = serve(args.model, model_dir, profile, profile.server.kv_cache, log)
        try:
            served = card_mib()
            t0 = time.time()
            policy = Policy(profile, Lora(), trainer_cfg, path=model_dir)
            report(step="together", server_load_s=round(load_s, 1), server_mib=served,
                   trainer_load_s=round(time.time() - t0, 1), card_mib=card_mib())
            train_rows(policy, rows, report, "together")
        finally:
            server.stop()


if __name__ == "__main__":
    main()
