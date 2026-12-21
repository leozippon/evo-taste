"""Requests carry their sampling seed; a transient transport fault is retried within a bound; HTTP errors and
timeouts are never retried."""

import json

import httpx
import pytest

from evotaste import sampler
from evotaste.sampler import Request, Sampler

OK = {"choices": [{"index": 0, "text": "<answer>1</answer>", "token_ids": [5, 6], "finish_reason": "stop",
                   "logprobs": {"token_logprobs": [-0.5, -0.25]}}]}


def serve(monkeypatch, outcomes):
    """A Sampler whose requests meet `outcomes` in turn (an exception class, a status code, or 200 = success)."""
    calls, bodies = [], []

    def handler(request):
        outcome = outcomes[min(len(calls), len(outcomes) - 1)]
        calls.append(outcome)
        bodies.append(json.loads(request.content))
        if isinstance(outcome, type):
            raise outcome("injected", request=request)
        return httpx.Response(outcome, json=OK if outcome == 200 else {"error": "bad request"})

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(sampler, "RETRY_DELAY_S", 0.0)
    s = Sampler.__new__(Sampler)  # skips the server handshake
    s.url, s.base_model = "http://test", "m"
    s.bodies = bodies
    return s, calls


def generate(s):
    return s.generate([Request("m", [1, 2, 3], 1, 8, seed=1234)])


def test_transient_fault_is_retried(monkeypatch):
    s, calls = serve(monkeypatch, [httpx.ReadError, httpx.RemoteProtocolError, 200])
    [[sample]] = generate(s)
    assert sample.token_ids == [5, 6] and sample.logprob == -0.75 and len(calls) == 3
    assert [b["seed"] for b in s.bodies] == [1234] * 3  # a resent request keeps its seed
    assert {k: s.bodies[0][k] for k in ("temperature", "top_p", "n", "max_tokens")} == {
        "temperature": 1.0, "top_p": 1.0, "n": 1, "max_tokens": 8}


def test_retry_bound_fails_loudly(monkeypatch):
    s, calls = serve(monkeypatch, [httpx.ConnectError])  # a dead server
    with pytest.raises(RuntimeError, match="transport failed"):
        generate(s)
    assert len(calls) == sampler.RETRIES + 1


@pytest.mark.parametrize("outcome", [400, 500, httpx.ReadTimeout])
def test_no_retry_on_http_errors_or_timeouts(monkeypatch, outcome):
    s, calls = serve(monkeypatch, [outcome, 200])
    with pytest.raises((RuntimeError, httpx.ReadTimeout)):
        generate(s)
    assert len(calls) == 1


def test_publish_reports_its_parts_and_retires_the_old_version(tmp_path):
    s = Sampler.__new__(Sampler)
    s.root, s.current, s.counter, posts = tmp_path, {}, 0, []
    s._post = lambda route, body: posts.append((route, body["lora_name"]))
    first, parts = s.publish("m0", lambda p: p.mkdir())
    assert set(parts) == {"save_s", "load_s", "unload_s", "cleanup_s"}
    second, _ = s.publish("m0", lambda p: p.mkdir())
    assert first != second and not (tmp_path / first).exists() and (tmp_path / second).exists()
    assert posts == [("/v1/load_lora_adapter", first), ("/v1/load_lora_adapter", second),
                     ("/v1/unload_lora_adapter", first)]  # the new version is loaded before the old one goes


def test_a_server_runs_on_its_card_with_the_profile_flags_and_reports_why_it_failed(tmp_path, monkeypatch):
    started = {}

    class Popen:
        def __init__(self, cmd, env, **kw):
            started.update(cmd=cmd, env=env)
            self.pid, self.returncode = 1, 1

        def poll(self):
            return 1
    monkeypatch.setattr(sampler.subprocess, "Popen", Popen)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    cfg = type("S", (), {"kv_cache": "9G", "gpu_memory_utilization": 0.8, "max_num_seqs": 512,
                         "max_num_batched_tokens": 8192, "max_loras": 2})()
    log = tmp_path / "vllm.log"
    log.write_text("ValueError: an error of an earlier server in this file\n")
    server = sampler.Server(tmp_path / "m", "name", cfg, 32, log, max_model_len=32768,
                            extra_args=("--language-model-only",))
    server.start()
    assert started["env"]["CUDA_VISIBLE_DEVICES"] == "2" and started["cmd"][-1] == "--language-model-only"
    # the model's directory, served under the run's name of the model, so that no request names a machine's path
    assert started["cmd"][2:5] == [str(tmp_path / "m"), "--served-model-name", "name"]
    with open(log, "a") as f:  # what vLLM 0.34 logs when the recurrent-state cache is too small for max_num_seqs
        f.write("(EngineCore pid=9) ERROR 11-28 01:33:42 [core.py:1757] ValueError: max_num_seqs (512) exceeds "
                "available Mamba cache blocks (157). Each decode sequence requires one Mamba cache block\n"
                "    raise ValueError(\n"
                "RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}\n")
    with pytest.raises(RuntimeError) as failed:
        server.wait_ready()
    assert str(failed.value).startswith("vLLM exited with 1: ValueError: max_num_seqs (512) exceeds available Mamba")
    assert "earlier server" not in str(failed.value) and "Engine core initialization failed" in str(failed.value)
