"""Exercise PocketRL's vLLM request construction without installing vLLM."""

from dataclasses import replace
import json
import sys
from types import SimpleNamespace

import pytest

from pocketrl import PocketRLTrainer, TrainConfig
from pocketrl.engine import Engine
from pocketrl.evaluation import evaluate
from pocketrl.vllm_eval import VLLMEvaluator
from pocketrl.vllm_rollout import VLLMRollout


class RecordingLLM:
    def __init__(self):
        self.calls = []
        self.action_logprobs = None

    def generate(self, inputs, sampling_params, use_tqdm):
        self.calls.append(sampling_params)
        results = []
        for prompt, params in zip(inputs, sampling_params, strict=True):
            ids = prompt["prompt_token_ids"]
            # Return completions out of order so their indices matter.
            outputs = []
            for index in reversed(range(params.n)):
                if self.action_logprobs is None:
                    token = 10 * ids[0] + index
                    logprobs = None
                else:
                    token = 5 + index  # The tiny tokenizer's digits 0 through 7.
                    value = self.action_logprobs(ids, [token]).item()
                    logprobs = [{token: SimpleNamespace(logprob=value)}]
                outputs.append(SimpleNamespace(
                    index=index, token_ids=[token], finish_reason="length", logprobs=logprobs,
                ))
            results.append(SimpleNamespace(outputs=outputs))
        return results


def child_seeds(params):
    # vLLM 0.33 ParentRequest adds the child index to each request's seed.
    return [p.seed + draw for p in params for draw in range(p.n)]


@pytest.fixture
def llm(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    return RecordingLLM()


def test_rollout_seeds_after_skipped_update_and_resume(tmp_path, monkeypatch, llm):
    def cpu_engine(model, **kwargs):
        engine = Engine(model, device="cpu")
        llm.action_logprobs = engine.action_logprobs
        rollout = object.__new__(VLLMRollout)
        rollout.llm, rollout.released = llm, False
        rollout.release = lambda: None
        engine.rollout = rollout
        return engine

    monkeypatch.setattr("pocketrl.engine.resolve_rollout_backend", lambda *args, **kwargs: "vllm")
    monkeypatch.setattr("pocketrl.engine.Engine", cpu_engine)

    def reward(prompts, completions, **kwargs):
        assert completions == list("01234567") * 16
        scores = [0.0] * len(prompts)
        if len(llm.calls) > 1:
            scores[0] = 1.0
        return scores

    config = TrainConfig(output=str(tmp_path / "full"), seed=7, prompts_per_step=16, samples=8,
                         updates=2, max_new_tokens=1, max_rounds=3)
    PocketRLTrainer(config, reward_fn=reward).train()
    first, second, third = llm.calls
    for batch in llm.calls:
        assert len(batch) == 16
        assert all(p.n == 8 and p.stop_token_ids == [2] and p.logprobs == 0 for p in batch)
    assert len(set(child_seeds(first))) == 128
    assert child_seeds(first) + child_seeds(second) == list(range(config.seed, config.seed + 256))
    assert child_seeds(third) == list(range(config.seed + 256, config.seed + 384))

    llm.calls.clear()
    split = replace(config, output=str(tmp_path / "split"))
    checkpoint = PocketRLTrainer(replace(split, updates=1), reward_fn=reward).train()
    assert json.loads((checkpoint / "run.json").read_text())["round"] == 2
    PocketRLTrainer(split, reward_fn=reward).train(resume=True)
    assert list(map(child_seeds, llm.calls)) == list(map(child_seeds, [first, second, third]))


@pytest.mark.parametrize("samples,seed", [(8, 42), (1, 42), (3, 2**31 - 1)])
def test_eval_seeds_across_tail_batch(tmp_path, llm, samples, seed):
    engine = object.__new__(VLLMEvaluator)
    engine.llm = llm
    engine.tokenizer = SimpleNamespace(
        encode=lambda text, **kw: [int(text)], decode=lambda ids, **kw: str(ids[0]),
    )
    rows = [{"prompt": str(i)} for i in range(17)]
    path = tmp_path / "eval.jsonl"
    args = dict(samples=samples, max_new_tokens=1, context_length=64, temperature=1.0, top_p=1.0, seed=seed)
    evaluate(engine, rows, lambda prompts, texts: list(map(int, texts)),
             output=path, prompt_mode="plain", **args)
    first, tail = llm.calls
    assert len(first) == 16 and len(tail) == 1
    assert all(p.n == samples for p in first + tail)
    assert set(child_seeds(first)).isdisjoint(child_seeds(tail))
    assert child_seeds(first + tail) == list(range(seed, seed + 17 * samples))
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["row"], r["draw"], r["reward"]) for r in records] == [
        (row, draw, 10 * row + draw) for row in range(17) for draw in range(samples)
    ]

    engine.generate([[i] for i in range(17)], **args)
    assert child_seeds(llm.calls[-1]) == child_seeds(first + tail)


def test_vllm_seed_range_includes_last_child(llm):
    engine = object.__new__(VLLMEvaluator)
    engine.llm = llm
    args = dict(samples=8, max_new_tokens=1, context_length=64, temperature=1.0, top_p=1.0,
                prompt_offset=2**60 - 2)
    engine.generate([[5], [6]], seed=0, **args)
    assert child_seeds(llm.calls[0]) == list(range(2**63 - 16, 2**63))
    with pytest.raises(ValueError, match="seed"):
        engine.generate([[5], [6]], seed=1, **args)
    assert len(llm.calls) == 1
