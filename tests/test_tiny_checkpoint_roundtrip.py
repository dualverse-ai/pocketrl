import json
from pathlib import Path
import subprocess
import sys

import pytest
from safetensors.torch import load_file
import torch

from pocketrl.checkpoint import latest_checkpoint
from pocketrl.cli import main
from pocketrl.engine import Engine
from pocketrl.rewards import score_batch, toy


@pytest.fixture
def tiny_export(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        engine = Engine("tiny", device="cpu")
    engine.model.save_pretrained(tmp_path)
    engine.tokenizer.save_pretrained(tmp_path)
    return engine, tmp_path


def test_tiny_export_preserves_decode_and_reward(tiny_export):
    fresh, directory = tiny_export
    loaded = Engine(str(directory), device="cpu")
    for engine in (fresh, loaded):
        text = engine.tokenizer.decode([5, 6, 7], skip_special_tokens=True)
        assert text == "0 1 2"
        assert score_batch(toy, [{"prompt": "0 + 0 =", "answer": 0}], [text]) == [1.0]


@torch.no_grad()
def test_tiny_export_preserves_fp32_rope_and_logits(tiny_export):
    fresh, directory = tiny_export
    loaded = Engine(str(directory), device="cpu")
    frequencies = torch.tensor([1.0, 0.1, 0.01, 0.001], dtype=torch.float32, device="cpu")
    for engine in (fresh, loaded):
        rotary = engine.model.model.rotary_emb
        torch.testing.assert_close(rotary.inv_freq, frequencies, rtol=0, atol=0)
        torch.testing.assert_close(rotary.original_inv_freq, frequencies, rtol=0, atol=0)

    tokens = [5, 3, 6, 4, 7, 8] * 8
    torch.testing.assert_close(
        loaded.model.lm_head(loaded.hidden(tokens, offset=32)),
        fresh.model.lm_head(fresh.hidden(tokens, offset=32)),
        rtol=0, atol=0,
    )


def test_qwen2_bpe_export_uses_qwen_tokenizer(tiny_export):
    from transformers import Qwen2Tokenizer

    fresh, directory = tiny_export
    # Use the same vocab and model config as tiny to exercise the tokenizer format check.
    Qwen2Tokenizer(
        vocab=fresh.tokenizer.get_vocab(), merges=[],
        unk_token="<unk>", pad_token="<pad>", eos_token="<eos>",
    ).save_pretrained(directory)
    loaded = Engine(str(directory), device="cpu")
    assert isinstance(loaded.tokenizer, Qwen2Tokenizer)
    assert loaded.tokenizer.decode([5, 6, 7], skip_special_tokens=True) == "012"


def _train(run, method, updates, *, resume=False):
    args = [
        "train", "quickstart",
        "--model", "tiny", "--device", "cpu", "--rollout-backend", "native",
        "--seed", "42", "--refresh", "2", "--save-every", "1",
        "--method", method, "--updates", str(updates), "--output", str(run),
    ]
    if not resume:
        main(args)
        return

    # Resume in a fresh interpreter so training cannot mask cold-load failures.
    result = subprocess.run(
        [sys.executable, "-m", "pocketrl", *args, "--resume"],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _metrics(run):
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    for row in rows:
        del row["seconds"]
    return rows


def _optimizer(checkpoint):
    return torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)


def _assert_optimizer_equal(actual, expected, path="optimizer"):
    assert type(actual) is type(expected), path
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=lambda error: f"{path}\n{error}")
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            _assert_optimizer_equal(actual[key], expected[key], f"{path}[{key!r}]")
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), path
        for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
            _assert_optimizer_equal(left, right, f"{path}[{index}]")
    else:
        assert actual == expected, path


@pytest.mark.parametrize("method", ["actgra", "logra", "dense"])
def test_tiny_resume_matches_uninterrupted_training(tmp_path, method):
    continuous = tmp_path / "continuous"
    resumed = tmp_path / "resumed"
    _train(continuous, method, 4)
    _train(resumed, method, 2)

    metrics = _metrics(continuous)
    prefix = _metrics(resumed)
    assert [row["step"] for row in metrics if row["updated"]] == [1, 2, 3, 4]
    assert [row["step"] for row in prefix if row["updated"]] == [1, 2]
    assert prefix == metrics[:len(prefix)]
    checkpoint = latest_checkpoint(resumed)
    assert checkpoint.name == "step-000002"
    torch.testing.assert_close(
        load_file(checkpoint / "model.safetensors"),
        load_file(continuous / checkpoint.name / "model.safetensors"),
        rtol=0, atol=0,
    )
    before = _optimizer(checkpoint)
    assert before["step"] == 2

    _train(resumed, method, 4, resume=True)
    final = latest_checkpoint(resumed)
    expected = latest_checkpoint(continuous)
    assert final.name == expected.name == "step-000004"
    assert _metrics(resumed) == metrics
    torch.testing.assert_close(
        load_file(final / "model.safetensors"), load_file(expected / "model.safetensors"),
        rtol=0, atol=0,
    )
    after = _optimizer(final)
    assert after["step"] == 4
    _assert_optimizer_equal(after, _optimizer(expected))
    if method == "actgra":
        assert before["refitted_at"] == 0
        assert after["refitted_at"] == 2
