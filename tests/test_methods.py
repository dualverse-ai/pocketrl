import json

import pytest
import torch

from pocketrl.cli import main


def _metrics(run):
    return [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]


def _weights(path):
    from safetensors.torch import load_file

    return load_file(str(path / "model.safetensors"))


@pytest.mark.parametrize("method", ["actgra", "logra", "dense"])
def test_method_trains_and_resumes(tmp_path, method):
    run = tmp_path / method
    main(["train", "--method", method, "--updates", "2", "--output", str(run)])
    second = run / "step-000002"
    assert (second / "optimizer.pt").is_file()
    state = torch.load(second / "optimizer.pt", map_location="cpu", weights_only=True)
    assert state["step"] == 2

    main(["train", "--method", method, "--updates", "3", "--resume", "--output", str(run)])
    third = run / "step-000003"
    assert (third / "optimizer.pt").is_file()
    assert not (second / "optimizer.pt").exists()
    updates = [row for row in _metrics(run) if row["updated"]]
    assert len(updates) == 3 and all(row["grad_norm"] > 0 for row in updates)

    before, after = _weights(second), _weights(third)
    changed = [name for name in after if name.startswith("model.layers.") and not torch.equal(before[name], after[name])]
    assert changed, f"{method} did not update any decoder weight on resume"


def test_resume_rejects_a_different_method(tmp_path):
    run = tmp_path / "run"
    main(["train", "--method", "logra", "--updates", "1", "--output", str(run)])
    with pytest.raises(ValueError, match="changed since the saved checkpoint"):
        main(["train", "--method", "dense", "--updates", "2", "--resume", "--output", str(run)])


@pytest.mark.parametrize("bits,dtype", [(4, torch.bfloat16), (8, torch.float32)])
def test_low_rank_remainder_across_row_blocks(bits, dtype):
    from pocketrl.actgra import RoundingRemainder

    weight = torch.full((1025, 3), 1.5, dtype=torch.bfloat16)
    remainder = RoundingRemainder(weight, bits)
    generator = torch.Generator().manual_seed(42)
    update = torch.zeros((1025, 1), dtype=dtype)
    update[-2] = -1 / 128
    update[-1] = 1 / 256
    basis = torch.tensor([[1, 2, -1]], dtype=dtype)

    # At 1.5 the last row moves by half, one and minus half a BF16 ULP.
    expected = weight.clone()
    expected[-2] -= basis[0] / 128
    expected[-1, 1] += 1 / 128
    remainder.add_low_rank_(weight, update, basis, generator)
    if bits == 4:
        expected[-1, 0] += 1 / 128  # +8 carries, leaving -8 in the low nibble.
        assert (remainder.counts[:-2] == 0x88).all()
        assert remainder.counts[-2:].tolist() == [0x80, 0x00]
    else:
        assert (remainder.counts[:-1] == 0).all()
        assert remainder.counts[-1].tolist() == [127, 0, -127]
    assert torch.equal(weight, expected)

    # The second update consumes the remainders, giving exact whole ULPs.
    remainder.add_low_rank_(weight, update, basis, generator)
    expected[-2] -= basis[0] / 128
    expected[-1] = 1.5 + basis[0] / 128
    assert torch.equal(weight, expected)


def test_logra_step_scale_matches_the_predicted_kl_rule():
    from pocketrl.methods import kl_step_scale

    assert kl_step_scale(8e-4, 2e-4, 3.0) == pytest.approx(0.5)
    assert kl_step_scale(1e-6, 2e-4, 3.0) == 3.0
    assert kl_step_scale(float("nan"), 2e-4, 3.0) == 1.0


def test_rollout_backend_selection():
    import pytest
    from pocketrl.config import TrainConfig
    from pocketrl.engine import resolve_rollout_backend

    # CPU, MPS, the tiny model and multi-GPU runs always use the native decoder.
    assert resolve_rollout_backend("auto", model="tiny", device="cpu", gpus=1) == "native"
    assert resolve_rollout_backend("auto", model="Qwen/Qwen2.5-Math-7B", device="mps", gpus=1) == "native"
    assert resolve_rollout_backend("auto", model="Qwen/Qwen2.5-Math-7B", device="cuda", gpus=4) == "native"
    assert resolve_rollout_backend("native", model="Qwen/Qwen2.5-Math-7B", device="cuda", gpus=1) == "native"
    with pytest.raises(ValueError):
        resolve_rollout_backend("vllm", model="tiny", device="cpu", gpus=1)
    with pytest.raises(ValueError):
        resolve_rollout_backend("vllm", model="Qwen/Qwen2.5-Math-7B", device="mps", gpus=1)
    with pytest.raises(ValueError):
        TrainConfig(rollout_backend="fast")


def test_mps_config_and_availability(monkeypatch):
    from pocketrl.config import TrainConfig
    from pocketrl.engine import Engine

    assert TrainConfig(device="mps", gpus=1).device == "mps"
    assert TrainConfig.from_recipe("paper-1.5b", device="mps").device == "mps"
    with pytest.raises(ValueError):
        TrainConfig(device="mps", gpus=2)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(ValueError, match="MPS is not available"):
        Engine("tiny", device="mps", gpus=1)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available")
@pytest.mark.parametrize("method", ["actgra", "dense"])
def test_mps_trains_resumes_and_evaluates(tmp_path, method):
    run = tmp_path / f"mps-{method}"
    main(["train", "--device", "mps", "--method", method, "--updates", "2", "--output", str(run)])
    second = run / "step-000002"
    assert (second / "optimizer.pt").is_file()

    main(["train", "--device", "mps", "--method", method, "--updates", "3", "--resume", "--output", str(run)])
    third = run / "step-000003"
    assert (third / "optimizer.pt").is_file()
    assert not (second / "optimizer.pt").exists()

    before, after = _weights(second), _weights(third)
    changed = [name for name in after if name.startswith("model.layers.") and not torch.equal(before[name], after[name])]
    assert changed, f"{method} did not update any decoder weight on MPS resume"

    output = tmp_path / f"mps-{method}-eval.jsonl"
    main(["eval", "--device", "mps", "--checkpoint", str(run), "--output", str(output)])
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 16 * 8


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available")
def test_mps_rejects_logra(tmp_path):
    with pytest.raises(ValueError, match="not supported on MPS"):
        main(["train", "--device", "mps", "--method", "logra", "--updates", "1", "--output", str(tmp_path / "logra")])
