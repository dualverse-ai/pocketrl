import json
import math
from types import SimpleNamespace

import pytest
import torch

from pocketrl.cli import main


def _metrics(run):
    return [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]


def _weights(path):
    from safetensors.torch import load_file

    return load_file(str(path / "model.safetensors"))


@pytest.mark.parametrize("objective", ["dr-grpo", "grpo"])
def test_group_advantages_distinguish_exact_ties(objective):
    from pocketrl.loss import group_advantages

    for rewards in ([0.1] * 3, [-0.1] * 3, [0.1] * 8):
        assert group_advantages(rewards, objective) == [0.0] * len(rewards)

    # Three adjacent floats with an exactly representable mean of 0.75.
    gap = math.ulp(0.75)
    rewards = [0.75 - gap, 0.75, 0.75 + gap]
    expected = gap if objective == "dr-grpo" else gap / (gap * math.sqrt(2 / 3) + 1e-4)
    assert group_advantages(rewards, objective) == [-expected, 0.0, expected]


def test_uniform_rewards_skip_optimizer_step(tmp_path):
    from pocketrl import PocketRLTrainer, TrainConfig

    mixed = [1.0, 0.0, 0.0]
    groups = iter([mixed, [0.1] * 3, mixed])

    def reward(prompts, completions, **kwargs):
        return next(groups)

    config = TrainConfig(
        output=str(tmp_path), prompts_per_step=1, samples=3, max_new_tokens=1,
        updates=2, max_rounds=3, save_every=1,
    )
    checkpoint = PocketRLTrainer(config, reward_fn=reward).train()
    metrics = _metrics(tmp_path)
    assert [row["step"] for row in metrics] == [1, 1, 2]
    assert metrics[1]["frac_reward_zero_std"] == 1.0
    assert metrics[1]["updated"] is False
    assert metrics[1]["grad_norm"] == 0.0
    saved = json.loads((checkpoint / "run.json").read_text())
    assert (saved["step"], saved["round"]) == (2, 3)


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


def test_paper_7b_vllm_budget_fits_context_and_kv_restore():
    from pocketrl.config import TrainConfig, select_gpu_memory_utilization

    config = TrainConfig.from_recipe("paper-7b")
    fraction = select_gpu_memory_utilization(
        config.gpu_memory_utilization, config.gpu_memory_utilization_by_device, "NVIDIA GeForce RTX 4090",
    )
    # Reproduce the vLLM 0.32 budget on a 24 GB RTX 4090 using the measured CUDA memory snapshot.
    total_bytes = 25_393_692_672
    non_kv_bytes = 16_685_987_840  # Includes the shared BF16 weights.
    free_after_update = 469_041_152  # Available at KV restore with the failing 0.70 setting.
    bytes_per_token = 2 * 28 * 4 * 128 * 2  # K and V, layers, KV heads, head size, BF16 bytes
    kv_budget = math.ceil(total_bytes * fraction) - non_kv_bytes
    assert config.context_length * bytes_per_token <= kv_budget <= free_after_update


def test_paper_7b_vllm_budget_fits_context_and_kv_restore_on_h7():
    from pocketrl.config import TrainConfig, select_gpu_memory_utilization

    config = TrainConfig.from_recipe("paper-7b")
    fraction = select_gpu_memory_utilization(
        config.gpu_memory_utilization, config.gpu_memory_utilization_by_device, "NVIDIA GeForce RTX 5090",
    )
    # H7 vLLM 0.31 logged a 5.39 GiB KV budget at 0.67, with only 4.0 GiB at restore.
    # Estimate the new budget using the same non-KV footprint and the logged 31.36 GiB CUDA total.
    kv_budget_gib = 5.39 + (fraction - 0.67) * 31.36
    bytes_per_token = 2 * 28 * 4 * 128 * 2
    assert config.context_length * bytes_per_token / 2**30 <= kv_budget_gib <= 4.0


def test_vllm_memory_fraction_selection():
    from pocketrl.config import TrainConfig, select_gpu_memory_utilization

    config = TrainConfig.from_recipe("paper-7b")
    overrides = config.gpu_memory_utilization_by_device
    assert config.gpu_memory_utilization == 0.55
    assert overrides == {"NVIDIA GeForce RTX 4090": 0.67, "NVIDIA GeForce RTX 5090": 0.55}
    assert select_gpu_memory_utilization(0.6, overrides, "NVIDIA GeForce RTX 4090") == 0.67
    assert select_gpu_memory_utilization(0.6, overrides, "NVIDIA GeForce RTX 5090") == 0.55
    assert select_gpu_memory_utilization(0.6, overrides, "NVIDIA GeForce RTX 4090 D") == 0.6
    assert select_gpu_memory_utilization(0.6, overrides, "nvidia geforce rtx 4090") == 0.6
    assert select_gpu_memory_utilization(0.6, None, "NVIDIA GeForce RTX 4090") == 0.6


@pytest.mark.parametrize("value", [True, False, None, "0.55", 0, -0.1, 1, float("nan"), float("inf")])
def test_vllm_memory_fraction_rejects_invalid_values(value):
    from pocketrl.config import TrainConfig

    with pytest.raises(ValueError, match="gpu_memory_utilization"):
        TrainConfig(gpu_memory_utilization=value)
    with pytest.raises(ValueError, match="gpu_memory_utilization_by_device"):
        TrainConfig(gpu_memory_utilization_by_device={"NVIDIA GeForce RTX 5090": value})


@pytest.mark.parametrize("overrides", [0.55, [], {"": 0.55}, {42: 0.55}, {" GPU ": 0.55}])
def test_vllm_memory_fraction_rejects_invalid_device_maps(overrides):
    from pocketrl.config import TrainConfig

    with pytest.raises(ValueError, match="gpu_memory_utilization_by_device"):
        TrainConfig(gpu_memory_utilization_by_device=overrides)


def test_vllm_memory_fraction_does_not_change_checkpoint_compatibility():
    from pocketrl.config import TrainConfig
    from pocketrl.trainer import PocketRLTrainer

    old = PocketRLTrainer(TrainConfig())._compatibility()
    new = PocketRLTrainer(TrainConfig(
        gpu_memory_utilization=0.55,
        gpu_memory_utilization_by_device={"NVIDIA GeForce RTX 4090": 0.67},
    ))._compatibility()
    assert new == old
    assert "gpu_memory_utilization_by_device" not in old["config"]


@pytest.mark.parametrize("backend,overrides,reserve,expected", [
    ("vllm", {"NVIDIA GeForce RTX 4090": 0.67}, 0, 0.67),
    ("vllm", {"NVIDIA GeForce RTX 4090": 0.67}, 1, 0.6),
    ("vllm", None, 0, 0.55),
    ("native", {"NVIDIA GeForce RTX 4090": 0.67}, 0, None),
])
def test_engine_applies_vllm_memory_fraction_before_reserve_cap(monkeypatch, backend, overrides,
                                                              reserve, expected):
    from pocketrl import engine

    device_queries = []
    vllm_fractions = []
    policy = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen2", eos_token_id=1),
        eval=lambda: policy, requires_grad_=lambda _: None,
    )
    tokenizer = SimpleNamespace(eos_token_id=1)

    def gpu_name(device):
        device_queries.append(device)
        return "NVIDIA GeForce RTX 4090"

    def vllm_policy(root, *, gpu_memory_utilization, **kwargs):
        vllm_fractions.append(gpu_memory_utilization)
        return policy, tokenizer, object()

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", gpu_name)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (7 << 30, 10 << 30))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: object())
    monkeypatch.setattr(engine, "_snapshot", lambda *args: "model")
    monkeypatch.setattr(engine, "_load", lambda *args: (policy, tokenizer))
    monkeypatch.setattr(engine, "_vllm_policy", vllm_policy)

    engine.Engine("model", backend=backend, gpu_memory_utilization=0.55,
                  gpu_memory_utilization_by_device=overrides, reserve_bytes=reserve)
    assert device_queries == ([torch.device("cuda", 0)] if backend == "vllm" and overrides else [])
    assert vllm_fractions == ([expected] if backend == "vllm" else [])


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
