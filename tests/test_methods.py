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


def test_logra_step_scale_matches_the_predicted_kl_rule():
    from pocketrl.methods import kl_step_scale

    assert kl_step_scale(8e-4, 2e-4, 3.0) == pytest.approx(0.5)
    assert kl_step_scale(1e-6, 2e-4, 3.0) == 3.0
    assert kl_step_scale(float("nan"), 2e-4, 3.0) == 1.0


def test_rollout_backend_selection():
    import pytest
    from pocketrl.config import TrainConfig
    from pocketrl.engine import resolve_rollout_backend

    # CPU, the tiny model and multi-GPU runs always use the native decoder.
    assert resolve_rollout_backend("auto", model="tiny", device="cpu", gpus=1) == "native"
    assert resolve_rollout_backend("auto", model="Qwen/Qwen2.5-Math-7B", device="cuda", gpus=4) == "native"
    assert resolve_rollout_backend("native", model="Qwen/Qwen2.5-Math-7B", device="cuda", gpus=1) == "native"
    with pytest.raises(ValueError):
        resolve_rollout_backend("vllm", model="tiny", device="cpu", gpus=1)
    with pytest.raises(ValueError):
        TrainConfig(rollout_backend="fast")
