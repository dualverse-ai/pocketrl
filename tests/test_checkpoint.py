import pytest
import torch
from safetensors.torch import load_file

from pocketrl import PocketRLTrainer, TrainConfig, checkpoint


@pytest.mark.parametrize("retry", [
    "same", "different_scores", "optimizer.pt", "model.safetensors", "tokenizer.json", "stale_index",
])
def test_retry_after_pointer_write_failure(tmp_path, monkeypatch, retry):
    root = tmp_path / "run"
    scores = [1.0, 0.0, 0.0]

    def reward(prompts, completions, **columns):
        return scores

    def train(updates):
        config = TrainConfig(output=str(root), prompts_per_step=1, samples=3, updates=updates)
        return PocketRLTrainer(config, reward_fn=reward).train(resume=updates > 1)

    previous = train(1)
    marker = root / "latest.json"
    target = root / "step-000002"
    write_json = checkpoint.write_json

    def committed_state():
        return marker.read_bytes(), (previous / "optimizer.pt").read_bytes()

    def interrupt(path, payload):
        if path == marker:
            raise OSError("interrupted pointer write")
        write_json(path, payload)

    original = committed_state()
    with monkeypatch.context() as patch:
        patch.setattr(checkpoint, "write_json", interrupt)
        with pytest.raises(OSError, match="interrupted pointer write"):
            train(2)
    assert committed_state() == original
    assert (target / "optimizer.pt").is_file()

    if retry == "different_scores":
        scores[:] = [0.0, 1.0, 0.0]
    elif retry == "stale_index":
        (target / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    elif retry != "same":
        with (target / retry).open("r+b") as stream:
            stream.write(b"corrupt")

    backup = tmp_path / "uncommitted"
    if retry != "same":
        files = {p.name: p.read_bytes() for p in target.iterdir()}
        with pytest.raises(FileExistsError, match="--resume") as error:
            train(2)
        assert str(target) in str(error.value)
        assert committed_state() == original
        assert {p.name: p.read_bytes() for p in target.iterdir()} == files
        target.rename(backup)

    assert train(2) == checkpoint.latest_checkpoint(root) == target
    assert torch.load(target / "optimizer.pt", map_location="cpu", weights_only=True)["step"] == 2
    assert not (previous / "optimizer.pt").exists()
    if retry == "different_scores":
        assert (target / "run.json").read_bytes() == (backup / "run.json").read_bytes()
        before = load_file(str(backup / "model.safetensors"))
        after = load_file(str(target / "model.safetensors"))
        assert any(not torch.equal(before[name], after[name]) for name in before)
    assert train(3) == root / "step-000003"
