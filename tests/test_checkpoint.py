from shutil import copytree

import pytest
import torch
from safetensors.torch import load_file

from pocketrl import PocketRLTrainer, TrainConfig, checkpoint


def _train(root, updates, different_scores=False):
    def reward(prompts, completions, **columns):
        return [0.0, 1.0, 0.0] if different_scores else [1.0, 0.0, 0.0]

    config = TrainConfig(output=str(root), prompts_per_step=1, samples=3, updates=updates)
    return PocketRLTrainer(config, reward_fn=reward).train(resume=updates > 1)


def _snapshot(root, *extra):
    files = [root / "latest.json", root / "step-000001/optimizer.pt", *extra]
    return {path: path.read_bytes() for path in files}


@pytest.fixture(scope="module")
def interrupted_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("interrupted")
    _train(root, 1)
    before = _snapshot(root)
    write_json = checkpoint.write_json

    def interrupt(path, payload):
        if path == root / "latest.json":
            raise OSError("interrupted pointer write")
        write_json(path, payload)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(checkpoint, "write_json", interrupt)
        with pytest.raises(OSError, match="interrupted pointer write"):
            _train(root, 2)
    assert _snapshot(root) == before
    assert (root / "step-000002/optimizer.pt").is_file()
    return root


@pytest.mark.parametrize("retry", [
    "same", "different_scores", "optimizer.pt", "model.safetensors", "tokenizer.json", "stale_index",
])
def test_retry_after_pointer_write_failure(tmp_path, interrupted_run, retry):
    root = copytree(interrupted_run, tmp_path / "run")
    target = root / "step-000002"
    different_scores = retry == "different_scores"
    if retry == "stale_index":
        (target / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    elif retry != "same" and not different_scores:
        with (target / retry).open("r+b") as stream:
            stream.write(b"corrupt")

    if retry != "same":
        before = _snapshot(root, *target.iterdir())
        with pytest.raises(FileExistsError, match="--resume") as error:
            _train(root, 2, different_scores)
        assert str(target) in str(error.value)
        assert _snapshot(root, *target.iterdir()) == before
        backup = target.rename(tmp_path / "uncommitted")

    assert _train(root, 2, different_scores) == checkpoint.latest_checkpoint(root) == target
    assert torch.load(target / "optimizer.pt", map_location="cpu", weights_only=True)["step"] == 2
    assert not (root / "step-000001/optimizer.pt").exists()
    if different_scores:
        assert (target / "run.json").read_bytes() == (backup / "run.json").read_bytes()
        old = load_file(str(backup / "model.safetensors"))
        new = load_file(str(target / "model.safetensors"))
        assert any(not torch.equal(old[name], new[name]) for name in old)
    assert _train(root, 3, different_scores) == root / "step-000003"
