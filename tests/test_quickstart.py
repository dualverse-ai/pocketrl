import json
from pocketrl.cli import main
from pocketrl.rewards import score_batch


def test_training_resume_and_evaluation(tmp_path):
    run = tmp_path / "run"
    main(["train", "--output", str(run)])
    first = run / "step-000003"
    assert (first / "optimizer.pt").is_file()
    main(["train", "--output", str(run), "--resume", "--updates", "4"])
    assert (run / "step-000004" / "optimizer.pt").is_file()
    assert (first / "model.safetensors").is_file()
    assert not (first / "optimizer.pt").exists()
    output = tmp_path / "heldout.jsonl"
    main(["eval", "--checkpoint", str(run), "--output", str(output)])
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 16 * 8
    assert all(row["reward"] in (0, 1) for row in rows)
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert len([row for row in metrics if row["updated"] and row["grad_norm"] > 0]) == 4


def test_custom_reward_receives_metadata():
    rows = [{"prompt": "a", "answer": "1", "weight": 0.5}, {"prompt": "a", "answer": "1", "weight": 2}]

    def reward(prompts, completions, answer, weight):
        return [scale * (got == want) for got, want, scale in zip(completions, answer, weight, strict=True)]

    assert score_batch(reward, rows, ["1", "2"]) == [0.5, 0.0]


def test_builtin_recipes_with_dots_load():
    import pytest
    from pocketrl.config import TrainConfig

    for name, model in (("paper-1.5b", "Qwen/Qwen2.5-Math-1.5B"), ("paper-7b", "Qwen/Qwen2.5-Math-7B"),
                        ("paper-27b", "Qwen/Qwen3.8-27B")):
        assert TrainConfig.from_recipe(name).model == model
    with pytest.raises(FileNotFoundError):
        TrainConfig.from_recipe("no-such-recipe")


def test_eval_and_resume_in_fresh_process(tmp_path):
    """Eval or resume from a saved checkpoint must work in a new process, not only after training in-process."""
    import os
    import subprocess
    import sys

    env = dict(os.environ)
    run = lambda *args: subprocess.run([sys.executable, "-m", "pocketrl", *args], env=env,
                                       capture_output=True, text=True, timeout=600)
    out = str(tmp_path / "run")
    assert run("train", "--output", out, "--updates", "2").returncode == 0
    evaluated = run("eval", "--checkpoint", out, "--backend", "native", "--output", str(tmp_path / "e.jsonl"))
    assert evaluated.returncode == 0, evaluated.stderr[-2000:]
    resumed = run("train", "--output", out, "--updates", "3", "--resume")
    assert resumed.returncode == 0, resumed.stderr[-2000:]
