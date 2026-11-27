"""Run with python examples/custom_reward.py from an installed checkout."""

from pocketrl import PocketRLTrainer, TrainConfig
from pocketrl.data import load_examples


def exact_first_token(prompts, completions, answer, **kwargs):
    return [
        float(completion.split()[:1] == [target])
        for completion, target in zip(completions, answer, strict=True)
    ]


if __name__ == "__main__":
    config = TrainConfig(output="runs/custom-reward")
    PocketRLTrainer(config, train_data=load_examples("toy-train"), reward_fn=exact_first_token).train()
