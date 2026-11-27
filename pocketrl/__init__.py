"""Memory-efficient reinforcement learning with verifiable rewards."""

from .config import TrainConfig


def __getattr__(name):
    if name == "PocketRLTrainer":
        from .trainer import PocketRLTrainer

        return PocketRLTrainer
    raise AttributeError(name)


__all__ = ["PocketRLTrainer", "TrainConfig"]
