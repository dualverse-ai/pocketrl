"""Batch rewards with one scalar per sampled completion."""

from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import math
from pathlib import Path


def toy(prompts, completions, answer, **kwargs):
    return [float(text.strip().split()[:1] == [str(target)]) for text, target in zip(completions, answer, strict=True)]


def boxed_math(prompts, completions, answer, **kwargs):
    try:
        from ._math_grader import boxed_reward_fn
    except ImportError as exc:
        raise RuntimeError("Install PocketRL with the [math] extra") from exc
    return [float(boxed_reward_fn(text, target, fast=False)[1])
            for text, target in zip(completions, answer, strict=True)]


def resolve_reward(spec):
    if callable(spec):
        return spec
    builtins = {"toy": toy, "boxed-math": boxed_math}
    if spec in builtins:
        return builtins[spec]
    module, separator, name = spec.partition(":")
    if not separator:
        raise ValueError(f"Unknown reward {spec!r}. Use toy, boxed-math, or module:function.")
    if module.endswith(".py"):
        path = Path(module)
        spec = spec_from_file_location("pocketrl_custom_reward", path)
        loaded = module_from_spec(spec)
        spec.loader.exec_module(loaded)
    else:
        loaded = import_module(module)
    reward = getattr(loaded, name)
    if not callable(reward):
        raise TypeError(f"Reward {spec!r} must be callable")
    return reward


def score_batch(reward, rows, completions):
    if len(rows) != len(completions):
        raise ValueError("Reward inputs have different batch sizes")
    keys = set().union(*(row.keys() for row in rows)) - {"prompt"}
    if keys & {"prompts", "completions"}:
        raise ValueError("prompts and completions are reserved reward arguments")
    columns = {key: [row.get(key) for row in rows] for key in sorted(keys)}
    scores = [float(value) for value in reward([row["prompt"] for row in rows], completions, **columns)]
    if len(scores) != len(rows) or not all(map(math.isfinite, scores)):
        raise ValueError("Reward must return one finite score per completion")
    return scores
