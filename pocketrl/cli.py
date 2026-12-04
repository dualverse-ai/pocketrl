"""PocketRL command line."""

import argparse
from pathlib import Path

# Training settings that can be changed from the command line; each maps to a TrainConfig field.
_HYPERPARAMETERS = (
    ("--lr", float, "Learning rate"),
    ("--prompts-per-step", int, "Prompts per update"),
    ("--samples", int, "Sampled answers per prompt"),
    ("--max-new-tokens", int, "Maximum tokens per sampled answer"),
    ("--context-length", int, "Prompt plus answer token limit"),
    ("--temperature", float, "Rollout sampling temperature"),
    ("--rank", int, "ActGRA basis rank"),
    ("--refresh", int, "Updates between ActGRA basis refits"),
    ("--remainder-bits", int, "Rounding remainder bits (4 or 8)"),
    ("--max-grad-norm", float, "Gradient norm clip"),
)


def _common(parser):
    parser.add_argument("recipe", nargs="?", default="quickstart", help="Built-in recipe name or YAML file")
    parser.add_argument("--model", help="Hugging Face model ID or local model directory")
    parser.add_argument("--gpus", type=int, help="Number of CUDA devices to use from CUDA_VISIBLE_DEVICES")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--data", help="Dataset name, Hugging Face source, or JSONL path")
    parser.add_argument("--reward", help="Built-in reward or importable module:function")
    parser.add_argument("--seed", type=int)


def _train(args):
    from .config import TrainConfig
    from .trainer import PocketRLTrainer

    options = {key: getattr(args, key) for key in (
        "model", "device", "gpus", "data", "reward", "output", "updates", "seed",
        "save_every", "wandb", "wandb_project", "method", "rollout_backend",
    ) + tuple(flag[2:].replace("-", "_") for flag, _, _ in _HYPERPARAMETERS)}
    if args.model:
        options["revision"] = args.revision
    if args.gpus is not None and args.device is None:
        options["device"] = "cuda"
    config = TrainConfig.from_recipe(args.recipe, **options)
    if args.model:
        # An override is a separate model and must never inherit the recipe's revision.
        from dataclasses import replace

        config = replace(config, revision=args.revision)
    print(f"Checkpoint {PocketRLTrainer(config).train(resume=args.resume)}")


def _eval(args):
    import json

    import torch

    from .checkpoint import latest_checkpoint
    from .config import TrainConfig
    from .data import load_examples
    from .evaluation import evaluate
    from .rewards import resolve_reward

    options = {key: getattr(args, key) for key in ("device", "gpus", "seed")}
    if args.gpus is not None and args.device is None:
        options["device"] = "cuda"
    config = TrainConfig.from_recipe(args.recipe, **options)
    checkpoint = Path(args.checkpoint) if args.checkpoint else None
    if checkpoint is not None and (checkpoint / "latest.json").is_file():
        checkpoint = latest_checkpoint(checkpoint)
    model = str(checkpoint) if checkpoint is not None else (args.model or config.model)
    revision = args.revision if args.model else (None if checkpoint is not None else config.revision)
    torch.manual_seed(config.seed)
    if config.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    backend = args.backend
    if backend == "auto":
        import importlib.util

        usable = config.device == "cuda" and model != "tiny" and importlib.util.find_spec("vllm") is not None
        backend = "vllm" if usable else "native"
        if not usable and config.device == "cuda" and model != "tiny":
            print("vLLM is not installed; evaluating with the native decoder. Install it with pip install -e '.[vllm]'.")
    if backend == "vllm":
        from .vllm_eval import VLLMEvaluator

        engine = VLLMEvaluator(model, revision=revision, gpus=config.gpus, device=config.device,
                               context_length=config.context_length)
    else:
        from .engine import Engine

        engine = Engine(model, revision=revision, device=config.device, gpus=config.gpus,
                        logprob_chunk_size=config.logprob_chunk_size, rollout_batch_size=config.rollout_batch_size)
    rows = load_examples(args.data or ("toy-eval" if config.data == "toy-train" else "paper-eval"))
    if args.limit:
        rows = rows[:args.limit]
    summary = evaluate(
        engine, rows, resolve_reward(args.reward or config.reward),
        samples=args.samples if args.samples is not None else config.samples,
        max_new_tokens=config.max_new_tokens if args.max_new_tokens is None else args.max_new_tokens,
        context_length=config.context_length, temperature=args.temperature,
        top_p=args.top_p, seed=config.seed, output=args.output, prompt_mode=config.prompt_mode,
    )
    print(json.dumps(summary, indent=2, allow_nan=False))


def _prepare(args):
    import json

    from .paper_data import prepare_paper_data

    print(json.dumps(prepare_paper_data(args.math_train, args.panels, args.output), indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pocketrl", description="Train and evaluate models with verifiable rewards")
    commands = parser.add_subparsers(required=True, dest="command")
    train = commands.add_parser("train", help="Run training or continue a checkpoint")
    _common(train)
    train.add_argument("--revision")
    train.add_argument("--output")
    train.add_argument("--updates", type=int)
    train.add_argument("--save-every", type=int)
    train.add_argument("--resume", action="store_true")
    train.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--wandb-project")
    tune = train.add_argument_group("hyperparameters (override the recipe)")
    tune.add_argument("--method", choices=("actgra", "logra", "dense"),
                      help="Gradient method: actgra (default), logra or dense")
    train.add_argument("--rollout-backend", choices=("auto", "vllm", "native"),
                       help="auto uses vLLM with shared weights when it is installed and one GPU is selected")
    for flag, kind, text in _HYPERPARAMETERS:
        tune.add_argument(flag, type=kind, help=text)
    train.set_defaults(run=_train)

    evaluate = commands.add_parser("eval", help="Sample and grade a model or run directory")
    _common(evaluate)
    paths = evaluate.add_mutually_exclusive_group()
    paths.add_argument("--checkpoint", help="Saved checkpoint or training output directory")
    evaluate.add_argument("--revision")
    evaluate.add_argument("--backend", choices=("auto", "native", "vllm"), default="auto",
                          help="auto uses vLLM when it is installed and a GPU is selected")
    evaluate.add_argument("--output", default="runs/eval.jsonl")
    evaluate.add_argument("--samples", type=int)
    evaluate.add_argument("--max-new-tokens", type=int)
    evaluate.add_argument("--temperature", type=float, default=1.0)
    evaluate.add_argument("--top-p", type=float, default=1.0)
    evaluate.add_argument("--limit", type=int)
    evaluate.set_defaults(run=_eval)

    prepare = commands.add_parser("prepare-paper-data", help="Convert reference datasets to recipe JSONL")
    prepare.add_argument("--math-train", required=True)
    prepare.add_argument("--panels", required=True)
    prepare.add_argument("--output", default="data")
    prepare.set_defaults(run=_prepare, revision=None)

    args = parser.parse_args(argv)
    if args.revision and not args.model:
        parser.error("--revision requires --model")
    if args.command == "eval":
        if args.model and args.checkpoint:
            parser.error("choose --model or --checkpoint")
        for field in ("samples", "max_new_tokens", "limit"):
            if getattr(args, field) is not None and getattr(args, field) < 1:
                parser.error(f"--{field.replace('_', '-')} must be positive")
        if args.temperature < 0 or not 0 < args.top_p <= 1:
            parser.error("use nonnegative temperature and 0 < top-p <= 1")
        if args.temperature == 0 and args.samples != 1:
            parser.error("greedy decoding requires --samples 1")
    args.run(args)
