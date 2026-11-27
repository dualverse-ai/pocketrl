"""Prompt rows and model-specific prompt rendering."""

import json
from pathlib import Path


PAPER_SETS = ("MATH-500", "AIME 2024", "AIME 2025", "AMC 2023", "Minerva Math", "OlympiadBench")


def _paper_rows(split):
    import os

    if "POCKETRL_DATA" in os.environ:
        root = Path(os.environ["POCKETRL_DATA"])
    elif (Path("data") / f"{split}.jsonl").is_file():
        root = Path("data")
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "pocketrl" / "data"
    path = root / f"{split}.jsonl"
    if not path.is_file():
        from .paper_data import download_paper_data

        print(f"Downloading the paper's MATH training set and six test sets to {root}")
        download_paper_data(root)
    rows = load_examples(path)
    if split == "paper-eval" and {row.get("dataset") for row in rows} != set(PAPER_SETS):
        raise ValueError(f"{path} must contain all six paper datasets")
    if split == "paper-train" and len(rows) != 8552:
        raise ValueError(f"{path} must contain 8,552 prompts")
    return rows


def load_examples(source):
    if isinstance(source, str) and source in {"toy-train", "toy-eval"}:
        # Single-token answers make mixed reward groups likely on a tiny random model.
        left = range(4) if source == "toy-train" else range(4, 8)
        return [{"prompt": f"{a} + {b} =", "answer": str((a + b) % 4), "dataset": source}
                for a in left for b in range(4)]
    if isinstance(source, str) and source in {"paper-train", "paper-eval"}:
        return _paper_rows(source)
    if isinstance(source, str) and source.startswith("hf:"):
        from datasets import load_dataset

        parts = source.removeprefix("hf:").split(":")
        if len(parts) not in (2, 3):
            raise ValueError("Use hf:owner/dataset:split or hf:owner/dataset:config:split")
        source = load_dataset(parts[0], *parts[1:-1], split=parts[-1])
    elif isinstance(source, (str, Path)):
        with Path(source).open(encoding="utf-8") as stream:
            source = [json.loads(line) for line in stream if line.strip()]
    rows = []
    for index, row in enumerate(source, 1):
        if not isinstance(row, dict) or not isinstance(row.get("prompt"), (str, list)) or not row["prompt"]:
            raise ValueError(f"Row {index} requires a nonempty prompt string or list of chat messages")
        rows.append(dict(row))
    if not rows:
        raise ValueError("Dataset is empty")
    return rows


def prompt_tokens(tokenizer, prompt, *, mode, max_prompt_tokens):
    math_user = "Please reason step by step, and put your final answer within \\boxed{}."
    if mode == "qwen-math":
        if not isinstance(prompt, str):
            raise ValueError("qwen-math prompts must be problem strings")
        prompt = (
            f"<|im_start|>system\n{math_user}<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        )
        ids = tokenizer.encode(prompt, add_special_tokens=False)
    elif mode == "plain":
        if not isinstance(prompt, str):
            raise ValueError("plain prompts must be strings")
        ids = tokenizer.encode(prompt, add_special_tokens=False)
    elif mode in ("chat", "native-math"):
        options = {}
        if mode == "native-math":
            if not isinstance(prompt, str):
                raise ValueError("native-math prompts must be problem strings")
            prompt += "\nShow your reasoning and put the final answer inside \\boxed{}."
            options["enable_thinking"] = True
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **options)
        ids = tokenizer.encode(rendered, add_special_tokens=False)
    else:
        raise ValueError(f"Unknown prompt mode: {mode}")
    if not 0 < len(ids) <= max_prompt_tokens:
        raise ValueError(f"Encoded prompt has {len(ids)} tokens. Expected 1 to {max_prompt_tokens}.")
    return ids
