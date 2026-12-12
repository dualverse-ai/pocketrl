"""Generate grouped responses and report the mean score for each dataset."""

from collections import defaultdict
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .data import prompt_tokens
from .rewards import score_batch


def evaluate(engine, rows, reward, *, samples, max_new_tokens, context_length, temperature, top_p,
             seed, output, prompt_mode):
    if not rows or samples < 1 or max_new_tokens < 1:
        raise ValueError("Evaluation needs rows, samples, and a positive token budget")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    values = defaultdict(list)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        path = Path(stream.name)
        try:
            for offset in range(0, len(rows), 16):
                batch = rows[offset:offset + 16]
                prompts = [prompt_tokens(engine.tokenizer, row["prompt"], mode=prompt_mode,
                                         max_prompt_tokens=context_length - 1) for row in batch]
                groups = list(engine.generate(
                    prompts, samples=samples, max_new_tokens=max_new_tokens, context_length=context_length,
                    temperature=temperature, top_p=top_p, seed=seed, prompt_offset=offset,
                ))
                if len(groups) != len(batch) or any(len(group) != samples for group in groups):
                    raise RuntimeError("Evaluation rollout returned incomplete groups")
                flat = [(row, draw) for row, group in zip(batch, groups, strict=True) for draw in group]
                decoded = [engine.tokenizer.decode(draw.tokens, skip_special_tokens=True) for _, draw in flat]
                scores = score_batch(reward, [row for row, _ in flat], decoded)
                for index, ((row, draw), text, score) in enumerate(zip(flat, decoded, scores, strict=True)):
                    dataset = row.get("dataset", "evaluation")
                    values[dataset].append(score)
                    stream.write(json.dumps({
                        "row": offset + index // samples, "draw": index % samples, "dataset": dataset,
                        "prompt": row["prompt"], "completion": text, "finished": draw.finished, "reward": score,
                    }, ensure_ascii=False, allow_nan=False) + "\n")
            stream.close()
            path.replace(output)
        finally:
            path.unlink(missing_ok=True)
    by_dataset = {name: {"avg": sum(scores) / len(scores), "questions": len(scores) // samples}
                  for name, scores in sorted(values.items())}
    return {"samples": samples, "datasets": by_dataset,
            "macro_avg": sum(entry["avg"] for entry in by_dataset.values()) / len(by_dataset)}
