# Data and rewards

Training and evaluation accept a JSON Lines file with one prompt per row, an iterable of Python mappings, or a Hugging Face dataset exposing the same fields. For Hugging Face sources, install the `data` extra and use `hf:owner/dataset:split` or `hf:owner/dataset:config:split`.

Pass `--reward path/to/rewards.py:score` for a local reward function, or `--reward package.module:score` for an installed Python module.

```json
{"prompt":"What is 2 + 2?","answer":"4","dataset":"arithmetic"}
```

Use `prompt_mode: chat` in a recipe for a tokenizer's chat template. The row's prompt can then also be a list of messages with `role` and `content`. All other columns are passed to the reward as same-length lists, in prompt-major completion order. Use the optional `dataset` column to report separate evaluation scores. A reward returns one finite scalar for each completion. [Runnable custom verifier](../examples/custom_reward.py)

## Paper datasets

The `paper-*` recipes download the paper's data automatically on first use: 8,552 MATH training problems (levels 3 to 5, excluding MATH-500) and the six test sets. The files come from pinned commits of the [reference MATH training JSON](https://github.com/rasbt/math_full_minus_math500), the [reference MATH-500 JSON](https://github.com/rasbt/reasoning-from-scratch/blob/a788466dc85cfe8617b6c0b809ed4ab9084485de/ch03/01_main-chapter-code/math500_test.json) and the [Thinker evaluation data](https://github.com/stephen-chung-mh/thinker-task/tree/a30d48a2f486243bdc24b2ede6032713506f047e/data/eval_data), and each file's SHA-256 is checked. PocketRL writes `paper-train.jsonl` and `paper-eval.jsonl` to `~/.cache/pocketrl/data`. Set `POCKETRL_DATA` to use another directory. A `data/` directory in the working directory is used first if it already holds both files.

To build the files from local copies instead, put the panels in one directory as `math500.json`, `aime24.json`, `aime25.json`, `amc23.json`, `minerva_math.json` and `olympiadbench.json`, then run:

```sh
pocketrl prepare-paper-data --math-train math_full_minus_math500.json --panels eval_data
```

The paper recipes use the boxed-answer grader from Dr. GRPO. Install it with `pip install -e '.[math]'`.
