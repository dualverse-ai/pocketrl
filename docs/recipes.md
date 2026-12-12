# Paper recipes

The three ActGRA recipes use Dr. GRPO, 16 prompts per update, eight draws per prompt, a cap of 3,000 new tokens within a 4,096-token context, temperature 1, top-p 1, gradient norm clip 1, learning rate 1e-6, and an activation basis of rank 128 refit every eight updates. They save a policy every 50 updates. Use separate outputs for seeds 42, 7, and 101.

| Recipe | Model | Updates | Remainder | Cards in the paper |
|:---|:---|---:|---:|:---|
| `paper-1.5b` | Qwen2.5-Math-1.5B | 700 | 8-bit | 1× RTX 5090 |
| `paper-7b` | Qwen2.5-Math-7B | 500 | 4-bit | 1× RTX 5090 |
| `paper-27b` | Qwen3.8-27B text policy | 100 | 4-bit | 4× RTX 5090 |

```sh
pip install -e '.[data,math,hybrid]'
CUDA_VISIBLE_DEVICES=0,1,2,3 pocketrl train paper-27b --gpus 4 --seed 7 --output runs/27b-seed7
pocketrl eval paper-27b --gpus 4 --checkpoint runs/27b-seed7 --samples 8 --output runs/27b-seed7-eval.jsonl
```

On an RTX 5090, use a PyTorch build with Blackwell support (CUDA 12.8 or newer). The 27B recipe also uses `flash-linear-attention` and `causal-conv1d`. Install the extensions for the same Torch and CUDA build. A local Hugging Face snapshot can be supplied with `--model`.

Pass `--resume` to the original training command to load the latest committed optimizer, BF16 policy, basis, and rounding remainder. `--updates` sets the target update count. Use `--save-every` to adjust checkpoint cadence. Earlier policy exports can be evaluated by passing their `step-000000` style directories to `--checkpoint`.

If saving stops before `latest.json` is updated, retrying the step needs temporary space for a fresh export. PocketRL reuses the existing directory only if every file matches byte for byte. On a conflict, keep the step named by `latest.json` in place, move the uncommitted directory named in the error outside the run directory, and retry with `--resume`.

## Evaluation

Sample eight responses at temperature 1 and top-p 1 on MATH-500, AIME 2024, AIME 2025, AMC 2023, Minerva Math, and OlympiadBench. For greedy scores, use `--samples 1 --temperature 0`. The evaluator reports each set and their unweighted mean for one checkpoint. To reproduce the paper aggregation, average the six scores within each seed, then compute the mean and standard error across the three seeds.

## vLLM sampling seeds

For both training and evaluation, prompt `i` gets `samples` consecutive seeds starting at
`seed + i * samples`. Training counts prompts from zero across all rollout rounds, including
rounds without an update. Resume continues from the saved round. Evaluation starts from
row zero and keeps the same seeds across batch boundaries. Earlier versions reused seeds
across prompts, so upgrading can change sampled responses even with the same seed or checkpoint.
Native sampling is unchanged.

## Paper and package

PocketRL's packaged trainer shares rollout and backward weights through its native decoder. The paper's 1.5B and 7B runs used colocated vLLM generation with shared weight views. The 27B runs used four contiguous stages with a pipelined rollout scheduler. The scores, times, and VRAM in the README come from those paper runs. Decoder, sampling RNG, and runtime version can affect an exact replay. `pip install -e '.[vllm]'` enables `pocketrl eval --backend vllm` for supported CUDA and model combinations.
