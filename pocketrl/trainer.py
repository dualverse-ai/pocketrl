"""Rollout, score, fit the ActGRA basis, and update one shared policy."""

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import statistics
import time
from itertools import cycle, islice

from .checkpoint import latest_checkpoint, save_checkpoint, write_json
from .config import TrainConfig
from .data import load_examples, prompt_tokens
from .loss import group_advantages, policy_loss
from .rewards import resolve_reward, score_batch


@contextmanager
def training_run(root, config, resume):
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    with (root / ".train.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"A trainer already owns {root}") from None
        marker = root / "latest.json"
        if resume and not marker.exists():
            raise FileNotFoundError(f"No committed checkpoint in {root}")
        if not resume and any(root.glob("step-*")):
            raise FileExistsError(f"{root} contains checkpoints. Use --resume or choose a new output.")
        if not resume and (root / "metrics.jsonl").exists():
            raise FileExistsError(f"{root} contains a run log. Choose a new output.")
        run = None
        try:
            if config.wandb:
                try:
                    import wandb
                except ImportError as exc:
                    raise RuntimeError("Install PocketRL with the [wandb] extra") from exc

                identity = root / "wandb.json"
                existing = json.loads(identity.read_text())["id"] if resume and identity.exists() else None
                run = wandb.init(
                    project=config.wandb_project, id=existing, resume="must" if existing else None,
                    config=asdict(config), settings=wandb.Settings(disable_code=True, console="off"),
                )
                write_json(identity, {"id": run.id})
            with (root / "metrics.jsonl").open("a", encoding="utf-8", buffering=1) as stream:
                def log(metrics):
                    line = json.dumps(metrics, allow_nan=False)
                    print(line, flush=True)
                    stream.write(line + "\n")
                    if run is not None:
                        run.log(metrics, step=metrics["round"])

                yield log
        finally:
            if run is not None:
                run.finish()


def _dense_reserve_bytes(config):
    """FP32 master, FP32 gradient accumulator and two Adam moments per decoder parameter."""
    from transformers import AutoConfig

    from .engine import _snapshot

    model_config = AutoConfig.from_pretrained(_snapshot(config.model, config.revision))
    model_config = getattr(model_config, "text_config", model_config)
    hidden, layers = model_config.hidden_size, model_config.num_hidden_layers
    heads, kv_heads = model_config.num_attention_heads, model_config.num_key_value_heads
    head_dim = getattr(model_config, "head_dim", None) or hidden // heads
    attention = hidden * head_dim * (heads + 2 * kv_heads) + heads * head_dim * hidden
    attention += head_dim * (heads + 2 * kv_heads)  # QKV bias
    mlp = 3 * hidden * model_config.intermediate_size
    per_layer = attention + mlp + 2 * hidden
    return int((layers * per_layer + hidden) * 16 * 1.05)


class PocketRLTrainer:
    def __init__(self, config: TrainConfig, *, train_data=None, reward_fn=None):
        self.config = config
        self.rows = load_examples(config.data if train_data is None else train_data)
        if not self.rows:
            raise ValueError("Training data is empty")
        self.reward = resolve_reward(config.reward if reward_fn is None else reward_fn)
        self.reward_name = config.reward if reward_fn is None else str(
            getattr(reward_fn, "__qualname__", type(reward_fn).__qualname__)
        )

    def _compatibility(self):
        config = asdict(self.config)
        for name in ("output", "updates", "max_rounds", "save_every", "wandb", "wandb_project",
                     "rollout_backend", "gpu_memory_utilization", "gpu_memory_utilization_by_device"):
            del config[name]
        if config["method"] == "actgra":
            # ActGRA is the default, so its checkpoints omit the method field; resume treats a missing field as ActGRA.
            del config["method"]
        return {
            "config": config,
            "reward": self.reward_name,
            "data_digest": hashlib.sha256(
                json.dumps(self.rows, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
            ).hexdigest(),
        }

    def train(self, *, resume=False):
        import torch

        from .actgra import ActGRA
        from .engine import Engine

        config = self.config
        root = Path(config.output)
        compatibility = self._compatibility()
        with training_run(root, config, resume) as log:
            checkpoint = latest_checkpoint(root) if resume else None
            completed_rounds = 0
            if checkpoint is not None:
                metadata = json.loads((checkpoint / "run.json").read_text(encoding="utf-8"))
                if metadata["compatibility"] != compatibility:
                    raise ValueError("Recipe, reward, or training rows changed since the saved checkpoint")
                completed_rounds = metadata["round"]
            torch.manual_seed(config.seed)
            if config.device == "cpu":
                torch.set_num_threads(min(torch.get_num_threads(), 4))
            from .engine import resolve_rollout_backend

            backend = resolve_rollout_backend(
                config.rollout_backend, model=config.model, device=config.device, gpus=config.gpus,
            )
            reserve = _dense_reserve_bytes(config) if backend == "vllm" and config.method == "dense" else 0
            engine = Engine(
                str(checkpoint) if checkpoint else config.model,
                revision=None if checkpoint else config.revision,
                gpus=config.gpus, device=config.device, backend=backend,
                logprob_chunk_size=config.logprob_chunk_size, rollout_batch_size=config.rollout_batch_size,
                context_length=config.context_length, seed=config.seed,
                gpu_memory_utilization=config.gpu_memory_utilization, reserve_bytes=reserve,
                gpu_memory_utilization_by_device=config.gpu_memory_utilization_by_device,
            )
            if config.method == "logra":
                from .methods import LoGRA

                optimizer = LoGRA(
                    engine, rank=config.rank, lr=config.lr, remainder_bits=config.remainder_bits,
                    max_grad_norm=config.max_grad_norm, seed=config.seed,
                )
            elif config.method == "dense":
                from .methods import Dense

                optimizer = Dense(engine.model, lr=config.lr, max_grad_norm=config.max_grad_norm)
            else:
                optimizer = ActGRA(
                    engine.model, rank=config.rank, refresh=config.refresh,
                    min_sketch_tokens=config.min_sketch_tokens, lr=config.lr,
                    remainder_bits=config.remainder_bits, max_grad_norm=config.max_grad_norm,
                    seed=config.seed,
                )
            observe = getattr(optimizer, "observe", None)
            if checkpoint is not None:
                optimizer.load_state_dict(
                    torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
                )
            if config.updates < optimizer.step_number:
                raise ValueError("updates is lower than the committed checkpoint step")
            ordered = random.Random(config.seed).sample(self.rows, len(self.rows))
            cursor = completed_rounds * config.prompts_per_step % len(ordered)
            schedule = cycle(ordered[cursor:] + ordered[:cursor])
            max_rounds = config.max_rounds or config.updates * 10
            for round_number in range(completed_rounds + 1, max_rounds + 1):
                if optimizer.step_number >= config.updates:
                    break
                start = time.monotonic()
                rows = list(islice(schedule, config.prompts_per_step))
                prompts = [
                    prompt_tokens(engine.tokenizer, row["prompt"], mode=config.prompt_mode,
                                  max_prompt_tokens=config.context_length - 1)
                    for row in rows
                ]
                if backend == "vllm":
                    # Skipped updates still consume a full round of prompts.
                    seed = config.seed
                    prompt_offset = (round_number - 1) * config.prompts_per_step
                else:
                    seed = config.seed + round_number
                    prompt_offset = 0
                draws = list(engine.generate(
                    prompts, samples=config.samples, max_new_tokens=config.max_new_tokens,
                    context_length=config.context_length, temperature=config.temperature,
                    top_p=config.top_p, seed=seed, prompt_offset=prompt_offset,
                ))
                if len(draws) != len(rows) or any(len(group) != config.samples for group in draws):
                    raise RuntimeError("Rollout returned an incomplete draw group")
                records = [(row, ids, draw) for row, ids, group in zip(rows, prompts, draws, strict=True)
                           for draw in group]
                completions = [engine.tokenizer.decode(draw.tokens, skip_special_tokens=True)
                               for _, _, draw in records]
                rewards = score_batch(self.reward, [row for row, _, _ in records], completions)
                if config.zero_on_truncation:
                    rewards = [reward if draw.finished else 0.0
                               for reward, (_, _, draw) in zip(rewards, records, strict=True)]
                advantages = [
                    advantage
                    for offset in range(0, len(rewards), config.samples)
                    for advantage in group_advantages(rewards[offset:offset + config.samples], config.objective)
                ]
                active = [(ids, draw, advantage) for (_, ids, draw), advantage in
                          zip(records, advantages, strict=True) if advantage and draw.tokens]
                active.sort(key=lambda record: len(record[0]) + len(record[1].tokens))
                norm, loss_value, parity = 0.0, 0.0, []
                engine.release_rollout_memory()
                if active:
                    if optimizer.needs_refit:
                        with optimizer.calibrate():
                            tokens = 0
                            for ids, draw, _ in active:
                                sequence = ids + draw.tokens
                                engine.hidden(sequence)
                                tokens += len(sequence)
                                if tokens >= config.min_sketch_tokens:
                                    break
                    optimizer.begin_step()
                    normalizer = len(records) * config.max_new_tokens
                    for ids, draw, advantage in active:
                        current = engine.action_logprobs(ids, draw.tokens, recompute=True)
                        rollout = current.new_tensor(draw.logprobs)
                        if current.shape != rollout.shape:
                            raise RuntimeError("Rollout and training returned different action counts")
                        parity.append((current.detach() - rollout).abs().cpu())
                        divisor = normalizer if config.objective == "dr-grpo" else len(records) * len(draw.tokens)
                        loss = policy_loss(current, rollout, advantage, clip=config.clip, normalizer=divisor)
                        loss.backward()
                        loss_value += float(loss.detach())
                        if observe is not None:
                            observe(ids, draw.tokens)
                    residual = torch.cat(parity)
                    if not torch.isfinite(residual).all() or residual.mean() > 0.35 or residual.quantile(0.95) > 1.0:
                        raise RuntimeError("Cached rollout log probabilities disagree with the training forward")
                    norm = optimizer.step()
                step = optimizer.step_number
                if active and (step == config.updates or step % config.save_every == 0):
                    checkpoint = save_checkpoint(root, engine, optimizer, {
                        "step": step, "round": round_number, "compatibility": compatibility,
                    })
                generated_tokens = sum(len(draw.tokens) for _, _, draw in records)
                uniform_groups = sum(
                    len(set(rewards[i:i + config.samples])) == 1
                    for i in range(0, len(rewards), config.samples)
                )
                log({
                    "step": step, "round": round_number, "updated": bool(active),
                    "reward": sum(rewards) / len(rewards), "loss": loss_value, "grad_norm": norm,
                    "generated_tokens": generated_tokens,
                    "reward_std": statistics.stdev(rewards) if len(rewards) > 1 else 0.0,
                    "frac_reward_zero_std": uniform_groups / len(rows),
                    "completions/mean_length": generated_tokens / len(records),
                    "seconds": round(time.monotonic() - start, 3),
                })
            if optimizer.step_number < config.updates:
                raise RuntimeError(
                    f"Only {optimizer.step_number} of {config.updates} updates had a usable reward signal "
                    f"after {max_rounds} rollout rounds. Check the reward and task."
                )
            return checkpoint
