"""Shared decoder weights for cached generation and checkpointed training."""

from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path

import torch
from torch import nn


def _import_model_code(config=None):
    """Import transformers' model and generation modules before any `torch.device("meta")` block.

    Transformers loads these lazily on first use; doing that inside a meta-device context makes
    torch._dynamo's import-time setup run on meta tensors and fail ("Tensor.item() cannot be called on
    meta tensors"). The first such use in a fresh process is eval or --resume from a checkpoint.
    """
    import torch._dynamo  # noqa: F401
    from transformers import AutoModelForCausalLM, GenerationMixin  # noqa: F401

    if config is not None:  # resolve the concrete class (e.g. Qwen2 or the 27B hybrid) on a real device
        AutoModelForCausalLM._model_mapping[type(config)]
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import select_gpu_memory_utilization


@dataclass
class Draw:
    tokens: list[int]
    logprobs: list[float]
    finished: bool


_TINY_VOCAB = {
    word: index for index, word in enumerate(["<unk>", "<pad>", "<eos>", "+", "="] + [str(i) for i in range(8)])
}


def _rebuild_rotary_embedding(policy, config, device):
    # RoPE's nonpersistent buffers are computed in FP32 on the target device.
    with torch.device(device):
        policy.model.rotary_emb = type(policy.model.rotary_emb)(config)


def _tiny(dtype, device):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    raw = Tokenizer(WordLevel(_TINY_VOCAB, unk_token="<unk>"))
    raw.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>",
    )
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(_TINY_VOCAB), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        eos_token_id=_TINY_VOCAB["<eos>"], pad_token_id=_TINY_VOCAB["<pad>"], tie_word_embeddings=False,
        attn_implementation="sdpa",
    )).to(device, dtype=dtype)
    _rebuild_rotary_embedding(model, model.config, device)
    return model, tokenizer


def _card(name, num_layers, count):
    if name.startswith("model.layers."):
        return int(name.split(".")[2]) * count // num_layers
    if name.startswith(("model.norm.", "lm_head.")):
        return count - 1
    return 0


def _load_tokenizer(root, config):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    tokenizer_file = root / "tokenizer.json"
    if config.model_type == "qwen2" and config.vocab_size == len(_TINY_VOCAB) and tokenizer_file.is_file():
        model = json.loads(tokenizer_file.read_text(encoding="utf-8")).get("model", {})
        if model.get("type") == "WordLevel" and model.get("vocab") == _TINY_VOCAB:
            # AutoTokenizer can replace the saved WordLevel backend with Qwen2's BPE.
            return PreTrainedTokenizerFast.from_pretrained(root, trust_remote_code=False)
    return AutoTokenizer.from_pretrained(root, trust_remote_code=False)


def _load(model, revision, devices, dtype):
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    root = Path(model)
    if not root.is_dir():
        root = Path(snapshot_download(model, revision=revision, allow_patterns=[
            "*.json", "*.safetensors", "*.txt", "*.model", "*.jinja",
        ]))
    config = AutoConfig.from_pretrained(root, trust_remote_code=False)
    tokenizer = _load_tokenizer(root, config)
    config = getattr(config, "text_config", config)
    if config.model_type not in ("qwen2", "qwen3_5_text"):
        raise ValueError("PocketRL's shared decoder supports Qwen2, Qwen2.5 and Qwen3.5-style hybrid text policies")
    config._attn_implementation = "sdpa"
    _import_model_code(config)
    with torch.device("meta"):
        policy = AutoModelForCausalLM.from_config(config, trust_remote_code=False)
    num_layers = len(policy.model.layers)
    if len(devices) > num_layers:
        raise ValueError(f"At most {num_layers} GPUs can be used with this decoder")
    index = root / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    else:
        with safe_open(root / "model.safetensors", framework="pt", device="cpu") as handle:
            mapping = dict.fromkeys(handle.keys(), "model.safetensors")
    placements = {}
    for name, parameter in policy.named_parameters():
        key = name
        if name.startswith("model.") and key not in mapping:
            key = "model.language_model." + name.removeprefix("model.")
        if key not in mapping and config.tie_word_embeddings and name == "lm_head.weight":
            continue
        if key not in mapping:
            raise ValueError(f"Model snapshot lacks {name}")
        stage = _card(name, num_layers, len(devices))
        placements.setdefault(mapping[key], []).append((name, key, stage, parameter.shape))
    for shard, entries in placements.items():
        with safe_open(root / shard, framework="pt", device="cpu") as handle:
            for name, key, stage, shape in entries:
                tensor = handle.get_tensor(key)
                if tensor.shape != shape:
                    raise ValueError(f"Unexpected shape for {key}")
                # Hybrid (Qwen3.5-style) models keep 1-D parameters in their stored dtype.
                target_dtype = tensor.dtype if config.model_type == "qwen3_5_text" and tensor.ndim == 1 else dtype
                parent, _, attribute = name.rpartition(".")
                setattr(policy.get_submodule(parent), attribute,
                        nn.Parameter(tensor.to(devices[stage], dtype=target_dtype), requires_grad=False))
    _rebuild_rotary_embedding(policy, config, devices[0])
    if config.tie_word_embeddings:
        if len(devices) > 1:
            raise ValueError("Tied embedding models require one device")
        policy.lm_head.weight = policy.model.embed_tokens.weight
    if any(tensor.is_meta for tensor in (*policy.parameters(), *policy.buffers())):
        raise RuntimeError("Incomplete model load")
    return policy, tokenizer


def _snapshot(model, revision):
    from huggingface_hub import snapshot_download

    root = Path(model)
    if root.is_dir():
        return root
    return Path(snapshot_download(model, revision=revision, allow_patterns=[
        "*.json", "*.safetensors", "*.txt", "*.model", "*.jinja",
    ]))


def _vllm_policy(root, *, context_length, seed, gpu_memory_utilization):
    """Build the HF policy on meta, then bind every tensor to vLLM's single weight copy."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from .vllm_rollout import VLLMRollout

    tokenizer = AutoTokenizer.from_pretrained(root, trust_remote_code=False)
    config = AutoConfig.from_pretrained(root, trust_remote_code=False)
    if config.model_type != "qwen2":
        raise ValueError("The vLLM rollout backend supports Qwen2 and Qwen2.5 models")
    config._attn_implementation = "sdpa"
    _import_model_code(config)
    with torch.device("meta"):
        policy = AutoModelForCausalLM.from_config(config, trust_remote_code=False, torch_dtype=torch.bfloat16)
    rollout = VLLMRollout(root, policy, context_length=context_length, seed=seed,
                          gpu_memory_utilization=gpu_memory_utilization)
    device = policy.model.embed_tokens.weight.device
    with torch.device(device):
        policy.model.rotary_emb = type(policy.model.rotary_emb)(config)
    if any(tensor.is_meta for tensor in (*policy.parameters(), *policy.buffers())):
        raise RuntimeError("vLLM weight binding left unbound tensors")
    return policy, tokenizer, rollout


def resolve_rollout_backend(requested, *, model, device, gpus):
    """auto picks vLLM for a single-GPU Qwen2-family model when vLLM is installed."""
    if requested not in ("auto", "vllm", "native"):
        raise ValueError("rollout_backend must be auto, vllm or native")
    if requested == "native":
        return "native"
    from .vllm_rollout import available

    supported = device == "cuda" and gpus == 1 and model != "tiny"
    if requested == "vllm":
        if not supported:
            raise ValueError("The vLLM rollout backend needs one CUDA GPU and a downloaded model")
        if not available():
            raise RuntimeError("Install vLLM with pip install -e '.[vllm]'")
        return "vllm"
    return "vllm" if supported and available() else "native"


class Engine:
    def __init__(self, model, *, revision=None, gpus=1, device="cuda", dtype="bfloat16",
                 backend="native", logprob_chunk_size=128, rollout_batch_size=8,
                 context_length=4096, seed=42, gpu_memory_utilization=0.35,
                 reserve_bytes=0, gpu_memory_utilization_by_device=None):
        if backend not in ("native", "vllm"):
            raise ValueError("Engine backend must be native or vllm")
        self.rollout = None
        if device == "cuda":
            if not 0 < gpus <= torch.cuda.device_count():
                raise ValueError(f"Requested {gpus} GPUs with {torch.cuda.device_count()} visible")
            self.devices = tuple(torch.device("cuda", index) for index in range(gpus))
        elif device == "mps" and gpus == 1:
            if not torch.backends.mps.is_available():
                raise ValueError("MPS is not available on this machine")
            self.devices = (torch.device("mps"),)
        elif device == "cpu" and gpus == 1:
            self.devices = (torch.device("cpu"),)
        else:
            raise ValueError("Use cpu or mps with one device, or cuda with a GPU count")
        precision = getattr(torch, dtype)
        if model == "tiny":
            if gpus > 2:
                raise ValueError("The two-block quickstart model supports at most two GPUs")
            self.model, self.tokenizer = _tiny(precision, self.devices[0])
            if gpus == 2:
                self.model.model.layers[1].to(self.devices[1])
                self.model.model.norm.to(self.devices[1])
                self.model.lm_head.to(self.devices[1])
        elif backend == "vllm":
            if device != "cuda" or gpus != 1 or dtype != "bfloat16":
                raise ValueError("The vLLM rollout backend needs one CUDA GPU and BF16 weights")
            if gpu_memory_utilization_by_device:
                gpu_memory_utilization = select_gpu_memory_utilization(
                    gpu_memory_utilization, gpu_memory_utilization_by_device,
                    torch.cuda.get_device_name(self.devices[0]),
                )
            root = _snapshot(model, revision)
            # Hold the optimizer's persistent state while vLLM measures free memory, so its KV
            # pool is sized around it. Released once vLLM has reserved its pool.
            hold = torch.empty(reserve_bytes, dtype=torch.uint8, device="cuda") if reserve_bytes else None
            if hold is not None:
                # vLLM's fraction is of the whole card and must be free at startup. With the
                # optimizer state held, cap it to what is actually free, minus a safety margin.
                free, total = torch.cuda.mem_get_info()
                fits = (free - (1 << 30)) / total
                if fits < 0.1:
                    raise RuntimeError(
                        f"Only {free / 2**30:.1f} GiB is free after reserving Dense's optimizer state; "
                        "use --rollout-backend native or a GPU with more memory"
                    )
                gpu_memory_utilization = min(gpu_memory_utilization, fits)
            self.model, self.tokenizer, self.rollout = _vllm_policy(
                root, context_length=context_length, seed=seed,
                gpu_memory_utilization=gpu_memory_utilization,
            )
            del hold
            torch.cuda.empty_cache()
        else:
            self.model, self.tokenizer = _load(model, revision, self.devices, precision)
        self.model.eval().requires_grad_(False)
        eos = self.model.config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        if self.tokenizer.eos_token_id is not None:
            self.eos_ids.add(self.tokenizer.eos_token_id)
        self.eos_ids.discard(None)
        self.logprob_chunk_size = logprob_chunk_size
        self.rollout_batch_size = rollout_batch_size
        self.hybrid = self.model.config.model_type == "qwen3_5_text"

    def hidden(self, token_ids, *, recompute=False, cache=None, offset=0):
        text = self.model.model
        batch = [token_ids] if isinstance(token_ids[0], int) else token_ids
        inputs = torch.tensor(batch, dtype=torch.long, device=self.devices[0])
        hidden = text.embed_tokens(inputs)
        if recompute:
            hidden.requires_grad_(True)
        length = inputs.shape[-1]
        positions = torch.arange(offset, offset + length, device=inputs.device)
        position_ids = positions.unsqueeze(0).expand(inputs.shape[0], -1)
        rope_ids = position_ids.unsqueeze(0).expand(3, -1, -1) if self.hybrid else position_ids
        rotary = text.rotary_emb(hidden, rope_ids)
        device_args = {
            dev: (position_ids.to(dev), positions.to(dev), tuple(item.to(dev) for item in rotary))
            for dev in self.devices
        }
        for index, layer in enumerate(text.layers):
            device = self.devices[index * len(self.devices) // len(text.layers)]
            ids, time_ids, embeddings = device_args[device]
            block = partial(
                layer, attention_mask=None, position_ids=ids, cache_position=time_ids,
                position_embeddings=embeddings, past_key_values=cache, use_cache=cache is not None,
            )
            hidden = hidden.to(device)
            hidden = checkpoint(block, hidden, use_reentrant=True) if recompute else block(hidden)
        return text.norm(hidden)

    def action_logprobs(self, prompt_ids, completion_ids, *, recompute=False):
        first = len(prompt_ids) - 1
        hidden = self.hidden(prompt_ids + completion_ids, recompute=recompute)
        actions = hidden[0, first:first + len(completion_ids)]
        targets = torch.tensor(completion_ids, dtype=torch.long, device=actions.device)

        def action_logprobs(hidden_chunk, target_chunk):
            return -F.cross_entropy(self.model.lm_head(hidden_chunk).float(), target_chunk, reduction="none")

        chunks = zip(actions.split(self.logprob_chunk_size), targets.split(self.logprob_chunk_size), strict=True)
        return torch.cat([
            checkpoint(action_logprobs, hidden_chunk, target_chunk, use_reentrant=False)
            if recompute else action_logprobs(hidden_chunk, target_chunk)
            for hidden_chunk, target_chunk in chunks
        ])

    def release_rollout_memory(self):
        """Give the rollout's KV cache back before backward (vLLM backend only)."""
        if self.rollout is not None:
            self.rollout.release()

    @torch.no_grad()
    def generate(self, prompts, *, samples, max_new_tokens, context_length, temperature, top_p, seed,
                 prompt_offset=0):
        if self.rollout is not None:
            groups = self.rollout.generate(
                list(prompts), samples=samples, max_new_tokens=max_new_tokens,
                context_length=context_length, temperature=temperature, top_p=top_p, seed=seed,
                stop_ids=self.eos_ids, prompt_offset=prompt_offset,
            )
            yield from groups
            return
        device = self.devices[-1]
        generator = torch.Generator(device=device).manual_seed(seed + prompt_offset)
        for prompt in prompts:
            budget = min(max_new_tokens, context_length - len(prompt))
            if not prompt or budget < 1:
                raise ValueError("Prompt leaves no room for generation")
            group = []
            for start in range(0, samples, self.rollout_batch_size):
                count = min(self.rollout_batch_size, samples - start)
                group.extend(self._decode(prompt, budget, count, temperature, top_p, generator))
            yield group

    def _decode(self, prompt, budget, count, temperature, top_p, generator):
        from transformers import DynamicCache

        cache = DynamicCache(config=self.model.config)
        draws = [Draw([], [], False) for _ in range(count)]
        hidden = self.hidden([prompt] * count, cache=cache)
        live = list(range(count))
        for index in range(budget):
            logits = self.model.lm_head(hidden[live, -1]).float()
            if temperature == 0:
                tokens = logits.argmax(dim=-1, keepdim=True)
            elif top_p >= 1:
                tokens = torch.multinomial((logits / temperature).softmax(-1), 1, generator=generator)
            else:
                probs, order = (logits / temperature).softmax(-1).sort(descending=True)
                probs.masked_fill_(probs.cumsum(-1) - probs >= top_p, 0)
                tokens = order.gather(1, torch.multinomial(probs, 1, generator=generator))
            logprobs = logits.gather(1, tokens)[:, 0] - logits.logsumexp(-1)
            next_input = [[min(self.eos_ids, default=0)] for _ in draws]
            for row, token, logprob in zip(live, tokens[:, 0].tolist(), logprobs.tolist(), strict=True):
                draw = draws[row]
                draw.tokens.append(token)
                draw.logprobs.append(logprob)
                draw.finished = token in self.eos_ids
                next_input[row][0] = token
            live = [row for row in live if not draws[row].finished]
            if not live or index + 1 == budget:
                break
            hidden = self.hidden(next_input, cache=cache, offset=len(prompt) + index)
        return draws
