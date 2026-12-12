"""vLLM rollout that shares one BF16 weight copy with the trainer.

The trainer keeps its Hugging Face policy module for the forward and backward pass, but every
matrix in it is a zero-copy view of vLLM's fused weight tensors. Optimizer updates written into
the trainer's weights are therefore what vLLM samples from on the next round. Nothing is copied
or reloaded. Between rollouts the KV cache storage is released so the update has its memory.
"""

import os

import torch
from torch import nn

from .engine import Draw

_RUNTIME = {"VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_USE_V2_MODEL_RUNNER": "0"}


def available():
    import importlib.util

    return importlib.util.find_spec("vllm") is not None


def prompt_seed(seed, prompt_index, samples):
    """vLLM adds the draw index to the parent seed. Reserve a full block per prompt."""
    first = seed + prompt_index * samples
    if not 0 <= first <= 2**63 - samples:
        raise ValueError("vLLM sampling seeds must fit in a nonnegative signed 64-bit integer")
    return first


def _configure():
    import sys

    loaded = any(name == "vllm" or name.startswith("vllm.") for name in sys.modules)
    for name, value in _RUNTIME.items():
        if os.environ.get(name, value) != value:
            raise RuntimeError(f"Set {name}={value} so PocketRL can share vLLM's weights in-process")
        if name not in os.environ and loaded:
            raise RuntimeError("vLLM was imported before PocketRL could configure its in-process runtime")
        os.environ[name] = value


def _runner_and_model(llm):
    executor = getattr(llm.llm_engine, "model_executor", None)
    worker = getattr(getattr(executor, "driver_worker", None), "worker", None)
    runner = getattr(worker, "model_runner", None)
    model = getattr(runner, "model", None)
    if runner is None or not isinstance(model, nn.Module):
        raise RuntimeError("PocketRL needs vLLM's in-process V1 worker to share weights")
    return runner, model


def _iter_tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensors(item)


def _view(parameter, tensor):
    """Point an existing nn.Parameter at a vLLM tensor without copying.

    vLLM wraps its weights in Parameter subclasses (ModelWeightParameter) whose detach() returns
    a plain Tensor, so they cannot be re-wrapped directly. Wrap the underlying storage instead.
    """
    data = tensor.data
    if data.shape != parameter.shape or data.dtype != parameter.dtype:
        raise RuntimeError(f"vLLM weight {tuple(data.shape)} {data.dtype} does not match "
                           f"{tuple(parameter.shape)} {parameter.dtype}")
    bound = torch.Tensor._make_subclass(nn.Parameter, data, False)
    if bound.data_ptr() != data.data_ptr():
        raise RuntimeError("vLLM weight binding copied instead of aliasing")
    return bound


class VLLMRollout:
    """Owns the vLLM engine, binds the trainer policy to its weights, and samples rollouts."""

    def __init__(self, root, policy, *, context_length, seed, gpu_memory_utilization):
        _configure()
        from vllm import LLM

        self.llm = LLM(
            model=str(root), tokenizer=str(root), dtype="bfloat16", seed=seed,
            gpu_memory_utilization=gpu_memory_utilization, max_model_len=context_length,
            enforce_eager=True, enable_prefix_caching=False, enable_sleep_mode=False,
            distributed_executor_backend="uni", tensor_parallel_size=1,
            logprobs_mode="raw_logprobs", trust_remote_code=False,
        )
        self.runner, self.rollout_model = _runner_and_model(self.llm)
        self._bind(policy)
        self._kv = []
        self.released = False

    @torch.no_grad()
    def _bind(self, policy):
        source = self.rollout_model
        text, rollout_text = policy.model, source.model
        if len(text.layers) != len(rollout_text.layers):
            raise RuntimeError("vLLM and PocketRL disagree on the layer count")
        text.embed_tokens.weight = _view(text.embed_tokens.weight, rollout_text.embed_tokens.weight)
        if policy.config.tie_word_embeddings:
            policy.lm_head.weight = text.embed_tokens.weight
        else:
            policy.lm_head.weight = _view(policy.lm_head.weight, source.lm_head.weight)
        for layer, rollout_layer in zip(text.layers, rollout_text.layers, strict=True):
            attention, rollout_attention = layer.self_attn, rollout_layer.self_attn
            q, k = attention.q_proj.weight.shape[0], attention.k_proj.weight.shape[0]
            fused = rollout_attention.qkv_proj.weight.data
            if fused.shape[0] != q + 2 * k:
                raise RuntimeError("Unexpected fused QKV layout in vLLM")
            attention.q_proj.weight = _view(attention.q_proj.weight, fused.narrow(0, 0, q))
            attention.k_proj.weight = _view(attention.k_proj.weight, fused.narrow(0, q, k))
            attention.v_proj.weight = _view(attention.v_proj.weight, fused.narrow(0, q + k, k))
            attention.o_proj.weight = _view(attention.o_proj.weight, rollout_attention.o_proj.weight)
            bias = getattr(rollout_attention.qkv_proj, "bias", None)
            bias = None if bias is None else bias.data
            if bias is not None and attention.q_proj.bias is not None:
                attention.q_proj.bias = _view(attention.q_proj.bias, bias.narrow(0, 0, q))
                attention.k_proj.bias = _view(attention.k_proj.bias, bias.narrow(0, q, k))
                attention.v_proj.bias = _view(attention.v_proj.bias, bias.narrow(0, q + k, k))
            mlp, rollout_mlp = layer.mlp, rollout_layer.mlp
            width = mlp.gate_proj.weight.shape[0]
            gate_up = rollout_mlp.gate_up_proj.weight.data
            if gate_up.shape[0] != 2 * width:
                raise RuntimeError("Unexpected fused gate/up layout in vLLM")
            mlp.gate_proj.weight = _view(mlp.gate_proj.weight, gate_up.narrow(0, 0, width))
            mlp.up_proj.weight = _view(mlp.up_proj.weight, gate_up.narrow(0, width, width))
            mlp.down_proj.weight = _view(mlp.down_proj.weight, rollout_mlp.down_proj.weight)
            layer.input_layernorm.weight = _view(layer.input_layernorm.weight,
                                                 rollout_layer.input_layernorm.weight)
            layer.post_attention_layernorm.weight = _view(layer.post_attention_layernorm.weight,
                                                          rollout_layer.post_attention_layernorm.weight)
        text.norm.weight = _view(text.norm.weight, rollout_text.norm.weight)
        shared = {p.data.untyped_storage().data_ptr() for p in source.parameters()}
        for name, parameter in policy.named_parameters():
            if parameter.untyped_storage().data_ptr() not in shared:
                raise RuntimeError(f"{name} is not a view of vLLM's weights")
        self._check_alias(policy)

    @torch.no_grad()
    def _check_alias(self, policy):
        """An in-place edit of a trainer weight must be visible to vLLM's own module."""
        trainer = policy.model.layers[0].self_attn.q_proj.weight
        rollout = self.rollout_model.model.layers[0].self_attn.qkv_proj.weight.data
        saved = trainer[0, 0].clone()
        trainer[0, 0] += 1.0
        moved = bool(rollout[0, 0] == trainer[0, 0])
        trainer[0, 0] = saved
        if not moved or rollout[0, 0] != saved:
            raise RuntimeError("Trainer weights do not alias vLLM's weights")

    @torch.no_grad()
    def release(self):
        """Free the KV cache before backward. The update invalidates it anyway."""
        if self.released:
            return
        if self.llm.llm_engine.has_unfinished_requests():
            raise RuntimeError("Finish the rollout before releasing the KV cache")
        self.llm.reset_prefix_cache()
        weights = {p.data.untyped_storage().data_ptr() for p in self.rollout_model.parameters()}
        weights.update(b.untyped_storage().data_ptr() for b in self.rollout_model.buffers())
        seen, self._kv = set(), []
        for tensor in _iter_tensors(getattr(self.runner, "kv_caches", None)):
            storage = tensor.untyped_storage()
            pointer = storage.data_ptr()
            if pointer in weights:
                raise RuntimeError("KV cache storage aliases model weights")
            if pointer in seen or storage.nbytes() == 0:
                continue
            seen.add(pointer)
            self._kv.append((storage, storage.nbytes()))
        torch.cuda.synchronize()
        for storage, _ in self._kv:
            storage.resize_(0)
        torch.cuda.empty_cache()
        self.released = True

    @torch.no_grad()
    def restore(self):
        if not self.released:
            return
        needed = sum(size for _, size in self._kv)
        free, _ = torch.cuda.mem_get_info()
        if needed > free:
            raise RuntimeError(
                f"vLLM's KV cache needs {needed / 2**30:.1f} GiB but only {free / 2**30:.1f} GiB is free after "
                "the update. Lower gpu_memory_utilization or use --rollout-backend native."
            )
        for storage, size in self._kv:
            storage.resize_(size)
            torch.tensor([], dtype=torch.uint8, device=storage.device).set_(storage).zero_()
        self._kv = []
        self.llm.reset_prefix_cache()
        torch.cuda.synchronize()
        self.released = False

    def generate(self, prompts, *, samples, max_new_tokens, context_length, temperature, top_p, seed,
                 stop_ids, prompt_offset=0):
        from vllm import SamplingParams

        self.restore()
        params = [
            SamplingParams(
                n=samples, max_tokens=min(max_new_tokens, context_length - len(prompt)),
                temperature=temperature, top_p=top_p, seed=prompt_seed(seed, index, samples),
                logprobs=0, stop_token_ids=sorted(stop_ids), skip_special_tokens=False, detokenize=False,
            )
            for index, prompt in enumerate(prompts, start=prompt_offset)
        ]
        outputs = self.llm.generate([{"prompt_token_ids": list(prompt)} for prompt in prompts],
                                    sampling_params=params, use_tqdm=False)
        groups = []
        for result in outputs:
            group = []
            for item in sorted(result.outputs, key=lambda item: item.index):
                tokens = list(item.token_ids)
                logprobs = [entry[token].logprob for entry, token in zip(item.logprobs, tokens, strict=True)]
                group.append(Draw(tokens, logprobs, item.finish_reason == "stop"))
            groups.append(group)
        return groups
