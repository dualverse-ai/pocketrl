"""Alternative gradient methods: LoGRA (random projection, RowAdam, predicted-KL step) and Dense Adam.

Both follow the optimizer interface the trainer uses for ActGRA: ``needs_refit``,
``begin_step``, ``step``, ``state_dict`` and ``load_state_dict``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import math
import re

import torch
from torch import nn

from .actgra import BETAS, EPSILON, SEED_MASK, RoundingRemainder, _small_grad_hook


# Settings of the LoGRA runs in the paper (authors' Molt implementation, RowAdam, kl_mode="auto").
LOGRA_MAX_UPDATE_RATIO = 6e-5
LOGRA_KL_BUDGET = 2e-4
LOGRA_KL_ALPHA_MAX = 3.0
LOGRA_PROBE_SEQUENCES = 2
LOGRA_PROBE_MAX_TOKENS = 4096
# Molt's default exclusion: routers and MoE gates are not sketched.
_EXCLUDE = re.compile(r"(^|\.)(\w+_)?(router|gate)(\.|$)")
_MASK62 = (1 << 62) - 1


def layer_seed(base_seed: int, round_index: int, name: str) -> int:
    """Per-update, per-layer projection seed, as in Molt's ``projection.layer_seed``."""
    digest = int.from_bytes(hashlib.blake2b(name.encode(), digest_size=8).digest(), "little")
    return (base_seed * 1_000_003 + round_index * 7_919 + digest) & _MASK62


def rademacher_projection(rank: int, width: int, seed: int, device) -> torch.Tensor:
    """Return A in R^{rank x width} with entries ±1/sqrt(rank), as in Molt's ``make_projection``."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed) & _MASK62)
    bits = torch.randint(0, 2, (rank, width), generator=generator, dtype=torch.uint8)
    return bits.to(torch.float32).mul_(2.0).sub_(1.0).mul_(1.0 / math.sqrt(rank)).to(device)


def kl_step_scale(kl_pred: float, budget: float, alpha_max: float) -> float:
    """alpha = sqrt(budget / kl_pred), capped; 1 for a nonfinite or zero prediction."""
    if not (math.isfinite(kl_pred) and kl_pred > 0.0) or budget <= 0.0:
        return 1.0
    return float(min(math.sqrt(budget / kl_pred), alpha_max))


def _small_parameters(model, skipped):
    """FP32 AdamW masters for 1-D and hybrid convolution parameters, shared by ActGRA and LoGRA."""
    small = {}
    for name, parameter in model.named_parameters():
        if name in skipped or name.startswith(("model.embed_tokens.", "lm_head.")):
            parameter.requires_grad_(False)
            continue
        if parameter.ndim != 1 and not name.endswith(".linear_attn.conv1d.weight"):
            parameter.requires_grad_(False)
            continue
        parameter.requires_grad_(True)
        small[name] = (parameter, nn.Parameter(parameter.detach().to(dtype=torch.float32, copy=True)))
    return small


@dataclass
class _SketchedLinear:
    name: str
    module: nn.Linear
    rank: int
    remainder_bits: int
    seed: int = 0
    projection: torch.Tensor | None = None
    row_variance: torch.Tensor | None = None
    remainder: RoundingRemainder = field(init=False)
    sketch: torch.Tensor | None = field(init=False, default=None)
    update: torch.Tensor | None = field(init=False, default=None)

    def __post_init__(self):
        self.rank = min(self.rank, self.module.weight.shape[1])
        self.remainder = RoundingRemainder(self.module.weight, self.remainder_bits)

    def reseed(self, base_seed: int, round_index: int) -> None:
        self.seed = layer_seed(base_seed, round_index, self.name)
        self.projection = rademacher_projection(
            self.rank, self.module.weight.shape[1], self.seed, self.module.weight.device,
        )


class LoGRA:
    """LoGRA with RowAdam and the predicted-KL step controller (kl_mode="auto").

    Mirrors the authors' Molt optimizer as configured for the paper runs
    (runtime_port/matched_molt_8165/matched_optimizer.py): a fresh Rademacher
    projection every update, row-wise second moments, layer-scale preservation,
    a total update norm targeted at 6e-5 of the weight norm, then a step scale
    alpha = min(sqrt(2e-4 / predicted KL), 3) from a forward-mode probe on two
    rollout sequences. Matrix updates are written to BF16 weights through the
    same rounding remainder as ActGRA.
    """

    needs_refit = False

    def __init__(self, engine, *, rank, lr, remainder_bits, max_grad_norm, seed):
        if engine.hybrid:
            raise ValueError("LoGRA's KL probe supports Qwen2 and Qwen2.5 models; use ActGRA for hybrid models")
        if any(device.type == "mps" for device in engine.devices):
            raise ValueError("LoGRA's forward-mode KL probe is not supported on MPS; use ActGRA or Dense")
        self.engine = engine
        model = engine.model
        self.rank, self.lr, self.remainder_bits = rank, lr, remainder_bits
        self.max_grad_norm, self.seed = max_grad_norm, seed
        self.step_number = 0
        self._step_active = False
        self._probe = deque(maxlen=LOGRA_PROBE_SEQUENCES)
        self.last_stats = {}
        self._layers = {}
        self._generators = {}
        for name, module in model.named_modules():
            if not name.startswith("model.layers.") or not isinstance(module, nn.Linear) or _EXCLUDE.search(name):
                continue
            if module.weight.dtype != torch.bfloat16:
                raise ValueError(f"LoGRA requires BF16 matrix weights, received {module.weight.dtype} for {name}")
            layer = _SketchedLinear(name, module, rank, remainder_bits)
            layer.reseed(seed, 0)
            self._layers[f"{name}.weight"] = layer
            device = module.weight.device
            if device not in self._generators:
                local = (seed ^ (0x5A5A3C3C + len(self._generators))) & SEED_MASK
                self._generators[device] = torch.Generator(device=device).manual_seed(local)
        if not self._layers:
            raise ValueError("LoGRA requires linear layers under model.layers")
        self._small = _small_parameters(model, set(self._layers))
        self._adam = torch.optim.AdamW(
            [master for _, master in self._small.values()],
            lr=lr, betas=BETAS, eps=EPSILON, weight_decay=0.0, foreach=False, fused=False,
        ) if self._small else None
        self._hooks = [layer.module.register_forward_hook(self._sketch_hook(layer)) for layer in self._layers.values()]
        self._hooks.append(model.model.embed_tokens.register_forward_hook(self._embed_anchor))
        self._hooks.extend(
            parameter.register_post_accumulate_grad_hook(_small_grad_hook(master, lambda: self._step_active))
            for parameter, master in self._small.values()
        )

    def _embed_anchor(self, _module, _inputs, output):
        if self._step_active and torch.is_grad_enabled():
            output.requires_grad_(True)

    def _sketch_hook(self, layer):
        def sketch(_module, inputs, output):
            if not self._step_active or not torch.is_grad_enabled() or not output.requires_grad:
                return
            with torch.no_grad():
                x = inputs[0].detach()
                projected = x.reshape(-1, x.shape[-1]) @ layer.projection.to(dtype=x.dtype).T

            def accumulate(output_gradient):
                with torch.no_grad():
                    grad = output_gradient.reshape(-1, output_gradient.shape[-1])
                    term = (grad.T @ projected.to(dtype=grad.dtype)).float()
                    layer.sketch = term if layer.sketch is None else layer.sketch.add_(term)

            output.register_hook(accumulate)

        return sketch

    def observe(self, prompt_ids, completion_ids) -> None:
        """Keep the first rollout sequences of the update for the KL probe."""
        if len(self._probe) < LOGRA_PROBE_SEQUENCES:
            self._probe.append((list(prompt_ids), list(completion_ids)))

    def begin_step(self) -> None:
        if self._step_active:
            raise RuntimeError("Finish the previous LoGRA update first")
        for parameter, master in self._small.values():
            parameter.grad = None
            master.grad = None
        self._step_active = True

    @torch.no_grad()
    def _predict_kl(self, scale: float) -> float:
        """Predicted per-token KL of the pending step on the probe rows (Molt ``KLProbe.predict``)."""
        from torch.autograd import forward_ad as fwAD
        from torch.nn.attention import SDPBackend, sdpa_kernel

        def tangent(layer):
            def hook(_module, inputs, output):
                x = fwAD.unpack_dual(inputs[0]).primal
                flat = x.reshape(-1, x.shape[-1]).float()
                change = -scale * ((flat @ layer.projection.T) @ layer.update.T)
                primal = fwAD.unpack_dual(output).primal
                return output + fwAD.make_dual(torch.zeros_like(primal), change.reshape(primal.shape).to(primal.dtype))

            return hook

        handles = [layer.module.register_forward_hook(tangent(layer)) for layer in self._layers.values()]
        total, tokens = 0.0, 0
        try:
            with sdpa_kernel([SDPBackend.MATH]), fwAD.dual_level():
                for prompt_ids, completion_ids in self._probe:
                    sequence = (prompt_ids + completion_ids)[-LOGRA_PROBE_MAX_TOKENS:]
                    actions = min(len(completion_ids), len(sequence) - 1)
                    first = len(sequence) - actions - 1
                    hidden = self.engine.hidden(sequence)[0, first:first + actions]
                    for chunk in hidden.split(512):
                        primal, change = fwAD.unpack_dual(self.engine.model.lm_head(chunk))
                        if change is None:
                            raise RuntimeError("LoGRA KL probe produced no tangent at the logits")
                        probabilities = primal.float().softmax(-1)
                        change = change.float()
                        centered = change - (probabilities * change).sum(-1, keepdim=True)
                        total += float((probabilities * centered.square()).sum())
                        tokens += chunk.shape[0]
        finally:
            for handle in handles:
                handle.remove()
        return 0.5 * total / tokens if tokens else float("nan")

    @torch.no_grad()
    def step(self) -> float:
        if not self._step_active:
            raise RuntimeError("Call begin_step() before computing LoGRA gradients")
        squares = 0.0
        for layer in self._layers.values():
            if layer.sketch is None:
                raise RuntimeError(f"Missing LoGRA backward sketch for {layer.name}")
            squares += float(layer.sketch.square().sum())
        for _, master in self._small.values():
            if master.grad is not None:
                squares += float(master.grad.square().sum())
        norm = math.sqrt(squares)
        if not math.isfinite(norm):
            raise FloatingPointError("LoGRA gradient norm is nonfinite")
        clip = min(1.0, self.max_grad_norm / max(norm, 1e-12))
        beta2 = BETAS[1]
        row_step = self.step_number + 1
        update_square, weight_square = 0.0, 0.0
        for layer in self._layers.values():
            sketch = layer.sketch.mul_(clip)
            # RowAdam: one second moment per output row, normalized to unit RMS, then layer scale preserved.
            row = sketch.square().mean(dim=1, keepdim=True)
            if layer.row_variance is None:
                layer.row_variance = torch.zeros_like(row)
            layer.row_variance.mul_(beta2).add_(row, alpha=1.0 - beta2)
            root = (layer.row_variance / (1.0 - beta2 ** row_step)).sqrt()
            inverse = 1.0 / (root + (EPSILON * root.mean()).clamp_min(torch.finfo(root.dtype).tiny))
            inverse = inverse / inverse.square().mean().sqrt().clamp_min(torch.finfo(inverse.dtype).tiny)
            update = inverse * sketch
            update = update * (sketch.norm() / update.norm().clamp_min(torch.finfo(update.dtype).tiny))
            layer.update = update.mul_(self.lr)
            gram = layer.projection @ layer.projection.T
            update_square += float(((layer.update @ gram) * layer.update).sum())
            weight_square += float(layer.module.weight.float().square().sum())
            layer.sketch = None
        raw_update = math.sqrt(update_square)
        update_scale = 1.0
        budget = LOGRA_MAX_UPDATE_RATIO * math.sqrt(weight_square)
        if budget > 0 and raw_update > 0:
            update_scale = budget / (raw_update + 1e-30)
        kl_pred = self._predict_kl(update_scale)
        if not math.isfinite(kl_pred):
            raise RuntimeError("LoGRA KL prediction is not finite; refusing an uncontrolled update")
        alpha = kl_step_scale(kl_pred, LOGRA_KL_BUDGET, LOGRA_KL_ALPHA_MAX)
        factor = update_scale * alpha
        for layer in self._layers.values():
            weight = layer.module.weight
            layer.remainder.add_low_rank_(
                weight, layer.update.mul_(-factor), layer.projection, self._generators[weight.device],
            )
            layer.update = None
        if self._adam is not None:
            for _, master in self._small.values():
                master.grad = torch.zeros_like(master) if master.grad is None else master.grad.mul_(clip)
            self._adam.step()
            for parameter, master in self._small.values():
                parameter.copy_(master)
            self._adam.zero_grad(set_to_none=True)
        self.step_number = row_step
        for layer in self._layers.values():
            layer.reseed(self.seed, self.step_number)
        self._probe.clear()
        self._step_active = False
        self.last_stats = {"kl_pred": kl_pred * alpha * alpha, "kl_alpha": alpha, "update_scale": update_scale}
        return norm

    def _settings(self):
        return ("logra", self.rank, self.lr, self.remainder_bits, self.max_grad_norm, self.seed)

    def state_dict(self) -> dict:
        if self._step_active:
            raise RuntimeError("Save LoGRA state between updates")
        return {
            "version": 1,
            "step": self.step_number,
            "settings": self._settings(),
            "layers": {
                name: {"row_variance": layer.row_variance, "remainder": layer.remainder.counts, "seed": layer.seed}
                for name, layer in self._layers.items()
            },
            "masters": {name: master.detach() for name, (_, master) in self._small.items()},
            "adam": self._adam.state_dict() if self._adam is not None else None,
            "rounding_rng": [generator.get_state() for generator in self._generators.values()],
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict) -> None:
        if (
            state.get("version") != 1
            or tuple(state["settings"]) != self._settings()
            or state["layers"].keys() != self._layers.keys()
            or state["masters"].keys() != self._small.keys()
            or len(state["rounding_rng"]) != len(self._generators)
        ):
            raise ValueError("LoGRA checkpoint has incompatible model, settings or device count")
        self.step_number = state["step"]
        for name, layer in self._layers.items():
            saved = state["layers"][name]
            device = layer.module.weight.device
            variance = saved["row_variance"]
            layer.row_variance = None if variance is None else variance.to(device=device, dtype=torch.float32)
            layer.remainder.counts.copy_(saved["remainder"])
            layer.reseed(self.seed, self.step_number)
            if layer.seed != saved["seed"]:
                raise ValueError(f"LoGRA projection seed mismatch for {name}")
        for name, (parameter, master) in self._small.items():
            master.copy_(state["masters"][name])
            parameter.copy_(master)
        if self._adam is not None:
            self._adam.load_state_dict(state["adam"])
        for generator, saved in zip(self._generators.values(), state["rounding_rng"], strict=True):
            generator.set_state(saved.cpu())


class Dense:
    """Uncompressed gradients with FP32 master weights and standard AdamW.

    Mirrors the paper's Dense baseline (runtime_port/dense_2gpu/optimizer.py):
    every decoder-block and final-norm parameter is trained, gradients are
    accumulated in FP32 after each backward, clipped by their global norm, and
    applied by AdamW to FP32 masters that are rounded back into the BF16 policy.
    Embeddings and the output head stay frozen, as in the paper runs.
    """

    needs_refit = False

    def __init__(self, model, *, lr, max_grad_norm):
        self.lr, self.max_grad_norm = lr, max_grad_norm
        self.step_number = 0
        self._step_active = False
        self._parameters = {}
        for name, parameter in model.named_parameters():
            trainable = name.startswith(("model.layers.", "model.norm."))
            parameter.requires_grad_(trainable)
            if trainable:
                self._parameters[name] = parameter
        if not self._parameters:
            raise ValueError("Dense training found no decoder parameters")
        self._masters = {
            name: nn.Parameter(parameter.detach().to(dtype=torch.float32, copy=True))
            for name, parameter in self._parameters.items()
        }
        self._gradients = {}
        self._adam = torch.optim.AdamW(
            list(self._masters.values()), lr=lr, betas=BETAS, eps=EPSILON, weight_decay=0.0,
            foreach=False, fused=False,
        )
        self._hooks = [
            parameter.register_post_accumulate_grad_hook(self._flush(name))
            for name, parameter in self._parameters.items()
        ]

    def _flush(self, name):
        # Move each BF16 gradient into an FP32 accumulator so summing many sequences keeps precision.
        def flush(parameter):
            with torch.no_grad():
                gradient = parameter.grad.float()
                if name in self._gradients:
                    self._gradients[name].add_(gradient)
                else:
                    self._gradients[name] = gradient
                parameter.grad = None

        return flush

    def begin_step(self) -> None:
        if self._step_active:
            raise RuntimeError("Finish the previous Dense update first")
        self._gradients.clear()
        self._step_active = True

    @torch.no_grad()
    def step(self) -> float:
        if not self._step_active:
            raise RuntimeError("Call begin_step() before computing Dense gradients")
        norm = math.sqrt(sum(float(gradient.square().sum()) for gradient in self._gradients.values()))
        if not math.isfinite(norm):
            raise FloatingPointError("Dense gradient norm is nonfinite")
        clip = min(1.0, self.max_grad_norm / (norm + 1e-6))
        for name, master in self._masters.items():
            gradient = self._gradients.pop(name, None)
            master.grad = torch.zeros_like(master) if gradient is None else gradient.mul_(clip)
        self._adam.step()
        for name, parameter in self._parameters.items():
            parameter.copy_(self._masters[name])
        self._adam.zero_grad(set_to_none=True)
        self.step_number += 1
        self._step_active = False
        return norm

    def _settings(self):
        return ("dense", self.lr, self.max_grad_norm)

    def state_dict(self) -> dict:
        if self._step_active:
            raise RuntimeError("Save Dense state between updates")
        return {
            "version": 1,
            "step": self.step_number,
            "settings": self._settings(),
            "masters": {name: master.detach() for name, master in self._masters.items()},
            "adam": self._adam.state_dict(),
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict) -> None:
        if (
            state.get("version") != 1
            or tuple(state["settings"]) != self._settings()
            or state["masters"].keys() != self._masters.keys()
        ):
            raise ValueError("Dense checkpoint has incompatible model or settings")
        for name, master in self._masters.items():
            master.copy_(state["masters"][name])
            self._parameters[name].copy_(master)
        self._adam.load_state_dict(state["adam"])
        self.step_number = state["step"]
