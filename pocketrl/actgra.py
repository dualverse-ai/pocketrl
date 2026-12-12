"""Activation-fitted gradient projection and low-bit BF16 updates."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math

import torch
from torch import nn


BETAS = (0.9, 0.95)
EPSILON = 1e-8
SEED_MASK = 0x7FFF_FFFF_FFFF_FFFF


def _small_grad_hook(master, is_step_active):
    """Flush each leaf gradient into the FP32 AdamW master's gradient."""
    @torch.no_grad()
    def flush(parameter):
        if not is_step_active():
            return
        if master.grad is None:
            master.grad = parameter.grad.float()
        else:
            master.grad.add_(parameter.grad)
        parameter.grad = None

    return flush


def _half_ulp(weight: torch.Tensor) -> torch.Tensor:
    exponent = (weight.view(torch.int32) & 0x7F800000).view(torch.float32)
    return exponent.mul_(1.0 / 256.0).clamp_min_(1.1920929e-7)


class RoundingRemainder:
    """Store four-bit or eight-bit stochastic rounding remainders next to BF16 weights."""

    def __init__(self, weight: torch.Tensor, bits: int):
        if bits == 4:
            self.counts = torch.full(
                ((weight.numel() + 1) // 2,), 0x88, dtype=torch.uint8, device=weight.device,
            )
        elif bits == 8:
            self.counts = torch.zeros_like(weight, dtype=torch.int8)
        else:
            raise ValueError("Rounding remainder must use four or eight bits")
        self.bits = bits

    @torch.no_grad()
    def add_low_rank_(
        self,
        weight: torch.Tensor,
        update: torch.Tensor,
        basis: torch.Tensor,
        generator: torch.Generator,
    ) -> None:
        """Lift the update in row chunks to bound the temporary FP32 allocation."""
        row_count, width = weight.shape
        for start in range(0, row_count, 1024):
            stop = min(start + 1024, row_count)
            if self.bits == 4:
                # Even chunk size keeps the start of each chunk aligned to a byte.
                stored_counts = self.counts[start * width // 2:(stop * width + 1) // 2]
            else:
                stored_counts = self.counts[start:stop]
            # Release this block's FP32 temporaries before starting the next block.
            self._add_low_rank_block_(weight[start:stop], update[start:stop], basis, stored_counts, generator)

    def _add_low_rank_block_(
        self,
        target: torch.Tensor,
        update: torch.Tensor,
        basis: torch.Tensor,
        stored_counts: torch.Tensor,
        generator: torch.Generator,
    ) -> None:
        if self.bits == 4:
            counts = torch.stack((stored_counts & 0x0F, stored_counts >> 4), dim=1)
            counts = counts.flatten()[:target.numel()].reshape_as(target).float().sub_(8)
            scale = 8
        else:
            counts = stored_counts.float()
            scale = 127

        high = target.float()
        reconstructed = high.add_(counts.mul_(1.0 / scale).mul_(_half_ulp(high)))
        lifted = update @ basis
        reconstructed.add_(lifted)
        rounded = reconstructed.to(torch.bfloat16)
        next_high = rounded.float()
        next_half_ulp = _half_ulp(next_high)
        stochastic = torch.empty_like(reconstructed).uniform_(generator=generator)
        quantized = reconstructed.sub_(next_high).div_(next_half_ulp).mul_(scale)
        quantized.add_(stochastic).floor_()

        if self.bits == 4:
            # Carry +8 to the neighboring BF16 value, then store its signed remainder.
            carry = quantized >= 8
            if bool(carry.any()):
                shifted = (next_high[carry] + 2.0 * next_half_ulp[carry]).to(torch.bfloat16)
                shifted_high = shifted.float()
                shifted_counts = (next_high[carry] + next_half_ulp[carry] - shifted_high)
                shifted_counts.div_(_half_ulp(shifted_high)).mul_(scale).round_()
                rounded[carry] = shifted
                quantized[carry] = shifted_counts
            nibbles = quantized.clamp_(-8, 7).add_(8).to(torch.uint8).flatten()
            stored_counts.copy_(nibbles[::2])
            stored_counts[:nibbles.numel() // 2].bitwise_or_(nibbles[1::2] << 4)
        else:
            stored_counts.copy_(quantized.clamp_(-127, 127))
        target.copy_(rounded)


@dataclass
class _ProjectedLinear:
    name: str
    module: nn.Linear
    rank: int
    seed: int
    remainder_bits: int
    momentum: torch.Tensor = field(init=False)
    variance: torch.Tensor = field(init=False)
    remainder: RoundingRemainder = field(init=False)
    basis: torch.Tensor | None = field(init=False, default=None)
    gradient: torch.Tensor | None = field(init=False, default=None)

    def __post_init__(self):
        rows, width = self.module.weight.shape
        self.rank = min(self.rank, rows, width)
        device = self.module.weight.device
        self.momentum = torch.zeros((rows, self.rank), dtype=torch.bfloat16, device=device)
        self.variance = torch.zeros((rows, 1), dtype=torch.float32, device=device)
        self.remainder = RoundingRemainder(self.module.weight, self.remainder_bits)

    @torch.no_grad()
    def refit(self, activation_sketch: torch.Tensor, tokens: int, seed: int) -> None:
        activation_sketch.mul_(1.0 / math.sqrt(tokens))
        generator = torch.Generator(device=activation_sketch.device).manual_seed((seed + 7919) & SEED_MASK)
        signs = torch.randint(
            0, 2, activation_sketch.shape, device=activation_sketch.device, generator=generator, dtype=torch.int8,
        )
        rank, width = activation_sketch.shape
        # Small isotropic jitter (entries of magnitude 1/sqrt(width)) keeps the QR basis well conditioned.
        perturbation = torch.where(signs > 0, 1.0 / math.sqrt(width), -1.0 / math.sqrt(width))
        mean_norm = activation_sketch.norm(dim=1).mean().clamp_min_(1e-6)
        activation_sketch.add_(perturbation.mul_(1e-3 * mean_norm))
        basis, triangular = torch.linalg.qr(activation_sketch.T.contiguous(), mode="reduced")
        diagonal_signs = triangular.diagonal().sign()
        diagonal_signs.masked_fill_(diagonal_signs == 0, 1)
        basis = basis.mul_(diagonal_signs).T.contiguous()
        if self.basis is not None:
            transport = self.basis.float() @ basis.T
            self.momentum.copy_(self.momentum.float() @ transport)
        self.basis = basis.to(torch.bfloat16)
        self.seed = seed

    @torch.no_grad()
    def apply(self, step: int, clip: float, lr: float, generator: torch.Generator) -> None:
        beta1, beta2 = BETAS
        projected = self.gradient.mul_(clip)
        self.variance.mul_(beta2).add_(projected.square().mean(dim=1, keepdim=True), alpha=1.0 - beta2)
        momentum = self.momentum.float().mul_(beta1).add_(projected, alpha=1.0 - beta1)
        self.momentum.copy_(momentum)

        corrected_momentum = momentum.div_(1.0 - beta1 ** step)
        denom = self.variance.div(1.0 - beta2 ** step).sqrt_().add_(EPSILON)
        normalized = corrected_momentum.div_(denom)
        if float(normalized.square().mean().sqrt()) > 1e-12:
            weight = self.module.weight
            update = normalized.mul_(-lr * math.sqrt(weight.shape[1] / self.rank)).to(torch.bfloat16)
            self.remainder.add_low_rank_(weight, update, self.basis, generator)
        self.gradient = None


@dataclass
class _ActivationSketch:
    value: torch.Tensor
    seed: int
    tokens: int = 0
    sequences: int = 0

    def add(self, inputs: torch.Tensor) -> None:
        activations = inputs.detach().reshape(-1, inputs.shape[-1])
        if activations.numel() == 0:
            return
        nonzero = activations.abs().amax(dim=-1) > 0
        if bool(nonzero.any()):
            activations = activations[nonzero]
        tokens = activations.shape[0]
        self.sequences += 1
        seed = (self.seed + 65537 * self.sequences) & SEED_MASK
        generator = torch.Generator(device=activations.device).manual_seed(seed)
        omega = torch.randn(
            (self.value.shape[0], tokens), device=activations.device, dtype=torch.float32, generator=generator,
        )
        self.value.addmm_(omega, activations.float())
        self.tokens += tokens


class ActGRA:
    """Fit activation bases and update frozen BF16 matrix storage in place.

    Projected parameters have autograd disabled. Forward hooks capture XQ and
    backward hooks accumulate dYᵀ(XQ), so no dense matrix gradient is allocated.
    Normalization, bias and hybrid convolution parameters use FP32 Adam state.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        rank: int,
        refresh: int,
        min_sketch_tokens: int,
        lr: float,
        remainder_bits: int,
        max_grad_norm: float,
        seed: int,
    ):
        if rank < 1 or refresh < 1 or min_sketch_tokens < 0:
            raise ValueError("Rank and refit interval must be positive and the sketch token budget nonnegative")
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("Learning rate must be positive and finite")
        if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
            raise ValueError("Maximum gradient norm must be positive and finite")
        if remainder_bits not in (4, 8):
            raise ValueError("Rounding remainder must use four or eight bits")
        self.rank = rank
        self.refresh = refresh
        self.min_sketch_tokens = min_sketch_tokens
        self.lr = lr
        self.remainder_bits = remainder_bits
        self.max_grad_norm = max_grad_norm
        self.step_number = 0
        self._refitted_at = -1
        self._calibrating = False
        self._step_active = False
        self._layers = {}
        self._small = {}
        self._generators = {}
        self._hooks = []
        projected_names = set()
        for name, module in model.named_modules():
            if not name.startswith("model.layers.") or not isinstance(module, nn.Linear):
                continue
            if module.weight.dtype != torch.bfloat16:
                raise ValueError(f"ActGRA requires BF16 projected weights, received {module.weight.dtype} for {name}")
            layer_seed = seed * 10007 + len(self._layers) * 1009 + 17
            name = f"{name}.weight"
            self._layers[name] = _ProjectedLinear(name, module, rank, layer_seed, remainder_bits)
            projected_names.add(name)
            device = module.weight.device
            if device not in self._generators:
                local_seed = (seed ^ (0x5A5A3C3C + len(self._generators))) & SEED_MASK
                self._generators[device] = torch.Generator(device=device).manual_seed(local_seed)
        if not self._layers:
            raise ValueError("ActGRA requires linear layers under model.layers")

        for name, parameter in model.named_parameters():
            if name in projected_names or name.startswith(("model.embed_tokens.", "lm_head.")):
                parameter.requires_grad_(False)
                continue
            if parameter.ndim != 1 and not name.endswith(".linear_attn.conv1d.weight"):
                raise ValueError(f"No ActGRA parameter rule for {name}")
            parameter.requires_grad_(True)
            master = nn.Parameter(parameter.detach().to(dtype=torch.float32, copy=True))
            self._small[name] = (parameter, master)
        self._adam = torch.optim.AdamW(
            [master for _, master in self._small.values()],
            lr=lr, betas=BETAS, eps=EPSILON, weight_decay=0.0, foreach=False, fused=False,
        ) if self._small else None

        for layer in self._layers.values():
            self._hooks.append(layer.module.register_forward_hook(self._projection_hook(layer)))
        self._hooks.append(model.model.embed_tokens.register_forward_hook(self._embed_anchor))
        self._hooks.extend(
            parameter.register_post_accumulate_grad_hook(_small_grad_hook(master, lambda: self._step_active))
            for parameter, master in self._small.values()
        )

    @property
    def needs_refit(self) -> bool:
        return self.step_number % self.refresh == 0 and self._refitted_at != self.step_number

    def _embed_anchor(self, _module, _inputs, output):
        if self._step_active and torch.is_grad_enabled():
            output.requires_grad_(True)

    def _projection_hook(self, layer: _ProjectedLinear):
        def project(_module, inputs, output):
            if not self._step_active or not torch.is_grad_enabled() or not output.requires_grad:
                return
            with torch.no_grad():
                x = inputs[0].detach()
                x_projected = x.reshape(-1, x.shape[-1]) @ layer.basis.to(dtype=x.dtype).T

            def accumulate(output_gradient):
                with torch.no_grad():
                    grad = output_gradient.reshape(-1, output_gradient.shape[-1])
                    sketched = grad.T @ x_projected.to(dtype=grad.dtype)
                    if layer.gradient is None:
                        layer.gradient = sketched.float()
                    else:
                        layer.gradient.add_(sketched)

            output.register_hook(accumulate)

        return project

    @contextmanager
    def calibrate(self):
        """Run representative unpadded trajectories through the model to fit its bases."""
        if self._step_active or self._calibrating or not self.needs_refit:
            raise RuntimeError("Calibrate ActGRA once before each scheduled refit step")
        self._calibrating = True
        sketches = {}

        def capture(layer):
            def collect(_module, inputs):
                sketch = sketches.get(layer.name)
                if sketch is None:
                    weight = layer.module.weight
                    sketch = _ActivationSketch(
                        torch.zeros((layer.rank, weight.shape[1]), device=weight.device, dtype=torch.float32),
                        seed=layer.seed + 100003,
                    )
                    sketches[layer.name] = sketch
                if sketch.tokens < max(1, self.min_sketch_tokens):
                    sketch.add(inputs[0])

            return collect

        handles = []
        try:
            for layer in self._layers.values():
                handles.append(layer.module.register_forward_pre_hook(capture(layer)))
            with torch.no_grad():
                yield
        finally:
            for handle in handles:
                handle.remove()
            self._calibrating = False

        missing = [name for name in self._layers if name not in sketches or not sketches[name].tokens]
        if missing:
            raise RuntimeError(f"Missing input activations during ActGRA calibration: {', '.join(missing)}")
        for name, layer in self._layers.items():
            sketch = sketches.pop(name)
            layer.refit(sketch.value, sketch.tokens, sketch.seed)
        self._refitted_at = self.step_number

    def begin_step(self) -> None:
        if self._step_active or self._calibrating or self.needs_refit:
            raise RuntimeError("Finish calibration before beginning an ActGRA update")
        for parameter, master in self._small.values():
            parameter.grad = None
            master.grad = None
        self._step_active = True

    @torch.no_grad()
    def step(self) -> float:
        """Clip the combined gradient, apply Adam updates and return the gradient norm."""
        if not self._step_active:
            raise RuntimeError("Call begin_step() before computing ActGRA gradients")

        squares = {device: torch.zeros((), device=device, dtype=torch.float32) for device in self._generators}
        for layer in self._layers.values():
            gradient = layer.gradient
            if gradient is None:
                raise RuntimeError(f"Missing ActGRA backward gradient for {layer.name}")
            squares[gradient.device].add_(gradient.square().sum())
        for _, master in self._small.values():
            if master.grad is not None:
                squares[master.device].add_(master.grad.square().sum())
        norm = math.sqrt(sum(float(total) for total in squares.values()))
        if not math.isfinite(norm):
            raise FloatingPointError("ActGRA gradient norm is nonfinite")
        clip = min(1.0, self.max_grad_norm / max(norm, 1e-12))
        next_step = self.step_number + 1
        for layer in self._layers.values():
            layer.apply(next_step, clip, self.lr, self._generators[layer.module.weight.device])
        if self._adam is not None:
            for _, master in self._small.values():
                master.grad = torch.zeros_like(master) if master.grad is None else master.grad.mul_(clip)
            self._adam.step()
            for parameter, master in self._small.values():
                parameter.copy_(master)
            self._adam.zero_grad(set_to_none=True)
        self.step_number = next_step
        self._step_active = False
        return norm

    def state_dict(self) -> dict:
        if self._step_active or self._calibrating:
            raise RuntimeError("Save ActGRA state between updates")
        return {
            "version": 1,
            "step": self.step_number,
            "refitted_at": self._refitted_at,
            "settings": (self.rank, self.refresh, self.min_sketch_tokens, self.lr, self.remainder_bits, self.max_grad_norm),
            "projected": {
                name: {
                    "basis": layer.basis,
                    "momentum": layer.momentum,
                    "variance": layer.variance,
                    "remainder": layer.remainder.counts,
                    "seed": layer.seed,
                }
                for name, layer in self._layers.items()
            },
            "masters": {name: master.detach() for name, (_, master) in self._small.items()},
            "adam": self._adam.state_dict() if self._adam is not None else None,
            "rounding_rng": [generator.get_state() for generator in self._generators.values()],
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict) -> None:
        if self._step_active or self._calibrating:
            raise RuntimeError("Restore ActGRA state between updates")
        settings = (self.rank, self.refresh, self.min_sketch_tokens, self.lr, self.remainder_bits, self.max_grad_norm)
        if (
            state["version"] != 1
            or state["settings"] != settings
            or state["projected"].keys() != self._layers.keys()
            or state["masters"].keys() != self._small.keys()
            or len(state["rounding_rng"]) != len(self._generators)
        ):
            raise ValueError("ActGRA checkpoint has incompatible model, settings or device count")
        for name, layer in self._layers.items():
            saved = state["projected"][name]
            device = layer.module.weight.device
            basis = saved["basis"]
            layer.basis = None if basis is None else basis.to(device=device, dtype=torch.bfloat16)
            layer.momentum.copy_(saved["momentum"])
            layer.variance.copy_(saved["variance"])
            layer.remainder.counts.copy_(saved["remainder"])
            layer.seed = saved["seed"]
        for name, (_, master) in self._small.items():
            master.copy_(state["masters"][name])
        if self._adam is not None:
            self._adam.load_state_dict(state["adam"])
        for generator, saved in zip(self._generators.values(), state["rounding_rng"], strict=True):
            generator.set_state(saved.cpu())
        self.step_number = state["step"]
        self._refitted_at = state["refitted_at"]
