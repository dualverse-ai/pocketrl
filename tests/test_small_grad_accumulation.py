from io import BytesIO
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from pocketrl.actgra import ActGRA
from pocketrl.methods import LoGRA


WEIGHT = "model.norm.weight"
BIAS = "model.norm.bias"
CONV = "model.layers.0.linear_attn.conv1d.weight"
LR = 0.02
MAX_NORM = 0.5


def _setup(method, *, hybrid=False):
    eye = torch.eye(2, dtype=torch.bfloat16)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        model = nn.Module()
        model.model = nn.Module()
        model.model.embed_tokens = nn.Embedding.from_pretrained(eye)
        matrix = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        matrix.weight.copy_(eye * 0.5)
        model.model.layers = nn.Sequential(matrix)
        model.model.norm = nn.LayerNorm(1, dtype=torch.float32 if hybrid else torch.bfloat16)
        model.lm_head = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        model.lm_head.weight.copy_(eye)
        if hybrid:
            matrix.linear_attn = nn.Module()
            matrix.linear_attn.conv1d = nn.Conv1d(1, 1, 3, bias=False, dtype=torch.bfloat16)

    def hidden(tokens):
        return model.model.layers(model.model.embed_tokens(torch.tensor([tokens])))

    settings = dict(rank=1, lr=LR, remainder_bits=4, max_grad_norm=MAX_NORM, seed=42)
    if method == "actgra":
        optimizer = ActGRA(model, refresh=4, min_sketch_tokens=2, **settings)
    else:
        engine = SimpleNamespace(model=model, hybrid=False, devices=(torch.device("cpu"),), hidden=hidden)
        optimizer = LoGRA(engine, **settings)
    parameters = dict(model.named_parameters())
    small = {name: parameters[name] for name in ((WEIGHT, BIAS, CONV) if hybrid else (WEIGHT, BIAS))}
    return model, optimizer, small


def _begin(model, optimizer):
    if optimizer.needs_refit:
        with optimizer.calibrate():
            model.model.layers(model.model.embed_tokens(torch.tensor([[0, 1]])))
    optimizer.begin_step()
    if isinstance(optimizer, LoGRA):
        optimizer.observe([0], [1])


def _backward(model, contributions=(), *, matrix_scale=0.0, recompute=False):
    def loss(inputs):
        outputs = model.model.layers(inputs)
        matrix_loss = outputs.float().diagonal(dim1=-2, dim2=-1).sum() * matrix_scale
        return matrix_loss + sum(leaf.float().sum() * value for leaf, value in contributions)

    inputs = model.model.embed_tokens(torch.tensor([[0, 1]]))
    total = checkpoint(loss, inputs, use_reentrant=True) if recompute else loss(inputs)
    total.backward()


def _reference_adam(small):
    masters = {name: nn.Parameter(leaf.detach().float().clone()) for name, leaf in small.items()}
    adam = torch.optim.AdamW(masters.values(), lr=LR, betas=(0.9, 0.95), weight_decay=0.0)
    return masters, adam


def _assert_step(optimizer, small, reference, contributions, *, matrix_scale):
    layer, = optimizer._layers.values()
    if isinstance(optimizer, ActGRA):
        projection, sketch, variance = layer.basis, layer.gradient, layer.variance
    else:
        projection, sketch, variance = layer.projection, layer.sketch, layer.row_variance
    # The inputs are the two rows of the identity and the output gradient is a
    # scaled identity. These give the same sketch for either leaf-grad order.
    expected_sketch = (projection.T.float() * matrix_scale).to(torch.bfloat16).float()
    torch.testing.assert_close(sketch, expected_sketch, rtol=0, atol=0)

    expected = {}
    for name, leaf in small.items():
        # Quantize each contribution once, as autograd does at the leaf.
        total = math.fsum(torch.tensor(contributions.get(name, ()), dtype=leaf.dtype).tolist())
        expected[name] = torch.full_like(leaf, total, dtype=torch.float32)
    norm = math.hypot(*(x.norm().item() for x in (*expected.values(), expected_sketch)))
    clip = min(1.0, MAX_NORM / norm) if norm else 1.0
    expected_variance = (expected_sketch * clip).square().mean(dim=1, keepdim=True) * 0.05
    if variance is not None:
        expected_variance += 0.95 * variance

    leaves_cleared = all(leaf.grad is None for leaf in small.values())
    adam_grads = {}

    def capture_grads(*_):
        adam_grads.update({name: master.grad.clone() for name, (_, master) in optimizer._small.items()
                           if master.grad is not None})

    hook = optimizer._adam.register_step_pre_hook(capture_grads)
    try:
        assert optimizer.step() == pytest.approx(norm, rel=1e-6, abs=1e-8)
    finally:
        hook.remove()
    assert leaves_cleared
    assert adam_grads.keys() == expected.keys()
    actual_variance = layer.variance if isinstance(optimizer, ActGRA) else layer.row_variance
    torch.testing.assert_close(actual_variance, expected_variance)

    masters, adam = reference
    for name, gradient in expected.items():
        # Check the effective clip at Adam's input, even for the first update
        # where a weight change alone is nearly insensitive to the grad scale.
        masters[name].grad = gradient * clip
        torch.testing.assert_close(adam_grads[name], masters[name].grad)
    adam.step()
    for name, leaf in small.items():
        _, master = optimizer._small[name]
        torch.testing.assert_close(master, masters[name])
        torch.testing.assert_close(leaf, master.to(leaf.dtype), rtol=0, atol=0)
        assert leaf.grad is None and master.grad is None


@pytest.mark.parametrize("method", ["actgra", "logra"])
@pytest.mark.parametrize("reverse", [False, True], ids=["large-first", "small-first"])
def test_bf16_trajectories_match_fp32_sum(method, reverse):
    model, optimizer, small = _setup(method)
    reference = _reference_adam(small)
    values = [1.0] + [0.001] * 127
    if reverse:
        values.reverse()

    _begin(model, optimizer)
    for index, value in enumerate(values):
        _backward(model, [(small[WEIGHT], value)], matrix_scale=0.5 if index == 0 else 0, recompute=True)
    _assert_step(optimizer, small, reference, {WEIGHT: values}, matrix_scale=0.5)


@pytest.mark.parametrize("method", ["actgra", "logra"])
def test_cancellation_then_zero_and_missing_gradients(method):
    model, optimizer, small = _setup(method)
    reference = _reference_adam(small)
    contributions = {WEIGHT: [1.0, 0.001, -1.0], BIAS: [-0.25]}
    _begin(model, optimizer)
    for name, values in contributions.items():
        for value in values:
            _backward(model, [(small[name], value)])
    _assert_step(optimizer, small, reference, contributions, matrix_scale=0)

    previous = {name: leaf.detach().clone() for name, leaf in small.items()}
    _begin(model, optimizer)
    _backward(model, [(small[WEIGHT], 0.0)])
    _assert_step(optimizer, small, reference, {WEIGHT: [0.0]}, matrix_scale=0)
    # Both Adam masters advance on the second step using the previous moments.
    assert all(not torch.equal(leaf, previous[name]) for name, leaf in small.items())

    # An out-of-step backward leaves a regular leaf gradient. The next
    # update clears it and still advances Adam when every small grad is absent.
    small[BIAS].float().sum().backward()
    assert small[BIAS].grad is not None
    _begin(model, optimizer)
    _backward(model)
    _assert_step(optimizer, small, reference, {}, matrix_scale=0)
    assert optimizer.step_number == 3


@pytest.mark.parametrize("method", ["actgra", "logra"])
def test_version_one_checkpoint_resumes(method):
    model, optimizer, small = _setup(method)
    reference = _reference_adam(small)
    _begin(model, optimizer)
    _backward(model, [(small[WEIGHT], 0.75), (small[BIAS], 0.25)], matrix_scale=0.5)
    _assert_step(optimizer, small, reference, {WEIGHT: [0.75], BIAS: [0.25]}, matrix_scale=0.5)

    state = optimizer.state_dict()
    extra_keys = {"projected", "refitted_at"} if method == "actgra" else {"layers"}
    assert state.keys() == {"version", "step", "settings", "masters", "adam", "rounding_rng"} | extra_keys
    assert state["version"] == 1
    if method == "actgra":
        layer_state, = state["projected"].values()
        assert layer_state.keys() == {"basis", "momentum", "variance", "remainder", "seed"}
    else:
        layer_state, = state["layers"].values()
        assert layer_state.keys() == {"row_variance", "remainder", "seed"}
    serialized = BytesIO()
    torch.save(state, serialized)
    serialized.seek(0)

    restored_model, restored_optimizer, restored_small = _setup(method)
    restored_model.load_state_dict(model.state_dict())
    restored_optimizer.load_state_dict(torch.load(serialized, weights_only=True))
    assert restored_optimizer.step_number == 1
    assert all(leaf.grad is None and master.grad is None for leaf, master in restored_optimizer._small.values())

    _begin(restored_model, restored_optimizer)
    _backward(restored_model, [(restored_small[WEIGHT], -0.001)], matrix_scale=0.5)
    _assert_step(restored_optimizer, restored_small, reference, {WEIGHT: [-0.001]}, matrix_scale=0.5)
    assert restored_optimizer.step_number == 2


def test_actgra_hybrid_convolution_and_fp32_leaves():
    model, optimizer, small = _setup("actgra", hybrid=True)
    reference = _reference_adam(small)
    values = [1.0, 0.001]
    _begin(model, optimizer)
    for value in values:
        _backward(model, [(small[CONV], value), (small[WEIGHT], value)])
    _assert_step(optimizer, small, reference, {CONV: values, WEIGHT: values}, matrix_scale=0)
