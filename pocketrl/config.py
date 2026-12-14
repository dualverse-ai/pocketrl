from dataclasses import dataclass, fields, replace
from importlib.resources import files
from pathlib import Path


def _validate_memory_fraction(name, fraction):
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 < fraction < 1:
        raise ValueError(f"{name} must be a number strictly between 0 and 1")


def select_gpu_memory_utilization(fallback, by_device, device_name):
    """Resolve the rollout memory fraction by exact CUDA device name."""
    return by_device.get(device_name, fallback) if by_device else fallback


@dataclass(frozen=True)
class TrainConfig:
    model: str = "tiny"
    revision: str | None = None
    data: str = "toy-train"
    reward: str = "toy"
    prompt_mode: str = "plain"
    output: str = "runs/quickstart"
    device: str = "cpu"
    gpus: int = 1
    backend: str = "native"
    rollout_backend: str = "auto"
    gpu_memory_utilization: float = 0.35
    seed: int = 42
    updates: int = 3
    max_rounds: int | None = None
    prompts_per_step: int = 4
    samples: int = 8
    max_new_tokens: int = 4
    context_length: int = 64
    temperature: float = 1.0
    top_p: float = 1.0
    objective: str = "dr-grpo"
    method: str = "actgra"
    clip: float = 0.2
    zero_on_truncation: bool = False
    rank: int = 8
    refresh: int = 8
    min_sketch_tokens: int = 32
    remainder_bits: int = 4
    lr: float = 1e-4
    max_grad_norm: float = 1.0
    logprob_chunk_size: int = 128
    rollout_batch_size: int = 8
    save_every: int = 50
    wandb: bool = False
    wandb_project: str = "pocketrl"
    gpu_memory_utilization_by_device: dict[str, float] | None = None

    def __post_init__(self):
        for key in (
            "gpus", "updates", "prompts_per_step", "max_new_tokens", "context_length",
            "rank", "refresh", "min_sketch_tokens", "logprob_chunk_size",
            "rollout_batch_size", "save_every",
        ):
            value = getattr(self, key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.samples < 2 or self.context_length < 2:
            raise ValueError("Training needs at least two samples per prompt and two context tokens")
        if self.max_rounds is not None and self.max_rounds < self.updates:
            raise ValueError("max_rounds must be at least updates")
        if not (self.temperature > 0 and 0 < self.top_p <= 1):
            raise ValueError("Training requires positive temperature and 0 < top_p <= 1")
        if not (0 < self.clip < 1 and self.lr > 0 and self.max_grad_norm > 0):
            raise ValueError("Use 0 < clip < 1 with a positive learning rate and gradient norm limit")
        if self.seed < 0 or self.seed >= 2**31:
            raise ValueError("seed must be in [0, 2**31)")
        if self.remainder_bits not in (4, 8):
            raise ValueError("remainder_bits must be 4 or 8")
        if self.device not in ("cpu", "cuda", "mps") or (self.device in ("cpu", "mps") and self.gpus != 1):
            raise ValueError("Use device='cpu' or device='mps' with gpus=1, or device='cuda'")
        if self.rollout_backend not in ("auto", "vllm", "native"):
            raise ValueError("rollout_backend must be auto, vllm or native")
        _validate_memory_fraction("gpu_memory_utilization", self.gpu_memory_utilization)
        by_device = self.gpu_memory_utilization_by_device
        if by_device is not None:
            if not isinstance(by_device, dict):
                raise ValueError("gpu_memory_utilization_by_device must be a mapping")
            for name, fraction in by_device.items():
                if not isinstance(name, str) or not name or name != name.strip():
                    raise ValueError("gpu_memory_utilization_by_device keys must be nonempty CUDA device names")
                _validate_memory_fraction(f"gpu_memory_utilization_by_device[{name!r}]", fraction)
        if self.objective not in ("dr-grpo", "grpo"):
            raise ValueError("objective must be dr-grpo or grpo")
        if self.method not in ("actgra", "logra", "dense"):
            raise ValueError("method must be actgra, logra or dense")

    @classmethod
    def from_recipe(cls, recipe="quickstart", **overrides):
        import yaml

        path = Path(recipe)
        if not path.is_file():
            # Built-in names such as "paper-1.5b" contain dots, so look them up before treating
            # the argument as a file path.
            builtin = files("pocketrl").joinpath("recipes", f"{recipe}.yaml")
            if path.name != recipe or not builtin.is_file():
                raise FileNotFoundError(f"No recipe file or built-in recipe named {recipe!r}")
            path = builtin
        values = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError(f"Recipe needs a mapping of settings: {recipe}")
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown recipe settings: {sorted(unknown)}")
        return replace(cls(**values), **{key: value for key, value in overrides.items() if value is not None})
