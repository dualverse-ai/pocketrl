"""Keep immutable policy exports and the latest verified optimizer state."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def write_json(path, payload):
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def latest_checkpoint(root):
    pointer = json.loads((root / "latest.json").read_text(encoding="utf-8"))
    step = pointer["step"]
    if type(step) is not int or step < 1:
        raise ValueError("Invalid latest checkpoint step")
    return root / f"step-{step:06d}"


def save_checkpoint(root, engine, optimizer, metadata):
    import torch
    from huggingface_hub import save_torch_state_dict

    marker = root / "latest.json"
    previous = latest_checkpoint(root) if marker.exists() else None
    number = optimizer.step_number
    target = root / f"step-{number:06d}"
    # A failed pointer commit can leave a complete export. Reuse it only when
    # the same deterministic run reached the same state.
    if target.exists():
        saved = json.loads((target / "run.json").read_text(encoding="utf-8"))
        if saved != metadata or not (target / "optimizer.pt").is_file():
            raise FileExistsError(f"Incompatible checkpoint already exists: {target}")
    else:
        with TemporaryDirectory(prefix=".checkpoint-", dir=root) as temporary:
            directory = Path(temporary)
            engine.model.config.save_pretrained(directory)
            engine.model.generation_config.save_pretrained(directory)
            # With the vLLM backend, q/k/v and gate/up are views into fused tensors. Export each
            # weight as its own tensor. Tied embeddings stay a single entry.
            state = {}
            seen = {}
            for name, tensor in engine.model.state_dict().items():
                key = (tensor.data_ptr(), tuple(tensor.shape), tensor.stride())
                if name == "lm_head.weight" and key in seen:
                    continue
                seen[key] = name
                view = tensor.untyped_storage().nbytes() != tensor.numel() * tensor.element_size()
                # Copy views to host memory so saving never allocates GPU memory.
                state[name] = tensor.detach().to("cpu", copy=True) if view else tensor
            save_torch_state_dict(
                state, directory, safe_serialization=True,
                shared_tensors_to_discard=["lm_head.weight"], max_shard_size="1GB",
            )
            engine.tokenizer.save_pretrained(directory)
            with (directory / "optimizer.pt").open("wb") as stream:
                torch.save(optimizer.state_dict(), stream)
                stream.flush()
                os.fsync(stream.fileno())
            write_json(directory / "run.json", metadata)
            directory.rename(target)
    write_json(marker, {"step": number})
    if previous is not None and previous != target:
        (previous / "optimizer.pt").unlink(missing_ok=True)
    return target
