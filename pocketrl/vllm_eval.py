"""Optional vLLM backend for standalone evaluation."""

from .engine import Draw
from .vllm_rollout import prompt_seed


class VLLMEvaluator:
    def __init__(self, model, *, revision, gpus, device, context_length):
        if device != "cuda":
            raise ValueError("vLLM evaluation requires a CUDA device. Pass --gpus.")
        if model == "tiny":
            raise ValueError("Use a downloaded model or a saved checkpoint with vLLM")
        try:
            from vllm import LLM
        except ImportError as exc:
            raise RuntimeError("Install PocketRL with the [vllm] extra") from exc
        self.llm = LLM(
            model=model, revision=revision, dtype="bfloat16", trust_remote_code=False,
            tensor_parallel_size=gpus, max_model_len=context_length,
        )
        self.tokenizer = self.llm.get_tokenizer()

    def generate(self, prompts, *, samples, max_new_tokens, context_length, temperature, top_p, seed,
                 prompt_offset=0):
        from vllm import SamplingParams

        inputs = [{"prompt_token_ids": prompt} for prompt in prompts]
        params = [
            SamplingParams(
                n=samples, max_tokens=min(max_new_tokens, context_length - len(prompt)),
                temperature=temperature, top_p=top_p, seed=prompt_seed(seed, index, samples),
            )
            for index, prompt in enumerate(prompts, start=prompt_offset)
        ]
        outputs = self.llm.generate(inputs, sampling_params=params, use_tqdm=False)
        return [
            [Draw(list(item.token_ids), [], item.finish_reason == "stop")
             for item in sorted(result.outputs, key=lambda item: item.index)]
            for result in outputs
        ]
