"""vLLM greedy generation on an NVIDIA GPU."""

from vllm import LLM, SamplingParams


def greedy_texts(
    model_path: str, prompts: list[str], max_tokens: int, max_model_len: int, gpu_memory_utilization: float
) -> list[str]:
    llm = LLM(model_path, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization)
    params = SamplingParams(temperature=0, max_tokens=max_tokens)
    texts = [o.outputs[0].text for o in llm.generate(prompts, params)]
    del llm
    return texts
