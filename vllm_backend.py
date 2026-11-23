"""Async Qwen3-ASR inference on the pinned vLLM V1 engine."""

import asyncio
from concurrent.futures import ThreadPoolExecutor

import torch
from qwen_asr import parse_asr_output
from qwen_asr.core.vllm_backend import Qwen3ASRForConditionalGeneration
from qwen_asr.inference.qwen3_asr import ASRTranscription
from transformers import AutoProcessor
from vllm import ModelRegistry, SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM


class VllmASR:
    def __init__(self, model_path, *, max_num_seqs, gpu_memory_utilization, max_model_len=32768):
        if torch.cuda.device_count() != 1:
            raise RuntimeError("ASR container must see exactly one CUDA GPU")
        architecture = "Qwen3ASRForConditionalGeneration"
        if architecture not in ModelRegistry.get_supported_archs():
            ModelRegistry.register_model(architecture, Qwen3ASRForConditionalGeneration)
        self.processor = AutoProcessor.from_pretrained(
            model_path, fix_mistral_regex=True, local_files_only=True,
        )
        self.engine_options = {
            "dtype": "bfloat16",
            "max_model_len": max_model_len,
            "max_num_seqs": max_num_seqs,
            "max_num_batched_tokens": 4096,
            "enable_chunked_prefill": True,
            "gpu_memory_utilization": gpu_memory_utilization,
            "enforce_eager": True,
            "enable_prefix_caching": False,
            "mm_processor_cache_gb": 0,
            "limit_mm_per_prompt": {"audio": 1},
        }
        self.sampling = SamplingParams(temperature=0, max_tokens=256, output_kind=RequestOutputKind.FINAL_ONLY)
        self.engine = AsyncLLM.from_engine_args(AsyncEngineArgs(model=model_path, **self.engine_options))
        self._preprocessing = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-preprocessing")

    def payload(self, samples, context):
        prompt = self.processor.apply_chat_template(
            [{"role": "system", "content": context},
             {"role": "user", "content": [{"type": "audio", "audio": ""}]}],
            add_generation_prompt=True,
            tokenize=False,
        )
        return {"prompt": prompt, "multi_modal_data": {"audio": [(samples, 16000)]}}

    def _prepare_request(self, samples, context, request_id):
        payload = self.payload(samples, context)
        request = self.engine.input_processor.process_inputs(request_id, payload, self.sampling)
        return request, payload["prompt"]

    async def transcribe(self, samples, context, request_id):
        # vLLM 0.14 accepts prepared requests, so audio processing can leave the API event loop.
        request, prompt_text = await asyncio.get_running_loop().run_in_executor(
            self._preprocessing, self._prepare_request, samples, context, request_id,
        )
        async for output in self.engine.generate(
            request, self.sampling, request_id=request_id, prompt_text=prompt_text,
        ):
            if output.finished:
                language, text = parse_asr_output(output.outputs[0].text)
                return ASRTranscription(language=language, text=text)
        raise RuntimeError(f"vLLM ended without a final result for {request_id}")

    def close(self):
        self._preprocessing.shutdown(wait=True, cancel_futures=True)
        self.engine.shutdown()
