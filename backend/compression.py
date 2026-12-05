"""One shared LLMLingua-2 instance, with bounded, serialized inference."""

import logging
import os
from threading import Lock
from time import perf_counter
from typing import Callable

MODEL_NAME = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"
MODEL_REVISION = "ebaba9b0e874dadd3003ffcff828e4397e568089"
MAX_PROMPT_TOKENS = 4096
logger = logging.getLogger("uvicorn.error")


class ModelUnavailable(Exception):
    pass


class ModelBusy(Exception):
    pass


class PromptTooLong(Exception):
    pass


def load_compressor():
    # Import in the loading thread so the API can report startup progress.
    import torch
    from llmlingua import PromptCompressor

    device = os.environ.get("ECHO_DEVICE", "auto")
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    if device not in {"cpu", "mps", "cuda"}:
        raise ValueError("ECHO_DEVICE must be cpu, mps, or cuda")
    torch.set_num_threads(4)
    compressor = PromptCompressor(
        model_name=MODEL_NAME,
        device_map=device,
        use_llmlingua2=True,
        model_config={
            "revision": MODEL_REVISION,
            "trust_remote_code": False,
            "torch_dtype": torch.float32 if device == "cpu" else torch.float16,
        },
        # Keep peak memory down on a local machine. No forced-token expansion.
        llmlingua2_config={"max_batch_size": 1, "max_force_token": 0},
    )
    compressor.model.eval()
    return compressor


class CompressionService:
    def __init__(self, loader: Callable = load_compressor):
        self._loader = loader
        self._compressor = None
        self._inference_lock = Lock()
        self.status = "loading"
        self.device = None

    def load(self):
        logger.info("Loading %s; first run downloads about 2.2 GB.", MODEL_NAME)
        try:
            self._compressor = self._loader()
            self.device = self._compressor.device
            self.status = "ready"
            logger.info("Prompt compression model ready on %s.", self.device)
        except Exception:
            self.status = "error"
            logger.exception("Model loading failed. Resolve the error and restart the backend.")

    def _run_compression(self, prompt: str, compression_rate: float) -> dict:
        # LLMLingua pads each batch to max_seq_len, even for a tiny prompt.
        # Use a smaller padded length only when the entire prompt fits. Count
        # the decoded/retokenized form too, since LLMLingua chunks that form.
        compressor = self._compressor
        original_length = compressor.max_seq_len
        tokens = compressor.tokenizer.tokenize(prompt)
        required_length = len(tokens) + 2  # CLS and SEP
        if required_length < original_length:
            normalized = compressor.tokenizer.convert_tokens_to_string(tokens)
            required_length = max(
                required_length, len(compressor.tokenizer.tokenize(normalized)) + 2
            )
        padded_length = max(32, ((required_length + 31) // 32) * 32)
        compressor.max_seq_len = min(original_length, padded_length)
        try:
            logger.info(
                "Inference: device=%s, padded_tokens=%d",
                compressor.device,
                compressor.max_seq_len,
            )
            return compressor.compress_prompt_llmlingua2(
                prompt,
                rate=compression_rate,
                use_context_level_filter=False,
                force_tokens=[],
            )
        finally:
            # The caller holds the inference lock; don't affect other requests
            # or change the usual chunking of longer prompts.
            compressor.max_seq_len = original_length

    def compress(self, prompt: str, compression_rate: float) -> dict:
        if self.status != "ready":
            message = (
                "Model is loading. Try again shortly."
                if self.status == "loading"
                else "Model failed to load. Check the backend terminal and restart it."
            )
            raise ModelUnavailable(message)
        if not self._inference_lock.acquire(blocking=False):
            raise ModelBusy("Model is busy. Wait for the current request to finish.")
        started = perf_counter()
        try:
            original_tokens = self._compressor.get_token_length(prompt, use_oai_tokenizer=True)
            if original_tokens > MAX_PROMPT_TOKENS:
                raise PromptTooLong(f"Prompt exceeds the {MAX_PROMPT_TOKENS}-token limit.")
            if compression_rate == 1:
                # A 100% target is an exact passthrough, including whitespace.
                compressed = prompt
            else:
                result = self._run_compression(prompt, compression_rate)
                compressed = result["compressed_prompt"]
                # Very short prompts can lose every word at aggressive targets.
                if not compressed.strip():
                    compressed = prompt
            compressed_tokens = self._compressor.get_token_length(
                compressed, use_oai_tokenizer=True
            )
            actual_rate = compressed_tokens / original_tokens if original_tokens else 1.0
            return {
                "compressed_prompt": compressed,
                "origin_tokens": original_tokens,
                "compressed_tokens": compressed_tokens,
                "compression_rate": compression_rate,
                "actual_rate": round(actual_rate, 4),
                "reduction_percent": round((1 - actual_rate) * 100, 1),
                "processing_ms": round((perf_counter() - started) * 1000, 1),
                "model": MODEL_NAME,
            }
        finally:
            self._inference_lock.release()
