"""The embedder for the stage 2 index: ``rag.embed.FastEmbedder`` (same model, prefixes and vectors) that refuses a silent
CPU fallback and waits out CUDA out-of-memory errors instead of failing (the GPU is shared with other jobs).

With ``FA_EMBED_DEVICE=cuda``, onnxruntime falls back to the CPU provider when the CUDA/cuDNN DLLs are not on PATH and
only logs a warning; here the session's providers are checked after loading and a CPU-only session is an error.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable

import numpy as np

from filings_analyst.rag import embed

OOM_MARKERS = ("out of memory", "memoryallocation", "bfcarena", "failed to allocate", "cudnn_status_alloc_failed")


def is_oom(err: BaseException) -> bool:
    text = str(err).lower()
    return any(m in text for m in OOM_MARKERS)


def session_providers(text_embedding) -> list[str] | None:
    """Execution providers of fastembed's ONNX session (``TextEmbedding.model.model``), or None if the layout differs."""
    session = getattr(getattr(text_embedding, "model", None), "model", None)
    get = getattr(session, "get_providers", None)
    return list(get()) if get else None


class CheckedGpuEmbedder(embed.FastEmbedder):
    def __init__(self, model_name: str = embed.MODEL_NAME, retries: int = 30, wait_s: float = 60.0,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        super().__init__(model_name)
        self.retries, self.wait_s, self.sleep = retries, wait_s, sleep
        self.oom_waits = 0
        self.providers: list[str] | None = None

    def _load(self):
        fresh = self._model is None
        model = super()._load()
        if fresh:
            self.providers = session_providers(model)
            if os.environ.get("FA_EMBED_DEVICE") == "cuda":
                if self.providers is None:
                    raise SystemExit("cannot read the ONNX session's providers; refusing to guess whether the GPU is used")
                if "CUDAExecutionProvider" not in self.providers:
                    raise SystemExit(f"FA_EMBED_DEVICE=cuda but the session runs on {self.providers}: put the nvidia cu13 and "
                                     "cudnn DLL directories on PATH (see README)")
        return model

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        for attempt in range(self.retries + 1):
            try:
                return super().embed_documents(texts)
            except Exception as e:  # noqa: BLE001 - onnxruntime raises plain RuntimeError-like types
                if not is_oom(e) or attempt == self.retries:
                    raise
                self.oom_waits += 1
                print(f"CUDA out of memory (attempt {attempt + 1}); waiting {self.wait_s:.0f}s for the shared GPU", flush=True)
                self.sleep(self.wait_s)
        raise AssertionError("unreachable")
