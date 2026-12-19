import numpy as np
import pytest

from filings_analyst.stage2 import gpu_embed


class FakeSession:
    def __init__(self, providers):
        self.providers = providers

    def get_providers(self):
        return self.providers


class FakeOnnx:
    def __init__(self, providers):
        self.model = FakeSession(providers)


class FakeModel:  # TextEmbedding -> OnnxTextEmbedding (.model) -> InferenceSession (.model)
    def __init__(self, providers):
        self.model = FakeOnnx(providers)


def test_is_oom():
    assert gpu_embed.is_oom(RuntimeError("[ONNXRuntimeError] : 6 : Failed to allocate memory for requested buffer"))
    assert gpu_embed.is_oom(RuntimeError("CUDA failure 2: out of memory"))
    assert not gpu_embed.is_oom(RuntimeError("shape mismatch"))


def test_refuses_cpu_session_when_cuda_requested(monkeypatch):
    monkeypatch.setenv("FA_EMBED_DEVICE", "cuda")
    e = gpu_embed.CheckedGpuEmbedder()
    monkeypatch.setattr(gpu_embed.embed.FastEmbedder, "_load", lambda self: FakeModel(["CPUExecutionProvider"]))
    with pytest.raises(SystemExit, match="CPUExecutionProvider"):
        e._load()
    monkeypatch.setattr(gpu_embed.embed.FastEmbedder, "_load", lambda self: FakeModel(["CUDAExecutionProvider", "CPUExecutionProvider"]))
    e._load()
    assert e.providers[0] == "CUDAExecutionProvider"


def test_waits_and_retries_on_oom_then_raises_other_errors(monkeypatch):
    calls, slept = [], []

    def fake(self, texts):
        calls.append(len(texts))
        if len(calls) < 3:
            raise RuntimeError("CUDA error: out of memory")
        return np.ones((len(texts), 2), dtype=np.float32)

    monkeypatch.setattr(gpu_embed.embed.FastEmbedder, "embed_documents", fake)
    e = gpu_embed.CheckedGpuEmbedder(wait_s=5, sleep=slept.append)
    assert e.embed_documents(["a", "b"]).shape == (2, 2)
    assert slept == [5, 5] and e.oom_waits == 2
    monkeypatch.setattr(gpu_embed.embed.FastEmbedder, "embed_documents", lambda self, t: (_ for _ in ()).throw(ValueError("bad input")))
    with pytest.raises(ValueError):
        e.embed_documents(["a"])
