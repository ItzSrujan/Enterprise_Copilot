import torch
from langchain_core.documents import Document

from backend.app.rag.reranking import cross_encoder
from backend.app.rag.reranking.cross_encoder import (
    CrossEncoderReranker,
    resolve_reranker_device,
)


def test_resolve_reranker_device_cpu_cuda_auto(monkeypatch):
    assert resolve_reranker_device("cpu") == "cpu"
    assert resolve_reranker_device("unknown_dev") == "cpu"

    # CUDA unavailable -> cpu fallback
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_reranker_device("cuda") == "cpu"
    assert resolve_reranker_device("auto") == "cpu"

    # CUDA available with sufficient VRAM (3500 MB free >= 1800 MB) -> cuda
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (3500 * 1024 * 1024, 4096 * 1024 * 1024))
    assert resolve_reranker_device("auto", min_vram_mb=1800) == "cuda"
    assert resolve_reranker_device("cuda", min_vram_mb=1800) == "cuda"

    # CUDA available with insufficient VRAM (1024 MB free < 1800 MB) -> cpu fallback
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1024 * 1024 * 1024, 4096 * 1024 * 1024))
    assert resolve_reranker_device("auto", min_vram_mb=1800) == "cpu"
    assert resolve_reranker_device("cuda", min_vram_mb=1800) == "cpu"


def test_cross_encoder_fp16_inference_mode_and_oom_fallback(monkeypatch):
    loaded_calls = []

    class FakeModel:
        def __init__(self, device, fail_batch_gt_1=False, always_oom=False):
            self.device = device
            self.fail_batch_gt_1 = fail_batch_gt_1
            self.always_oom = always_oom
            self.calls = []

        def predict(self, pairs, batch_size=16, show_progress_bar=False):
            assert torch.is_inference_mode_enabled()
            self.calls.append(batch_size)
            if self.device == "cuda" and (self.always_oom or (self.fail_batch_gt_1 and batch_size > 1)):
                raise RuntimeError("CUDA out of memory")
            return [0.9 - idx * 0.1 for idx, _ in enumerate(pairs)]

    cuda_model = FakeModel("cuda", fail_batch_gt_1=True)
    cpu_model = FakeModel("cpu")

    def fake_loader(model_name, device, max_length, use_fp16=False):
        loaded_calls.append((model_name, device, max_length, use_fp16))
        return cuda_model if device == "cuda" else cpu_model

    monkeypatch.setattr(cross_encoder, "_load_cross_encoder", fake_loader)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (3500 * 1024 * 1024, 4096 * 1024 * 1024))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    docs = [
        Document(page_content="First chunk", metadata={"chunk_id": 1}),
        Document(page_content="Second chunk", metadata={"chunk_id": 2}),
    ]

    reranker = CrossEncoderReranker("BAAI/bge-reranker-v2-m3", device="auto", batch_size=4, max_length=512, use_fp16=True)
    assert reranker.device == "cuda"
    assert reranker.use_fp16 is True
    assert loaded_calls[-1] == ("BAAI/bge-reranker-v2-m3", "cuda", 512, True)

    # First attempt at batch_size=4 OOMs -> retries at batch_size=1 on CUDA and succeeds
    out = reranker.rerank("test query", docs, top_n=2)
    assert [d.metadata["chunk_id"] for d in out] == [1, 2]
    assert cuda_model.calls == [4, 1]

    # Persistent OOM even at batch_size=1 -> falls back to CPU model
    cuda_model.always_oom = True
    out2 = reranker.rerank("test query", docs, top_n=2, batch_size=2)
    assert [d.metadata["chunk_id"] for d in out2] == [1, 2]
    assert cpu_model.calls == [2]
