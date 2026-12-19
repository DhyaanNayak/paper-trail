"""Page-image indexing and query scoring with a ColQwen-family late-interaction model. GPU only.

Runs in the separate ``.venv-visual`` (CUDA torch + colpali-engine), not the main venv:

    PYTHONPATH=src .venv-visual/Scripts/python.exe -m filings_analyst.visual.colqwen --plan data/visual-cache/plan.json

Reads the plan written by ``experiment plan`` (docs -> pages to index; questions -> candidate pages), then
1. index: render each page (pypdfium2), cache the PNG by content hash, encode in small batches, cache the multi-vector
   embedding (fp16 .npy) by image hash + model; pages stream one batch at a time (the laptop has little free RAM);
2. query: encode each question and MaxSim-score its candidate pages; writes ``scores-<model>.jsonl``;
3. stats: pages/s, query latency, peak VRAM, bytes per page -> ``stats-<model>.json``.

GPU discipline (another process shares the 8 GB card): wait for free VRAM before loading, retry a batch after CUDA
OOM every 60 s for up to an hour, never fall back to CPU, unload the model at the end.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from filings_analyst.visual.fusion import maxsim

DEFAULT_MODEL = "vidore/colqwen2-v1.0"
RENDER_SCALE = 1.5  # 108 dpi; the processor then resizes to its own visual-token budget
WAIT_S = 60
WAIT_TRIES = 60  # an hour
CACHE = Path("data/visual-cache")


def slug(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", model).strip("-").lower()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def gpu_free_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.split()[0])


def gpu_used_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.split()[0])


def wait_for_vram(need_mib: int) -> None:
    for attempt in range(WAIT_TRIES + 1):
        free = gpu_free_mib()
        if free >= need_mib:
            return
        if attempt == WAIT_TRIES:
            raise SystemExit(f"GPU has {free} MiB free after an hour of waiting; need {need_mib} MiB")
        print(f"VRAM free {free} MiB < {need_mib} MiB; waiting {WAIT_S}s ({attempt + 1}/{WAIT_TRIES})", flush=True)
        time.sleep(WAIT_S)


def is_oom(e: BaseException) -> bool:
    return "out of memory" in str(e).lower()


def render_page(pdf, page: int, scale: float = RENDER_SCALE) -> bytes:
    """PNG bytes of one page."""
    img = pdf[page].render(scale=scale).to_pil().convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


class Model:
    def __init__(self, name: str, need_mib: int, quant: str = "bf16", headroom_mib: int = 700) -> None:
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("CUDA is not available in this venv; refusing to run the visual model on CPU")
        wait_for_vram(need_mib)
        from colpali_engine.models import ColQwen2, ColQwen2_5, ColQwen2_5_Processor, ColQwen2Processor

        cls, proc = (ColQwen2_5, ColQwen2_5_Processor) if "qwen2.5" in name else (ColQwen2, ColQwen2Processor)
        for attempt in range(WAIT_TRIES + 1):
            try:
                torch.cuda.reset_peak_memory_stats()
                extra = {}
                if quant == "4bit":
                    from transformers import BitsAndBytesConfig

                    extra["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
                self.model = cls.from_pretrained(
                    name, torch_dtype=torch.bfloat16, device_map="cuda:0", use_kernels=False, **extra).eval()
                break
            except torch.OutOfMemoryError:
                if attempt == WAIT_TRIES:
                    raise
                self.unload()
                print(f"OOM while loading; retry in {WAIT_S}s", flush=True)
                time.sleep(WAIT_S)
        self.processor = proc.from_pretrained(name)
        self.torch = torch
        self.name = name
        self.tag = slug(name) + ("-4bit" if quant == "4bit" else "")
        self.headroom_mib = headroom_mib
        self.spill_waits = 0
        self.slow_batches = 0
        self.batch_times: list[float] = []

    def _guard(self) -> None:
        """Windows WDDM lets CUDA spill into system RAM instead of raising OOM (it then crawls); so before each forward
        wait until the card has ``headroom_mib`` free, counting this process's cached-but-unused blocks as free."""
        torch = self.torch
        for attempt in range(WAIT_TRIES + 1):
            spare = (torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) // 2**20
            free = gpu_free_mib() + spare
            if free >= self.headroom_mib:
                return
            if attempt == WAIT_TRIES:
                raise SystemExit(f"GPU headroom {free} MiB < {self.headroom_mib} MiB for an hour; stopping")
            self.spill_waits += 1
            print(f"GPU headroom {free} MiB < {self.headroom_mib} MiB (shared card); waiting {WAIT_S}s", flush=True)
            time.sleep(WAIT_S)

    def _run(self, batch) -> list[np.ndarray]:
        torch = self.torch
        for attempt in range(WAIT_TRIES + 1):
            self._guard()
            try:
                t0 = time.monotonic()
                with torch.inference_mode():
                    out = self.model(**batch.to(self.model.device))
                mask = batch["attention_mask"].bool()
                res = [o[m].to(torch.float16).cpu().numpy() for o, m in zip(out, mask, strict=True)]
                dt = time.monotonic() - t0
                self.batch_times.append(dt)
                if len(self.batch_times) > 5 and dt > 10 * float(np.median(self.batch_times)):
                    self.slow_batches += 1  # WDDM sysmem spill shows up as a 10x+ slower batch, not as an OOM
                    print(f"slow batch {dt:.1f}s (median {np.median(self.batch_times):.2f}s): likely VRAM spill", flush=True)
                return res
            except torch.OutOfMemoryError:
                if attempt == WAIT_TRIES:
                    raise
                torch.cuda.empty_cache()
                print(f"CUDA OOM in a batch; retry in {WAIT_S}s ({attempt + 1}/{WAIT_TRIES})", flush=True)
                time.sleep(WAIT_S)
        raise AssertionError("unreachable")

    def encode_images(self, images) -> list[np.ndarray]:
        return self._run(self.processor.process_images(images))

    def encode_queries(self, queries: list[str]) -> list[np.ndarray]:
        return self._run(self.processor.process_queries(queries))

    def unload(self) -> None:
        for attr in ("model",):
            if hasattr(self, attr):
                delattr(self, attr)
        gc.collect()
        import torch

        torch.cuda.empty_cache()


def index_pages(m: Model, plan: dict, cache: Path, batch: int, limit: int | None) -> dict:
    import pypdfium2 as pdfium
    from PIL import Image

    img_dir, emb_dir = cache / "images", cache / "emb" / m.tag
    img_dir.mkdir(parents=True, exist_ok=True)
    emb_dir.mkdir(parents=True, exist_ok=True)
    page_hash: dict[str, str] = {}
    done = encoded = 0
    t_render = t_encode = 0.0
    n_tokens: list[int] = []
    pending: list[tuple[Path, str]] = []  # (image path, image hash)

    def flush() -> None:
        nonlocal encoded, t_encode
        if not pending:
            return
        images = [Image.open(path).convert("RGB") for path, _ in pending]
        t0 = time.monotonic()
        embs = m.encode_images(images)
        t_encode += time.monotonic() - t0
        for (_, h), e in zip(pending, embs, strict=True):
            np.save(emb_dir / f"{h}.npy", e)
            n_tokens.append(e.shape[0])
        encoded += len(pending)
        pending.clear()

    total = sum(len(d["pages"]) for d in plan["docs"].values())
    for doc, d in sorted(plan["docs"].items()):
        pdf_sha = sha256_file(Path(d["pdf"]))
        pdf = None
        for page in d["pages"]:
            key = f"{doc}:{page}"
            img_key = hashlib.sha256(f"{pdf_sha}:{page}:{RENDER_SCALE}".encode()).hexdigest()[:32]
            img_path = img_dir / f"{img_key}.png"
            if not img_path.exists():
                if pdf is None:
                    pdf = pdfium.PdfDocument(d["pdf"])
                t0 = time.monotonic()
                png = render_page(pdf, page)
                t_render += time.monotonic() - t0
                tmp = img_path.with_suffix(".tmp")
                tmp.write_bytes(png)
                tmp.replace(img_path)
            h = hashlib.sha256(img_path.read_bytes()).hexdigest()[:32]
            page_hash[key] = h
            if not (emb_dir / f"{h}.npy").exists():
                pending.append((img_path, h))
                if len(pending) >= batch:
                    flush()
            done += 1
            if done % 200 == 0:
                print(f"index {done}/{total} pages, encoded {encoded}, encode {t_encode:.0f}s render {t_render:.0f}s",
                      flush=True)
            if limit and encoded >= limit:
                break
        if pdf is not None:
            pdf.close()
        if limit and encoded >= limit:
            break
    flush()
    sizes = [(emb_dir / f"{h}.npy").stat().st_size for h in page_hash.values() if (emb_dir / f"{h}.npy").exists()]
    return {
        "pages_indexed": len(page_hash), "pages_encoded_this_run": encoded, "encode_seconds": round(t_encode, 1),
        "render_seconds": round(t_render, 1),
        "encode_pages_per_s": round(encoded / t_encode, 3) if t_encode else None,
        "mean_tokens_per_page": round(float(np.mean(n_tokens)), 1) if n_tokens else None,
        "mean_bytes_per_page_fp16": round(float(np.mean(sizes)), 0) if sizes else None,
        "page_hash": page_hash,
    }


def score_queries(m: Model, plan: dict, cache: Path, page_hash: dict[str, str], out: Path) -> dict:
    emb_dir = cache / "emb" / m.tag
    lat_encode, lat_score = [], []
    with out.open("w", encoding="utf-8") as f:
        for q in plan["questions"]:
            t0 = time.monotonic()
            qv = m.encode_queries([q["question"]])[0].astype(np.float32)
            t1 = time.monotonic()
            scores = {}
            for p in q["candidates"]:
                scores[str(p)] = maxsim(qv, np.load(emb_dir / f"{page_hash[f'{q['doc']}:{p}']}.npy"))
            t2 = time.monotonic()
            lat_encode.append(t1 - t0)
            lat_score.append(t2 - t1)
            f.write(json.dumps({"id": q["id"], "scores": scores}) + "\n")
    return {
        "queries": len(lat_encode),
        "query_encode_ms_median": round(1000 * float(np.median(lat_encode)), 1),
        "query_encode_ms_p95": round(1000 * float(np.percentile(lat_encode, 95)), 1),
        "maxsim_ms_median_per_candidate_set": round(1000 * float(np.median(lat_score)), 1),
        "candidates_per_query_mean": round(float(np.mean([len(q["candidates"]) for q in plan["questions"]])), 1),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", type=Path, default=CACHE / "plan.json")
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--need-mib", type=int, default=6000, help="free VRAM to wait for before loading")
    ap.add_argument("--quant", choices=("bf16", "4bit"), default="bf16")
    ap.add_argument("--headroom-mib", type=int, default=700, help="free VRAM required before each forward pass")
    ap.add_argument("--limit", type=int, help="encode at most this many new pages (throughput probe)")
    ap.add_argument("--skip-queries", action="store_true")
    ap.add_argument("--suffix", default="", help="appended to the scores/stats file names (e.g. -full)")
    args = ap.parse_args(argv)
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    used_before = gpu_used_mib()
    t0 = time.monotonic()
    m = Model(args.model, args.need_mib, args.quant, args.headroom_mib)
    load_s = time.monotonic() - t0
    stats = {"model": args.model, "quant": args.quant, "batch": args.batch, "render_scale": RENDER_SCALE, "load_seconds": round(load_s, 1),
             "gpu_used_mib_before_load": used_before}
    try:
        stats["index"] = idx = index_pages(m, plan, args.cache, args.batch, args.limit)
        if not args.skip_queries and not args.limit:
            stats["query"] = score_queries(m, plan, args.cache, idx["page_hash"],
                                           args.cache / f"scores-{m.tag}{args.suffix}.jsonl")
        torch = m.torch
        stats["peak_vram_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
        stats["peak_vram_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
        stats["headroom_waits"] = m.spill_waits
        stats["slow_batches"] = m.slow_batches
    finally:
        m.unload()
    name = f"stats-{m.tag}{args.suffix}{'-probe' if args.limit else ''}.json"
    (args.cache / name).write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "index"}, indent=1))
    print(json.dumps({k: v for k, v in stats.get("index", {}).items() if k != "page_hash"}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
