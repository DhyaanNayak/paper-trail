"""List prices per model and the cost arithmetic. The only place prices live.

USD per million tokens at standard rates. Every run goes through
the Batches API at half price, unless FA_NO_BATCH=1 (direct Messages calls, full price). Cache writes bill at 1.25x the
input price; cache reads and the long-prompt tier are per model.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class LongPromptTier:
    """Rates for a request whose prompt (input + cache tokens) exceeds ``above_tokens``."""

    above_tokens: int
    input_usd_per_mtok: float
    output_usd_per_mtok: float


@dataclass(frozen=True)
class ModelPrice:
    input_usd_per_mtok: float
    output_usd_per_mtok: float
    cache_read_usd_per_mtok: float
    long_prompt: LongPromptTier | None = None


PRICES: dict[str, ModelPrice] = {
    "claude-haiku-5-5": ModelPrice(0.10, 0.50, 0.01, LongPromptTier(100_000, 0.50, 2.50)),
    "claude-sonnet-5-5": ModelPrice(2.00, 10.00, 0.10),
}
BATCH_DISCOUNT = 0.5
CACHE_WRITE_MULTIPLIER = 1.25


def discount() -> float:
    """Price multiplier for paid calls: the batch discount, or 1.0 when FA_NO_BATCH=1 sends direct Messages calls."""
    return 1.0 if os.environ.get("FA_NO_BATCH") == "1" else BATCH_DISCOUNT


class UnknownModelError(ValueError):
    pass


def price(model: str) -> ModelPrice:
    try:
        return PRICES[model]
    except KeyError:
        raise UnknownModelError(f"no price for model {model!r}; known: {', '.join(sorted(PRICES))} (add it to pricing.PRICES)") from None


def require_priced(model: str) -> None:
    """CLI boundary: refuse a model with no price before any client is built or batch created."""
    try:
        price(model)
    except UnknownModelError as e:
        raise SystemExit(str(e)) from None


def batch_cost_usd(model: str, input_tokens: int, output_tokens: int, cache_write_tokens: int = 0, cache_read_tokens: int = 0) -> float:
    """Batch-discounted USD for ONE request's measured usage (``input_tokens`` excludes cache reads and writes).

    The long-prompt tier is chosen by this request's prompt size (input + cache tokens), so call it per request.
    """
    p = price(model)
    in_rate, out_rate = p.input_usd_per_mtok, p.output_usd_per_mtok
    tier = p.long_prompt
    if tier is not None and input_tokens + cache_write_tokens + cache_read_tokens > tier.above_tokens:
        in_rate, out_rate = tier.input_usd_per_mtok, tier.output_usd_per_mtok
    usd = input_tokens * in_rate + cache_write_tokens * CACHE_WRITE_MULTIPLIER * in_rate + cache_read_tokens * p.cache_read_usd_per_mtok
    return (usd + output_tokens * out_rate) / 1e6 * discount()


def estimate_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Pre-run ESTIMATE at the base tier. Inputs are totals over many requests, so a prompt-size tier cannot apply;
    our prompts are about 4K tokens, far under Haiku's 100K long-prompt threshold."""
    p = price(model)
    return (input_tokens * p.input_usd_per_mtok + output_tokens * p.output_usd_per_mtok) / 1e6 * discount()
