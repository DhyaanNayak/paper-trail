"""Who may read a chunk: tenant and document permissions, plus the amendment (supersession) rule.

Every chunk carries ``tenant`` (the owner; ``public`` for EDGAR filings), ``acl`` (permission groups inside that
tenant; empty means every member of the tenant) and ``superseded_by`` (accession of a 10-K/A that replaces the
filing; empty when current). A ``Scope`` says who is asking. The mask from ``visible`` is AND-ed into the candidate
mask inside ``retrieve._rank`` / ``retrieve.search``, i.e. before any top-k is taken, never applied to results.

Rules (``can_read``):
- public chunks are readable by every scope; a private chunk only by a scope of the same tenant, and when the chunk
  has an ``acl``, only by a scope holding one of its groups;
- a superseded chunk is hidden unless the scope asks for it (``include_superseded`` True, or the doc name listed).

The default scope (``DEFAULT_SCOPE``: tenant ``public``, no groups) sees exactly what retrieval saw before
tenancy existed: every public, current chunk.
"""

from __future__ import annotations

import threading
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

import numpy as np

PUBLIC_TENANT = "public"


@dataclass(frozen=True)
class Scope:
    tenant: str = PUBLIC_TENANT
    groups: frozenset[str] = field(default_factory=frozenset)
    include_superseded: bool | frozenset[str] = False  # True: all; a set: those doc names only

    def __post_init__(self) -> None:
        object.__setattr__(self, "groups", frozenset(self.groups))
        if not isinstance(self.include_superseded, bool):
            object.__setattr__(self, "include_superseded", frozenset(self.include_superseded))
        if not self.tenant:
            raise ValueError("tenant must be a non-empty string")


DEFAULT_SCOPE = Scope()


def make_scope(
    tenant: str = PUBLIC_TENANT, groups: Collection[str] | str = (), include_superseded: bool | Collection[str] = False,
) -> Scope:
    """A scope from CLI-style values (``groups`` may be a comma-separated string)."""
    if isinstance(groups, str):
        groups = [g.strip() for g in groups.split(",") if g.strip()]
    inc = include_superseded if isinstance(include_superseded, bool) else frozenset(include_superseded)
    return Scope(tenant, frozenset(groups), inc)


def can_read(chunk, scope: Scope = DEFAULT_SCOPE) -> bool:
    tenant = getattr(chunk, "tenant", PUBLIC_TENANT)
    if tenant != PUBLIC_TENANT:
        if tenant != scope.tenant:
            return False
        acl = getattr(chunk, "acl", ())
        if acl and not scope.groups.intersection(acl):
            return False
    if getattr(chunk, "superseded_by", ""):
        inc = scope.include_superseded
        if inc is not True and (inc is False or chunk.doc_name not in inc):
            return False
    return True


# Visibility masks are cached per (chunk sequence object, scope); the sequence is held so its id cannot be reused.
_CACHE_MAX = 16
_cache: dict[tuple[int, Scope], tuple[Sequence, np.ndarray]] = {}
_lock = threading.Lock()


def visible(chunks: Sequence, scope: Scope = DEFAULT_SCOPE) -> np.ndarray:
    """Boolean mask (read-only) over ``chunks``: True where ``scope`` may read the chunk."""
    key = (id(chunks), scope)
    with _lock:
        hit = _cache.get(key)
        if hit is not None and hit[0] is chunks and len(hit[1]) == len(chunks):
            return hit[1]
    m = np.fromiter((can_read(c, scope) for c in chunks), dtype=bool, count=len(chunks))
    m.setflags(write=False)
    if isinstance(chunks, tuple):  # only immutable sequences are cached (a list could change under the same id)
        with _lock:
            if len(_cache) >= _CACHE_MAX:
                _cache.pop(next(iter(_cache)))
            _cache[key] = (chunks, m)
    return m


def restrict(mask: np.ndarray, chunks: Sequence, scope: Scope = DEFAULT_SCOPE) -> np.ndarray:
    """``mask`` AND the scope's visibility (a new array)."""
    v = visible(chunks, scope)
    if mask.shape != v.shape:
        raise ValueError(f"mask has shape {mask.shape}, chunks {v.shape}")
    return np.logical_and(mask, v)
