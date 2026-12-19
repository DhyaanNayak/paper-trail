"""Private analyst notes as a second tenant's chunks (``rag.access``).

A notes file is JSONL, one note per line: ``note_id``, ``tenant``, ``acl`` (permission groups inside the tenant;
empty = the whole tenant), ``company`` (corpus company key), ``fiscal_year``, ``title``, ``text`` and ``synthetic``.
The repository ships only a synthetic set (``fixtures/tenants/acme-research-notes.jsonl``, every row
``"synthetic": true``); no real research is stored here.

Each note becomes one chunk named like a filing (``<COMPANY>_<year>_NOTE-<id>``) so the company and year filters of
``rag.query`` apply to it unchanged; the form-type filter never matches it (no 10-K/10-Q suffix).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from filings_analyst.rag.access import PUBLIC_TENANT
from filings_analyst.rag.corpus import Chunk

SYNTHETIC_NOTES = Path("fixtures/tenants/acme-research-notes.jsonl")
REQUIRED = ("note_id", "tenant", "acl", "company", "fiscal_year", "title", "text")
_ID = re.compile(r"^[A-Za-z0-9-]+$")


def note_doc_name(company: str, fiscal_year: int, note_id: str) -> str:
    return f"{company.upper()}_{fiscal_year}_NOTE-{note_id}"


def load_notes(path: Path) -> list[Chunk]:
    """Chunks of every note in ``path``; a malformed row is an error (never silently public)."""
    out: list[Chunk] = []
    seen: set[str] = set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = [k for k in REQUIRED if k not in row]
        if missing:
            raise ValueError(f"{path}:{n}: missing {missing}")
        tenant, acl = row["tenant"], row["acl"]
        if not isinstance(tenant, str) or not tenant or tenant == PUBLIC_TENANT:
            raise ValueError(f"{path}:{n}: a note needs a private tenant, got {tenant!r}")
        if not isinstance(acl, list) or not all(isinstance(g, str) and g for g in acl):
            raise ValueError(f"{path}:{n}: acl must be a list of group names")
        if not _ID.match(str(row["note_id"])):
            raise ValueError(f"{path}:{n}: note_id must be letters, digits and dashes")
        name = note_doc_name(row["company"], int(row["fiscal_year"]), row["note_id"])
        if name in seen:
            raise ValueError(f"{path}:{n}: duplicate note {name}")
        seen.add(name)
        context = f"{'SYNTHETIC ' if row.get('synthetic') else ''}analyst note | {row['company']} | FY{row['fiscal_year']} | {row['title']}"
        out.append(Chunk(name, 0, 0, row["text"], section="analyst note", kind="note", context=context,
                         tenant=tenant, acl=tuple(acl)))
    return out
