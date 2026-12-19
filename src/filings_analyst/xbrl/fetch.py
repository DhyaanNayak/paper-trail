"""Fetch EDGAR companyfacts JSON for the corpus companies into ``data/xbrl`` (gitignored).

Files are content-hashed in ``manifest.json``; a re-run skips cached files unless ``refresh``. A company
EDGAR has no XBRL for (HTTP 404) is recorded, not guessed around.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path

from filings_analyst.edgar import EdgarClient
from filings_analyst.rag.edgar_names import Entry, match_corpus
from filings_analyst.rag.query import company_key

COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
DEFAULT_DIR = Path("data/xbrl")
# Delisted corpus companies EDGAR's current ticker/name list no longer carries (CIK checked against companyfacts entityName).
CIK_OVERRIDES = {"ACTIVISIONBLIZZARD": Entry(718877, "ATVI", "ACTIVISION BLIZZARD, INC.")}


def cache_path(out_dir: Path, cik: int) -> Path:
    return out_dir / f"CIK{cik:010d}.json"


def read_manifest(out_dir: Path) -> dict:
    p = out_dir / "manifest.json"
    if not p.exists():
        return {"companies": {}, "files": {}, "no_xbrl": [], "unmatched": []}
    return json.loads(p.read_text(encoding="utf-8"))


def _write_manifest(out_dir: Path, manifest: dict) -> None:
    p = out_dir / "manifest.json"
    tmp = p.with_name(p.name + ".part")
    tmp.write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(p)


def corpus_names(doc_names: Iterable[str], company_by_doc: Mapping[str, str]) -> dict[str, set[str]]:
    """Company key -> names to match on (the key and FinanceBench's ``company`` field), for the given docs."""
    names: dict[str, set[str]] = {}
    for doc in doc_names:
        key = company_key(doc)
        names.setdefault(key, {key}).add(company_by_doc[doc])
    return names


def resolve_ciks(names: Mapping[str, Iterable[str]], entries: list[Entry]) -> tuple[dict[str, Entry], list[str]]:
    """(company key -> its EDGAR entry, unmatched keys). Matched by name, else by the key being exactly one CIK's ticker.
    A title shared by several CIKs counts as unmatched; ``CIK_OVERRIDES`` covers delisted companies."""
    titles, _ = match_corpus(names, entries)
    by_title: dict[str, dict[int, Entry]] = {}
    for e in entries:
        by_title.setdefault(e.title, {}).setdefault(e.cik, e)
    matched = {k: next(iter(by_title[ts[0]].values())) for k, ts in titles.items() if len(by_title[ts[0]]) == 1}
    for key in set(names) - set(matched):
        if key in CIK_OVERRIDES:
            matched[key] = CIK_OVERRIDES[key]
            continue
        by_ticker = {e.cik: e for e in entries if e.ticker == key}
        if len(by_ticker) == 1:
            matched[key] = next(iter(by_ticker.values()))
    return matched, sorted(set(names) - set(matched))


def fetch_all(
    client: EdgarClient, matched: Mapping[str, Entry], unmatched: list[str], out_dir: Path = DEFAULT_DIR, refresh: bool = False,
) -> dict:
    """Download companyfacts per matched company (skipping cached files unless ``refresh``); returns the manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(out_dir)
    manifest["unmatched"] = unmatched
    no_xbrl: set[str] = set()
    for key, e in sorted(matched.items()):
        manifest["companies"][key] = {"cik": e.cik, "title": e.title, "ticker": e.ticker}
        path = cache_path(out_dir, e.cik)
        if path.exists() and not refresh:
            body = path.read_bytes()
        else:
            try:
                body = client.get(COMPANYFACTS_URL.format(cik=e.cik))
            except RuntimeError as err:
                if not str(err).startswith("EDGAR 404"):
                    raise
                no_xbrl.add(key)
                continue
            tmp = path.with_name(path.name + ".part")
            tmp.write_bytes(body)
            tmp.replace(path)
        manifest["files"][str(e.cik)] = {"sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)}
    manifest["no_xbrl"] = sorted(no_xbrl)
    _write_manifest(out_dir, manifest)
    return manifest
