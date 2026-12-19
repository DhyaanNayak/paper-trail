"""The stage 2 company list (chosen 2026-12-11; the reasons are in docs/stage2-companies.md).

``key`` is the corpus company key (doc_name prefix, as ``rag.query.company_key`` returns it); keys of companies
already in FinanceBench reuse its key so both corpora name a company the same way. CIKs were checked against
SEC ``company_tickers.json`` and each company's companyfacts ``entityName``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Company:
    key: str
    ticker: str
    cik: int
    name: str
    sector: str  # GICS sector
    financebench: bool  # also in the FinanceBench corpus


_ROWS = (
    # in FinanceBench (15)
    ("3M", "MMM", 66740, "3M Company", "Industrials", True),
    ("AMAZON", "AMZN", 1018724, "Amazon.com, Inc.", "Consumer Discretionary", True),
    ("AMD", "AMD", 2488, "Advanced Micro Devices, Inc.", "Information Technology", True),
    ("AMERICANEXPRESS", "AXP", 4962, "American Express Company", "Financials", True),
    ("BOEING", "BA", 12927, "The Boeing Company", "Industrials", True),
    ("COCACOLA", "KO", 21344, "The Coca-Cola Company", "Consumer Staples", True),
    ("COSTCO", "COST", 909832, "Costco Wholesale Corporation", "Consumer Staples", True),
    ("CVSHEALTH", "CVS", 64803, "CVS Health Corporation", "Health Care", True),
    ("JOHNSON_JOHNSON", "JNJ", 200406, "Johnson & Johnson", "Health Care", True),
    ("JPMORGAN", "JPM", 19617, "JPMorgan Chase & Co.", "Financials", True),
    ("LOCKHEEDMARTIN", "LMT", 936468, "Lockheed Martin Corporation", "Industrials", True),
    ("MICROSOFT", "MSFT", 789019, "Microsoft Corporation", "Information Technology", True),
    ("NIKE", "NKE", 320187, "NIKE, Inc.", "Consumer Discretionary", True),
    ("PEPSICO", "PEP", 77476, "PepsiCo, Inc.", "Consumer Staples", True),
    ("VERIZON", "VZ", 732712, "Verizon Communications Inc.", "Communication Services", True),
    # not in FinanceBench (25)
    ("APPLE", "AAPL", 320193, "Apple Inc.", "Information Technology", False),
    ("ALPHABET", "GOOGL", 1652044, "Alphabet Inc.", "Communication Services", False),
    ("NVIDIA", "NVDA", 1045810, "NVIDIA Corporation", "Information Technology", False),
    ("CONOCOPHILLIPS", "COP", 1163165, "ConocoPhillips", "Energy", False),
    ("CHEVRON", "CVX", 93410, "Chevron Corporation", "Energy", False),
    ("NEXTERAENERGY", "NEE", 753308, "NextEra Energy, Inc.", "Utilities", False),
    ("DUKEENERGY", "DUK", 1326160, "Duke Energy Corporation", "Utilities", False),
    ("UNITEDHEALTH", "UNH", 731766, "UnitedHealth Group Incorporated", "Health Care", False),
    ("MERCK", "MRK", 310158, "Merck & Co., Inc.", "Health Care", False),
    ("ABBOTT", "ABT", 1800, "Abbott Laboratories", "Health Care", False),
    ("PROCTERGAMBLE", "PG", 80424, "The Procter & Gamble Company", "Consumer Staples", False),
    ("HOMEDEPOT", "HD", 354950, "The Home Depot, Inc.", "Consumer Discretionary", False),
    ("TARGET", "TGT", 27419, "Target Corporation", "Consumer Staples", False),
    ("MCDONALDS", "MCD", 63908, "McDonald's Corporation", "Consumer Discretionary", False),
    ("STARBUCKS", "SBUX", 829224, "Starbucks Corporation", "Consumer Discretionary", False),
    ("CATERPILLAR", "CAT", 18230, "Caterpillar Inc.", "Industrials", False),
    ("DEERE", "DE", 315189, "Deere & Company", "Industrials", False),
    ("UNIONPACIFIC", "UNP", 100885, "Union Pacific Corporation", "Industrials", False),
    ("UPS", "UPS", 1090727, "United Parcel Service, Inc.", "Industrials", False),
    ("VISA", "V", 1403161, "Visa Inc.", "Financials", False),
    ("BANKOFAMERICA", "BAC", 70858, "Bank of America Corporation", "Financials", False),
    ("COMCAST", "CMCSA", 1166691, "Comcast Corporation", "Communication Services", False),
    ("DISNEY", "DIS", 1744489, "The Walt Disney Company", "Communication Services", False),
    ("DOW", "DOW", 1751788, "Dow Inc.", "Materials", False),
    ("PROLOGIS", "PLD", 1045609, "Prologis, Inc.", "Real Estate", False),
)

COMPANIES: tuple[Company, ...] = tuple(Company(*r) for r in _ROWS)
BY_KEY: dict[str, Company] = {c.key: c for c in COMPANIES}
BY_CIK: dict[int, Company] = {c.cik: c for c in COMPANIES}
YEARS = 5  # most recent fiscal years per company
FORM = "10-K"
