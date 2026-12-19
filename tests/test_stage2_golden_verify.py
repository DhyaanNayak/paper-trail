import re
from decimal import Decimal

from filings_analyst.rag.parse import Element
from filings_analyst.stage2 import golden_verify as gv

TABLE = "\n".join([
    "|  | 2024 | 2023 |", "|---|---|---|",
    "| Total net sales | $391,035 | $383,285 |",
    "| Purchases of property and equipment | (9,447) | (10,959) |",
    "| Diluted | $6.08 | $6.13 |",
])
ELS = [Element(3, "text", None, "(In millions, except per-share amounts)"), Element(3, "table", None, TABLE),
       Element(4, "text", None, "Net sales were $391.0 billion in 2024.")]


def test_norm_number():
    assert gv.norm_number("$(1,234)") == "1234"
    assert gv.norm_number("12.5%") == "12.5"
    assert gv.norm_number("Total") is None
    assert gv.norm_number("—") is None


def test_find_value_matches_row_label_scale_and_unit():
    [m] = gv.find_value(ELS, Decimal("391035000000"), re.compile("net sales", re.I))
    assert (m.unit, m.element, m.scale, m.scale_stated, m.col) == (3, 1, "millions", True, 0)
    assert m.row == "Total net sales | $391,035 | $383,285"
    assert m.header == "2024 | 2023"
    # sign dropped: capex tagged positive, shown in parentheses
    assert gv.find_value(ELS, Decimal("9447000000"), re.compile("property", re.I))
    # wrong label -> no match
    assert not gv.find_value(ELS, Decimal("391035000000"), re.compile("assets", re.I))
    [eps] = gv.find_value(ELS, Decimal("6.08"), re.compile("diluted", re.I), per_share=True)
    assert eps.scale == "units"


def test_absent_checks_every_scale():
    nums = gv.doc_numbers(ELS)
    assert not gv.absent(Decimal("391035000000"), [nums])  # in the table, millions
    assert not gv.absent(Decimal("391000000000"), [nums])  # "$391.0 billion" in text
    assert gv.absent(Decimal("229234000000"), [nums])
