from filings_analyst.stage2 import xbrl_coverage
from filings_analyst.stage2.companies import BY_CIK, BY_KEY, COMPANIES
from filings_analyst.xbrl.concepts import tags_for


def test_company_list_is_forty_unique_with_both_groups():
    assert len(COMPANIES) == 40 == len(BY_KEY) == len(BY_CIK)
    assert sum(c.financebench for c in COMPANIES) == 15
    assert len({c.sector for c in COMPANIES}) == 11


def test_stage2_map_additions_are_fallbacks_after_the_original_tags():
    assert tags_for("accounts_payable")[0] == "us-gaap:AccountsPayableCurrent"
    assert tags_for("accounts_payable")[-1] == "us-gaap:AccountsPayableTradeCurrent"
    assert tags_for("long_term_debt")[:2] == ("us-gaap:LongTermDebtNoncurrent", "us-gaap:LongTermDebt")
    assert tags_for("inventory")[0] == "us-gaap:InventoryNet"
    assert tags_for("dividends")[-1] == "us-gaap:PaymentsOfOrdinaryDividends"
    assert tags_for("interest_expense")[-1] == "us-gaap:InterestAndDebtExpense"


def test_coverage_report_excludes_not_applicable_concepts_for_banks():
    report = {
        "hits": {("JPMORGAN", "revenue"): [2024, 2025], ("APPLE", "revenue"): [2025]},
        "misses": {("JPMORGAN", "cogs"): [2024, 2025], ("APPLE", "cogs"): [2025]},
        "concepts": ["revenue", "cogs"],
        "sectors": {"JPMORGAN": "Financials", "APPLE": "Information Technology"},
    }
    text = xbrl_coverage.format_report(report)
    assert "JPMORGAN           2/2 (100%); never: -" in text
    assert "APPLE              1/2 (50%); never: cogs" in text
    assert "cogs 0/1" in text


def test_match_company_by_squashed_key_and_state_tagged_title():
    from filings_analyst.xbrl.facts import match_company

    rows = [(70858, "BANKOFAMERICA", "BANK OF AMERICA CORP /DE/", "BAC"), (200406, "JOHNSON_JOHNSON", "JOHNSON & JOHNSON", "JNJ"),
            (19617, "JPMORGAN", "JPMORGAN CHASE & CO", "JPM")]
    assert match_company(rows, "Bank of America") == [70858]
    assert match_company(rows, "Bank of America Corporation") == [70858]
    assert match_company(rows, "Johnson & Johnson") == [200406]
    assert match_company(rows, "JPM") == [19617]
    assert match_company(rows, "America") == []
    assert match_company([(909832, "COSTCO", "COSTCO WHOLESALE CORP /NEW", "COST")], "Costco Wholesale Corporation") == [909832]
