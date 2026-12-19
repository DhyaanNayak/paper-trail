"""Standard concepts -> ordered us-gaap/dei tags (first tag with a fact for the period wins).

Also the keyword patterns used by ``fa-xbrl coverage`` to guess which concepts a question needs. The
guess is only a coverage measure; the answerer chooses its own tool calls.
"""

from __future__ import annotations

import re

_PRETAX = "IncomeLossFromContinuingOperationsBeforeIncomeTaxes"

CONCEPTS: dict[str, tuple[str, ...]] = {
    "revenue": (
        "us-gaap:Revenues", "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
        "us-gaap:RevenueFromContractWithCustomerIncludingAssessedTax", "us-gaap:SalesRevenueNet", "us-gaap:SalesRevenueGoodsNet",
    ),
    "cogs": ("us-gaap:CostOfGoodsAndServicesSold", "us-gaap:CostOfRevenue", "us-gaap:CostOfGoodsSold"),
    "gross_profit": ("us-gaap:GrossProfit",),
    "operating_expenses": ("us-gaap:OperatingExpenses", "us-gaap:CostsAndExpenses"),
    "sga": ("us-gaap:SellingGeneralAndAdministrativeExpense",),
    "rnd": ("us-gaap:ResearchAndDevelopmentExpense",),
    "operating_income": ("us-gaap:OperatingIncomeLoss",),
    "interest_expense": (
        "us-gaap:InterestExpense", "us-gaap:InterestExpenseNonoperating", "us-gaap:InterestExpenseDebt", "us-gaap:InterestAndDebtExpense",
    ),
    "income_before_tax": (
        f"us-gaap:{_PRETAX}ExtraordinaryItemsNoncontrollingInterest",
        f"us-gaap:{_PRETAX}MinorityInterestAndIncomeLossFromEquityMethodInvestments",
        f"us-gaap:{_PRETAX}",
    ),
    "income_tax": ("us-gaap:IncomeTaxExpenseBenefit",),
    "net_income": ("us-gaap:NetIncomeLoss", "us-gaap:ProfitLoss", "us-gaap:NetIncomeLossAvailableToCommonStockholdersBasic"),
    "eps_basic": ("us-gaap:EarningsPerShareBasic",),
    "eps_diluted": ("us-gaap:EarningsPerShareDiluted",),
    "total_assets": ("us-gaap:Assets",),
    "current_assets": ("us-gaap:AssetsCurrent",),
    "total_liabilities": ("us-gaap:Liabilities",),
    "current_liabilities": ("us-gaap:LiabilitiesCurrent",),
    "total_equity": ("us-gaap:StockholdersEquity", "us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
    "cash": ("us-gaap:CashAndCashEquivalentsAtCarryingValue", "us-gaap:CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"),
    "inventory": (
        "us-gaap:InventoryNet", "us-gaap:InventoryNetOfAllowancesCustomerAdvancesAndProgressBillings",
        "us-gaap:InventoryFinishedGoodsNetOfReserves",
    ),
    "accounts_receivable": (
        "us-gaap:AccountsReceivableNetCurrent", "us-gaap:AccountsNotesAndLoansReceivableNetCurrent", "us-gaap:ReceivablesNetCurrent",
    ),
    "accounts_payable": ("us-gaap:AccountsPayableCurrent", "us-gaap:AccountsPayableTradeCurrent"),
    "ppe_net": ("us-gaap:PropertyPlantAndEquipmentNet",),
    "goodwill": ("us-gaap:Goodwill",),
    "restructuring": ("us-gaap:RestructuringCharges", "us-gaap:RestructuringSettlementAndImpairmentProvisions"),
    "long_term_debt": ("us-gaap:LongTermDebtNoncurrent", "us-gaap:LongTermDebt", "us-gaap:LongTermDebtAndCapitalLeaseObligations"),
    "capex": (
        "us-gaap:PaymentsToAcquirePropertyPlantAndEquipment", "us-gaap:PaymentsToAcquireProductiveAssets",
        "us-gaap:PaymentsToAcquireOtherProductiveAssets",
    ),
    "depreciation_amortization": (
        "us-gaap:DepreciationDepletionAndAmortization", "us-gaap:DepreciationAndAmortization",
        "us-gaap:DepreciationAmortizationAndAccretionNet", "us-gaap:Depreciation",
    ),
    "operating_cash_flow": ("us-gaap:NetCashProvidedByUsedInOperatingActivities",),
    "dividends": ("us-gaap:PaymentsOfDividends", "us-gaap:PaymentsOfDividendsCommonStock", "us-gaap:PaymentsOfOrdinaryDividends"),
    "share_repurchases": ("us-gaap:PaymentsForRepurchaseOfCommonStock",),
    "shares_outstanding": ("dei:EntityCommonStockSharesOutstanding", "us-gaap:CommonStockSharesOutstanding"),
}


def tags_for(concept: str) -> tuple[str, ...] | None:
    """Ordered tags for a standard concept name, or the single tag when ``concept`` is already ``taxonomy:Tag``; else None."""
    if concept in CONCEPTS:
        return CONCEPTS[concept]
    return (concept,) if re.fullmatch(r"[a-z][a-z0-9-]*:[A-Za-z0-9_]+", concept) else None


# (regex on lower-cased question text, concepts it implies). Matches accumulate.
QUESTION_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (r"\b(revenue|revenues|net sales|total sales|sales)\b", ("revenue",)),
    (r"\bcost of (goods sold|sales|revenue|products sold)|\bcogs\b", ("cogs",)),
    (r"\bgross profit\b", ("gross_profit",)),
    (r"\bgross (profit )?margin\b", ("gross_profit", "revenue")),
    (r"\boperating (expenses|costs)\b", ("operating_expenses",)),
    (r"\b(sg&a|selling, general)", ("sga",)),
    (r"\b(r&d|research and development)", ("rnd",)),
    (r"\boperating (income|profit)\b|\bebit\b", ("operating_income",)),
    (r"\boperating (profit )?margin\b", ("operating_income", "revenue")),
    (r"\bebitda\b", ("operating_income", "depreciation_amortization")),
    (r"\binterest expense\b|\binterest coverage\b", ("interest_expense",)),
    (r"\binterest coverage\b", ("operating_income",)),
    (r"\b(pre-?tax|before (income )?tax)", ("income_before_tax",)),
    (r"\b(income tax|effective tax rate|tax rate)", ("income_tax", "income_before_tax")),
    (r"\bnet (income|earnings|profit|loss)\b|\bprofit\b|\bearnings\b", ("net_income",)),
    (r"\bnet (profit |income )?margin\b", ("net_income", "revenue")),
    (r"\b(basic eps|basic earnings per share)", ("eps_basic",)),
    (r"\b(diluted eps|diluted earnings per share|earnings per share|eps)\b", ("eps_diluted",)),
    (r"\btotal assets\b|\basset turnover\b|\breturn on assets\b|\broa\b", ("total_assets",)),
    (r"\basset turnover\b", ("revenue",)),
    (r"\b(return on assets|roa)\b", ("net_income",)),
    (r"\bcurrent assets\b|\bcurrent ratio\b|\bquick ratio\b|\bworking capital\b", ("current_assets",)),
    (r"\btotal liabilities\b|\bdebt[- ]to[- ]assets?\b", ("total_liabilities",)),
    (r"\bcurrent liabilities\b|\bcurrent ratio\b|\bquick ratio\b|\bworking capital\b", ("current_liabilities",)),
    (r"\b(shareholders'?|stockholders'?) equity\b|\bdebt[- ]to[- ]equity\b|\breturn on equity\b|\broe\b", ("total_equity",)),
    (r"\b(return on equity|roe)\b", ("net_income",)),
    (r"\bcash( and cash equivalents| equivalents)\b|\bquick ratio\b", ("cash",)),
    (r"\binventor(y|ies)\b", ("inventory",)),
    (r"\binventory turnover\b", ("cogs",)),
    (r"\b(accounts|trade) receivable|\breceivables\b|\bdays sales outstanding\b|\bdso\b", ("accounts_receivable",)),
    (r"\baccounts payable\b|\bdays payable\b", ("accounts_payable",)),
    (r"\b(pp&e|ppne|ppe|property, plant|fixed asset)", ("ppe_net",)),
    (r"\brestructuring\b", ("restructuring",)),
    (r"\bgoodwill\b", ("goodwill",)),
    (r"\b(long[- ]term debt|total debt|debt[- ]to)", ("long_term_debt",)),
    (r"\b(capex|capital expenditures?|capital spending|purchases? of property)", ("capex",)),
    (r"\bfree cash flow\b|\bfcf\b", ("operating_cash_flow", "capex")),
    (r"\b(depreciation|amortization|d&a)", ("depreciation_amortization",)),
    (r"\b(operating cash flow|cash flow from operations|cash from operating|cash flow from operating)", ("operating_cash_flow",)),
    (r"\bdividends?\b|\bpayout\b", ("dividends",)),
    (r"\b(buybacks?|repurchases?)\b", ("share_repurchases",)),
    (r"\bshares outstanding\b", ("shares_outstanding",)),
)
_COMPILED = tuple((re.compile(p), cs) for p, cs in QUESTION_PATTERNS)


def mentioned(question: str) -> list[str]:
    """Standard concepts the question text appears to need, in first-seen order."""
    text = question.lower()
    found: list[str] = []
    for rx, concepts in _COMPILED:
        if rx.search(text):
            found += [c for c in concepts if c not in found]
    return found


def question_years(question: str, default: int) -> list[int]:
    """Fiscal years named as ``FY2019`` / ``fiscal 2019`` in the question, else ``[default]``."""
    years = sorted({int(y) for y in re.findall(r"\b(?:fy|fiscal(?: year)?)\s*'?(\d{4})\b", question.lower())})
    return years or [default]
