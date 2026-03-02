"""
Tool definitions for the financial research agent.

Each tool is a plain function. The agent's tool_executor node calls them
by name based on the router's decision.
"""

from __future__ import annotations


# ── Calculator tool ───────────────────────────────────────────────────────────

def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the result.

    Supports basic arithmetic, percentages, and common financial calculations.
    Only safe built-in math operations are allowed (no arbitrary code execution).

    Args:
        expression: A math expression string, e.g. ``"(150 - 120) / 120 * 100"``.

    Returns:
        The numeric result as a string, or an error message.
    """
    # Whitelist of safe names that may appear in financial formulas
    import math

    allowed_names = {
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sum": sum,
        "pow": pow,
        "sqrt": math.sqrt,
        "log": math.log,
        "log10": math.log10,
    }

    try:
        result = eval(expression, {"__builtins__": {}}, allowed_names)  # noqa: S307
        return str(result)
    except Exception as exc:
        return f"Calculation error: {exc}"


# ── Company info tool ─────────────────────────────────────────────────────────

# Hardcoded reference data for a handful of well-known companies.
# This demonstrates tool-use without requiring a live external API.
_COMPANY_DATABASE: dict[str, dict[str, str]] = {
    "AAPL": {
        "name": "Apple Inc.",
        "sector": "Technology",
        "ceo": "Tim Cook",
        "market_cap": "$3.4 T",
        "headquarters": "Cupertino, CA",
        "fiscal_year_end": "September",
    },
    "MSFT": {
        "name": "Microsoft Corporation",
        "sector": "Technology",
        "ceo": "Satya Nadella",
        "market_cap": "$3.1 T",
        "headquarters": "Redmond, WA",
        "fiscal_year_end": "June",
    },
    "GOOGL": {
        "name": "Alphabet Inc.",
        "sector": "Technology / Communication Services",
        "ceo": "Sundar Pichai",
        "market_cap": "$2.1 T",
        "headquarters": "Mountain View, CA",
        "fiscal_year_end": "December",
    },
    "AMZN": {
        "name": "Amazon.com Inc.",
        "sector": "Consumer Discretionary / Technology",
        "ceo": "Andy Jassy",
        "market_cap": "$1.9 T",
        "headquarters": "Seattle, WA",
        "fiscal_year_end": "December",
    },
    "TSLA": {
        "name": "Tesla Inc.",
        "sector": "Consumer Discretionary / Automotive",
        "ceo": "Elon Musk",
        "market_cap": "$780 B",
        "headquarters": "Austin, TX",
        "fiscal_year_end": "December",
    },
    "JPM": {
        "name": "JPMorgan Chase & Co.",
        "sector": "Financials",
        "ceo": "Jamie Dimon",
        "market_cap": "$590 B",
        "headquarters": "New York, NY",
        "fiscal_year_end": "December",
    },
    "NVDA": {
        "name": "NVIDIA Corporation",
        "sector": "Technology / Semiconductors",
        "ceo": "Jensen Huang",
        "market_cap": "$2.8 T",
        "headquarters": "Santa Clara, CA",
        "fiscal_year_end": "January",
    },
}


def company_info(ticker: str) -> str:
    """
    Look up basic reference information for a company by its stock ticker.

    Args:
        ticker: The stock ticker symbol (e.g. ``"AAPL"``).

    Returns:
        A formatted string with the company's information, or a message
        indicating the ticker was not found.
    """
    ticker = ticker.upper().strip()
    info = _COMPANY_DATABASE.get(ticker)
    if info is None:
        available = ", ".join(sorted(_COMPANY_DATABASE.keys()))
        return (
            f"No data found for ticker '{ticker}'. "
            f"Available tickers: {available}"
        )

    lines = [f"Company info for {ticker}:"]
    for key, value in info.items():
        lines.append(f"  {key.replace('_', ' ').title()}: {value}")
    return "\n".join(lines)


# ── Tool registry ─────────────────────────────────────────────────────────────
# Maps tool names to their callable + description (used by the router prompt).

TOOL_REGISTRY: dict[str, dict] = {
    "calculator": {
        "fn": calculator,
        "description": (
            "Evaluates a math expression. Useful for percentage changes, "
            "ratios, growth rates, and other financial calculations."
        ),
    },
    "company_info": {
        "fn": company_info,
        "description": (
            "Returns basic reference data (market cap, sector, CEO, etc.) "
            "for a company given its stock ticker symbol."
        ),
    },
}
