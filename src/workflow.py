from pathlib import Path
import re

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "business_metrics.csv"
OUTPUT_PATH = ROOT / "outputs" / "sample_report.txt"
METRICS = ("revenue", "orders", "customers", "ad_spend", "support_tickets")
COUNT_METRICS = ("orders", "customers", "support_tickets")
MONTHS = {name: i for i, name in enumerate(
    "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), 1
)}


def _validate_unique_columns(columns: pd.Index) -> None:
    duplicates = columns[columns.duplicated(keep=False)].unique()
    if len(duplicates):
        names = ", ".join(repr(name) for name in duplicates)
        raise ValueError(f"Duplicate column names: {names}")


def load_data(file_path: str | Path) -> pd.DataFrame:
    # Read the header as record zero so extra fields trigger a parser error
    # instead of becoming an implicit index. With NA conversion disabled the
    # Python parser pads short records with None but preserves explicit blanks.
    records = pd.read_csv(
        file_path, engine="python", encoding="utf-8-sig",
        header=None, dtype=str, keep_default_na=False,
    )
    _validate_unique_columns(pd.Index(records.iloc[0]))
    short = records.isna().any(axis=1)
    if short.any():
        record = short.idxmax()
        raise ValueError(
            f"CSV data record {record}: expected {records.shape[1]} fields, "
            f"found {records.loc[record].count()}"
        )
    # Use the same CSV dialect and normal type inference for the actual KPIs.
    return pd.read_csv(file_path, engine="python", encoding="utf-8-sig")


def _month_index(label: object) -> int:
    match = re.fullmatch(r"([A-Za-z]{3})-([0-9]{2})", str(label))
    if not match or match[1] not in MONTHS:
        raise ValueError(f"Invalid month {label!r}; expected MMM-YY, e.g. Feb-26")
    # The dataset's two-digit years denote 2000 through 2099.
    return (2000 + int(match[2])) * 12 + MONTHS[match[1]]


def calculate_metrics(df: pd.DataFrame) -> pd.DataFrame:
    _validate_unique_columns(df.columns)
    required = ("month", *METRICS)
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("No monthly KPI observations")

    df = df.copy()
    df["_month_index"] = df["month"].map(_month_index)
    duplicates = df["_month_index"].duplicated(keep=False)
    if duplicates.any():
        raise ValueError(f"Duplicate months: {', '.join(df.loc[duplicates, 'month'].unique())}")
    df = df.sort_values("_month_index").reset_index(drop=True)

    for name in METRICS:
        values = pd.to_numeric(df[name], errors="coerce")
        invalid = values.isna() | values.isin([float("inf"), -float("inf")])
        if invalid.any():
            raise ValueError(f"Nonfinite or nonnumeric {name} for {', '.join(df.loc[invalid, 'month'])}")
        if name in COUNT_METRICS:
            invalid_counts = (
                values.lt(0) | values.mod(1).ne(0) | df[name].map(pd.api.types.is_bool)
            )
            if invalid_counts.any():
                months = ", ".join(df.loc[invalid_counts, "month"])
                raise ValueError(f"Expected nonnegative whole counts for {name}: {months}")
        df[name] = values

    adjacent = df["_month_index"].diff().eq(1)
    for name in METRICS:
        previous = df[name].shift()
        baseline = previous.where(adjacent & previous.gt(0))
        change = (df[name] - baseline) / baseline * 100
        df[f"{name}_mom_pct"] = change.replace([float("inf"), -float("inf")], float("nan"))

    revenue_delta = df["revenue"] - df["revenue"].shift().where(adjacent)
    df["revenue_mom_delta"] = revenue_delta.replace([float("inf"), -float("inf")], float("nan"))

    for name, numerator, denominator in (
        ("avg_order_value", "revenue", "orders"),
        ("customer_value", "revenue", "customers"),
        ("ad_spend_ratio", "ad_spend", "revenue"),
    ):
        ratio = df[numerator] / df[denominator].where(df[denominator].gt(0))
        df[name] = ratio.replace([float("inf"), -float("inf")], float("nan"))

    return df.drop(columns="_month_index")


def generate_flags(current: pd.Series) -> list[str]:
    revenue, orders, customers, spend, tickets = (
        current[f"{name}_mom_pct"] for name in METRICS
    )
    flags = []
    if revenue > 5:
        flags.append("Revenue shows strong month-over-month growth.")
    elif revenue < 0:
        flags.append("Revenue declined compared with the previous month.")
    if spend > revenue and spend > 0:
        flags.append("Marketing spend grew faster than revenue; review spend efficiency.")
    if customers < 2:
        flags.append("Customer growth was below 2% and should be monitored.")
    if tickets > 8:
        flags.append("Support ticket volume increased materially, which may indicate service pressure.")
    if orders > 0 and revenue < orders:
        flags.append("Revenue grew more slowly than orders, suggesting weaker monetization.")
    return flags


def _mom(value: float) -> str:
    return f"{value:.1f}% MoM" if pd.notna(value) else "MoM unavailable"


def _metric(value: float, format_spec: str, prefix: str = "") -> str:
    return f"{prefix}{value:{format_spec}}" if pd.notna(value) else "unavailable"


def build_management_summary(current: pd.Series, flags: list[str]) -> str:
    available = sum(pd.notna(current[f"{name}_mom_pct"]) for name in METRICS)
    summary = [
        f"Monthly Performance Summary for {current['month']}",
        "-" * 50,
        f"Revenue: ${current['revenue']:,} ({_mom(current['revenue_mom_pct'])})",
        f"Orders: {current['orders']:,} ({_mom(current['orders_mom_pct'])})",
        f"Customers: {current['customers']:,} ({_mom(current['customers_mom_pct'])})",
        f"Average Order Value: {_metric(current['avg_order_value'], '.2f', '$')}",
        f"Ad Spend as % of Revenue: {_metric(current['ad_spend_ratio'], '.2%')}",
        "",
        "Key Insights:",
    ]
    revenue_delta = current["revenue_mom_delta"]
    if pd.isna(current["revenue_mom_pct"]) and pd.notna(revenue_delta):
        direction = "-" if revenue_delta < 0 else "+"
        summary.append(f"- Revenue change from the prior month: {direction}${abs(revenue_delta):,.2f}.")
    summary.extend(f"- {flag}" for flag in flags)
    if not flags and available:
        summary.append("- No warning rules triggered for the available comparisons.")
    if available < len(METRICS):
        summary.append("- Some or all MoM comparisons are unavailable; an adjacent prior month "
                       "and a positive baseline are required.")

    summary.extend(["", "Suggested Actions:"])
    actions = []
    if any("spend efficiency" in flag for flag in flags):
        actions.append("Review paid acquisition efficiency using channel-level cost and outcome data.")
    if any("Customer growth" in flag for flag in flags):
        actions.append("Investigate acquisition funnel conversion and customer retention.")
    if any("Support ticket" in flag for flag in flags):
        actions.append("Assess customer support operations and recent service issues.")
    if any("Revenue" in flag for flag in flags):
        actions.append("Review the mix of products and orders driving revenue changes.")
    if available < len(METRICS):
        actions.append("Check missing months and nonpositive baselines before drawing trend conclusions.")
    if not actions:
        actions.append("Continue monitoring the available trends.")
    summary.extend(f"- {action}" for action in actions)
    return "\n".join(summary)


def make_report(df: pd.DataFrame) -> str:
    current = calculate_metrics(df).iloc[-1]
    return build_management_summary(current, generate_flags(current))


def save_report(report_text: str, output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report_text + "\n", encoding="utf-8")


def main() -> None:
    try:
        report = make_report(load_data(DATA_PATH))
    except (OSError, ValueError) as error:
        raise SystemExit(f"KPI input error: {error}") from None
    save_report(report, OUTPUT_PATH)
    print(report)


if __name__ == "__main__":
    main()
