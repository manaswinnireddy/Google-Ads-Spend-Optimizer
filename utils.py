"""
utils.py
--------
Data ingestion helpers: flexible column-name mapping, cleaning,
derived-metric computation, and a synthetic sample-data generator
so users can try the tool without their own file.
"""

import numpy as np
import pandas as pd

# Maps many possible real-world Google Ads export header names -> our canonical names
COLUMN_ALIASES = {
    "campaign_name": ["campaign", "campaign name", "campaign_name", "name"],
    "spend": ["cost", "spend", "amount spent", "amount_spent", "cost (inr)", "cost (usd)", "budget spent"],
    "impressions": ["impressions", "impr.", "impr"],
    "clicks": ["clicks"],
    "conversions": ["conversions", "conv.", "conversion", "conversions (all)"],
    "revenue": ["revenue", "conv. value", "conversion value", "total conv. value", "sales", "value"],
}

REQUIRED_CANONICAL = ["campaign_name", "spend", "impressions", "clicks", "conversions", "revenue"]


class DataValidationError(Exception):
    pass


def _normalize(col):
    return str(col).strip().lower().replace("_", " ")


def map_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename whatever columns the user uploaded to our canonical schema."""
    normalized_lookup = {_normalize(c): c for c in df.columns}
    rename_map = {}

    for canonical, aliases in COLUMN_ALIASES.items():
        found = None
        for alias in aliases:
            if alias in normalized_lookup:
                found = normalized_lookup[alias]
                break
        if found is None:
            if _normalize(canonical) in normalized_lookup:
                found = normalized_lookup[_normalize(canonical)]
        if found is not None:
            rename_map[found] = canonical

    missing = [c for c in REQUIRED_CANONICAL if c not in rename_map.values()]
    if missing:
        raise DataValidationError(
            f"Could not find columns for: {', '.join(missing)}. "
            f"Your file must contain (in some recognizable form) columns for: "
            f"Campaign name, Spend/Cost, Impressions, Clicks, Conversions, Revenue/Conversion value."
        )

    df = df.rename(columns=rename_map)
    return df[REQUIRED_CANONICAL].copy()


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Clean numeric columns, drop bad rows, compute derived KPIs."""
    df = df.copy()

    for col in ["spend", "impressions", "clicks", "conversions", "revenue"]:
        df[col] = (
            df[col].astype(str)
            .str.replace(r"[^0-9.\-]", "", regex=True)
            .replace("", np.nan)
            .astype(float)
        )

    df["campaign_name"] = df["campaign_name"].astype(str).str.strip()
    df = df.dropna(subset=["campaign_name"])
    df = df[df["campaign_name"] != ""]

    # aggregate duplicate campaign rows (e.g. daily rows for the same campaign)
    df = df.groupby("campaign_name", as_index=False).agg({
        "spend": "sum", "impressions": "sum", "clicks": "sum",
        "conversions": "sum", "revenue": "sum"
    })

    # drop campaigns with zero spend - nothing to optimize
    df = df[df["spend"] > 0].reset_index(drop=True)
    if df.empty:
        raise DataValidationError("No valid campaigns with spend > 0 were found in the file.")

    df["clicks"] = df["clicks"].clip(lower=0)
    df["impressions"] = df[["impressions", "clicks"]].max(axis=1)  # impressions can't be < clicks

    df["ctr"] = np.where(df["impressions"] > 0, df["clicks"] / df["impressions"], 0)
    df["cpc"] = np.where(df["clicks"] > 0, df["spend"] / df["clicks"], 0)
    df["conversion_rate"] = np.where(df["clicks"] > 0, df["conversions"] / df["clicks"], 0)
    df["cpa"] = np.where(df["conversions"] > 0, df["spend"] / df["conversions"], np.nan)
    df["roas"] = np.where(df["spend"] > 0, df["revenue"] / df["spend"], 0)

    df["cpa"] = df["cpa"].fillna(df["spend"])

    return df.round(4)


def load_and_process(uploaded_file) -> pd.DataFrame:
    """Full pipeline: read csv/xlsx -> map columns -> clean -> engineer features."""
    name = getattr(uploaded_file, "name", "")
    if name.lower().endswith((".xlsx", ".xls")):
        raw = pd.read_excel(uploaded_file)
    else:
        raw = pd.read_csv(uploaded_file)

    if raw.empty:
        raise DataValidationError("The uploaded file is empty.")

    mapped = map_columns(raw)
    return clean_and_engineer(mapped)


def generate_sample_data(n_campaigns=12, seed=42) -> pd.DataFrame:
    """Synthetic but realistic SME Google Ads dataset for demo purposes."""
    rng = np.random.default_rng(seed)
    categories = ["Search-Brand", "Search-Generic", "Shopping", "Display", "PMax", "Remarketing"]

    names = [f"{rng.choice(categories)} - {i+1}" for i in range(n_campaigns)]
    spend = rng.uniform(150, 4000, n_campaigns).round(2)
    ctr_base = rng.uniform(0.01, 0.09, n_campaigns)
    impressions = (spend / rng.uniform(0.5, 3.0, n_campaigns)) * 100
    clicks = impressions * ctr_base
    conv_rate = rng.uniform(0.01, 0.12, n_campaigns)
    conversions = clicks * conv_rate
    aov = rng.uniform(20, 220, n_campaigns)
    revenue = conversions * aov * rng.uniform(0.7, 1.6, n_campaigns)

    df = pd.DataFrame({
        "campaign_name": names,
        "spend": spend,
        "impressions": impressions.round(0),
        "clicks": clicks.round(0),
        "conversions": conversions.round(1),
        "revenue": revenue.round(2),
    })
    return clean_and_engineer(df)
