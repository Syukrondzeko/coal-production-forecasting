"""Rebuild data/processed/us_coal_production_monthly_full.csv from the raw EIA file.

Source: U.S. EIA, Monthly Energy Review, Table 6.1 (MSN CLPRPUS, coal production, thousand short tons).
Annual totals are stored with month code 13 and are dropped.
"""
import pandas as pd
from coal_forecast.config import ROOT, DATA_FULL

raw = pd.read_csv(ROOT / "data" / "raw" / "EIA_MER_T06_01_raw.csv", dtype=str)
s = raw[(raw.MSN == "CLPRPUS") & (raw.YYYYMM.str[4:] != "13")].copy()
s["Value"] = pd.to_numeric(s.Value, errors="coerce")
s = s.dropna(subset=["Value"])
s["Date"] = pd.to_datetime(s.YYYYMM, format="%Y%m")
out = s[["Date", "Value"]].rename(columns={"Value": "Production"}).sort_values("Date")
out.to_csv(DATA_FULL, index=False, date_format="%Y-%m-%d")
print(f"{len(out)} months, {out.Date.min():%b %Y} to {out.Date.max():%b %Y} -> {DATA_FULL}")
