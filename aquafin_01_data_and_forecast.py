"""AquaFin step 1: fix the day/month date swap, rebuild hourly demand, train and compare forecast models.

Usage (Windows, from the project folder):
  python aquafin_01_data_and_forecast.py --raw "C:\\Users\\DAYANA\\Downloads\\attach_for_claude" --project "C:\\Users\\DAYANA\\Downloads\\Water_Distribution_Project"
--raw     folder holding water_consumption.csv and calender.csv
--project folder holding provisional_hourly_dataset.csv (used only for its weather columns); outputs are written here
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--project", required=True)
a = ap.parse_args()
RAW, PROJECT = Path(a.raw), Path(a.project)

def unswap_day_month(ts):
    """The source file stores dates with day and month swapped whenever day <= 12. Undo that."""
    ts = pd.Series(ts)
    m = ts.dt.day <= 12
    s = ts[m]
    out = ts.copy()
    parts = {"year": s.dt.year, "month": s.dt.day, "day": s.dt.month, "hour": s.dt.hour}
    if "minute" in dir(s.dt): parts["minute"] = s.dt.minute
    out[m] = pd.to_datetime(pd.DataFrame(parts))
    return out

# ---- 1. raw meter readings (cumulative) ----
raw = pd.read_csv(RAW / "water_consumption.csv")
raw["ts"] = unswap_day_month(pd.to_datetime(raw.timestamp))
raw = raw.sort_values(["meter_id", "ts"]).dropna(subset=["consumption"])
print("Date range after fix:", raw.ts.min(), "->", raw.ts.max())

# ---- 2. hourly consumption per meter (diff of the cumulative reading at the hour marks) ----
out = {}
for mid, g in raw.groupby("meter_id"):
    g = g.drop_duplicates("ts", keep="last").set_index("ts").consumption.sort_index()
    seg = (g.diff() < -1e-9).cumsum()            # a negative step is a meter reset: start a new segment
    hrs = pd.date_range(g.index.min().ceil("h"), g.index.max().floor("h"), freq="h")
    vals = pd.Series(np.nan, index=hrs)
    for _, gs in g.groupby(seg):
        if len(gs) < 2: continue
        idx = hrs[(hrs >= gs.index.min()) & (hrs <= gs.index.max())]
        if len(idx) == 0: continue
        t, v, it = gs.index.values.astype("int64"), gs.values, idx.values.astype("int64")
        pos = np.searchsorted(t, it)
        left, right = t[np.clip(pos - 1, 0, len(t) - 1)], t[np.clip(pos, 0, len(t) - 1)]
        near = np.minimum(np.abs(it - left), np.abs(right - it)) <= 20 * 60e9   # a real reading within 20 min
        vals.loc[idx] = np.where(near, np.interp(it, t, v), np.nan)
    out[mid] = vals.diff().shift(-1)
H = pd.DataFrame(out)
H = H.mask(H < 0)             # resets / corrections
H = H.mask(H > 50)            # catch-up readings (3 meter-hours)
tot = H.sum(axis=1, min_count=H.shape[1]).dropna().asfreq("h")
tot.index.name = "timestamp"

# ---- 3. features: calendar + weather + lags ----
w = pd.read_csv(PROJECT / "provisional_hourly_dataset.csv", parse_dates=["timestamp"])
w["timestamp"] = unswap_day_month(w.timestamp)
w = w.set_index("timestamp").sort_index()
cal = pd.read_csv(RAW / "calender.csv", parse_dates=["date"]).set_index("date")
df = pd.DataFrame({"y": tot})
df["hour"], df["dow"] = df.index.hour, df.index.dayofweek
df["weekend"] = (df.dow >= 5).astype(int)
df["hsin"], df["hcos"] = np.sin(2 * np.pi * df.hour / 24), np.cos(2 * np.pi * df.hour / 24)
d = df.index.normalize()
for c in ["is_holiday", "is_semester", "is_exam"]: df[c] = cal[c].reindex(d).values
for c in ["air_temperature", "apparent_temperature", "dew_point_temperature"]: df[c] = w[c].reindex(df.index).values
df["lag24"], df["lag168"] = df.y.shift(24), df.y.shift(168)
df["roll24"] = df.y.shift(24).rolling(24, min_periods=12).mean()
df = df.dropna()
df.to_csv(PROJECT / "aquafin_hourly_demand_corrected.csv")
print("Modelling rows:", len(df), df.index.min(), "->", df.index.max())

# ---- 4. chronological split and model comparison ----
cut = int(len(df) * 0.8)
tr, te = df.iloc[:cut], df.iloc[cut:]
feat = [c for c in df.columns if c != "y"]
res = []
def rec(name, p):
    res.append(dict(model=name, MAE=mean_absolute_error(te.y, p),
                    RMSE=mean_squared_error(te.y, p) ** 0.5, R2=r2_score(te.y, p)))
rec("MedianBaseline", np.full(len(te), tr.y.median()))
rec("MeanBaseline", np.full(len(te), tr.y.mean()))
rec("SameHourYesterday", te.lag24.values)
rec("SameHourLastWeek", te.lag168.values)
rec("HourOfDayProfile", te.hour.map(tr.groupby("hour").y.mean()).values)
rec("Ridge", Ridge(alpha=1.0).fit(tr[feat], tr.y).predict(te[feat]))
rf = RandomForestRegressor(300, min_samples_leaf=5, random_state=0, n_jobs=-1).fit(tr[feat], tr.y)
rec("RandomForest", rf.predict(te[feat]))
gb = GradientBoostingRegressor(random_state=0).fit(tr[feat], tr.y)
rec("GradientBoosting", gb.predict(te[feat]))
R = pd.DataFrame(res).round(4).sort_values("RMSE")
R.to_csv(PROJECT / "aquafin_forecast_model_comparison_corrected.csv", index=False)
pd.DataFrame({"timestamp": te.index, "actual": te.y.values, "predicted_rf": rf.predict(te[feat]),
              "predicted_gb": gb.predict(te[feat])}).to_csv(PROJECT / "aquafin_test_predictions_corrected.csv", index=False)
print(R.to_string(index=False))
