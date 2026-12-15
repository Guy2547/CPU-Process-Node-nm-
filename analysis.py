import re
import numpy as np
import pandas as pd

INTEL_NAMES = {"Intel 7": 10.0, "Intel 4": 7.0, "Intel 3": 3.0}  # marketing names -> nm-class label

def label_to_nm(label: str) -> float:
    """Convert a node label ('14nm', '1.4nm', '18A', 'A16', 'Intel 7') to nm."""
    s = str(label).strip()
    if s in INTEL_NAMES:
        return INTEL_NAMES[s]
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*nm", s, flags=re.I)
    if m:
        return float(m.group(1))
    m = re.fullmatch(r"A?(\d+(?:\.\d+)?)A?", s)          # angstrom: 18A / A16
    if m:
        return float(m.group(1)) / 10.0
    raise ValueError(f"unknown node label: {label}")

def load_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop_duplicates(subset=["foundry", "node_label"]).copy()
    df["foundry"] = df["foundry"].str.strip().str.title().replace({"Tsmc": "TSMC"})
    df["nm"] = df["node_label"].map(label_to_nm)
    df["status"] = df["status"].str.lower().str.strip()
    df = df.sort_values(["first_volume_year", "nm"], ascending=[True, False]).reset_index(drop=True)
    return df

def record_series(df: pd.DataFrame) -> pd.DataFrame:
    """Each time a new smallest label appears among ACTUAL nodes."""
    a = df[df.status == "actual"].sort_values(["first_volume_year", "nm"])
    best, rows = np.inf, []
    for y, g in a.groupby("first_volume_year"):
        m = g.nm.min()
        if m < best:
            best = m
            r = g[g.nm == m].iloc[0]
            rows.append({"year": int(y), "nm": float(m), "foundry": r.foundry, "node_label": r.node_label})
    return pd.DataFrame(rows)

def fit_loglinear(years, nm):
    x = np.asarray(years, float); y = np.log(np.asarray(nm, float))
    b, a = np.polyfit(x, y, 1)
    return a, b          # log(nm) = a + b*year

def predict(a, b, years):
    return np.exp(a + b * np.asarray(years, float))

def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    rmsle = np.sqrt(np.mean((np.log(y_true) - np.log(y_pred)) ** 2))
    return {"MAE_nm": mae, "RMSE_nm": rmse, "MAPE_%": mape, "RMSLE": rmsle}

def year_reaching(a, b, target_nm):
    return (np.log(target_nm) - a) / b
