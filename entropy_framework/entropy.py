"""Rolling VIX-change histogram entropy and regime classification."""
from math import log2
import numpy as np
import pandas as pd
from .entropy_data import get_vix_data, get_spx_data

BINS = [-np.inf, -4, -2, 0, 2, 4, np.inf]
MAX_ENTROPY = log2(6)

def compute_entropy(vix, window=21):
    """
    Rolling normalised Shannon entropy on daily VIX changes.

    Label convention: entropy at date T uses the 21 changes whose most
    recent observation is the close on T. Available only after that close,
    so act at the T+1 open. No lookahead bias for an end-of-day strategy.
    """
    if not isinstance(window, int) or window < 1:
        raise ValueError("window must be a positive integer")
    changes = vix.diff().dropna()
    H_vals, occ_vals, dates = [], [], []

    for i in range(window - 1, len(changes)):
        w         = changes.iloc[i - window + 1 : i + 1]
        counts, _ = np.histogram(w, bins=BINS)
        occ       = int((counts > 0).sum())

        c = counts[counts > 0]
        p = c / c.sum()
        H = -np.sum(p * np.log2(p))

        H_vals.append(min(H / MAX_ENTROPY * 100, 100.0))
        occ_vals.append(occ)
        dates.append(changes.index[i])

    return (pd.Series(H_vals,   index=dates, name="Entropy_%"),
            pd.Series(occ_vals, index=dates, name="Active_Bins"))


def classify_regime(h, vix, h_threshold=65, vix_threshold=22):
    """
    Interpretive landmarks on the normalised scale:
        38.7%  = 2 bins equally populated
        61.3%  = 3 bins equally populated
        65.9%  = full-sample unconditional entropy  -> Danger Zone threshold
        77.4%  = 4 bins equally populated
        79.1%  = a perfectly GAUSSIAN distribution  -> HIGH ENTROPY threshold
        89.8%  = 5 bins equally populated
    """
    if h >= 80:
        return "HIGH ENTROPY - Maximum caution"
    if h >= h_threshold:
        return ("DANGER ZONE - Entropy elevated, VIX calm" if vix <= vix_threshold
                else "ELEVATED - Both signals warn")
    if h >= 40:
        return "MODERATE - Normal uncertainty"
    return "LOW - Orderly market, trend-following optimal"


def _quadrant_name(vix, h, h_threshold=65, vix_threshold=22):
    if h >= h_threshold:
        return ("DANGER ZONE (low VIX, high disorder)" if vix <= vix_threshold
                else "OPEN STRESS (high VIX, high disorder)")
    return ("ORDERLY & CALM (low VIX, low disorder)" if vix <= vix_threshold
            else "ORDERLY CORRECTION (high VIX, low disorder)")


def analyze_market_entropy(start="2025-01-01", end=None, window=21,
                           h_threshold=65, vix_threshold=22,
                           nyse_filter=True,
                           include_spx=True):
    """Download, compute entropy, classify regime. Returns a DataFrame."""
    vix = get_vix_data(start=start, end=end, nyse_filter=nyse_filter)

    print("Computing rolling entropy...")
    H, occ = compute_entropy(vix, window=window)

    df = pd.DataFrame({"VIX": vix, "Entropy_%": H, "Active_Bins": occ}).dropna()

    if df.empty:
        raise ValueError("Insufficient VIX history for entropy window")
    df["Perplexity"] = 2 ** (df["Entropy_%"] / 100 * MAX_ENTROPY)
    if include_spx:
        spx = get_spx_data(start=start, end=end)
        if spx is not None:
            df["SPX"] = spx.reindex(df.index)
            
    df["Regime"] = df.apply(
        lambda r: classify_regime(r["Entropy_%"], r["VIX"],
                                  h_threshold, vix_threshold), axis=1)
    df["Danger_Zone"] = ((df["Entropy_%"] >= h_threshold) &
                         (df["VIX"] <= vix_threshold))
    return df
