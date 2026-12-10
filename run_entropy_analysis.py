"""Run the independent entropy monitor."""
from pathlib import Path
from regime_framework.entropy_config import EntropyConfig
from regime_framework.entropy import analyze_market_entropy
from regime_framework.entropy_reporting import (print_current_regime, print_danger_zone_periods,
    quadrant_occupancy, print_date_range)
from regime_framework.entropy_plotting import plot_regimes, plot_quadrant, plot_zoom


def main(config=None):
    c = config or EntropyConfig()
    if not 40 <= c.ENTROPY_THRESHOLD <= 80 or c.VIX_THRESHOLD <= 0:
        raise ValueError("Require entropy threshold in [40, 80] and positive VIX threshold")
    out = Path(c.OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    df = analyze_market_entropy(c.START_DATE, c.END_DATE, c.ENTROPY_WINDOW,
        c.ENTROPY_THRESHOLD, c.VIX_THRESHOLD, c.NYSE_FILTER, c.INCLUDE_SPX)
    print_current_regime(df)
    print_danger_zone_periods(df)
    df = quadrant_occupancy(df, c.ENTROPY_THRESHOLD, c.VIX_THRESHOLD)
    df.to_csv(out / "entropy_results.csv", index_label="Date")
    df.groupby("Quadrant").agg(Sessions=("VIX", "size"), Mean_VIX=("VIX", "mean")).assign(
        Share=lambda x: x.Sessions / len(df)).to_csv(out / "entropy_quadrant_occupancy.csv")
    kw = dict(h_threshold=c.ENTROPY_THRESHOLD, vix_threshold=c.VIX_THRESHOLD, show=c.SHOW_PLOTS)
    plot_regimes(df, filename=out / "entropy_regimes.png", **kw)
    plot_quadrant(df, lookback=c.QUADRANT_LOOKBACK, filename=out / "entropy_quadrant.png", **kw)
    if c.CASE_START and c.CASE_END:
        print_date_range(df, c.CASE_START, c.CASE_END)
        plot_zoom(df, c.CASE_START, c.CASE_END, filename=out / "entropy_zoom.png", **kw)
    return df


if __name__ == "__main__":
    main()
