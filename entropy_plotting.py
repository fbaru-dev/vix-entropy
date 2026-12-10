import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from .entropy import _quadrant_name


def regime_bands(h_threshold):
    return [(0, 40, "#4CAF50", "LOW"), (40, h_threshold, "#FFC107", "MODERATE"),
            (h_threshold, 80, "#FF9800", "ELEVATED / DANGER ZONE"),
            (80, 100, "#F44336", "HIGH ENTROPY")]

def plot_quadrant(df, lookback=40, h_threshold=65, vix_threshold=22,
                  filename="entropy_quadrant.png", start_date=None, end_date=None, show=True):
    """
    VIX x Entropy four-quadrant situation chart.

    A state map, not a forecast. The two axes measure different things —
    VIX the expected MAGNITUDE of moves, entropy the DISORDER of their
    distribution — so each quadrant is a qualitatively different market,
    and the path between them is more informative than any single point.

        top-left     low VIX,  high H  -> Danger Zone: calm surface, no
                                          dominant mode. Premium is thin
                                          relative to the distribution.
        top-right    high VIX, high H  -> Open stress: both measures agree.
        bottom-left  low VIX,  low H   -> Orderly and calm: one dominant
                                          mode. Directional structures work.
        bottom-right high VIX, low H   -> Orderly correction: large moves,
                                          but concentrated in one direction.

    The trail shows the last `lookback` sessions, oldest faint to newest
    solid; the star is the most recent close.

    With lookback=0 the trail covers start_date to end_date instead
    (both inclusive, any format pandas understands, e.g. "2026-03-01").
    Either date can be left as None to start at the beginning of the data
    or run to the end of it.
    """
    clean = df.dropna(subset=["VIX", "Entropy_%"])
    if lookback > 0:
        sub = clean.tail(lookback)
        period = f"last {len(sub)} sessions"
    else:
        start = pd.Timestamp(start_date) if start_date is not None else None
        end = pd.Timestamp(end_date) if end_date is not None else None
        if start is not None and end is not None and start > end:
            raise ValueError(f"start_date {start.date()} is after end_date {end.date()}")
        sub = clean.loc[start:end]
        period = (f"{sub.index[0].date()} to {sub.index[-1].date()}, "
                  f"{len(sub)} sessions" if not sub.empty else "")
    if sub.empty:
        print("No data to plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 8))

    x_lo, x_hi = min(10, float(sub["VIX"].min()) * .9, vix_threshold - 1), max(50, float(sub["VIX"].max()) * 1.15, vix_threshold + 1)
    y_lo, y_hi = 0, 100

    pad = (x_hi - x_lo) * 0.025

    # Shading, plus labels pinned to the OUTER corners so the centre of each
    # quadrant stays clear for the data trail.
    quadrants = [
        # x0, x1, y0, y1, colour, title, subtitle, tcol, label_x, ha, label_y, va
        (x_lo, vix_threshold, h_threshold, y_hi, "#F44336", "DANGER ZONE",
         "low VIX, high disorder", "#B71C1C", x_lo + pad, "left", 97.5, "top"),
        (vix_threshold, x_hi, h_threshold, y_hi, "#E53935", "OPEN STRESS",
         "high VIX, high disorder", "#C62828", x_hi - pad, "right", 97.5, "top"),
        (x_lo, vix_threshold, y_lo, h_threshold, "#4CAF50", "ORDERLY & CALM",
         "low VIX, low disorder", "#1B5E20", x_lo + pad, "left", 8.5, "bottom"),
        (vix_threshold, x_hi, y_lo, h_threshold, "#FF9800", "ORDERLY CORRECTION",
         "high VIX, low disorder", "#E65100", x_hi - pad, "right", 8.5, "bottom"),
    ]

    for (x0, x1, y0, y1, colour, title, subtitle, tcol,
         lx, ha, ly, va) in quadrants:
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                   color=colour, alpha=.10, zorder=0))
        ax.text(lx, ly, title, ha=ha, va=va, fontsize=10.5,
                fontweight="bold", color=tcol, alpha=.9, zorder=1)
        ax.text(lx, ly - 3.2 if va == "top" else ly - 3.2, subtitle,
                ha=ha, va=va, fontsize=7.5, color=tcol, alpha=.75, zorder=1)

    # Threshold lines
    ax.axvline(vix_threshold, color="#555555", ls="--", lw=1.0, zorder=2)
    ax.axhline(h_threshold,   color="#555555", ls="--", lw=1.0, zorder=2)
    ax.text(x_hi - pad, h_threshold + 1.2, f"H = {h_threshold}%", fontsize=8,
            ha="right", color="#555555", zorder=2)
    ax.text(vix_threshold + pad * 0.4, 60, f"VIX = {vix_threshold}",
            fontsize=8, color="#555555", zorder=2)


    # Trail, oldest faint to newest solid
    n = len(sub)
    ax.plot(sub["VIX"], sub["Entropy_%"], color="#5C85C4",
            lw=1.0, alpha=.45, zorder=3)
    for k, (_, r) in enumerate(sub.iterrows()):
        ax.scatter(r["VIX"], r["Entropy_%"], s=42,
                   color="#2B5797", alpha=0.12 + 0.88 * (k / max(n - 1, 1)),
                   edgecolors="none", zorder=4)

    # Today — annotated directly rather than via a legend, which would
    # collide with the bottom-left quadrant label.
    last = sub.iloc[-1]
    ax.scatter(last["VIX"], last["Entropy_%"], marker="*", s=420,
               color="#FFFFFF", edgecolors="#1A237E", linewidths=1.6, zorder=6)
    ax.annotate(f"{sub.index[-1].date()}\nVIX {last['VIX']:.1f} · H {last['Entropy_%']:.0f}%",
                xy=(last["VIX"], last["Entropy_%"]),
                xytext=(14, 14), textcoords="offset points",
                fontsize=8.5, fontweight="bold", color="#1A237E", zorder=7,
                bbox=dict(boxstyle="round,pad=0.35", fc="white",
                          ec="#1A237E", lw=0.9, alpha=.92))

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("VIX  (expected magnitude)")
    ax.set_ylabel("Shannon entropy  (% of maximum — distributional disorder)")
    ax.set_title("VIX × Entropy — Four-Quadrant Situation Map\n"
                 f"(state chart, not a forecast — {period}, "
                 f"faint = oldest)",
                 fontsize=12, fontweight="bold")
    ax.grid(alpha=.25, zorder=1)

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    print(f"Chart saved: {filename}")

    print(f"\nCurrent position: VIX {last['VIX']:.2f}, "
          f"entropy {last['Entropy_%']:.1f}%, "
          f"{int(last['Active_Bins'])}/6 bins, ")
    print(f"Quadrant: {_quadrant_name(last['VIX'], last['Entropy_%'], h_threshold, vix_threshold)}")


def _shade_danger(ax, df, label=None):
    """Shade Danger Zone over a panel's full height, whatever its y-limits."""
    ax.fill_between(df.index, 0, 1, where=df["Danger_Zone"],
                    transform=ax.get_xaxis_transform(),
                    color="red", alpha=.13, label=label, zorder=0)


def plot_regimes(df, title="Market Entropy Monitor", filename="entropy_regimes.png", h_threshold=65, vix_threshold=22, show=True):
    """Panels: SPX (if available), VIX, entropy with regime bands, active bins."""
    has_spx = "SPX" in df.columns and df["SPX"].notna().any()

    if has_spx:
        fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 2, 3, 1.5]})
        ax0, ax1, ax2, ax3 = axes
    else:
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 3, 1.5]})
        ax0 = None
        ax1, ax2, ax3 = axes

    fig.suptitle(title, fontsize=14, fontweight="bold")

    # SPX
    if has_spx:
        spx = df["SPX"].dropna()
        ax0.plot(spx.index, spx, color="#2E7D32", lw=1.4, label="S&P 500")
        _shade_danger(ax0, df, label="Danger Zone")
        ax0.set_ylabel("S&P 500")
        ax0.legend(fontsize=8, loc="upper left")
        ax0.grid(alpha=.3)

    # VIX
    ax1.plot(df.index, df["VIX"], color="#1565C0", lw=1.4, label="VIX (CBOE)")
    ax1.axhline(vix_threshold, color="#C62828", ls="--", lw=0.9, alpha=.8, label=f"VIX = {vix_threshold}")
    _shade_danger(ax1, df, label=None if has_spx else "Danger Zone")
    ax1.set_ylabel("VIX")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(alpha=.3)

    # Entropy with regime bands
    for lo, hi, colour, label in regime_bands(h_threshold):
        ax2.axhspan(lo, hi, color=colour, alpha=.10)
        ax2.text(df.index[min(2, len(df)-1)], (lo + hi) / 2, label, fontsize=7,
                 va="center", color=colour, fontweight="bold", alpha=.9)

    ax2.plot(df.index, df["Entropy_%"], color="#D84315", lw=1.6, label="Entropy %")
    ax2.axhline(h_threshold, color="#E65100", ls="--", lw=0.9,
                label=f"{h_threshold}% — entropy threshold")

    ax2.set_ylabel("Normalised entropy (%)")
    ax2.set_ylim(0, 103)
    ax2.legend(fontsize=7, loc="lower left", ncol=2)
    ax2.grid(alpha=.3)

    # Active bins
    colours = ["#C62828" if dz else "#6A1B9A" for dz in df["Danger_Zone"]]
    ax3.bar(df.index, df["Active_Bins"], color=colours, alpha=.75, width=1.0)
    ax3.axhline(6, color="#C62828", ls="--", lw=0.8, label="all 6 bins")
    ax3.set_ylabel("Active bins")
    ax3.set_ylim(0, 7)
    ax3.set_yticks(range(0, 7))
    ax3.legend(fontsize=8)
    ax3.grid(alpha=.3)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    print(f"Chart saved: {filename}")


def plot_zoom(df, start_date, end_date, filename=None, h_threshold=65, vix_threshold=22, show=True):
    """Zoomed view with every value annotated — for a case study."""
    sub = df.loc[(df.index >= pd.Timestamp(start_date)) &
                 (df.index <= pd.Timestamp(end_date))]
    if sub.empty:
        print("No data in that range.")
        return

    has_spx = "SPX" in sub.columns and sub["SPX"].notna().any()
    filename = filename or f"zoom_{start_date}_{end_date}.png"

    if has_spx:
        fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(14, 10), sharex=True,
                                            gridspec_kw={"height_ratios": [2, 2, 3]})
    else:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        ax0 = None

    fig.suptitle(f"Entropy vs VIX — {start_date} to {end_date}",
                 fontsize=13, fontweight="bold")

    if has_spx:
        spx = sub["SPX"].dropna()
        ax0.plot(spx.index, spx, color="#2E7D32", lw=1.8, marker="o", ms=3,
                 label="S&P 500")
        _shade_danger(ax0, sub, label="Danger Zone")
        ax0.set_ylabel("S&P 500")
        ax0.legend(fontsize=8, loc="upper left")
        ax0.grid(alpha=.3)

    ax1.plot(sub.index, sub["VIX"], color="#1565C0", lw=1.8, marker="o", ms=3)
    ax1.axhline(vix_threshold, color="#C62828", ls="--", lw=0.9, label=f"VIX = {vix_threshold}")
    _shade_danger(ax1, sub)
    for d, r in sub.iterrows():
        ax1.annotate(f"{r['VIX']:.1f}", (d, r["VIX"]), textcoords="offset points",
                     xytext=(0, 7), fontsize=5.5, ha="center", color="#0D47A1")
    ax1.set_ylabel("VIX")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=.3)

    for lo, hi, colour, _ in regime_bands(h_threshold):
        ax2.axhspan(lo, hi, color=colour, alpha=.10)
    ax2.plot(sub.index, sub["Entropy_%"], color="#D84315", lw=1.8, marker="o", ms=3)
    ax2.axhline(h_threshold, color="#E65100", ls="--", lw=0.9, label=f"{h_threshold}%")
    # ax2.axhline(79.1, color="#424242", ls=":", lw=1.1, label="Gaussian 79.1%")
    ax2.fill_between(sub.index, 0, 103, where=sub["Danger_Zone"],
                     color="red", alpha=.12, label="Danger Zone")
    for d, r in sub.iterrows():
        ax2.annotate(f"{r['Entropy_%']:.0f}\n{int(r['Active_Bins'])}b",
                     (d, r["Entropy_%"]), textcoords="offset points",
                     xytext=(0, 7), fontsize=5.5, ha="center", color="#BF360C")
    ax2.set_ylabel("Entropy (%)")
    ax2.set_ylim(0, 103)
    ax2.legend(fontsize=8, loc="lower left")
    ax2.grid(alpha=.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))

    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    print(f"Chart saved: {filename}")
