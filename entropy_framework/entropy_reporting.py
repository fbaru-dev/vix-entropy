import pandas as pd
from .entropy import _quadrant_name

def print_current_regime(df):
    r = df.iloc[-1]
    print(f"\n{'='*58}")
    print(f"CURRENT MARKET REGIME  —  {r.name.date()}")
    print(f"{'='*58}")
    print(f"VIX            : {r['VIX']:.2f}")
    print(f"Entropy        : {r['Entropy_%']:.1f}%")
    print(f"Active bins    : {int(r['Active_Bins'])}/6")
    print(f"Regime         : {r['Regime']}")
    print(f"Danger Zone    : {'YES' if r['Danger_Zone'] else 'No'}")
    print(f"{'='*58}")
    print(f"Danger Zone days in last 30 sessions: "
          f"{int(df['Danger_Zone'].tail(30).sum())}")


def print_danger_zone_periods(df):
    print("\n--- Danger Zone periods ---")
    periods = []
    start = previous = None
    count = 0
    for date, active in df["Danger_Zone"].items():
        if active:
            if start is None:
                start = date
            previous = date
            count += 1
        elif start is not None:
            periods.append((start, previous))
            print(f"  {start.date()} -> {previous.date()} ({count} sessions)")
            start, count = None, 0
    if start is not None:
        periods.append((start, previous))
        print(f"  {start.date()} -> {previous.date()} ({count} sessions)")
    if not periods:
        print("  None found.")
    return periods


def print_date_range(df, start_date, end_date):
    """Day-by-day table for a chosen window."""
    sub = df.loc[(df.index >= pd.Timestamp(start_date)) &
                 (df.index <= pd.Timestamp(end_date))]
    if sub.empty:
        print(f"No data between {start_date} and {end_date}.")
        return sub

    print("\n" + "=" * 92)
    print(f"DATE-BY-DATE  {start_date} -> {end_date}")
    print("=" * 92)
    print(f"{'Date':<13}{'VIX':>7}{'Entropy%':>10}{'Bins':>6}"
          f"{'EffReg':>8}{'DZ':>5}  Regime")
    print("-" * 92)
    for date, r in sub.iterrows():
        print(f"{date.strftime('%Y-%m-%d'):<13}"
              f"{r['VIX']:>7.2f}{r['Entropy_%']:>10.1f}"
              f"{int(r['Active_Bins']):>6}{r['Perplexity']:>8.2f}"
              f"{'YES' if r['Danger_Zone'] else '-':>5}  {r['Regime']}")
    print("-" * 92)
    dz = int(sub["Danger_Zone"].sum())
    print(f"Sessions: {len(sub)}   Danger Zone: {dz} ({dz/len(sub)*100:.0f}%)")
    print("=" * 92)
    return sub


def quadrant_occupancy(df, h_threshold=65, vix_threshold=22):
    """How much time the market spends in each quadrant, and what SPX did."""
    data = df.copy()
    data["Quadrant"] = [
        _quadrant_name(v, h, h_threshold, vix_threshold)
        for v, h in zip(data["VIX"], data["Entropy_%"])
    ]

    print("\n" + "=" * 72)
    print("QUADRANT OCCUPANCY")
    print("=" * 72)
    print(f"{'Quadrant':<42}{'Sessions':>10}{'Share':>9}{'Mean VIX':>11}")
    for q, grp in data.groupby("Quadrant"):
        print(f"{q:<42}{len(grp):>10}{len(grp)/len(data)*100:>8.1f}%"
              f"{grp['VIX'].mean():>11.2f}")
    print("=" * 72)
    return data
