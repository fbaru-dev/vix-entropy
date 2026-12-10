import io
import pandas as pd
import requests

CBOE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"

def get_vix_data(start="2025-01-01", end=None, nyse_filter=True):
    """Download CBOE VIX daily closes, optionally filtered to NYSE sessions."""
    print("Downloading VIX from CBOE...")
    resp = requests.get(CBOE_URL, timeout=20)
    resp.raise_for_status()

    df = pd.read_csv(io.StringIO(resp.text))
    df.columns = df.columns.str.strip()
    df["DATE"] = pd.to_datetime(df["DATE"])
    df = df.set_index("DATE").sort_index()

    close = df["CLOSE"].dropna()
    close.index = pd.DatetimeIndex(close.index)
    close.name = "VIX"

    start_ts = pd.Timestamp(start)
    end_ts   = pd.Timestamp(end) if end else pd.Timestamp.today()
    close    = close.loc[(close.index >= start_ts) & (close.index <= end_ts)]

    if close.empty:
        raise ValueError("No VIX observations in requested period")
    if nyse_filter:
        n_before = len(close)
        import pandas_market_calendars as mcal
        nyse     = mcal.get_calendar("NYSE")
        schedule = nyse.schedule(start_date=str(close.index[0].date()),
                                 end_date=str(close.index[-1].date()))
        tdays = mcal.date_range(schedule, frequency="1D")
        tdays = pd.DatetimeIndex([d.date() for d in tdays])
        close = close[close.index.isin(tdays)]
        print(f"  NYSE filter removed {n_before - len(close)} non-trading days")

    if close.empty:
        raise ValueError("No VIX sessions after filtering")
    print(f"  {len(close)} sessions  "
          f"{close.index[0].date()} -> {close.index[-1].date()}")
    return close


def get_spx_data(start, end=None):
    """
    S&P 500 closes, for context only.
    """

    print("Downloading SPX from Yahoo Finance...")
    import yfinance as yf
    end = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d") if end else None
    raw = yf.download("^GSPC", start=start, end=end, progress=False,
                          auto_adjust=False)
    close = raw["Close"]
    if hasattr(close, "columns"):          # recent yfinance MultiIndex
        close = close.iloc[:, 0]
    close = close.dropna()
    close.index = pd.DatetimeIndex([d.date() for d in close.index])
    close.name = "SPX"
    return close
