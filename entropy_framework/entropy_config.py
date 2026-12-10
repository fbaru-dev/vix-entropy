class EntropyConfig:
    START_DATE = "2025-12-02"
    END_DATE = None  # inclusive
    ENTROPY_WINDOW = 21
    ENTROPY_THRESHOLD = 65
    VIX_THRESHOLD = 22
    NYSE_FILTER = True
    INCLUDE_SPX = True
    QUADRANT_LOOKBACK = 40
    CASE_START = None
    CASE_END = None
    OUTPUT_DIR = "."
    SHOW_PLOTS = True
