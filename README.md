# VIX Shannon Entropy Monitor
##  [Fabio Baruffa](https://fabiobaruffa.com) — The Quantitative Edge

Independent research extension for Market Regime Framework. Copy the files into the existing repository without replacing its existing modules. Append this documentation or link to it from the root README. Install the existing requirements and the additional dependencies:

[![Blog](https://img.shields.io/badge/Blog-The%20Quantitative%20Edge-185FA5)](https://fabiobaruffa.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Installation

```bash
pip install -r requirements.txt -r requirements-entropy.txt
python run_entropy_analysis.py
```

Edit `regime_framework/entropy_config.py` to configure the date range (inclusive), 21-session window, entropy threshold (65%), VIX threshold (22), NYSE filter, SPX context, output directory and chart display. The first 21 closes are warm-up; start earlier if necessary. Set CASE_START and CASE_END for an optional detailed case study.

## Method

CBOE VIX closes are filtered to NYSE sessions. Daily point changes are assigned to six fixed bins with edges -infinity, -4, -2, 0, 2, 4, infinity. Normalized Shannon entropy is `-100 * sum(p * log2(p)) / log2(6)` over the trailing window. Perplexity is `2 ** (H_percent / 100 * log2(6))`. Danger Zone is entropy at or above the configured threshold and VIX at or below its threshold. High entropy (80% or higher) takes precedence in the textual regime label, but does not suppress the independent Danger Zone flag.

The four quadrants combine high/low entropy and high/low VIX. They are descriptive states, not validated forecasts. Fixed-width bins make entropy sensitive to magnitude as well as dispersion; entropy ignores temporal ordering and does not establish trend direction. The thresholds are research hypotheses, not proven trading rules. Any calibration must use training data only. Values at close T may only be used for subsequent execution. Missing sessions can distort changes; inspect source coverage before backtesting.

## Outputs

- entropy_results.csv: VIX, entropy, active bins, perplexity, optional SPX, regime, Danger Zone, quadrant.
- entropy_quadrant_occupancy.csv: session counts, mean VIX, fractions.
- entropy_regimes.png and entropy_quadrant.png: 300 dpi charts.
- entropy_zoom.png: optional case study.

## Library usage

```python
from regime_framework.entropy import analyze_market_entropy, compute_entropy
result = analyze_market_entropy(start="2015-01-01")
```

Existing three-signal strategy, backtest and position sizing are unchanged. No entropy trading rule or backtest is introduced. Test with `python -m unittest discover -s tests -p test_entropy.py`.
