# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty
[u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).

`main.py` reads one JSON line per `.in` file from `MAKEFUN_INPUT_DIR`
(default `/input`) — `timestamps` and `values` — and writes one JSON line
per `.out` file to `MAKEFUN_OUTPUT_DIR` (default `/output`) with exactly
`label` and `onset_time`.

Classifier (Python 3.13 stdlib only, deterministic):

- Works in log10 space. Inactive floor readings are found as the largest
  gap in the lower values; isolated single-reading glitches are removed.
- `insufficient_data` per the brief's rules A (fewer than 15 active
  readings), B (active span under 14 days) and C (a clear departure only
  at the very end, 2–5 elevated readings).
- A flat-then-linear changepoint scan catches slow sustained rises that
  cross the departure threshold late; steps are split by a MAD-loss
  changepoint; spikes are detected as multi-day elevated runs that
  recover; brief restart transients are skipped.
- Passes all 8 public dev examples (checked with the kit's checker).
