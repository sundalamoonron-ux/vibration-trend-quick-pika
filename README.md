[![make.fun bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![make.fun rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/sundalamoonron-ux/vibration-trend-quick-pika/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard)
[![make.fun reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/sundalamoonron-ux/vibration-trend-quick-pika/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard)

# Vibration Trend Classification and Onset Estimation

An entry for make.fun's [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) bounty ($20, winner-take-all).

`main.py` (Python 3.13, standard library only) reads one JSON line
`{timestamps, values}` from `MAKEFUN_INPUT_DIR/*.in` and writes one JSON line
`{label, onset_time}` to `MAKEFUN_OUTPUT_DIR/*.out`.

## Method

1. Split inactive "floor" readings from active ones via the largest
   multiplicative gap in the sorted values (the floor is a tight low band).
2. Rules A/B: fewer than 15 active readings, or an active span under 14 days,
   means `insufficient_data`.
3. The best single split on log values (median difference) finds a sustained
   upward departure; the onset is refined with a CUSUM-style walk around
   the split.
4. The post-onset shape decides `sustained_rise` / `step_stable` /
   `spike_recovery`.
5. With no sustained departure, a spike scan runs, then the rule-C tail
   check, otherwise `no_change`.

Dev phase: **8/8 public examples pass** (house checker in the kit).

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

## License

0BSD — see [LICENSE](LICENSE).
