# claims-frequency-model

Predicting motor-insurance claim frequency per policy on the public French Motor TPL dataset
(freMTPL2freq, 678,013 policies), comparing a Poisson GLM with gradient boosting.

## Quick start
```bash
uv sync
uv run python -m claims_freq.eda      # downloads data once, prints tables, saves figures
uv run pytest
```

## Key EDA findings
- 94.98% of policies have zero claims, so accuracy is meaningless; we use Poisson deviance and Gini.
- Portfolio frequency is 0.1006 claims per policy-year (total claims / total exposure).
  The naive mean of ClaimNb/Exposure is 0.2635, inflated by short policies.
- Bonus-malus is the strongest single factor (0.08 at the best level to 0.38 at the worst).
- Drivers aged 18–21 claim at 0.23, more than twice the average.
- Area and Density carry the same signal (frequency rises with urban density).

![Frequency by factor](reports/figures/frequency_by_factor.png)

## Status
Day 1: scaffold, data loader, EDA. Next: Poisson GLM baseline and evaluation module.
