# Model card: motor TPL claim-frequency model (LightGBM, Poisson)

## Intended use
- **What it estimates:** the expected number of third-party-liability claims per policy-year
  for French private motor policies, as one input to technical pricing alongside a severity
  model.
- **Who it's for:** pricing analysts and actuaries, as a challenger to an existing GLM.
- **Not for:**
  - automated individual decisions without human review;
  - other countries, lines of business or periods without revalidation;
  - severity or total-premium estimation on its own.

## Data
- **Source:** freMTPL2freq (OpenML 41214, public), 678,013 policies observed over one period.
- **Features:** driver age, vehicle age/power/brand/fuel, bonus-malus, area code, population
  density of the home town and region.
- **No protected attributes:** there is no gender, nationality or ethnicity in the data.
- **Preprocessing:** claim counts capped at 4, exposure at 1 year.
- **Split:** random 75/25 train/test with seed 0. All tuning used a validation split carved from
  train; the test set was used only for final scoring.

## Metrics (test set, 169,504 policies)
| | Poisson GLM | LightGBM |
|---|---|---|
| Exposure-weighted Poisson deviance | 0.5902 | 0.5641 |
| Deviance explained vs constant (D²) | 5.1% | 9.3% |
| Gini (ranking) [95% bootstrap CI] | 0.279 [0.266, 0.292] | 0.349 [0.336, 0.360] |
| Predicted / observed total claims | 1.003 | 1.005 |
| Worst decile calibration error | 8.3% | 5.4% |

Each risk decile holds about 700 claims, so pure Poisson noise is about ±7.5%. Both models'
calibration errors are within or close to that noise.

## Fairness and compliance
**EU gender-neutral pricing.** The Test-Achats ruling of the EU Court of Justice (C-236/09,
March 2011, effective 21 December 2012) bans gender as a rating factor in EU insurance pricing.
This dataset has no gender column, but that does not make the model gender-neutral. Rating
factors correlated with gender, such as vehicle power, brand and possibly age × power
patterns, can reintroduce it indirectly. Checking for this needs data that contains the
protected attribute (for example a held-out audit sample).

**Geography as a proxy.** Location is a legitimate and powerful rating factor, but it
correlates with characteristics that may not be used, such as ethnic origin or income.

*How strongly the geographic features encode each other (Cramér's V, 0 = unrelated,
1 = identical):*

| Pair | Cramér's V |
|---|---|
| Area vs Density decile | 0.79 |
| Region vs Area | 0.32 |
| Region vs Density decile | 0.24 |

*Ablation, retraining without the features:*

| Model | Gini, all | Without Region | Without Region, Area, Density | Deviance change (all geo removed) |
|---|---|---|---|---|
| GLM | 0.279 | 0.274 (−0.004) | 0.272 (−0.007) | +0.0005 |
| LightGBM | 0.349 | 0.334 (−0.016) | 0.316 (−0.034) | +0.0098 |

**Reading of the ablation:**
- **Geography matters more to LightGBM than to the GLM.** LightGBM uses it in interactions,
  notably Region × driver age.
- **Removing Region alone is not a fix.** It removes less than half of LightGBM's geographic
  signal (−0.016 of −0.034 Gini), because Area and Density carry much of the same information.
- **The non-geographic model still wins.** Without any geography, LightGBM (0.316) still beats
  the full GLM (0.279).

## Limits and risks
- **Stability:** there is no time dimension in the data, so stability over time and under
  inflation or regulation changes is untested.
- **Bonus-malus effect:** LightGBM's learned effect is not monotone (bumps near 63 and 73). For
  pricing, impose a monotonic constraint or smooth it.
- **Sparse levels:** effects for brand-new vehicles and rare brands rest on few claims. The GLM's
  2.9× relativity for vehicle age 0 is likely a data artefact (short exposures on new cars).
- **Overfitting:** the train/test gap is large (deviance 0.499 vs 0.564). Early stopping and the
  held-out test protect the reported numbers, but in-sample fit must never be used to judge the
  model.
- **Interpretability:** the model is explained with SHAP and partial dependence, not a simple
  relativity table. Underwriters and regulators may still require a GLM for the filed tariff,
  with the GBM used to find missing interactions.
