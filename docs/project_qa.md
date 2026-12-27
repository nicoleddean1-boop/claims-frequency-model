# Interview questions and model answers

All numbers come from code in this repository, run on the fixed test set (169,504 policies)
unless stated.

---

### 1. Walk me through the project in 3 minutes.
See [walkthrough.md](walkthrough.md). Short version:
- **Problem:** predict claims per policy-year on 678k French motor policies.
- **GLM baseline:** Gini 0.28.
- **Tuned LightGBM:** Gini 0.35. Its deviance gain over the GLM has a bootstrap 95% CI of
  [0.024, 0.028], and it stays calibrated in every risk decile.
- **Subsampling study:** balanced, reweighted sampling reaches 0.336 Gini with 25% of the data
  in a quarter of the time.
- **Also:** SHAP interpretation, a geography fairness ablation, and a tested CLI/API/Docker
  package.

### 2. Why this dataset, and what are its limits?
**Why:** it is the standard public benchmark for insurance frequency modelling (used in the
actuarial literature and in scikit-learn's Poisson example). It is real, large (678k policies)
and has exposure, so it raises the true problems: rare events, unequal exposure, categorical
rating factors.

**Limits:**
- One country and one period, with no dates, so drift can't be tested.
- Frequency only, no severity.
- Coarse geography, no driver history beyond bonus-malus, no protected attributes to audit
  fairness directly.
- Claim counts above 4 and exposures above 1 year look like data errors and were capped.

### 3. How did you handle exposure?
- **Target and weight:** frequency (ClaimNb / Exposure) is the target, and Exposure is the
  sample weight in every model and every metric. For a Poisson log-link model this gives the
  same fit as modelling counts with a log(exposure) offset.
- **Why it matters:** the naive average of ClaimNb/Exposure is 0.26, but the true portfolio
  frequency (total claims / total exposure) is 0.10. Short policies with one claim inflate the
  naive figure.
- **Calibration:** the deciles have equal exposure, not equal policy counts.

### 4. Why a random split here but not for time series?
- **Here:** the dataset has no dates, and policies are treated as independent draws from one
  period, so a random split gives an unbiased estimate of performance on similar policies.
- **With time:** you must split by time (train on past years, test on later ones). Otherwise
  you leak future information (inflation, rule changes, claims trends) and overstate
  performance.
- **In my forecasting work** I always validate out of time. That would be the first thing to
  change on real portfolio data.

### 5. Why start with a GLM?
- **It's the industry standard.** Tariffs are filed and explained as GLM relativities.
- **It's fast and stable:** 3.6 s on 508k policies.
- **It's readable:** every coefficient is a multiplier, for example +42% frequency per standard
  deviation of bonus-malus.
- **It sets the bar.** The GBM's extra complexity has to justify itself against it: here a Gini
  of 0.279 vs 0.349.

### 6. Why Poisson and not MSE?
- **The data are counts:** non-negative, mostly zero, with variance rising with the mean. That
  is exactly the Poisson assumption.
- **Log link:** predictions are always positive, and effects are multiplicative, matching how
  tariffs work.
- **Exposure:** weights enter correctly.
- **The problem with MSE:** it assumes constant variance, so it would be dominated by short
  policies with one claim (a frequency of 20 on 0.05 years), and it can predict negative
  frequencies.
- **Same rule for evaluation:** I report Poisson deviance, not MSE.

### 7. Which LightGBM hyperparameters mattered most?
- **fANOVA on the 50 Optuna trials:**
  - `min_child_samples` explains 76% of the variation in validation deviance;
  - `num_leaves` 12%;
  - row/feature subsampling 10% combined;
  - learning rate 2%, because early stopping adapts the number of trees to it.
- **Best model:** small leaves (21 policies) and many of them (228), learning rate 0.021, 839
  trees.
- **Caveat:** the best values sit near the edge of the search range, so a wider search could
  add a little. The top five trials are within 0.0002 deviance of each other.

### 8. How do you know the GBM isn't overfitting?
- **It does fit noise in training:** train deviance 0.499 vs test 0.564.
- **But that doesn't hurt the reported performance:**
  - the number of trees was chosen by early stopping on a validation split;
  - the test set was never used for tuning;
  - test deviance beats the GLM by 0.026, with a bootstrap CI of [0.024, 0.028];
  - calibration holds in every decile, including the top one (predicted 0.318 vs observed
    0.319).
- **The real check is out-of-sample:** in-sample fit is irrelevant for a GBM.

### 9. Is the GBM's gain meaningful, and would you deploy it?
**Statistically, yes:**
- The paired bootstrap of the deviance gain never comes near zero.
- The Gini intervals don't overlap: GLM [0.266, 0.292] vs LightGBM [0.336, 0.360].

**Commercially:** it mainly separates the worst risks better (top decile 0.32 vs 0.27 claims
per year), which protects against adverse selection.

**Would I deploy it as is?** Not directly as the filed tariff. I would:
1. add a monotonic constraint on bonus-malus;
2. validate it out of time;
3. use it either as a challenger model, or to find interactions (fuel × vehicle age, region ×
   age) and add them to the GLM. That keeps a readable tariff and captures much of the gain.

### 10. Why not accuracy? What do Gini and calibration each tell you?
- **Accuracy is useless here:** 95% of policies have no claim, so "predict zero" is 95%
  accurate.
- **Gini measures ranking:** does the model order policies from safe to risky? It's 0 for
  random ranking and higher is better. It's what you need for segmentation and risk selection.
- **Calibration measures level:** within each risk band, do predicted claims match observed?
  It's what you need for setting the price.
- **Results:**
  - LightGBM has Gini 0.349 and every decile within 5.4% of observed;
  - the GLM has Gini 0.279 and is within 8.3%;
  - both errors are within Poisson noise of about ±7.5%.

### 11. High Gini but poor calibration: what's wrong, and is it usable for pricing?
- **What's wrong:** the model ranks well but gets the levels wrong. Typical causes:
  - a shift between training and scoring data (another year, another portfolio);
  - a biased training sample;
  - over-confident extremes from overfitting.
- **I saw it in this project:** the balanced subsample without reweighting has a Gini of 0.336
  (excellent) but predicts 3.6× too many claims.
- **Usable for pricing?** Not directly, since the premiums would be wrong. But the ranking is
  valuable. Recalibrate it (fix the sampling weights, rescale on a holdout, or fit a GLM on the
  model score), then re-check the deciles.

### 12. How much data do you really need, and which sampling method do you recommend?
**Mean test Gini over 5 seeds:**

| Training data | Random | Stratified | Balanced + reweighted |
|---|---|---|---|
| 1% | 0.189 | 0.192 | 0.254 |
| 10% | 0.278 | 0.276 | 0.316 |
| 25% | 0.307 | 0.308 | 0.336 |
| 100% | 0.343 | 0.344 | 0.340 |

- **Recommendation:** balanced sampling with inverse-probability weights. It keeps all the
  information-rich claim policies and thins out the zeros.
  - At 10% of the data it already beats random sampling at 25%.
  - At 25% it is within 0.007 Gini of the full data, in about 5 s instead of about 20 s.
- **Stratifying on claim/no-claim** barely helps: with 25k claim policies, the claim share in a
  random sample is already stable.
- **At 100% balancing has no benefit.** It must duplicate each claim policy about 4 times. I
  also had to split validation by policy so duplicates couldn't leak across the early-stopping
  split.

### 13. Why does this matter for a reinsurer?
- **Assessing cedents:** a reinsurer prices treaties from a cedent's portfolio. Frequency models
  show whether that portfolio is well segmented, and Gini tells you how much hidden risk
  heterogeneity there is.
- **Checking the expected loss:** calibration tells you whether the cedent's expected-loss
  estimate is right.
- **Data volume:** reinsurers see many portfolios in many markets and must decide how much data
  to request and process. The subsampling result says a well-designed sample of claims-rich
  data gets nearly full accuracy at a fraction of the cost.
- **Explainability and fairness:** these matter because reinsurers advise cedents and work
  under EU regulation.

### 14. What does SHAP show that GLM coefficients don't?
- **Non-linear shapes:** for drivers aged 20, LightGBM's partial dependence is 1.41× average vs
  the GLM's 1.11×, because the GLM's bands and linear bonus-malus term smooth it away.
- **Interactions:** the GLM has none, but SHAP finds fuel type × vehicle age, bonus-malus ×
  vehicle age, and Region × driver age.
- **Per-policy explanations:** SHAP values add up exactly to each policy's log prediction, so
  every quote can be explained.
- **Problems:** it exposes the non-monotone bonus-malus curve (bumps near 63 and 73), which I
  would constrain.
- **Ranking (mean |SHAP|):** bonus-malus 0.27, vehicle age 0.17, driver age 0.13, the rest
  0.03–0.07.

### 15. How would you explain the model to a sceptical underwriter?
1. **Start from what they know:** the GLM relativity curves.
2. **Overlay the GBM's partial dependence** on the same axes. For most factors the shapes
   agree, so the model has learned the same rating logic.
3. **Show where they differ, and that the differences are real:** young drivers, the worst
   bonus-malus levels, the top decile (0.32 claims per year predicted and observed).
4. **Show a single quote broken down by SHAP:** "this policy is 40% above average: +25% from
   bonus-malus, +15% from vehicle age…"
5. **Offer a safe deployment path:** use the GBM to find interactions to add to the GLM, or as
   a challenger for referral decisions, not as an unexplained black box.

### 16. Which features could be proxies for protected characteristics, and what did the ablation show?
**Candidate proxies:**
- for ethnic origin and income: geography (Region, Area, Density);
- for gender, which EU law (Test-Achats, effective December 2012) bans in pricing: vehicle
  power and brand, possibly combined with age.

The data has no protected attributes, so I can't measure bias directly.

**Ablation (Gini):**

| Model | All features | Without Region | Without all geography |
|---|---|---|---|
| LightGBM | 0.349 | 0.334 | 0.316 |
| GLM | 0.279 | 0.274 | 0.272 |

- **Area and density are near-duplicates** (Cramér's V 0.79), so dropping Region alone removes
  less than half of the geographic signal.
- **Without any geography, LightGBM still beats the full GLM.**
- **A proper audit** needs a sample with the protected attribute, to test whether predictions
  differ by group after conditioning on risk.

### 17. How would someone else run and test it?
- **Install and test:** clone, `uv sync`, then `uv run pytest`. 33 tests on synthetic data
  check shapes, no NaNs, deviance ≥ 0, that the models beat the constant baseline, sampling
  weights, and that the API returns a positive frequency. They run in about 2 s with no
  download.
- **Train and evaluate:** `uv run claims-freq train` downloads the data once and saves models;
  `uv run claims-freq evaluate` scores them.
- **Settings:** `configs/config.yaml`, with fixed seeds everywhere.
- **API:** `uvicorn claims_freq.api:app`, then POST a policy to `/predict`. Pydantic rejects
  invalid inputs (e.g. driver age 12, unknown region) with HTTP 422.
- **CI:** GitHub Actions runs ruff and pytest on each push.
- **Docker:** the Dockerfile packages the API with the trained models. I built and ran it on
  my Mac, and the container returned exactly the same prediction as the local run.

### 18. Did you use AI tools to write the code, and how did you check their output?
Yes. I used Claude Code as a pair programmer for the implementation, and I set the design and
the rules in a written instructions file: fixed seeds, no invented numbers, tests before every commit, the
test set untouched during tuning. Checking caught real errors:
- **Reweighting bias.** The balanced-sampling recalibration multiplied by exposure twice; a
  sanity check of predicted vs observed claims on each data split exposed it.
- **Leakage.** At 100% data, duplicated claim policies leaked across the early-stopping split.
  The model ran to 5,000 trees with worse test Gini, and fixing the split by policy brought it
  back to about 700 trees.
- **Lint.** Lint errors slipped into one commit because pre-commit only checks tracked files.

Beyond fixing those, I verify output by:
- hand-checking key numbers (the constant model equals total claims / total exposure;
  calibration deciles sum to the 9,003 test claims);
- checking our deviance against scikit-learn's implementation;
- comparing against known benchmark results for this dataset;
- reading every diff.
