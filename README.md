# claims-frequency-model

Predicting how many motor-insurance claims a policy will produce per year, on the public French
Motor Third-Party Liability dataset. A Poisson GLM, the industry standard, is compared with
gradient boosting (HistGradientBoosting and Optuna-tuned LightGBM). The project also includes a
subsampling study on how much data the boosted model really needs, SHAP interpretation, a
fairness ablation, and a tested CLI, API and Docker image.

**Live demo:** https://claims-frequency-model.streamlit.app/ — price a policy with sliders,
compare the GLM and LightGBM predictions, and see a SHAP breakdown of why. If the app has
been asleep, the first visit retrains the models (1–2 minutes).

## Problem
An insurer prices a policy from its **expected claim frequency** (claims per policy-year) and
expected claim severity. This project models frequency. The target is rare (95% of policies
have no claim) and observed over different lengths of cover (*exposure*), so it calls for count
models, exposure weighting and ranking/calibration metrics, not accuracy.

## Data
[freMTPL2freq](https://www.openml.org/d/41214) (OpenML 41214): 678,013 policies, 9 rating
factors (driver age, vehicle age/power/brand/fuel, bonus-malus, area, population density,
region), claim count and exposure. Claim counts are capped at 4 and exposure at 1 year.
There is one fixed random split, 75% train (508,509) and 25% test (169,504), with seed 0.

- 94.98% of policies have zero claims.
- Portfolio frequency is **0.1006** claims per policy-year (total claims / total exposure). The
  naive mean of ClaimNb/Exposure is 0.2635, inflated by short policies.

## Approach
| Step | What | Module |
|---|---|---|
| Baselines | Constant mean, and a Poisson GLM on one-hot factors, age bands, log density and capped bonus-malus. Both are trained on ClaimNb/Exposure with weight = Exposure. | `features.py`, `model.py` |
| Boosting | HistGradientBoosting (Poisson), then LightGBM (Poisson) tuned with Optuna: 50 trials, early stopping on a validation split carved from train. | `gbm.py` |
| Evaluation | Exposure-weighted Poisson deviance, Lorenz curve + Gini, calibration by predicted-risk decile, and paired-bootstrap 95% intervals. | `evaluate.py` |
| Subsampling | 1–100% of the training data × {random, stratified, balanced+reweighted} × 5 seeds. | `subsample.py` |
| Interpretation | Exact TreeSHAP, interactions, and partial dependence against the GLM relativities. | `interpret.py` |
| Fairness | Retrain without Region, then without all geography; measure proxy strength. | `fairness.py`, `MODEL_CARD.md` |
| Engineering | YAML config, CLI, FastAPI service, Dockerfile, GitHub Actions CI. | `cli.py`, `api.py` |
| Demo | Streamlit app: price a policy with sliders, see both models' predictions and a SHAP breakdown of why. | `app.py` |

## Results (fixed test set)
| Model | Test deviance ↓ | D² | Gini ↑ [95% CI] | Claims predicted / observed | Train time |
|---|---|---|---|---|---|
| Constant mean | 0.6219 | 0.000 | 0.005 | 1.005 | 0.02 s |
| Poisson GLM | 0.5902 | 0.051 | 0.279 [0.266, 0.292] | 1.003 | 3.6 s |
| HistGradientBoosting | 0.5702 | 0.083 | 0.333 [0.320, 0.344] | 1.009 | 2.5 s |
| **LightGBM (tuned)** | **0.5641** | **0.093** | **0.349 [0.336, 0.360]** | 1.005 | 13 s |

- **LightGBM beats the GLM on deviance.** The paired-bootstrap 95% interval for the gain is
  [0.024, 0.028], well clear of zero.
- **Its top risk decile is priced accurately:** predicted 0.318 vs observed 0.319 claims per
  year. The GLM's top decile only reaches 0.265.
- **All three fitted models are calibrated.** LightGBM is within 5.4% of observed in every decile;
  across all three models the worst decile is within 8.3% (the GLM), about the size of the Poisson noise.

![Lorenz curves](reports/figures/lorenz_curves.png)
![Calibration](reports/figures/calibration_deciles.png)

### How much data is needed? (subsampling, Gini averaged over 5 seeds)
| Training data | Random | Stratified | **Balanced + reweighted** | Time (balanced) |
|---|---|---|---|---|
| 1% | 0.189 | 0.192 | **0.254** | 0.5 s |
| 10% | 0.278 | 0.276 | **0.316** | 2.4 s |
| 25% | 0.307 | 0.308 | **0.336** | 5.1 s |
| 100% | 0.343 | 0.344 | 0.340 | ~20 s |

- **Balanced sampling:** keep claim policies at 20% of the sample (instead of 5%), then weight
  each row by the inverse of its sampling rate so the frequency level stays unbiased.
- **Payoff:** with 25% of the data it gets within 0.007 Gini of the full-data model in a quarter
  of the time.
- **The weights are essential:** without them, the model predicts 3.6× too many claims.

![Subsampling](reports/figures/subsampling_tradeoff.png)

### What the model learned
- **Most important features** (mean |SHAP|): bonus-malus 0.27, vehicle age 0.17, driver age
  0.13, then Region, power, density and brand at about 0.07 each.
- **Young drivers:** LightGBM rates 20-year-olds at 1.41× average, against the GLM's 1.11×. The
  GLM's age bands and its linear bonus-malus term blur this effect.
- **Interactions the GLM cannot express:** fuel type × vehicle age, bonus-malus × vehicle age,
  and Region × driver age.
- **Bonus-malus curve:** LightGBM's is not monotone (bumps at 63 and 73). Before production use
  I would add a monotonic constraint.

![Partial dependence](reports/figures/pdp_glm_vs_lgbm.png)

### Fairness (geography ablation)
| Model | All features | Without Region | Without Region, Area, Density |
|---|---|---|---|
| GLM Gini | 0.279 | 0.274 | 0.272 |
| LightGBM Gini | 0.349 | 0.334 | 0.316 |

- Area and density are near-duplicates: Cramér's V = 0.79. So removing Region alone leaves most
  of the geographic signal in place.
- See [MODEL_CARD.md](MODEL_CARD.md) for discussion.

## How to run

### First-time setup on a Mac
Tested on an Apple-silicon iMac.
1. **Install uv:**
   ```zsh
   curl -LsSf https://astral.sh/uv/install.sh | sh
   source $HOME/.local/bin/env
   ```
2. **Install libomp** (the OpenMP runtime LightGBM needs on macOS). Without it, the tests fail
   with `Library not loaded: @rpath/libomp.dylib`. This needs [Homebrew](https://brew.sh); then:
   ```zsh
   brew install libomp
   ```
3. **Get the code.** Either `git clone` (requires git, from Apple's Command Line Tools), or on GitHub click **Code → Download ZIP**, unzip it,
   and `cd ~/Downloads/claims-frequency-model-main`.

### Commands
```bash
uv sync                                     # install (Python 3.12, uv)
uv run pytest                               # 34 tests on synthetic data, ~2 s, no download
uv run claims-freq train                    # downloads data once, fits and saves models/ (~20 s)
uv run claims-freq evaluate                 # scores saved models on the test set
uv run python -m claims_freq.evaluate       # full evaluation + bootstrap + figures (~90 s)
uv run python -m claims_freq.gbm --tune     # re-run the Optuna search (~20 min)
uv run claims-freq experiment [--quick]     # subsampling grid (~25 min; --quick ~1 min)
uv run claims-freq interpret                # SHAP + partial dependence (~1 min)
uv run claims-freq fairness                 # geography ablation (~2 min)

uv run claims-freq app                      # interactive demo in the browser (after `train`)
uv run uvicorn claims_freq.api:app --port 8000     # API: GET /health, POST /predict
docker build -t claims-freq . && docker run -p 8000:8000 claims-freq   # after `train`
```
- **Settings:** all live in `configs/config.yaml`. Every result uses fixed seeds.
- **CI:** each push runs ruff and pytest (`.github/workflows/ci.yml`).
- **Docker:** built and run on macOS (Apple silicon, Docker Desktop). The containerised API
  returns the same prediction as the local run to every digit (0.09165… claims per year for
  the example policy in `api.py`).

## Limits
- **One country, one period.** These are French policies from a single year. There is no time
  dimension, so a random split is fine here but says nothing about drift.
- **Frequency only.** Severity (claim cost) is not modelled, so this is not a full premium.
- **Coarse geography, no driver history.** Region and density are the only location variables,
  and there is no claims history beyond the bonus-malus score.
- **Light tuning.** The 50-trial search ended at the edge of its range for `min_child_samples`
  and `num_leaves`.
- **Small effects need care.** Effects for rare levels (some brands, new cars) rest on few
  policies, as the confidence intervals show.
