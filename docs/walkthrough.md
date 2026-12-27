# 3-minute walkthrough (spoken script)

*About 430 words, roughly 3 minutes at a relaxed pace. The numbers in bold are worth memorising.*

---

**The problem (30 s).**
"I built a claim-frequency model for motor third-party liability, the kind of model that sits
behind every motor premium. I used the public French MTPL dataset: **678,000 policies**, nine
rating factors, and a claim count with its exposure, meaning how long each policy was covered.
Two things make it hard. Claims are rare: **95% of policies have none**. And exposure varies,
so you have to model claims per policy-year, not claims per row."

**Baseline (30 s).**
"I started where the industry starts, with a Poisson GLM: log link, banded ages, log density,
exposure as the weight. It's fast, about **4 seconds**, and every coefficient is a multiplier an
underwriter can read. It removes **5%** of the deviance of a constant model and has a Gini of
**0.28**."

**Boosting (40 s).**
"Then I trained LightGBM with a Poisson objective and tuned it with Optuna on a validation
split, so the test set was never touched. It reaches a Gini of **0.35** and almost doubles the
deviance explained, to **9.3%**. A paired bootstrap shows the gain is clearly real. I checked
calibration by risk decile, because ranking isn't enough for pricing: the level has to be right
too. In the riskiest decile LightGBM predicts **0.318** claims per year against **0.319**
observed, while the GLM tops out at 0.27."

**The subsampling study (40 s).**
"This is where my PhD comes in: my thesis was on subsampling big data for random forests and
boosting. I retrained the model on 1% to 100% of the data with three sampling schemes and five
seeds each. The winner is balanced sampling: over-represent the claim policies, then reweight
by the inverse sampling rate so the frequency stays unbiased. With **25%** of the data it reaches
**0.336** Gini against **0.343** for all of it, in a quarter of the time. Without the reweighting
the model over-predicts claims **3.6 times**. That's the difference between a trick and a
method."

**Interpretation and fairness (30 s).**
"SHAP shows bonus-malus, vehicle age and driver age drive the model. It also finds interactions
a plain GLM can't express, like fuel type with vehicle age. For fairness, I retrained without
geography. Region alone hides little, because area and density are near-duplicates. But even
with no geography at all, the boosted model still beats the GLM."

**Engineering and what I'd do next (20 s).**
"It's a tested Python package with a CLI, a FastAPI endpoint running in Docker, and CI. Next I'd add
a severity model, monotonic constraints on bonus-malus, and a time-based validation on real
portfolio data. For a reinsurer, the subsampling result is the practical one: it says how much
cedent data you really need to rank a portfolio well."
