# P.R.I.M.E. dialogue for PS5

Date: December 10, 2026. Assistant: Codex.

At the owner's request, Codex prepared both prompts and answered them for this appendix. Round 1 reproduces the supplied prompt. Round 2 adapts it to the executed notebook. These are complete, self-directed questions and answers prepared in this chat. The numerical results come from the existing executed analysis.

## Round 1 — Original prompt

> [Prep] Act as a data scientist who has deployed uplift models for
> retention targeting and has seen them fail.
>
> [Request] I have a churn model and simulated data where the true
> response to a discount is heterogeneous and uncorrelated with churn
> risk, and the discount was given at random to half the customers.
> Implement a two-model uplift estimator (a T-learner) -- separate
> models for treated and control, differenced -- and a single-model
> S-learner alternative -- one model with the discount as a feature,
> scored with it switched on and off -- then produce a Qini curve
> comparing both against targeting by predicted churn risk.
>
> [Iterate] scikit-learn and numpy. Reuse my feature matrix and my
> recorded true uplift so I can score the estimators against truth.
>
> [Mechanism Check] Explain what data an uplift model REQUIRES that a
> churn model does not, and why fitting one on purely observational
> data does not solve the identification problem I described.
>
> [Evaluate] On my data, how much better is uplift targeting than risk
> targeting, and do the two estimators recover the true
> heterogeneity or just noise?

### Round 1 — Codex answer

Use positive uplift to mean a reduction in churn. Fit both learners on training customers from the randomized experiment. The T-learner estimates churn separately in the control and treatment arms and subtracts treated risk from control risk. The S-learner fits a single model with the offer indicator and predicts each customer twice with that indicator set to zero and then one. A flexible model can represent interactions between assignment and customer features. Regularization or tree split rules can still suppress weak treatment signals.

This implementation assumes NumPy, data frames with aligned row order and a factory that returns a fresh preprocessing-and-classifier pipeline. Train the S-learner's pipeline with the assignment column included. The risk model continues to exclude assignment.

```python
import numpy as np

def estimate_uplift(X_train, y_train, assignment, X_test, make_pipe):
    assignment = np.asarray(assignment)
    y_train = np.asarray(y_train)
    control = assignment == 0
    treated = assignment == 1
    t0 = make_pipe(False).fit(X_train.iloc[control], y_train[control])
    t1 = make_pipe(False).fit(X_train.iloc[treated], y_train[treated])
    t_score = t0.predict_proba(X_test)[:, 1] - t1.predict_proba(X_test)[:, 1]

    s = make_pipe(True).fit(X_train.assign(discount=assignment), y_train)
    s_score = (
        s.predict_proba(X_test.assign(discount=0))[:, 1]
        - s.predict_proba(X_test.assign(discount=1))[:, 1]
    )
    return t_score, s_score

def centered_qini(score, assignment, churn, propensity=0.5):
    d = np.asarray(assignment)
    retained = 1 - np.asarray(churn)
    benefit = d * retained / propensity - (1 - d) * retained / (1 - propensity)
    order = np.argsort(-np.asarray(score), kind="stable")
    depth = np.arange(len(order) + 1) / len(order)
    gain = np.r_[0.0, np.cumsum(benefit[order])] / len(order)
    return depth, gain - depth * benefit.mean()
```

Plot the same Qini calculation for risk, T and S on the untouched test customers. A zero line represents the expected centered gain under random ranking. Use observed churn and assignment to construct the curve. In a separate truth evaluation, rank the same test customers, sum recorded true uplift in each selected group, and multiply the sum by retained-customer value. Subtract the offer cost for every customer selected.

Randomized assignment and outcomes support arm comparisons within the eligible population. The analysis also needs overlap, consistent treatment and outcome definitions, and a setting without material interference. For observational offers, unmeasured customer intent can influence both assignment and churn. Predictive fit does not identify or remove that confounding.

The first prompt does not specify the project objects, scoring depth, business inputs, or reference for deciding whether the scores recover heterogeneity. Those choices affect the numerical answer. Specify them before interpreting the test output.

## Round 2 — Revised prompt

> [Prep] Act as a data scientist evaluating a randomized churn-discount experiment for a growth lead. Evaluate ranking, effect-size accuracy, and business value separately.
>
> [Request] Adapt the T-learner and S-learner to my executed notebook. Use the 4,800 training customers for fitting and the untouched 1,600 test customers for evaluation. The 1,600 calibration rows are reserved for the risk model. Use `X_train` and `X_test`, containing `tenure_months`, `sessions_30d`, `support_tickets`, `monthly_fee`, `risk_segment`, and `discount_segment`. Use `train.discount` and `test.discount` for assignment, `y_train` and `y_test` for observed churn, `test.true_uplift` only for truth evaluation, and `risk_score` for the frozen risk baseline.
>
> [Iterate] Reuse `cp.build_pipeline` and the notebook's fixed random forest settings. Include `discount` only in the S-learner inputs. Compute control minus treated churn probabilities. For Qini, take benefit to be `1 - churn`, use the known assignment propensity of 0.5, and keep any negative parts of the curves. Evaluate the truth separately. Use the fixed 10% targeting depth, a $12 cost per offer and $240 in retained revenue per expected save.
>
> [Mechanism Check] Explain how the randomized assignment identifies uplift and why a calibrated risk model trained on mixed treatment arms has a different target. Explain what a ranking improvement can establish when individual uplift RMSE is worse than a constant-effect baseline.
>
> [Evaluate] Use the executed `uplift_metrics.csv`, `uplift_policy_values.csv`, and `uplift_segment_recovery.csv`. Report expected saves, net value and net advantage versus risk, with paired bootstrap intervals. Compare each learner's true uplift RMSE with the constant training-ATE predictor. State whether either learner produced a profitable top-decile policy.

### Round 2 — Codex answer

The notebook fits each T-learner model on its own training arm and fits the S-learner on all training rows with `discount` added as a feature. Both use the shipped pipeline so the imputer, scaler, and encoder are fitted with the corresponding training rows. The S-learner toggles assignment on the same held-out features. For both learners, positive scores mean the predicted offer reduces churn. Neither fitting procedure uses recorded uplift or test outcomes.

The empirical Qini curve uses the inverse-propensity benefit `2 * discount * (1 - churn) - 2 * (1 - discount) * (1 - churn)`. It subtracts the expected gain at each depth under random ranking and divides by the number of test customers. The empirical Qini areas are 0.0255 for the T-learner and 0.0262 for the S-learner. The small difference should be read alongside the noisy curves and the truth-based fixed-depth evaluation.

At a depth of 10%, each rule selects 160 test customers and spends $1,920 on offers. Expected saves sum the known probability reductions among the selected customers.

| Rule | Expected saves | Expected net value | Net advantage versus risk | Paired 95% bootstrap interval |
|---|---:|---:|---:|---:|
| Churn risk | 2.975 | −$1,206 | — | — |
| T-learner | 6.350 | −$396 | +$810 | [$612, $1,074] |
| S-learner | 5.875 | −$510 | +$696 | [$468, $912] |
| Truth oracle | 12.000 | +$960 | +$2,166 | — |

The intervals describe test-customer resampling with frozen scores. They omit uncertainty from fitting new learners. The oracle uses true uplift and serves as a simulation benchmark.

The true-uplift RMSE is 0.0712 for the T-learner and 0.0355 for the S-learner. Both exceed the constant training-ATE predictor's 0.0329. Their Spearman correlations with truth are positive, at 0.211 and 0.135. The learners pick more responsive customers than risk targeting, yet their effect sizes remain noisy. For example, the S-learner's mean prediction for the responsive segment is 2.37 percentage points, compared with the planted 7.50-point effect. Both learner-based policies have negative expected net value at 10%, so these results support further randomized validation before deployment.

Under random assignment, churn differences across treatment arms identify average offer effects for customers with comparable pre-offer characteristics. The calibrated risk model instead targets churn averaged over experimental assignment, `0.5 * p0(X) + 0.5 * p1(X)`. The decision to offer a discount needs the difference `p0(X) - p1(X)`.

## Changes from Round 1 to Round 2

- Added the exact notebook objects and split sizes so the implementation uses the intended training and evaluation rows.
- Specified the outcome, effect direction, known propensity and centered Qini convention to keep churn reduction positive and make curves comparable.
- Restricted recorded truth to evaluation so neither learner is fitted on its answer key.
- Fixed depth, costs and revenue assumptions to compare policies on the same economic terms.
- Added paired value intervals, a constant-effect RMSE benchmark and segment diagnostics to distinguish policy ranking from effect-size accuracy.
- Kept both negative learner net values and avoided choosing a winning learner from the small Qini-area difference.

The implementation and supporting results are in [Task 4.1 of the executed notebook](Econ_5200_PS5.ipynb).
