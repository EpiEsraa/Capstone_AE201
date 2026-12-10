# Wadi Fitness Clubs: which memberships ending next month will lapse

A ranked call list for Wadi's retention team. Each month the model scores the memberships ending next month, and the team calls the highest-risk fifth with an offer.

*AE-201 capstone. The data are synthetic and the organisation is fictional; no row describes a real person. All code is in `wadi_capstone.ipynb`, built on the course's capstone demo.*

## 1. Framing

- **Decision:** each month the retention team calls members whose membership ends the following month and makes them an offer. It can call at most **20% of each month's expiring memberships**.
- **Target, unit, moment:** `lapsed` (1 = not renewed). One row is **one membership expiry**. The prediction is made **before the expiry month (30 days before `period_end`)**, when that month's call list is built. Members repeat: there are 2,936 members across 12,000 rows.
- **Population:** every expiring membership can be scored a month ahead, so all 12,000 rows are eligible and none are excluded.
  - Development: January 2025 – February 2026 (9,467 rows, lapse rate 22.4%).
  - Test: March – June 2026 (2,533 rows).
- **Costs** (from `datasets.json`): a call costs SAR 25 and keeps a would-be leaver one time in four; a lapse loses SAR 600. A call to a would-be leaver is worth 0.25 × 600 = SAR 150, so **a call pays when the probability of lapse is above 25 / 150 = 1/6 (0.167)**. Savings are reported in SAR per expiring membership against calling nobody.
- **Columns left out, and why:**
  - `exit_survey_score` is recorded after the member leaves (leak, section 4).
  - `member_lapse_rate` is the member's lapse rate over all periods, later ones included (leak, section 4). It is replaced by three history features built from periods already ended at the moment.
  - `row_id` and `member_id` are identifiers; `period_end` and `month` are used only for splitting.
  - `age` is left out for **data minimisation**: a retention offer does not need it, and it is mostly unrecorded at one club (WADI-A, 54% missing against 5–7% elsewhere).
  - **Assumption:** visits, complaints, tenure and price are taken to be measured at the moment. The data do not say which 30 days `visits_last_30d` covers; if it were the last 30 days of the period, it would be a further leak.

## 2. Baseline

Mean over the four validation folds (section 3). Decision score: expected SAR saved per expiring membership with the monthly 20% call limit.

| Baseline | Ranking score (average precision) | Decision score (SAR per membership) |
|---|---|---|
| No action | 0.230 (the prevalence) | 0.00 |
| Low-visits rule: call members with 5 or fewer visits in the last 30 days, up to 20% a month | **0.407** (ROC AUC 0.722) | **8.63** |

The rule reaches 40% of lapses (recall 0.396) using 20% of calls.

## 3. Pipeline and validation

- **Preparation:** one scikit-learn `Pipeline` per model, fitted on each fold's training rows only.
  - Numeric columns: median imputation with missing-value indicators, then scaling (linear model only).
  - `club`, `plan`, `joined_channel`, `payment_method`: most-frequent imputation, then one-hot encoding.
  - Nine supplied columns plus three history features become 30 model inputs after encoding.
- **History features:** the member's number of earlier periods, their smoothed lapse rate and the days since the last one ended. They count **only periods that had ended by the moment**. A quarter (27%) of a member's consecutive periods are less than 30 days apart, so "earlier rows" is not the same as "known outcomes".
- **Leakage test (time-travel test, Lab 1.4):** flip every outcome from October 2025 on, drop the last three months, and recompute. Features of rows scored before October must not move.
  - The history features pass: largest change 0.0.
  - `member_lapse_rate` fails: largest change 1.0.
- **Validation scheme:** **time-ordered**. Four expanding folds by month (`TimeSeriesSplit`, `gap=1`), each validating on two months: Jul–Aug, Sep–Oct and Nov–Dec 2025, then Jan–Feb 2026.
  - Why time-ordered: the model will score next month's memberships from the past. Random folds would also hide the change in the monthly plan from November 2025.
  - Why the one-month gap: when a month's list is built, the current month's periods have not ended, so their labels do not exist yet.
  - Returning members appear on both sides (member overlap 74–87%), as they will in use; identifiers are not inputs. First-period members are reported separately in section 7.
- **Test block:** March – June 2026 (2,533 rows), scored once, after the model, features and threshold were frozen (9 December 2026).
  - Disclosure: an earlier version of this project used a different split, and in that version I scored April – June 2026 on 8 December. The move to the course demo's design was made to follow the course template, not in response to those results.

## 4. Leakage audit

Logistic regression on the four time-ordered folds, mean over folds.

| Leak | How it was found | Score before | Score after |
|---|---|---|---|
| `exit_survey_score`: recorded after the member leaves | Crosstab with the target: non-zero for all 2,116 lapsed development rows and none of the 7,351 renewed ones. A survey at exit cannot exist a month before the period ends. | ROC AUC 1.000; AP 1.000 | ROC AUC 0.912; AP 0.781 |
| `member_lapse_rate`: the member's rate over all periods, later ones included | For the 770 members with one record, it equals the member's own outcome in 100% of rows. It equals `groupby(member_id).lapsed.mean()` over the whole table on 100% of rows. It fails the time-travel test (1.0). | ROC AUC 0.912; AP 0.781 | ROC AUC 0.779; AP 0.522 |
| *(Rebuild)* the member's past, honestly | History from periods ended by the moment only; passes the time-travel test (0.0). | ROC AUC 0.779; AP 0.522 | ROC AUC 0.791; AP 0.542 |

## 5. Models

Average precision on the four time-ordered folds, using the same features (section 3).

| Model | Mean over folds | Spread over folds (SD) |
|---|---|---|
| Baseline: low-visits rule | 0.407 | 0.042 |
| Regularised linear model (logistic regression, C = 0.1) | **0.542** | 0.035 |
| Gradient-boosted trees (`HistGradientBoostingClassifier`, 120 iterations, 15 leaves, L2 = 2) | 0.504 | 0.046 |

ROC AUC: logistic 0.791, boosted 0.770, rule 0.722. Logistic regression has the highest mean average precision and is the model carried forward.

## 6. Metrics and threshold

![Precision-recall curve](figures/precision_recall.png)

![Calibration curve](figures/calibration.png)

![Expected saving by threshold](figures/saving_by_threshold.png)

![Confusion matrix at the selected policy](figures/confusion_matrix.png)

- **Calibration:** both models sit close to the diagonal and slightly under-predict. Logistic regression's mean prediction is 0.201 against 0.230 observed; Brier score 0.142 (boosted 0.148), log loss 0.439 (boosted 0.457). No recalibration was fitted on validation labels.
- **Threshold from the costs:** a call pays above 1/6. In each month, members are called in order of risk, among those above the threshold, until 20% of that month's expiring memberships have been called.
  - Thresholds were scanned from 0.167 to 0.95 on the validation folds, and the highest-saving one was kept: **0.298**.
  - At every threshold up to about 0.3, the 20% cap is reached before the threshold excludes anyone. **Capacity binds**, and every member called has an estimated risk well above break-even.
- **At the selected policy** (validation, four folds pooled):
  - 20% of memberships called; precision 0.537, recall 0.465, false-positive rate 0.120 (501 false alarms, 667 missed lapses).
  - **Expected saving SAR 11.08 per expiring membership**, against SAR 8.63 for the rule.
- **Test months (March – June 2026), scored once:**
  - AP 0.597, ROC AUC 0.783, Brier 0.169.
  - 19.9% called; precision 0.622, recall 0.416, false-positive rate 0.107 (191 false alarms, 441 missed lapses).
  - **Expected saving SAR 13.61 per membership**: SAR 34,475 over the 2,533 test memberships.

## 7. Errors by slice

Logistic regression at the selected policy, validation folds pooled. Age band is used only to see who the errors fall on; age is not an input.

| Slice | n | Rate | Recall | False alarms (FPR) | Ranking inside the slice (ROC AUC) |
|---|---|---|---|---|---|
| Plan: annual | 1,364 | 0.212 | 0.443 | 0.127 | 0.771 |
| Plan: **monthly** | 1,378 | 0.199 | **0.215** | 0.037 | 0.818 |
| Plan: quarterly | 1,363 | 0.196 | 0.404 | 0.081 | 0.796 |
| Plan: student | 1,308 | 0.319 | 0.683 | 0.263 | 0.782 |
| Club: WADI-A (age mostly unrecorded) | 570 | 0.196 | 0.357 | 0.085 | 0.786 |
| Club: WADI-I | 704 | 0.247 | 0.603 | 0.166 | 0.816 |
| First known period | 902 | 0.226 | 0.525 | 0.149 | 0.772 |
| Returning member | 4,511 | 0.231 | 0.453 | 0.114 | 0.796 |
| Age 16–24 | 727 | 0.165 | 0.567 | 0.143 | 0.818 |
| Age 50+ | 878 | 0.339 | 0.426 | 0.098 | 0.791 |

**Worst slice:** the monthly plan. Recall is 0.215 (approximate 95% Wilson interval 0.171 to 0.268), against 0.465 overall.

The model ranks monthly members well *inside* the plan (ROC AUC 0.818), but under-predicts them: mean prediction 0.135 against an observed rate of 0.199. So they sink below other members on the call list. The monthly plan's lapse rate roughly doubled from November 2025 (13–14% before, 25–32% after), and the folds trained before then cannot know it.

**Change tested:** one feature, `visit_decline` = visits in the previous 30 days minus visits in the last 30. Tested on the boosted model, as the demo specifies, on identical folds.

**Effect on every slice (recall):**

| Plan | Before | After | Change |
|---|---|---|---|
| Annual | 0.412 | 0.429 | +0.017 |
| Monthly | 0.252 | 0.212 | −0.040 |
| Quarterly | 0.356 | 0.382 | +0.026 |
| Student | 0.655 | 0.643 | −0.012 |

The largest fall, −0.040, is in the weakest slice itself. **Not adopted** (see also section 8).

## 8. Comparison

Paired comparison on the same validation rows. The 95% interval comes from a member-level bootstrap: 3,000 resamples of members with all their rows, seed 42. Each interval also has a Bonferroni-adjusted version (97.5%), for the two challengers compared against the logistic model.

The **minimum worthwhile effect, stated in advance, is SAR 2 per expiring membership**. Effects are measured on the expected saving at each model's own selected policy.

| Challenger vs baseline | Difference (SAR per membership) | 95% interval | Adjusted interval | Verdict |
|---|---|---|---|---|
| Boosted trees vs logistic regression | −0.67 | −1.30 to −0.04 | −1.40 to +0.05 | **Keep the baseline** (logistic) |
| Boosted trees + `visit_decline` vs logistic regression | −0.78 | −1.42 to −0.12 | −1.52 to −0.05 | **Keep the baseline** (logistic) |
| Logistic regression vs low-visits rule | +2.41 | +1.51 to +3.35 | +1.37 to +3.50 | **Undecided** |

The logistic model is better than the rule: the interval excludes zero. But it is not shown to be better by the SAR 2 minimum, because the lower bound is below 2. The frozen policy is logistic regression on the 12 inputs, at threshold 0.298 with the 20% monthly cap.

## 9. Who is harmed, and limits

*The project's Responsible AI section. The notebook's "Responsible AI" section covers the same four points, with the subgroup tables.*


- **A missed case harms:**
  - The club loses the membership (SAR 600).
  - The member who would have stayed for an offer never hears it.
  - Misses fall unevenly: monthly-plan members are called at less than half the overall rate (recall 0.215 against 0.465 in validation, 0.180 in the test months), so they receive fewer offers than their risk deserves.
- **A false alarm harms:**
  - A member who would have renewed anyway gets a sales call, may feel watched, and may receive a discount the club did not need to give.
  - The call is not made to a member at real risk.
  - Students are called most (false-positive rate 0.263). Because the offer has value, the model also decides who receives discounts; that distribution should be reviewed, not only the accuracy.
  - Scores must not be used to refuse renewal or change prices.
- **Errors by subgroup (test months, frozen policy):**
  - Recall by plan: monthly 0.180, quarterly 0.381, annual 0.431, student 0.613. Students also have the most false alarms (false-positive rate 0.194).
  - By club, recall ranges from 0.284 (WADI-C) to 0.526 (WADI-D).
  - Members in their first known period: recall 0.375, against 0.419 for returning members.
  - Age bands (used only for this check; age is not an input): recall 0.356–0.541. Members aged 50+ lapse most (0.415) and are called slightly more (23.5%).
- **Columns left out:** see section 1. The leaks; the identifiers; `age`, for data minimisation and so that who receives an offer does not depend on age.
- **This validation does not show:**
  - **That a call changes anything.** The model predicts who will lapse, not who will stay *because* of a call. The one-in-four effect is assumed equal for everyone; savings are modelled, not observed. A randomised test would be needed.
  - **That the model keeps up with change.** The monthly plan's shift was not learnt by the folds, and the plan is still under-called in the test months. Monitoring by plan and regular retraining are needed.
  - **That the features exist at the moment.** If `visits_last_30d` covers the last 30 days of the period, every score here is optimistic.
  - **Performance on new members.** Most validation rows are returning members (overlap 74–87%).
  - **Precise uncertainty.** The intervals are conditional on thresholds chosen on the same validation rows. The data are synthetic, from one fictional organisation, and June 2026 is incomplete.

## 10. Reproduce

```
git clone <this repository> && cd wadi-capstone
uv sync --locked
uv run --locked jupyter nbconvert --to notebook --execute wadi_capstone.ipynb --output wadi_capstone.ipynb
```

Or open `wadi_capstone.ipynb` in Jupyter or Colab and run all cells. It reads `data/wadi_renewals.csv`, or the course's copy from GitHub if that file is absent (byte-for-byte the same file). The notebook writes nothing to disk; every result is shown in place, and it is committed with its outputs. The figures above were exported from the executed notebook.

Environment: `uv.lock`, with Python 3.13, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1 and matplotlib 3.11.2. Seed 42 (models and bootstrap). Data SHA-256 `c865aa32…d84f88`, printed in the notebook's last cell. Re-running from a clean copy reproduces every number in this README.

Machine learning capstone project developed as part of the Advanced Machine
Learning Methods training program at SDAIA Academy.
- SDAIA Academy: https://github.com/SDAIAAcademy
- Course Resources: https://github.com/SDAIAAcademy/ae-201
