# Waymo Collision Risk Classification

**Among reported Waymo crashes, which ones involved an injury or airbag deployment?**

Speed alone gave little information about this outcome. On 275 held-out reports, adding road type, weather, time of day and details about the other road user raised ROC AUC from **0.533 to 0.698**. Road type accounted for the largest single increase.

[View the analysis notebook](Final%20Project.ipynb) · [Explore the figures](figures/)

PSTAT 100 team project by **Jun Taek Oh, Rachel Seo and Sou Hamura**  
Python · pandas · NumPy · statsmodels · scikit-learn · SciPy · Matplotlib

## Why 90% accuracy was misleading

Only 32 of the 275 test reports met our severity definition. At the usual 0.50 cutoff, the full model achieved **89.8% accuracy but missed 28 of those 32 cases**. Predicting the majority class every time would already achieve 88.4% accuracy.

| Decision threshold | Cases found | Cases missed | False positives | Recall | Specificity |
|---|---:|---:|---:|---:|---:|
| 0.500 | 4 | 28 | 0 | 12.5% | 100% |
| 0.047 | 31 | 1 | 181 | 96.9% | 25.5% |

![Test-set confusion matrices at the default and high-recall thresholds](figures/thresholds.png)

Lowering the cutoff caught 27 additional cases at the cost of 181 false alarms. We chose 0.047 by searching the test ROC curve for the highest cutoff with at least 95% recall. That makes this comparison exploratory. A future evaluation should select the cutoff on validation data, freeze it and measure performance on fresh reports.

## Building the dataset

We linked Waymo Safety Impact Data Hub crash records to NHTSA Standing General Order reports for automated driving systems. The records span **September 2020 through December 2025** across Arizona, California, Georgia and Texas.

1. Combine two NHTSA releases, filter to Waymo LLC and retain the highest report version for each report ID.
2. Join Waymo CSV2 to those reports by SGO report ID. Excluding 16 records without incident times leaves **1,374 of 1,390** records.
3. Label a crash positive if any vehicle had an airbag deployment or anyone reported an injury. **159 reports (11.6%)** met that definition.
4. Use a stratified 80/20 split with seed 42. The training set contains 1,099 reports, including 127 positives.

![Class balance and pre-crash speed distributions](figures/distributions.png)

The unit of analysis is a reported collision. These results cannot estimate the probability of crashing per mile or establish fault. We used [benchmark counts](figures/benchmarks.png) and [geographic exposure](figures/exposure.png) for context, separate from the incident-level model.

## What each feature group added

We refit four nested logistic regressions on the same training split and compared them with cross-validated L1 regularization. Each row from M2 through M4 retains the preceding features.

| Model | Additional information | Test ROC AUC |
|---|---|---:|
| M1 | Vehicle speed before impact | 0.5327 |
| M2 | Intersection and parking lot indicators | 0.6264 |
| M3 | Time-of-day proxy for darkness and rain | 0.6454 |
| **M4** | **Road user type, backing movement and darkness × intersection** | **0.6979** |
| Lasso | Same nine predictors as M4, with an L1 penalty | 0.6939 |

![Test ROC AUC across the five models](figures/models.png)

The full model and Lasso scored within 0.004 AUC of each other. For M4, 1,000 bootstrap resamples of the test set gave a **95% AUC interval of 0.603–0.778**. Average precision was 0.298 against a prevalence baseline of 0.116. The Brier score improved from 0.1028 for a constant prediction to 0.0949 for M4.

[ROC curves](figures/roc.png) · [Precision–recall and calibration](figures/calibration.png) · [Full-sample model fit](figures/fit.png)

## Which factors stood out?

We used the full sample to estimate adjusted associations. The largest odds ratio came from reports involving a pedestrian, cyclist or scooter rider. Only **21 reports** involved this group, so the estimate is imprecise.

| Predictor | Adjusted odds ratio | 95% confidence interval |
|---|---:|---:|
| Pedestrian, cyclist or scooter rider involved | 8.84 | 3.59–21.78 |
| Parking lot versus street | 0.18 | 0.04–0.75 |
| Other road user backing up | 0.22 | 0.08–0.61 |
| Vehicle speed, per additional mph | 1.012 | 0.994–1.030 |

![Adjusted odds ratios and uncertainty for the full logistic regression](figures/odds.png)

These estimates describe associations. The notebook codes missing speed as zero and uses the incident hour to approximate darkness. Both choices can blur differences between crashes. A useful next step would be to separate unknown speeds from stopped vehicles and validate the model on a later reporting period.

[Feature distributions](figures/features.png) · [Single-predictor estimates](figures/univariate.png)

## Run the analysis

Use the original project’s five CSV inputs in a local `dataset/` folder. The notebook lists exact filenames in Section 3.1. They include Waymo CSV2, CSV3 and CSV4 plus the two NHTSA ADS incident report releases. Later releases may revise historical reports.

```bash
python -m pip install jupyterlab pandas numpy scipy matplotlib statsmodels scikit-learn
jupyter lab "Final Project.ipynb"
```

Set `DATA_PATH = "dataset/"` in the data-loading cell and run the notebook from top to bottom. Sections 3.4 and 4 cover exploration and modeling. Sections 4.6–4.8 contain the held-out comparisons and threshold analysis.

All figures and reported estimates come from the saved notebook outputs.
