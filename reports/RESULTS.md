# Test-set results (held-out, never used for training or threshold selection)

Models: convnext_tiny_full224e10, effnetv2_s_full224, convnext_tiny_full384 | test images: 638 | thresholds: GREEN < 0.052 <= AMBER < 0.418 <= RED

## Score-level discrimination

| metric | value | 95% CI |
|---|---|---|
| ROC-AUC | 0.977 | 0.966 - 0.986 |
| PR-AUC (average precision) | 0.935 | 0.908 - 0.960 |
| Brier score | 0.053 | |
| Expected calibration error | 0.034 | |

| operating point | sensitivity | specificity | PPV | NPV | accuracy | F1 | MCC |
|---|---|---|---|---|---|---|---|
| score >= 0.5 (0.500) | 76.4% (69.6%-83.1%) | 97.6% (96.1%-98.8%) | 90.4% | 93.2% | 92.6% | 0.828 | 0.786 |
| RED cut-off (0.418) | 79.7% (73.0%-86.5%) | 97.1% (95.5%-98.6%) | 89.4% | 94.1% | 93.1% | 0.843 | 0.801 |
| not-GREEN cut-off (0.052) | 97.3% (94.6%-99.3%) | 81.8% (78.4%-85.3%) | 61.8% | 99.0% | 85.4% | 0.756 | 0.694 |

## Triage outcome (all test images, quality gate and OOD check included)

| true class | RED | AMBER | GREEN |
|---|---|---|---|
| cancer | 116 (78.4%) | 28 (18.9%) | 4 (2.7%) |
| non_cancer | 12 (2.4%) | 87 (17.8%) | 391 (79.8%) |

* cancers flagged RED: **78.4%**; cancers not cleared as GREEN (RED or AMBER): **97.3%**; cancers called GREEN: **2.7%**
* non-cancers called GREEN: **79.8%**; non-cancers flagged RED: **2.4%**
* PPV of RED: **90.6%**; NPV of GREEN: **99.0%**
* AMBER rate: 18.0% (poor image 1.9%, not an oral photo 0.6%, uncertain score 15.5%)

## Per-source discrimination (test split)

| source | n | cancers | ROC-AUC | sensitivity@0.5 | specificity@0.5 |
|---|---|---|---|---|---|
| chandrashekar | 60 | 29 | 0.961 | 75.9% | 96.8% |
| photomoci | 128 | 40 | 0.996 | 100.0% | 95.5% |
| shivam | 17 | 10 | 0.900 | 70.0% | 71.4% |
| srilanka | 318 | 27 | 0.961 | 44.4% | 98.3% |
| zaidpy_v1 | 59 | 26 | 0.997 | 76.9% | 100.0% |
| zaidpy_v2 | 56 | 16 | 0.984 | 75.0% | 100.0% |

## Robustness (synthetically degraded test photos -> AMBER)

| degradation | AMBER | cancer photos called GREEN |
|---|---|---|
| grayscale | 100.0% | 0.0% |
| haze / low contrast | 100.0% | 0.0% |
| over-exposed | 91.6% | 0.0% |
| strong blur | 98.4% | 0.0% |
| tiny thumbnail | 100.0% | 0.0% |
| under-exposed | 100.0% | 0.0% |

Non-oral images (scikit-image samples, noise, flat colour): **100.0% AMBER** (n=22).

## Oral potentially malignant disorders (never used in training)

n=1406: RED 6.0%, AMBER 20.6%, GREEN 73.4%; median score 0.036 (Sri Lankan test medians: benign 0.036, healthy 0.033, oral cancer 0.444).
