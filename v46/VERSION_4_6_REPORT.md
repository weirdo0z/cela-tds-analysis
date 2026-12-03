# TDS Version 4.6 — Rolling-temperature deviation models

## Objective
Use the temperature series recorded alongside each Raw TDS sample to create a causal, time-varying temperature baseline, reconstruct continuous pseudo-True, and compare three forward models.

## Data and alignment
- Raw samples: 1965; True samples: 248.
- Matched True sessions: 12; training: 9; held out: 3 (session IDs 4, 8, 12).
- Raw time offset: +42604 s, retained from V4.5 for pairing sparse True sessions; both TDS and Temp are shifted together. No extra temperature-only time lag is applied.
- The +42,604 s offset remains a prior alignment hypothesis and should be confirmed from logger metadata if available.

## Temperature baseline
- Primary mean: trailing 24-hour time-based rolling mean, using current and past temperatures only.
- `DeltaT(t) = Temp_C(t) - trailing_mean_24h(Temp_C)`.
- 95th percentile absolute temperature deviation: 0.961 °C.
- 12 h and 48 h windows are sensitivity checks.

## Pseudo-true construction
For each candidate beta:
1. At each training True session center, compute `S_i = median(TDS_true_i) - beta * DeltaT(t_i)`.
2. PCHIP-interpolate these de-tempered anchors to obtain `S_beta(t)`; outside anchor range, hold endpoint values constant.
3. Restore the continuous temperature component: `Y_pseudo(t) = S_beta(t) + beta * DeltaT(t)`.

The 3 held-out True sessions are not used as interpolation anchors.

## Model definitions
- **G1 — Exponential Baseline Model (EBM):** `Raw_hat = B0 + D(t)*S0(t)`, no explicit temperature term.
- **G2 — Independent Thermal Offset Model (ITOM):** `Raw_hat = B0 + D(t)*S_beta(t) + beta*DeltaT(t)`, the thermal deviation bypasses sensor-gain attenuation.
- **G3 — Attenuated Thermal Response Model (ATRM):** `Raw_hat = B0 + D(t)*(S_beta(t) + beta*DeltaT(t))`, the thermal deviation is attenuated by the same sensor gain.
- In every model, `D(t)=D_inf+(D0-D_inf)*exp(-t/tau_D)`.
- Robust soft-L1 fitting is used. All Raw points remain in the primary fit; local Hampel flags are reported for sensitivity only.

## Pseudo-truth temperature sensitivity
|   beta_TDS_per_C |   temperature_component_p95_abs_TDS |   pseudo_min |   pseudo_max |   anchor_LOO_MAE |   heldout_true_MAE_n3 |
|-----------------:|------------------------------------:|-------------:|-------------:|-----------------:|----------------------:|
|          -30.000 |                              28.829 |       84.775 |      164.480 |           13.957 |                34.054 |
|          -20.000 |                              19.219 |       98.366 |      162.654 |            9.445 |                24.154 |
|          -15.000 |                              14.414 |      105.384 |      161.734 |            9.697 |                19.143 |
|          -10.000 |                               9.610 |      108.326 |      161.066 |            9.701 |                14.326 |
|           -5.000 |                               4.805 |      108.663 |      160.496 |           12.083 |                12.168 |
|            0.000 |                               0.000 |      109.000 |      160.000 |           14.730 |                15.124 |
|            5.000 |                               4.805 |      108.875 |      161.338 |           17.339 |                17.913 |
|           10.000 |                               9.610 |      108.583 |      168.198 |           19.943 |                20.621 |
|           13.300 |                              12.781 |      106.619 |      173.251 |           22.083 |                22.382 |
|           15.000 |                              14.414 |      104.845 |      175.837 |           23.271 |                23.283 |
|           20.000 |                              19.219 |       99.230 |      183.394 |           26.776 |                25.986 |
|           30.000 |                              28.829 |       87.514 |      198.360 |           33.832 |                31.416 |

LOO is calculated over 7 interior training sessions; held-out True metrics are based on 3 sessions only. These criteria can disagree and must not be treated as precise physical identification of beta.

## Forward-model performance
Selected coefficient scenarios:
|   beta_TDS_per_C | model                          |   full_RMSE |   full_R2 |   CV_RMSE |   CV_R2 |   CV_RMSE_unflagged |
|-----------------:|:-------------------------------|------------:|----------:|----------:|--------:|--------------------:|
|          -20.000 | G2_independent_thermal_offset  |      12.248 |    -0.943 |    17.298 |  -2.875 |              17.259 |
|          -20.000 | G3_attenuated_thermal_response |       4.668 |     0.718 |     5.969 |   0.539 |               5.884 |
|          -15.000 | G2_independent_thermal_offset  |      10.073 |    -0.314 |    15.214 |  -1.998 |              15.173 |
|          -15.000 | G3_attenuated_thermal_response |       4.656 |     0.719 |     5.920 |   0.546 |               5.834 |
|            0.000 | G1_exponential_baseline        |       4.623 |     0.723 |     5.751 |   0.572 |               5.662 |
|            0.000 | G2_independent_thermal_offset  |       4.623 |     0.723 |     5.751 |   0.572 |               5.662 |
|            0.000 | G3_attenuated_thermal_response |       4.623 |     0.723 |     5.751 |   0.572 |               5.662 |

Best beta per model by Raw day-block CV (exploratory; beta selected from these same folds):
| model                          |   best_CV_beta |   best_CV_RMSE |   best_CV_MAE |   best_CV_R2 |   full_RMSE_at_best_CV_beta | parameters_json                                                                                                                                    |
|:-------------------------------|---------------:|---------------:|--------------:|-------------:|----------------------------:|:---------------------------------------------------------------------------------------------------------------------------------------------------|
| G1_exponential_baseline        |          0.000 |          5.751 |         4.385 |        0.572 |                       4.623 | {"B0": 21.08949663677144, "D_inf": 1.314148544165145e-19, "D0_at_t0": 1.6368670785645387, "tau_days": 0.36880603765529374}                         |
| G2_independent_thermal_offset  |          5.000 |          4.228 |         3.292 |        0.768 |                       3.994 | {"B0": 20.772547336976498, "D_inf": 3.1699809489071304e-15, "D0_at_t0": 2.695845401798851, "tau_days": 0.29244867275755293, "beta_TDS_per_C": 5.0} |
| G3_attenuated_thermal_response |         30.000 |          5.406 |         4.168 |        0.621 |                       4.575 | {"B0": 20.96444167715286, "D_inf": 2.881797830209765e-14, "D0_at_t0": 1.575357689853951, "tau_days": 0.38999297474516953, "beta_TDS_per_C": 30.0}  |

## Nested time-block CV (beta selected inside each outer training fold)
| model                          |   outer_CV_RMSE |   outer_CV_MAE |   outer_CV_MSE |   outer_CV_R2 |   outer_CV_MAPE_pct |   outer_CV_sMAPE_pct | beta_selection                            | selected_beta_by_outer_fold                      |
|:-------------------------------|----------------:|---------------:|---------------:|--------------:|--------------------:|---------------------:|:------------------------------------------|:-------------------------------------------------|
| G1_exponential_baseline        |           5.751 |          4.385 |         33.073 |         0.572 |              19.196 |               18.654 | fixed beta=0                              | []                                               |
| G2_independent_thermal_offset  |           4.348 |          3.481 |         18.904 |         0.755 |              15.405 |               15.322 | inner day-block CV within each outer fold | [5.0, 0.0, 5.0, 5.0, 5.0, 5.0, 0.0, 5.0]         |
| G3_attenuated_thermal_response |           5.406 |          4.168 |         29.229 |         0.621 |              18.478 |               17.934 | inner day-block CV within each outer fold | [30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0] |

## Rolling-window sensitivity
|   window_hours |   beta_TDS_per_C | model                          |   temperature_deviation_p95_abs_C |   temperature_component_p95_abs_TDS |   full_RMSE |   full_R2 |   CV_RMSE |   CV_R2 | parameters_json                                                                                                                                      |
|---------------:|-----------------:|:-------------------------------|----------------------------------:|------------------------------------:|------------:|----------:|----------:|--------:|:-----------------------------------------------------------------------------------------------------------------------------------------------------|
|             12 |          -20.000 | G2_independent_thermal_offset  |                             0.882 |                              17.636 |      12.109 |    -0.899 |    14.518 |  -1.730 | {"B0": -0.37191961545520646, "D_inf": 0.16961361796162724, "D0_at_t0": 1.272761090944481, "tau_days": 0.4892742686622197, "beta_TDS_per_C": -20.0}   |
|             12 |          -20.000 | G3_attenuated_thermal_response |                             0.882 |                              17.636 |       4.661 |     0.719 |     5.967 |   0.539 | {"B0": 21.162861014476157, "D_inf": 1.7103678826086966e-21, "D0_at_t0": 1.734454631157893, "tau_days": 0.3510730121815554, "beta_TDS_per_C": -20.0}  |
|             12 |            0.000 | G2_independent_thermal_offset  |                             0.882 |                               0.000 |       4.623 |     0.723 |     5.751 |   0.572 | {"B0": 21.08949663677144, "D_inf": 1.314148544165145e-19, "D0_at_t0": 1.6368670785645387, "tau_days": 0.36880603765529374, "beta_TDS_per_C": 0.0}    |
|             12 |            0.000 | G3_attenuated_thermal_response |                             0.882 |                               0.000 |       4.623 |     0.723 |     5.751 |   0.572 | {"B0": 21.08949663677144, "D_inf": 1.314148544165145e-19, "D0_at_t0": 1.6368670785645387, "tau_days": 0.36880603765529374, "beta_TDS_per_C": 0.0}    |
|             12 |            5.000 | G2_independent_thermal_offset  |                             0.882 |                               4.409 |       4.147 |     0.777 |     6.300 |   0.486 | {"B0": 20.957120356480893, "D_inf": 3.9546300166760755e-18, "D0_at_t0": 2.3305128381627567, "tau_days": 0.31073532377933405, "beta_TDS_per_C": 5.0}  |
|             12 |            5.000 | G3_attenuated_thermal_response |                             0.882 |                               4.409 |       4.614 |     0.724 |     5.693 |   0.580 | {"B0": 21.07286711116461, "D_inf": 7.416780909938237e-16, "D0_at_t0": 1.6193946710636082, "tau_days": 0.37284488892737816, "beta_TDS_per_C": 5.0}    |
|             12 |           13.300 | G2_independent_thermal_offset  |                             0.882 |                              11.728 |       5.928 |     0.545 |     7.768 |   0.219 | {"B0": 20.915873952760595, "D_inf": 1.1197936055773966e-16, "D0_at_t0": 2.9298637103778753, "tau_days": 0.2828939974986285, "beta_TDS_per_C": 13.3}  |
|             12 |           13.300 | G3_attenuated_thermal_response |                             0.882 |                              11.728 |       4.602 |     0.726 |     5.598 |   0.594 | {"B0": 21.048803341477825, "D_inf": 7.30555360154656e-18, "D0_at_t0": 1.5960454632857064, "tau_days": 0.3791412982790091, "beta_TDS_per_C": 13.3}    |
|             24 |          -20.000 | G2_independent_thermal_offset  |                             0.961 |                              19.219 |      12.248 |    -0.943 |    17.298 |  -2.875 | {"B0": 4.031938891242325, "D_inf": 0.13486934307084833, "D0_at_t0": 0.7747087911942658, "tau_days": 0.8165864136728432, "beta_TDS_per_C": -20.0}     |
|             24 |          -20.000 | G3_attenuated_thermal_response |                             0.961 |                              19.219 |       4.668 |     0.718 |     5.969 |   0.539 | {"B0": 21.203571316975207, "D_inf": 7.082136451646671e-23, "D0_at_t0": 1.7600694934733012, "tau_days": 0.3480089281187005, "beta_TDS_per_C": -20.0}  |
|             24 |            0.000 | G2_independent_thermal_offset  |                             0.961 |                               0.000 |       4.623 |     0.723 |     5.751 |   0.572 | {"B0": 21.08949663677144, "D_inf": 1.314148544165145e-19, "D0_at_t0": 1.6368670785645387, "tau_days": 0.36880603765529374, "beta_TDS_per_C": 0.0}    |
|             24 |            0.000 | G3_attenuated_thermal_response |                             0.961 |                               0.000 |       4.623 |     0.723 |     5.751 |   0.572 | {"B0": 21.08949663677144, "D_inf": 1.314148544165145e-19, "D0_at_t0": 1.6368670785645387, "tau_days": 0.36880603765529374, "beta_TDS_per_C": 0.0}    |
|             24 |            5.000 | G2_independent_thermal_offset  |                             0.961 |                               4.805 |       3.994 |     0.793 |     4.228 |   0.768 | {"B0": 20.772547336976498, "D_inf": 3.1699809489071304e-15, "D0_at_t0": 2.695845401798851, "tau_days": 0.29244867275755293, "beta_TDS_per_C": 5.0}   |
|             24 |            5.000 | G3_attenuated_thermal_response |                             0.961 |                               4.805 |       4.612 |     0.724 |     5.692 |   0.580 | {"B0": 21.062804394848996, "D_inf": 1.6777945055736005e-20, "D0_at_t0": 1.6176515624950796, "tau_days": 0.3731818080197337, "beta_TDS_per_C": 5.0}   |
|             24 |           13.300 | G2_independent_thermal_offset  |                             0.961 |                              12.781 |       5.673 |     0.583 |     8.412 |   0.084 | {"B0": 17.899310834687665, "D_inf": 0.01892083146343516, "D0_at_t0": 2.999999999635277, "tau_days": 0.28362142329365564, "beta_TDS_per_C": 13.3}     |
|             24 |           13.300 | G3_attenuated_thermal_response |                             0.961 |                              12.781 |       4.597 |     0.726 |     5.596 |   0.594 | {"B0": 21.022661506244418, "D_inf": 1.0948748674551468e-16, "D0_at_t0": 1.5945474533600927, "tau_days": 0.37966189508339426, "beta_TDS_per_C": 13.3} |
|             48 |          -20.000 | G2_independent_thermal_offset  |                             1.051 |                              21.022 |      12.765 |    -1.110 |    16.476 |  -2.515 | {"B0": -33.485980174034815, "D_inf": 0.43242033786330647, "D0_at_t0": 1.1015426742296135, "tau_days": 0.8243418451025765, "beta_TDS_per_C": -20.0}   |
|             48 |          -20.000 | G3_attenuated_thermal_response |                             1.051 |                              21.022 |       4.666 |     0.718 |     5.965 |   0.539 | {"B0": 21.19663323477061, "D_inf": 2.4508439463437976e-22, "D0_at_t0": 1.7567677901159195, "tau_days": 0.34871387785045793, "beta_TDS_per_C": -20.0} |
|             48 |            0.000 | G2_independent_thermal_offset  |                             1.051 |                               0.000 |       4.623 |     0.723 |     5.751 |   0.572 | {"B0": 21.08949663677144, "D_inf": 1.314148544165145e-19, "D0_at_t0": 1.6368670785645387, "tau_days": 0.36880603765529374, "beta_TDS_per_C": 0.0}    |
|             48 |            0.000 | G3_attenuated_thermal_response |                             1.051 |                               0.000 |       4.623 |     0.723 |     5.751 |   0.572 | {"B0": 21.08949663677144, "D_inf": 1.314148544165145e-19, "D0_at_t0": 1.6368670785645387, "tau_days": 0.36880603765529374, "beta_TDS_per_C": 0.0}    |
|             48 |            5.000 | G2_independent_thermal_offset  |                             1.051 |                               5.256 |       3.867 |     0.806 |     4.063 |   0.786 | {"B0": 20.3017973121917, "D_inf": 1.1227202942335705e-17, "D0_at_t0": 2.6626991526979276, "tau_days": 0.29642680878376954, "beta_TDS_per_C": 5.0}    |
|             48 |            5.000 | G3_attenuated_thermal_response |                             1.051 |                               5.256 |       4.613 |     0.724 |     5.692 |   0.580 | {"B0": 21.06572695582862, "D_inf": 1.4455033623575058e-15, "D0_at_t0": 1.6177234536659437, "tau_days": 0.37307267680465395, "beta_TDS_per_C": 5.0}   |
|             48 |           13.300 | G2_independent_thermal_offset  |                             1.051 |                              13.980 |       5.630 |     0.590 |     7.905 |   0.191 | {"B0": 10.76218986189426, "D_inf": 0.06709904735131335, "D0_at_t0": 2.9999999999992872, "tau_days": 0.29377004490704733, "beta_TDS_per_C": 13.3}     |
|             48 |           13.300 | G3_attenuated_thermal_response |                             1.051 |                              13.980 |       4.599 |     0.726 |     5.602 |   0.594 | {"B0": 21.035158810911316, "D_inf": 4.831630166355051e-17, "D0_at_t0": 1.5948932723755396, "tau_days": 0.3790671944031225, "beta_TDS_per_C": 13.3}   |

## Key interpretation from V4.6
- Raw-only tuning suggests G2 with beta=+5 TDS/°C; nested outer CV gives RMSE **4.348**, compared with **5.751** for G1 and **5.406** for G3.
- G2 selected beta values across outer folds are `[5.0, 0.0, 5.0, 5.0, 5.0, 5.0, 0.0, 5.0]`; mostly +5, with 0 in two folds. This is more stable than selecting one beta on the full dataset, but the outer-fold sample is still only eight time blocks.
- The independent True-session check does **not** validate beta=+5: beta=+5 gives held-out True MAE **17.913**, versus **15.124** for beta=0; beta=-5 gives **12.168**. Thus the beta preferred by Raw prediction differs from the beta preferred by sparse True-session reconstruction.
- G3 selected beta=+30 on every outer fold, the upper edge of the tested grid. Its coefficient is therefore not identified by this search and its apparent optimum should not be interpreted as a measured thermal sensitivity.
- At beta=+5, G2's raw thermal term has p95 absolute amplitude about **4.805 TDS**. G3's best-beta (+30) thermal contribution after multiplication by D(t) is only about **1.208 TDS** p95 over the observed timeline.

## Interpretation
1. G1 is the temperature-free baseline. G2 allows temperature variation to affect Raw independently of sensor gain. G3 makes temperature-related variation part of the True-side signal subject to the same gain decay.
2. Compare G2 and G3 at matched beta values; do not compare a best-beta result with a different beta without noting that the coefficient was selected by CV.
3. If beta is nonzero, this means a temperature-associated signal is useful under the current reconstruction assumptions; it does not by itself prove direct thermal causation.
4. The moving mean is causal and uses only past/current Temp values, but its window is an analysis choice. Results are reported for 12/24/48 h.
5. The Raw time offset +42,604 s is inherited from V4.5. It aligns sparse True sessions under the previous temperature matching hypothesis; it is not independently verified clock metadata.
6. Three held-out True sessions are too few for a definitive coefficient estimate. Raw day-block CV is conditional on pseudo-True built from the nine training sessions.
7. Local outliers are not silently removed; robust loss is used and outlier-excluded metrics are also reported.

## Output files
- `G1_G2_G3_primary_comparison.csv`
- `model_comparison_all_betas.csv`
- `pseudo_truth_temperature_sensitivity.csv`
- `heldout_true_session_predictions.csv`
- `continuous_pseudo_truth_all_beta.csv`
- `continuous_raw_forward_predictions.csv`
- `rolling_window_sensitivity.csv`
- `day_block_cv_details.csv`
- `nested_time_block_CV_summary.csv`
- `nested_time_block_CV_predictions.csv`
- `figures/09_nested_CV_predictions_over_time.png`
- `figures/`
