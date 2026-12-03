# TDS Version 4.4 — time alignment and temperature-wave forward models

## Primary assumptions

- Primary whole-Raw time offset: **+42,604 s**; this is the sign-consistent whole-series equivalent of the earlier `T_raw(t - 4.89 h)` query when the prior +25,000 s coordinate is converted. The user-proposed +7,396 s is retained as an opposite-sign comparator. The same offset is applied to Raw TDS and Raw temperature; no separate temperature lag.

- Other offsets: +25,000 s; +25,774.453 s (common-endpoint assumption); +42,604 s (sign-consistent whole-series equivalent to the earlier `T_raw(t - 4.89 h)` query).

- Temperature component: Raw temperature trend removed; first 24 h and second 12 h harmonics retained.

- Pseudo-truth coefficient scenarios: 0.0, -10.0, -15.0, -20.0, -28.6 TDS/°C. Values are exploratory, not independently measured.

- Actual reference sessions 4, 8, and 12 are held out at every offset; all other overlapping sessions are training. This keeps the test cases identical when the offset changes.

## Offset comparison

|   offset_s | description                                                                          |   matched_sessions |   train_sessions |   test_sessions |   temperature_same_time_MAE_C |   temperature_same_time_train_MAE_C |   temperature_same_time_test_MAE_C |
|-----------:|:-------------------------------------------------------------------------------------|-------------------:|-----------------:|----------------:|------------------------------:|------------------------------------:|-----------------------------------:|
|   7396.000 | user-proposed arithmetic: 25,000 s minus 4.89 h (opposite sign to prior query shift) |                 12 |                9 |               3 |                         0.733 |                               0.574 |                              1.210 |
|  25000.000 | legacy approximate warm-up offset                                                    |                 12 |                9 |               3 |                         0.472 |                               0.402 |                              0.681 |
|  25774.453 | endpoint-alignment sensitivity comparator                                            |                 12 |                9 |               3 |                         0.453 |                               0.385 |                              0.655 |
|  42604.000 | sign-consistent whole-series shift equivalent to prior T_raw(t - 4.89 h) query       |                 12 |                9 |               3 |                         0.109 |                               0.117 |                              0.083 |

## Pseudo-truth and M1/M2 model comparison

|   k_TDS_per_C |   pseudo_wave_p95_abs_TDS | model   |   LOO_MAE |   heldout_pseudo_MAE_n3 |   full_fit_RMSE |   full_fit_R2 |   CV_RMSE |   CV_R2 |
|--------------:|--------------------------:|:--------|----------:|------------------------:|----------------:|--------------:|----------:|--------:|
|         0.000 |                     0.000 | M1      |    14.730 |                  15.124 |           4.623 |         0.723 |     5.751 |   0.572 |
|         0.000 |                     0.000 | M2      |    14.730 |                  15.124 |           4.623 |         0.723 |     5.751 |   0.572 |
|       -10.000 |                     4.976 | M1      |    13.945 |                  16.474 |           4.630 |         0.722 |     5.790 |   0.566 |
|       -10.000 |                     4.976 | M2      |    13.945 |                  16.474 |           5.671 |         0.584 |     6.111 |   0.516 |
|       -15.000 |                     7.464 | M1      |    13.512 |                  17.105 |           4.633 |         0.722 |     5.810 |   0.563 |
|       -15.000 |                     7.464 | M2      |    13.512 |                  17.105 |           6.421 |         0.466 |     6.829 |   0.396 |
|       -20.000 |                     9.952 | M1      |    12.834 |                  17.696 |           4.637 |         0.722 |     5.831 |   0.560 |
|       -20.000 |                     9.952 | M2      |    12.834 |                  17.696 |           7.265 |         0.316 |     7.872 |   0.197 |
|       -28.600 |                    14.231 | M1      |    11.891 |                  18.569 |           4.644 |         0.721 |     5.866 |   0.554 |
|       -28.600 |                    14.231 | M2      |    11.891 |                  18.569 |           8.889 |        -0.023 |    10.305 |  -0.375 |

## Selected coefficient (training-only rule)

- Best training LOO MAE coefficient: k=-28.6, MAE=11.891.

- Minimum training LOO MAE coefficient: **k=-28.6** (exploratory wave candidate). The one-SE threshold is 16.347; k=0 is also inside that uncertainty band and remains the conservative baseline.

- This coefficient is selected without using held-out reference TDS values.


## M1/M2 metrics at selected k and primary offset

| model   |   offset_s |   k_TDS_per_C | full_fit                                                                                                                                                                                                                                                                | time_block_CV                                                                                                                                                                                                                                                           |   full_fit_RMSE_excl_flagged |   CV_RMSE_excl_flagged |
|:--------|-----------:|--------------:|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------:|-----------------------:|
| M1      |      42604 |         -28.6 | {"n": 1965, "MAE": 3.5582800997899864, "MSE": 21.562990776488565, "RMSE": 4.643596749986864, "R2": 0.7207592632033255, "MAPE_pct": 16.36445948325147, "sMAPE_pct": 15.783504750713162, "bias_pred_minus_obs": -0.19949636992536127, "max_abs_error": 32.45389438715727} | {"n": 1965, "MAE": 4.456867283601379, "MSE": 34.408663011616746, "RMSE": 5.865889788567182, "R2": 0.5544078040403906, "MAPE_pct": 19.405067730631725, "sMAPE_pct": 18.881468642815197, "bias_pred_minus_obs": -0.9471850485008172, "max_abs_error": 32.050464708014786} |                      4.52902 |                5.77904 |
| M2      |      42604 |         -28.6 | {"n": 1965, "MAE": 6.629824843985413, "MSE": 79.02061443626773, "RMSE": 8.889353994316332, "R2": -0.023316979821231154, "MAPE_pct": 29.511017867088192, "sMAPE_pct": 32.73387042134283, "bias_pred_minus_obs": -1.5752570343036, "max_abs_error": 45.17302530890296}    | {"n": 1965, "MAE": 7.920102482319391, "MSE": 106.1887482876714, "RMSE": 10.304792491247527, "R2": -0.3751443210603973, "MAPE_pct": 33.05709965174917, "sMAPE_pct": 36.19662936830641, "bias_pred_minus_obs": -0.8131486400462855, "max_abs_error": 44.85901175947654}   |                      8.77652 |               10.2104  |

## Selected model parameters

{
  "B0": 21.112129181239215,
  "D_inf": 1.1849802955116754e-18,
  "D0_t0": 1.7193999407886298,
  "tau_days": 0.3553142557209703,
  "optimizer_success": true
}

## Figures

- `01_raw_scatter_true_derived_equations.png`

- `02_pseudotruth_and_true_sessions.png`

- `03_residuals_M1_M2.png`

- `04_CV_predicted_vs_observed_M1_M2.png`

- `05_time_offset_temperature_phase.png`

- `06_gain_and_temperature_wave_attenuation.png`


## Interpretation limits

1. +7,396 s is the literal arithmetic requested earlier, but it moves the whole Raw series in the opposite direction from the previous `T_raw(t - 4.89 h)` temperature query. +42,604 s is the sign-consistent equivalent under the same coordinate convention. Neither is established by logger metadata.

2. The +25,774.453 s option assumes common final timestamps. It is a comparator, not necessarily the true clock offset.

3. Pseudo-truth is generated from sparse reference-session medians and a Raw-temperature harmonic. Generated points do not add independent ground-truth observations.

4. M1/M2 Raw metrics are conditional on the pseudo-truth construction. Raw CV tests time-block prediction, not independent physical truth accuracy.

5. Session holdout metrics assess pseudo-truth interpolation against measured reference medians; only 3 sessions are available.

6. The actual held-out reference session IDs are fixed at 4, 8, and 12 across offsets; the training session set can differ at the boundaries because the Raw coverage shifts.

7. A good forward fit does not prove an accurate inverse TDS calibration or prove biofouling as the unique cause.
