# Drift report

Reference: 30,727 training snapshots. Current: 3,473 active customers.

Churn score: PSI 0.028 (stable), mean 0.509 -> 0.538.

| column | psi | ks | reference_mean | current_mean | status | expected |
|---|---|---|---|---|---|---|
| tenure_days | 1.685 | 0.552 | 193.230 | 434.320 | BIG CHANGE | yes (lifetime total) |
| orders_total | 0.362 | 0.249 | 4.500 | 8.730 | BIG CHANGE | yes (lifetime total) |
| overdue_ratio | 0.355 | 0.272 | 2.670 | 1.250 | BIG CHANGE |  |
| units_total | 0.271 | 0.206 | 1,306 | 2,517 | BIG CHANGE | yes (lifetime total) |
| revenue_total | 0.244 | 0.201 | 2,072 | 4,184 | some change | yes (lifetime total) |
| distinct_products | 0.227 | 0.200 | 65.220 | 111.190 | some change | yes (lifetime total) |
| recency_days | 0.116 | 0.145 | 62.800 | 48.520 | some change |  |
| orders_90 | 0.084 | 0.115 | 1.510 | 1.890 | stable |  |
| revenue_90 | 0.083 | 0.117 | 676.490 | 918.090 | stable |  |
| avg_gap_days | 0.083 | 0.101 | 71.050 | 98.430 | stable |  |
| orders_30 | 0.077 | 0.136 | 0.500 | 0.800 | stable |  |
| return_lines | 0.056 | 0.100 | 2.110 | 3.950 | stable | yes (lifetime total) |
| return_unit_ratio | 0.016 | 0.092 | 0.030 | 0.010 | stable |  |
| avg_order_value | 0.014 | 0.038 | 383.720 | 384.080 | stable |  |
| revenue_180 | 0.005 | 0.028 | 1,308 | 1,443 | stable |  |
| orders_180 | 0.003 | 0.023 | 2.900 | 3.020 | stable |  |
| is_uk | 0.000 | 0.018 | 0.920 | 0.900 | stable |  |


**Action:** Plan a retrain: overdue_ratio moved a lot (the churn scores themselves are stable). At that retrain, test replacing lifetime totals with per-month rates, which would not drift with age.
