# Drift report

Reference: 30,749 training snapshots. Current: 3,474 active customers.

Churn score: PSI 0.03 (stable), mean 0.509 -> 0.536.

| column | psi | ks | reference_mean | current_mean | status | expected |
|---|---|---|---|---|---|---|
| tenure_days | 1.685 | 0.552 | 193.220 | 434.410 | BIG CHANGE | yes (lifetime total) |
| orders_total | 0.362 | 0.249 | 4.510 | 8.750 | BIG CHANGE | yes (lifetime total) |
| overdue_ratio | 0.356 | 0.272 | 2.710 | 1.250 | BIG CHANGE |  |
| units_total | 0.270 | 0.207 | 1,320 | 2,552 | BIG CHANGE | yes (lifetime total) |
| revenue_total | 0.244 | 0.201 | 2,090 | 4,253 | some change | yes (lifetime total) |
| distinct_products | 0.227 | 0.201 | 65.250 | 111.230 | some change | yes (lifetime total) |
| recency_days | 0.117 | 0.146 | 62.800 | 48.470 | some change |  |
| orders_90 | 0.084 | 0.116 | 1.510 | 1.890 | stable |  |
| revenue_90 | 0.083 | 0.117 | 686.540 | 972.290 | stable |  |
| avg_gap_days | 0.081 | 0.100 | 70.970 | 98.450 | stable |  |
| orders_30 | 0.077 | 0.136 | 0.500 | 0.800 | stable |  |
| return_lines | 0.059 | 0.101 | 2.270 | 4.230 | stable | yes (lifetime total) |
| return_unit_ratio | 0.044 | 0.093 | 0.020 | 0.020 | stable |  |
| avg_order_value | 0.014 | 0.039 | 385.120 | 407.970 | stable |  |
| revenue_180 | 0.005 | 0.028 | 1,323 | 1,499 | stable |  |
| orders_180 | 0.003 | 0.023 | 2.910 | 3.030 | stable |  |
| is_uk | 0.000 | 0.017 | 0.920 | 0.900 | stable |  |


**Action:** Plan a retrain: overdue_ratio moved a lot (the churn scores themselves are stable). At that retrain, test replacing lifetime totals with per-month rates, which would not drift with age.
