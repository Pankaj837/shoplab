# Fairness check: churn score

Test snapshot. 'Flagged' = the 20% with the highest score. Country is the only personal detail the data has.

| group | customers | really_churned | roc_auc | share_flagged | right_when_flagged | churners_found |
|---|---|---|---|---|---|---|
| UK | 2510 | 0.399 | 0.767 | 0.207 | 0.696 | 0.361 |
| outside UK | 270 | 0.352 | 0.757 | 0.137 | 0.622 | 0.242 |
| smaller spenders | 893 | 0.600 | 0.632 | 0.561 | 0.681 | 0.636 |
| bigger spenders | 1887 | 0.297 | 0.765 | 0.029 | 0.782 | 0.077 |


Smaller spenders are flagged 56% of the time and bigger spenders 3%. They also really churn more (60% against 30%), so part of that gap is true behaviour. The bigger problem: one shared list finds only 8% of the bigger spenders who leave, so to keep valuable customers rank each group on its own. Use the score to offer something, never to withdraw something.
