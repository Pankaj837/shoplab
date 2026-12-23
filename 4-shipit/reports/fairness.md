# Fairness check: churn score

Test snapshot. 'Flagged' = the 20% with the highest score. Country is the only personal detail the data has.

| group | customers | really_churned | roc_auc | share_flagged | right_when_flagged | churners_found |
|---|---|---|---|---|---|---|
| UK | 2510 | 0.399 | 0.769 | 0.205 | 0.707 | 0.364 |
| outside UK | 270 | 0.352 | 0.746 | 0.152 | 0.634 | 0.274 |
| smaller spenders | 893 | 0.600 | 0.635 | 0.552 | 0.694 | 0.638 |
| bigger spenders | 1887 | 0.297 | 0.767 | 0.033 | 0.762 | 0.086 |


Smaller spenders are flagged 55% of the time and bigger spenders 3%. They also really churn more (60% against 30%), so part of that gap is true behaviour. The bigger problem: one shared list finds only 9% of the bigger spenders who leave, so to keep valuable customers rank each group on its own. Use the score to offer something, never to withdraw something.
