# Model cards

Historical demo data: none of these models should drive real decisions.

## Churn score

- **Use:** rank customers who may not order in the next 90 days
- **Trained on:** UCI Online Retail II, one UK gift retailer, 2009-2011 (monthly customer snapshots, split by time)
- **Measured:** test ROC-AUC 0.767 for the deployed model, which is refit on train + validation; the train-only ensemble chosen on validation scores 0.761 on the same test month (recency alone: 0.658)
- **Limits:** the base rate changes with the season, so use the ranking, not a fixed cut-off; weaker for small spenders, and one shared list misses most big spenders who leave (see reports/fairness.md)
- **Do not use for:** refusing service or pricing

## Return score

- **Use:** rank customers likely to send goods back
- **Trained on:** UCI Online Retail II, one UK gift retailer, 2009-2011 (monthly customer snapshots, split by time)
- **Measured:** test ROC-AUC 0.778 (past return lines alone: 0.725)
- **Limits:** mostly driven by past returns
- **Do not use for:** blocking or penalising a customer

## Spend in the next 90 days

- **Use:** rough value of a customer
- **Trained on:** UCI Online Retail II, one UK gift retailer, 2009-2011 (monthly customer snapshots, split by time)
- **Measured:** test mean absolute error GBP 586 (simple 'same as last 90 days' rule: GBP 624; difference GBP -39, 95% range -88 to 8). It is the average of a gradient-boosting model and a BG/NBD + Gamma-Gamma model
- **Limits:** very large buyers are badly estimated; the test month is the Christmas peak and the total is under-predicted
- **Do not use for:** budgets or credit limits

## Bought-together recommender

- **Use:** suggest products on a product page
- **Trained on:** the shop's invoices before September 2011
- **Measured:** hit-rate@10 0.199 against 0.032 for most popular
- **Limits:** new products have no history, so no suggestions
- **Do not use for:** anything beyond suggestions

## Review sentiment (DistilBERT)

- **Use:** positive or negative
- **Trained on:** 48,000 Amazon product reviews (English)
- **Measured:** accuracy 93.6% on 6,000 held-out reviews
- **Limits:** no neutral class; sarcasm and other languages are weak
- **Do not use for:** judging a person; moderation without a human

## Search autocomplete

- **Use:** next word in the search box
- **Trained on:** the shop's own product names
- **Measured:** top-3 accuracy 58.9%
- **Limits:** only knows words from past product names
- **Do not use for:** free text writing
