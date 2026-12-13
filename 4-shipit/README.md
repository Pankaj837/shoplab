# ShipIt: the service around the models

A protected web API, checks on the models after they are built, and files to put it on AWS (never deployed).

| Page | What it answers |
|---|---|
| [Model cards](MODEL_CARDS.md) | what each model is for and where it fails |
| [Uncertainty](reports/uncertainty.md) | how sure are the headline numbers |
| [Fairness](reports/fairness.md) | does the churn model treat groups differently |
| [Drift](reports/drift.md) | has the data moved since training |
| [Deploy guide](DEPLOY.md) | putting it online, and what that can cost |

```bash
SHIPIT_API_KEY=a-long-random-string setup/py.sh -m uvicorn src.shipit.api:app --port 8000    # docs at /docs
```
Code: [`src/shipit`](../src/shipit). Run the commands from the project's top folder.
