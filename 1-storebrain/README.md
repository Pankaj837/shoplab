# StoreBrain: predictions for the shop

Cleans two years of sales, then answers: who will stop buying, what will they spend, what sells together, how much
will sell next week, and which offer to show. Results: [RESULTS.md](RESULTS.md). Code: [`src/storebrain`](../src/storebrain).

```bash
setup/py.sh -m src.storebrain.load_data                  # raw spreadsheet -> database (once)
setup/run_storebrain.sh                                  # every model and report, 20-30 minutes
setup/py.sh -m streamlit run src/storebrain/app.py       # the dashboard
```
Run the commands from the project's top folder. Offer clicks and the A/B test are simulated.
