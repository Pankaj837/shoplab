# ShopPilot: an assistant for customers and staff

Answers from the shop's help pages, looks up orders, asks a person before any refund, and lets staff question the sales
data. It runs on a small local model. Results and weak spots: [RESULTS.md](RESULTS.md). Code:
[`src/shoppilot`](../src/shoppilot).

```bash
setup/start-ollama.sh                                    # the local model
setup/py.sh -m streamlit run src/shoppilot/app.py        # chat page
setup/run_shoppilot.sh                                   # every evaluation and demo
setup/crew.sh                                            # the CrewAI version of the weekly note (own environment)
```
Run the commands from the project's top folder. Help pages, questions, tickets and attack messages are invented.
