# ShopLab: one online shop, four AI projects

Data science, deep learning, an AI agent and cloud engineering built around one online gift shop,
running **entirely free on a laptop** (6 GB GPU). It answers what a shop owner would ask: who is about to leave, what to
suggest next, what reviews say, and how to answer customers without inventing things.

### [Try the live demo](https://shoplab-demo.streamlit.app/) (StoreBrain, the shop predictions; nothing to install, it may need a minute to wake up)

```mermaid
flowchart LR
  D[(Shop database)] --> P1[StoreBrain<br>predictions and segments]
  R[(Reviews and photos)] --> P2[ReviewLens<br>deep learning]
  P1 --> P3[ShopPilot<br>AI help desk and analyst]
  P2 --> P3
  K[(Help pages)] --> P3
  P1 --> P4[ShipIt<br>API, tests, monitoring, AWS files]
  P2 --> P4
  P3 --> P4
```

## Results, measured on data the models never saw

| Task | Result | 95% range | Compared with |
|---|---|---|---|
| Which customers will stop buying (next 90 days) | ROC-AUC **0.768** (deployed model; **0.762** for the train-only ensemble) | 0.749 to 0.784 | 0.740 for a simple three-number model, 0.658 using only "days since last order" |
| What a customer will spend (next 90 days) | average error **£582** (two methods averaged) | £90 better to £8 worse than the simple rule: **may be luck** | £621 "same as last 90 days", £878 "the average" |
| Product recommendations: a hidden product is in the top 10 | **19.6%** knowing the rest of the basket; 8.4% from one product, as on a product page | 18.2% to 21.0% (first number) | 2.7% and 2.3% recommending bestsellers |
| Review positive or negative | **93.6%** (DistilBERT) | 92.9% to 94.2% | 89.2% TF-IDF, 87.9% best recurrent network on validation (GRU) |
| Clothing photos, 10 classes | **93.9%** (ResNet18) | 93.5% to 94.4% | 92.9% own CNN, 83.9% pixels + regression |
| Finding the right help page (first result), unseen questions | **82%** vector search | 69% to 90% | 66% keyword search |
| Agent picks the right tool, unseen requests | **91%** of 32 requests | 76% to 97% | 84% with a smaller 3B model |
| Answer contains the key fact, unseen questions (fixed search-then-answer chain, not the agent) | **92%** of 50 questions | 81% to 97% | 88% with the 3B model |
| Agent answer contains the key fact, unseen casually worded messages | **65%** of 40 messages | 50% to 78% | 9 of 40 before the fix below |

"Unseen" questions were written after the assistant was final; a later safety fix (a refund needs an order number the
customer wrote) changed it, so they were run again: right tool 88% and casual messages 68% the first time. On the
questions used to choose the search method and the model the first three ShopPilot rows read 96%, 94% and 94%: scores on
your own practice questions flatter you. Writing the new ones also showed that the model often answered casual messages
("plate turned up in bits this morning") without opening the help pages.
Now code searches them whenever the model answers without looking anything up ([details](3-shoppilot/RESULTS.md)).

The range is what luck in the choice of test cases alone could give ([details](4-shipit/reports/uncertainty.md)).
Not every result is good, and the weak ones are reported too: spend prediction barely beats the simple rule,
the headline writers built from scratch lose to copying the first five words, and the small local model only drives the multi-step "deep agent" when given explicit orders. Details: [StoreBrain](1-storebrain/RESULTS.md),
[ReviewLens](2-reviewlens/RESULTS.md), [ShopPilot](3-shoppilot/RESULTS.md),
[model cards](4-shipit/MODEL_CARDS.md), [fairness check](4-shipit/reports/fairness.md),
[drift report](4-shipit/reports/drift.md).

**Cleaning mattered.** The shop's biggest "order" (80,995 paper birds, £168,470) was cancelled 12 minutes after it was typed in.
1,218 such lines worth £340,061 were cancelled the same day; they are removed, so they never count as sales or good customers.

## What it looks like

| StoreBrain dashboard | ReviewLens: why it said "positive" |
|---|---|
| ![StoreBrain overview](assets/storebrain_overview.png) | ![ReviewLens explanation](assets/reviewlens_explain.png) |

More: [one customer's profile](assets/storebrain_customer.png), [model comparison page](assets/storebrain_models.png). Screenshots are taken from the real running apps (`streamlit run ...`).

## What is inside

| Project | Built with |
|---|---|
| [**StoreBrain**](1-storebrain/README.md): cleaning, statistics, regression, classification, clustering, basket analysis, forecasting, bandits, A/B test, a customer-value model written from scratch (BG/NBD), dashboard | pandas, scikit-learn, LightGBM, XGBoost, CatBoost, PyTorch, SHAP, SciPy, Streamlit |
| [**ReviewLens**](2-reviewlens/README.md): sentiment (with word-by-word explanations and a confidence check), autocomplete, encoder-decoder with attention, LoRA fine-tuning, image classification | PyTorch, Hugging Face Transformers, PEFT |
| [**ShopPilot**](3-shoppilot/README.md): help desk and staff analyst with memory, tools, refunds that need a human, 7 search methods, multi-agent report, MCP server | LangChain, LangGraph, CrewAI, Chroma, FAISS, Kuzu, Ollama |
| [**ShipIt**](4-shipit/README.md): protected API, container, CI, drift and fairness checks, AWS templates | FastAPI, Docker, GitHub Actions, CloudFormation, Glue, SageMaker |

## Safety choices in the agent
- Tools depend on who is signed in; the customer number comes from the session, never from the model.
- Database access is read-only and time-limited; a refund is checked in code, paused, and needs a named staff member (in the API,
  with a separate staff key). The check and the write are one locked step, so simultaneous approvals cannot pay twice.
- The person approving a refund is warned if the customer has already sent those products back.
- Links and images are removed from answers, so hostile text cannot make a page call an outside site.
- Numbers in reports are computed by code; model text containing other numbers is rejected or marked unverified.
- A word filter alone stopped none of the reworded attacks, so protection does not depend on it.

## Run it
Needs Ubuntu (WSL2 works) with Python 3.12, about 20 GB of disk and, for the training steps, an NVIDIA GPU with 6 GB.

1. Download *Online Retail II* from the [UCI repository](https://archive.ics.uci.edu/dataset/502) into `data/raw/`.
2. `bash setup/setup-all.sh` installs everything, builds the database, trains the models and runs the tests
   (the first run takes a few hours).
3. Try it:

```bash
setup/py.sh -m streamlit run src/storebrain/app.py      # sales dashboard
streamlit run demo/streamlit_app.py --server.address 127.0.0.1   # small version: no data download or training (pip install -r demo/requirements.txt)
setup/py.sh -m streamlit run src/reviewlens/app.py      # review models
setup/start-ollama.sh && setup/py.sh -m streamlit run src/shoppilot/app.py   # AI help desk
```

## Cost
Free. Paid services are refused unless switched on by hand: see [COSTS.md](COSTS.md).

## Limitations
- The AWS parts were checked on a laptop, and GitHub builds and starts the container; **neither was ever deployed**.
- Offer clicks and the A/B test are **simulated**. Help pages, test questions and support tickets are **invented**.
- Reviews and clothing photos are public datasets that do not come from this shop.
- The shop data is from 2009-2011.
- The agent tests are small (32 to 50 questions each, 12 + 10 attack messages) and written by the author, so differences of a few points are noise.
- The number check on model-written notes finds invented numbers, not a real number attached to the wrong name.
- About 1 in 3 casually worded messages still get a wrong or incomplete answer from the small local model, and it sometimes invents an answer the
  help pages do not contain; both are listed in the results.
- The one-command setup has only been run on the author's own laptop. A rebuild there from a fresh copy gave the same classic
  machine-learning, sentiment and agent scores; the image and headline models, trained on the GPU, moved by under 1 point.

## Data
[UCI Online Retail II](https://archive.ics.uci.edu/dataset/502) (CC BY 4.0), Amazon Review Polarity (Apache-2.0),
Fashion-MNIST (MIT).

Models (downloaded by the setup, not stored here): Qwen3-4B, Qwen2.5-0.5B, DistilBERT and the two MiniLM search models
(all Apache-2.0), and ResNet18 with ImageNet weights from torchvision.

## Licence
Code: MIT, see [LICENSE](LICENSE).
Data derived from UCI Online Retail II (`demo/bundle/` and the StoreBrain reports in `1-storebrain/reports/`) stays under CC BY 4.0.
