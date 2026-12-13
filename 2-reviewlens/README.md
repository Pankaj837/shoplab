# ReviewLens: deep learning on text and pictures

Is a review positive or negative (with the words that decided it), what comes next in a product search, a short headline
for a review, and what kind of clothing is in a photo. Results: [RESULTS.md](RESULTS.md). Code:
[`src/reviewlens`](../src/reviewlens).

```bash
setup/run_reviewlens_text.sh                             # classic and recurrent networks
setup/run_reviewlens_deep.sh                             # DistilBERT, headline writer, pictures (needs a GPU)
setup/py.sh -m streamlit run src/reviewlens/app.py       # try it
```
Run the commands from the project's top folder. The reviews and photos are public datasets, not from this shop.
