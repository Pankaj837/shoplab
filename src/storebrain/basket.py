"""Step 1.5 - what is bought together (Apriori, Eclat) and a product recommender.

Run:  setup/py.sh -m src.storebrain.basket
"""
import time
from collections import defaultdict

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from src.common.paths import MODELS
from src.common.report import save_fig, save_json
from src.storebrain.data import load_tables

SPLIT_DATE = pd.Timestamp("2011-09-01")   # recommender: learn before, test after
CHOOSE_DATE = pd.Timestamp("2011-06-01")  # the method is picked on June-August, so the test months only report it


def eclat(transactions, min_count, max_len=3):
    """Eclat written from scratch. Each item keeps the set of baskets it is in (its 'tidset');
    an itemset's support is the size of the intersection of its items' tidsets.
    transactions: list of sets of items.  Returns {frozenset(items): count}."""
    tids = defaultdict(set)
    for tid, basket in enumerate(transactions):
        for item in basket:
            tids[item].add(tid)
    level = sorted((i, t) for i, t in tids.items() if len(t) >= min_count)
    found = {}

    def grow(prefix, candidates):
        for i, (item, tidset) in enumerate(candidates):
            itemset = prefix + (item,)
            found[frozenset(itemset)] = len(tidset)
            if len(itemset) >= max_len:
                continue
            nxt = []
            for other, other_t in candidates[i + 1:]:
                both = tidset & other_t
                if len(both) >= min_count:
                    nxt.append((other, both))
            if nxt:
                grow(itemset, nxt)
    grow((), level)
    return found


def baskets_from_sales(sales):
    return sales.groupby("invoice")["stock_code"].agg(lambda s: frozenset(s))


def one_hot(baskets, items):
    index = {s: i for i, s in enumerate(items)}
    rows, cols = [], []
    for r, basket in enumerate(baskets):
        for item in basket:
            if item in index:
                rows.append(r)
                cols.append(index[item])
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(baskets), len(items)))


def hit_rate_at_k(score_fn, test_baskets, k=10, seed=0, n=3000):
    rng = np.random.default_rng(seed)
    pool = [b for b in test_baskets if len(b) >= 3]
    chosen = rng.choice(len(pool), min(n, len(pool)), replace=False)
    hits = rr = 0
    for i in chosen:
        basket = sorted(pool[i])
        hidden = basket[int(rng.integers(len(basket)))]
        query = [x for x in basket if x != hidden]
        top = score_fn(query, k)
        if hidden in top:
            hits += 1
            rr += 1 / (top.index(hidden) + 1)
    return {"hit_rate": hits / len(chosen), "mrr": rr / len(chosen), "baskets_tested": int(len(chosen))}


def build_recommenders(train_b) -> dict:
    """Three ways to suggest a product, each learned from the given baskets only: {name: function(query, k)}."""
    items = sorted(set().union(*train_b))
    idx = {s: i for i, s in enumerate(items)}
    M = one_hot(list(train_b), items)                      # baskets x items
    popularity = np.asarray(M.sum(axis=0)).ravel()
    pop_rank = [items[i] for i in np.argsort(-popularity)]

    def popular(query, k):
        q = set(query)
        return [s for s in pop_rank if s not in q][:k]

    Mn = normalize(M, axis=0)                              # each item column has length 1
    cosine = (Mn.T @ Mn).toarray().astype(np.float32)      # item x item cosine similarity
    np.fill_diagonal(cosine, 0)

    def item_item(query, k):
        q = [idx[s] for s in query if s in idx]
        if not q:
            return popular(query, k)
        sc = cosine[q].sum(axis=0)
        sc[q] = -1
        return [items[i] for i in np.argsort(-sc)[:k]]

    svd = TruncatedSVD(64, random_state=0).fit(M)
    V = normalize(svd.components_.T)                       # item vectors

    def svd_rec(query, k):
        q = [idx[s] for s in query if s in idx]
        if not q:
            return popular(query, k)
        sc = V @ V[q].mean(axis=0)
        sc[q] = -1
        return [items[i] for i in np.argsort(-sc)[:k]]

    return {"most popular items": popular, "item-item cosine": item_item, "SVD latent factors (64)": svd_rec}


def main():
    sales, _, products = load_tables()
    name = dict(zip(products["stock_code"], products["description"]))
    all_baskets = baskets_from_sales(sales)
    out = {"n_baskets": len(all_baskets)}

    # --- association rules on the 300 most common items
    top_items = sales["stock_code"].value_counts().head(300).index.tolist()
    restricted = [frozenset(b & set(top_items)) for b in all_baskets]
    restricted = [b for b in restricted if len(b) >= 2]
    min_support = 0.015
    min_count = int(np.ceil(min_support * len(restricted)))
    X = one_hot(restricted, top_items)
    frame = pd.DataFrame.sparse.from_spmatrix(X.astype(bool), columns=top_items)
    t0 = time.time()
    # low_memory: counts candidate by candidate. Without it this one step needed 3.5 GB of memory.
    freq = apriori(frame, min_support=min_support, use_colnames=True, max_len=3, low_memory=True)
    t_apriori = time.time() - t0
    t0 = time.time()
    ecl = eclat(restricted, min_count, max_len=3)
    t_eclat = time.time() - t0
    ap = {frozenset(r.itemsets): round(r.support * len(restricted)) for r in freq.itertuples()}
    out["apriori"] = {"itemsets": len(ap), "seconds": round(t_apriori, 2)}
    out["eclat"] = {"itemsets": len(ecl), "seconds": round(t_eclat, 2)}
    out["apriori_and_eclat_agree"] = ap == ecl
    rules = association_rules(freq, metric="lift", min_threshold=1.5)
    rules = rules[(rules["confidence"] >= 0.4) & (rules["antecedents"].map(len) == 1)].copy()
    rules["if_bought"] = rules["antecedents"].map(lambda s: name.get(next(iter(s)), "?"))
    rules["also_bought"] = rules["consequents"].map(lambda s: " + ".join(sorted(name.get(c, "?") for c in s)))   # all of them
    order = ["lift", "confidence", "if_bought", "also_bought"]                    # ties always come out in the same order
    top_rules = rules.sort_values(order, ascending=[False, False, True, True]).head(15)[
        ["if_bought", "also_bought", "support", "confidence", "lift"]]
    out["top_rules"] = top_rules
    out["n_rules_lift_over_1_5"] = int(len(rules))
    print(top_rules.to_string())

    # --- recommender: pick the method on an earlier period, then report all three on the untouched test period
    first = sales.groupby("invoice")["invoice_date"].min().reindex(all_baskets.index)
    earlier = build_recommenders(all_baskets[first < CHOOSE_DATE])
    choose_b = list(all_baskets[(first >= CHOOSE_DATE) & (first < SPLIT_DATE)])
    on_validation = {n: hit_rate_at_k(fn, choose_b) for n, fn in earlier.items()}
    out["recommender_hit_rate_on_validation"] = on_validation
    out["recommender_chosen"] = max(on_validation, key=lambda n: on_validation[n]["hit_rate"])
    if out["recommender_chosen"] != "item-item cosine":
        raise RuntimeError(f"the validation period now picks {out['recommender_chosen']}: deploy that one instead")

    train_b = all_baskets[first < SPLIT_DATE]
    test_b = list(all_baskets[first >= SPLIT_DATE])
    res = {n: hit_rate_at_k(fn, test_b) for n, fn in build_recommenders(train_b).items()}
    out["recommender_hit_rate_at_10"] = res
    out["recommender_split"] = {"train_baskets": len(train_b), "test_baskets": len(test_b), "split": str(SPLIT_DATE.date())}
    print(res)

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.bar(list(res), [v["hit_rate"] * 100 for v in res.values()])
    ax.set_ylabel("hidden item found in top 10 (%)")
    ax.set_title("Recommender: hide one item of a basket, find it again")
    plt.setp(ax.get_xticklabels(), rotation=12)
    save_fig("storebrain", "recsys_hit_rate", fig)

    # --- the deployed recommender uses ALL baskets
    items_all = sorted(set().union(*all_baskets))
    Ma = one_hot(list(all_baskets), items_all)
    Mn_a = normalize(Ma, axis=0)
    cos_a = (Mn_a.T @ Mn_a).toarray().astype(np.float32)
    np.fill_diagonal(cos_a, 0)
    neighbours = {items_all[i]: [(items_all[j], float(cos_a[i, j])) for j in np.argsort(-cos_a[i])[:20] if cos_a[i, j] > 0]
                  for i in range(len(items_all))}
    pop_all = {items_all[i]: int(np.asarray(Ma.sum(axis=0)).ravel()[i]) for i in range(len(items_all))}
    joblib.dump({"neighbours": neighbours, "popularity": pop_all, "names": name}, MODELS / "recommender.joblib")
    save_json("storebrain", "basket", out)


if __name__ == "__main__":
    main()
