"""Step 1.4 - customer groups: K-Means, hierarchical clustering, PCA, Kernel PCA and LDA.

Run:  setup/py.sh -m src.storebrain.segments
"""
import sqlite3

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA, KernelPCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import trustworthiness
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.common.paths import DB_PATH, MODELS
from src.common.report import save_fig, save_json
from src.storebrain.data import build_split, load_tables

SEED = 42
CLUSTER_FEATURES = ["recency_days", "orders_total", "revenue_total", "tenure_days",
                    "avg_order_value", "distinct_products", "avg_gap_days", "return_unit_ratio"]


def all_customer_features(sales, returns):
    """Every customer who ever ordered, features as of the day after the last sale (no activity filter)."""
    import src.storebrain.data as d
    old = d.ACTIVE_DAYS
    d.ACTIVE_DAYS = 10 ** 6
    try:
        return d.latest_features(sales, returns)
    finally:
        d.ACTIVE_DAYS = old


def preprocess():
    return make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler())


def name_segments(frame, labels):
    """Plain-language names from the numbers (no guessing): recent/not recent x frequent x big."""
    q_r = frame["recency_days"].quantile([1 / 3, 2 / 3]).values
    q_f = frame["orders_total"].median()
    q_m = frame["revenue_total"].median()
    names, used = {}, {}
    for k in sorted(set(labels)):
        g = frame[labels == k]
        r, f, m = g["recency_days"].median(), g["orders_total"].median(), g["revenue_total"].median()
        recent = r <= q_r[0]
        lapsed = r >= q_r[1]
        if g["return_unit_ratio"].median() > 0.15:              # a group defined by sending goods back
            base = "Heavy returners"
        elif recent and f > q_f and m > q_m:
            base = "Champions"
        elif recent and f <= q_f:
            base = "Newer / occasional"
        elif lapsed and m > q_m:
            base = "Big spenders gone quiet"
        elif lapsed:
            base = "Lapsed small buyers"
        else:
            base = "Steady regulars"
        used[base] = used.get(base, 0) + 1
        names[k] = base if used[base] == 1 else f"{base} ({used[base]})"
    return names


def main():
    sales, returns, _ = load_tables()
    frame = all_customer_features(sales, returns).set_index("customer_id")
    X = frame[CLUSTER_FEATURES]
    pre = preprocess().fit(X)
    Z = pre.transform(X)
    out = {"n_customers": len(X)}

    # --- K-Means: elbow + silhouette
    ks = list(range(2, 11))
    inertia, sil = [], []
    for k in ks:
        km = KMeans(k, n_init=10, random_state=SEED).fit(Z)
        inertia.append(float(km.inertia_))
        sil.append(float(silhouette_score(Z, km.labels_, sample_size=4000, random_state=SEED)))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot(ks, inertia, marker="o"); axes[0].set_title("Elbow (inertia)"); axes[0].set_xlabel("k")
    axes[1].plot(ks, sil, marker="o"); axes[1].set_title("Silhouette"); axes[1].set_xlabel("k")
    save_fig("storebrain", "seg_choose_k", fig)
    candidates = [k for k in ks if 3 <= k <= 6]          # fewer than 3 is too coarse, more than 6 is too many to act on
    k_best = max(candidates, key=lambda k: sil[ks.index(k)])
    out.update(k_chosen=k_best, silhouette_by_k=dict(zip(ks, sil)), inertia_by_k=dict(zip(ks, inertia)))

    km = KMeans(k_best, n_init=20, random_state=SEED).fit(Z)
    labels = km.labels_

    # --- hierarchical (Ward) for comparison, plus a dendrogram on a sample
    hier = AgglomerativeClustering(n_clusters=k_best, linkage="ward").fit(Z)
    out["agreement_kmeans_vs_hierarchical_ARI"] = float(adjusted_rand_score(labels, hier.labels_))
    sample = np.random.default_rng(SEED).choice(len(Z), 120, replace=False)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    dendrogram(linkage(Z[sample], "ward"), ax=ax, no_labels=True, color_threshold=0)
    ax.set_title("Hierarchical clustering (Ward), 120 random customers")
    save_fig("storebrain", "seg_dendrogram", fig)

    names = name_segments(frame, labels)
    seg = pd.DataFrame({"customer_id": frame.index, "segment_id": labels,
                        "segment_name": [names[l] for l in labels],
                        "recency_days": frame["recency_days"].values, "orders": frame["orders_total"].values,
                        "revenue": frame["revenue_total"].values, "return_ratio": frame["return_unit_ratio"].values})
    summary = (seg.groupby(["segment_id", "segment_name"])
                  .agg(customers=("customer_id", "size"), median_recency_days=("recency_days", "median"),
                       median_orders=("orders", "median"), median_revenue=("revenue", "median"),
                       total_revenue=("revenue", "sum"), median_return_ratio=("return_ratio", "median")).reset_index())
    summary["share_of_customers"] = summary["customers"] / summary["customers"].sum()
    summary["share_of_revenue"] = summary["total_revenue"] / summary["total_revenue"].sum()
    summary["description"] = summary.apply(
        lambda r: (f"{int(r.customers)} customers ({r.share_of_customers:.0%}) bring {r.share_of_revenue:.0%} of revenue; "
                   f"typical customer ordered {r.median_orders:.0f} times, last {r.median_recency_days:.0f} days ago, "
                   f"spent GBP {r.median_revenue:,.0f}, returned {r.median_return_ratio:.0%} of units."), axis=1)
    out["segments"] = summary.sort_values("share_of_revenue", ascending=False)
    print(summary[["segment_name", "customers", "share_of_revenue", "description"]].to_string())

    # --- PCA vs Kernel PCA: which 2D picture keeps neighbours together? (trustworthiness)
    pca = PCA(2, random_state=SEED).fit(Z)
    P = pca.transform(Z)
    kp = KernelPCA(2, kernel="rbf", gamma=0.15, random_state=SEED)
    idx = np.random.default_rng(SEED).choice(len(Z), 1500, replace=False)
    K = kp.fit_transform(Z[idx])
    out["pca_explained_variance_2d"] = float(pca.explained_variance_ratio_.sum())
    out["trustworthiness_pca_2d"] = float(trustworthiness(Z[idx], P[idx], n_neighbors=10))
    out["trustworthiness_kernel_pca_2d"] = float(trustworthiness(Z[idx], K, n_neighbors=10))

    # --- LDA: the 2D view that best separates the segments
    lda = LinearDiscriminantAnalysis(n_components=2).fit(Z, labels)
    L = lda.transform(Z)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, M, t in ((axes[0], P, "PCA"), (axes[1], K, "Kernel PCA (rbf)"), (axes[2], L, "LDA (uses the segment labels)")):
        pts = M
        lab = labels if len(M) == len(labels) else labels[idx]
        for s in sorted(set(lab)):
            ax.scatter(pts[lab == s, 0], pts[lab == s, 1], s=5, alpha=0.5, label=names[s])
        ax.set_title(t)
    axes[0].legend(fontsize=7, markerscale=2)
    save_fig("storebrain", "seg_projections", fig)

    # --- LDA for churn: does one direction separate churners from stayers?
    train, val, test = build_split(sales, returns)
    both = pd.concat([train, val], ignore_index=True)
    pre2 = preprocess().fit(both[CLUSTER_FEATURES])
    lda2 = LinearDiscriminantAnalysis(n_components=1).fit(pre2.transform(both[CLUSTER_FEATURES]), both["churned"])
    s_test = lda2.transform(pre2.transform(test[CLUSTER_FEATURES])).ravel()
    out["lda_churn_direction_test_auc"] = float(roc_auc_score(test["churned"], s_test))

    # --- save: database table + model that can place a new customer
    with sqlite3.connect(DB_PATH) as con:
        seg.to_sql("customer_segments", con, if_exists="replace", index=False)
        summary.drop(columns=["description"]).to_sql("segment_summary", con, if_exists="replace", index=False)
        con.execute("CREATE INDEX IF NOT EXISTS idx_segments_customer ON customer_segments(customer_id)")
    joblib.dump({"pre": pre, "kmeans": km, "names": names, "features": CLUSTER_FEATURES}, MODELS / "segments.joblib")
    save_json("storebrain", "segments", out)
    print({k: v for k, v in out.items() if k != "segments"})


if __name__ == "__main__":
    main()
