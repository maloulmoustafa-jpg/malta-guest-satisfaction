"""
explain.py: grouped SHAP rankings, the H3 stability rule and model agreement (Proposal 5.6).

SHAP misleads when features move together (Aas, Jullum and Loland, 2021), so
features whose absolute Spearman correlation exceeds 0.7 are merged into one
group before ranking. One hot columns are summed back to their source variable.
"""
import itertools

import numpy as np
import pandas as pd

from . import config


def correlation_groups(df: pd.DataFrame, numeric, threshold=config.CORR_THRESHOLD) -> dict:
    """Map each numeric feature to a group name. Correlated features share a group.

    Groups are the connected components of the graph whose edges join pairs
    with |Spearman rho| above the threshold.
    """
    corr = df[numeric].corr(method="spearman").abs().fillna(0)
    parent = {c: c for c in numeric}

    def find(c):
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c

    for a, b in itertools.combinations(numeric, 2):
        if corr.loc[a, b] > threshold:
            parent[find(a)] = find(b)
    members = {}
    for c in numeric:
        members.setdefault(find(c), []).append(c)
    mapping = {}
    for cols in members.values():
        name = " + ".join(sorted(cols)) if len(cols) > 1 else cols[0]
        for c in cols:
            mapping[c] = name
    return mapping


def shap_table(pipe, X_sample: pd.DataFrame, X_background: pd.DataFrame, cache_dir=None, chunk=250) -> pd.DataFrame:
    """SHAP values for the transformed columns of a fitted pipeline.

    cache_dir : optional folder. Tree SHAP on deep Random Forests is slow, so values
                are computed in chunks and each chunk is saved, letting an
                interrupted run resume. The model is refitted with the same seed,
                so saved chunks match the refitted model.
    """
    import shap
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    cols = prep.get_feature_names_out()
    Xs = pd.DataFrame(prep.transform(X_sample), columns=cols)
    if hasattr(model, "feature_importances_"):
        explainer = shap.TreeExplainer(model)
        if cache_dir is None:
            values = explainer.shap_values(Xs, check_additivity=False)
        else:
            cache_dir.mkdir(parents=True, exist_ok=True)
            parts = []
            for start in range(0, len(Xs), chunk):
                path = cache_dir / f"rows_{start:05d}.csv"
                if path.exists():
                    parts.append(pd.read_csv(path).to_numpy())
                    continue
                part = np.asarray(explainer.shap_values(Xs.iloc[start:start + chunk], check_additivity=False))
                pd.DataFrame(part, columns=cols).to_csv(path, index=False)
                parts.append(part)
            values = np.vstack(parts)
    else:
        Xb = pd.DataFrame(prep.transform(X_background), columns=cols)
        values = shap.LinearExplainer(model, Xb).shap_values(Xs)
    return pd.DataFrame(np.asarray(values), columns=cols)


def group_name(column: str, categorical, corr_map: dict) -> str:
    for c in categorical:
        if column.startswith(c + "_"):
            return c
    return corr_map.get(column, column)


def grouped_importance(shap_df: pd.DataFrame, categorical, corr_map: dict) -> pd.Series:
    """Mean absolute SHAP value per feature group, largest first.

    Values within a group are summed per row before taking the absolute mean,
    so a group's share is not split between correlated members.
    """
    grouped = shap_df.T.groupby(lambda c: group_name(c, categorical, corr_map)).sum().T
    return grouped.abs().mean().sort_values(ascending=False)


def stability(rank_a: pd.Series, rank_b: pd.Series, k=config.STABILITY_TOP_K,
              min_overlap=config.STABILITY_MIN_OVERLAP) -> dict:
    """H3: at least min_overlap of the top k groups recur across the two rankings."""
    top_a, top_b = list(rank_a.index[:k]), list(rank_b.index[:k])
    shared = [g for g in top_a if g in top_b]
    common = rank_a.index.intersection(rank_b.index)
    rho = rank_a[common].rank().corr(rank_b[common].rank(), method="spearman") if len(common) > 2 else np.nan
    return {"top_a": top_a, "top_b": top_b, "shared": shared, "overlap": len(shared),
            "stable": len(shared) >= min_overlap, "spearman_all": rho}


def model_agreement(rankings: dict, k=config.STABILITY_TOP_K) -> pd.DataFrame:
    """Top k overlap for every pair of models (descriptive, not a hypothesis)."""
    rows = []
    for (a, ra), (b, rb) in itertools.combinations(rankings.items(), 2):
        s = stability(ra, rb, k=k)
        rows.append({"model_a": a, "model_b": b, "overlap": s["overlap"], "shared": ", ".join(s["shared"])})
    return pd.DataFrame(rows)
