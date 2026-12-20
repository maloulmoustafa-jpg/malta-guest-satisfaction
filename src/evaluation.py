"""
evaluation.py: validation, tuning and significance testing (Proposal 5.5).

- Folds are grouped by listing, so a listing present in both snapshots never
  sits in training and testing at once (9,096 listings appear in both).
- Settings are tuned by random search inside each training fold only.
- Regression is scored by RMSE and MAE against a baseline that always predicts
  the training mean, overall and by rating band.
- The median split classification takes its threshold from the training fold
  and is scored by accuracy, F1 and ROC AUC, with class shares reported.
- Model differences use the corrected resampled t test (Nadeau and Bengio, 2003).
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier, XGBRegressor

from . import config
from .features import build_preprocessor, get_feature_set


# ── Folds ─────────────────────────────────────────────────────
def grouped_folds(groups: pd.Series, n_folds=config.N_FOLDS, n_repeats=None, seed=config.SEED):
    """Repeated K fold split where all rows of a listing land in the same fold."""
    n_repeats = n_repeats or config.N_REPEATS_RUN
    groups = pd.Series(groups).reset_index(drop=True)
    unique = groups.unique()
    folds = []
    for r in range(n_repeats):
        rng = np.random.default_rng(seed + r)
        order = rng.permutation(unique)
        fold_of = pd.Series(np.arange(len(order)) % n_folds, index=order)
        assigned = groups.map(fold_of).to_numpy()
        for k in range(n_folds):
            test = np.where(assigned == k)[0]
            train = np.where(assigned != k)[0]
            folds.append({"repeat": r, "fold": k, "train": train, "test": test})
    return folds


# ── Models and search spaces (Design chapter, Table 3.3) ──────
def model_and_space(name: str, task: str):
    fast = config.FAST_MODE
    if name == "baseline":
        return (DummyRegressor(strategy="mean") if task == "regression"
                else DummyClassifier(strategy="most_frequent")), {}
    if name == "ridge":
        if task == "regression":
            return Ridge(), {"model__alpha": loguniform(1e-3, 1e3)}
        return LogisticRegression(max_iter=2000), {"model__C": loguniform(1e-3, 1e3)}
    if name == "random_forest":
        cls = RandomForestRegressor if task == "regression" else RandomForestClassifier
        return cls(n_estimators=100 if fast else config.RF_TREES, random_state=config.SEED, n_jobs=-1), {
            "model__max_depth": [None, 8, 12, 16, 24],
            "model__min_samples_leaf": [1, 2, 5, 10, 20],
            "model__max_features": ["sqrt", 0.3, 0.5],
        }
    if name == "xgboost":
        cls = XGBRegressor if task == "regression" else XGBClassifier
        return cls(tree_method="hist", random_state=config.SEED, n_jobs=-1, verbosity=0), {
            "model__n_estimators": randint(100, 300) if fast else randint(200, 800),
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__max_depth": randint(3, 9),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.5, 0.5),
            "model__min_child_weight": randint(1, 11),
            "model__reg_lambda": loguniform(0.1, 10),
        }
    raise ValueError(name)


def make_pipeline(numeric, categorical, model):
    return Pipeline([("prep", build_preprocessor(numeric, categorical)), ("model", model)])


# ── Metrics ───────────────────────────────────────────────────
def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def band_errors(y_true, y_pred) -> dict:
    """MAE within each rating band, so failure on low rated listings is visible."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {}
    for lo, hi, label in config.RATING_BANDS:
        m = (y_true >= lo) & (y_true < hi)
        out[f"mae_{label}"] = float(mean_absolute_error(y_true[m], y_pred[m])) if m.any() else np.nan
        out[f"n_{label}"] = int(m.sum())
    return out


def band_weights(y_train) -> np.ndarray:
    """Training weights that give each rating band the same total weight.

    Listings below 4.5 are about one in seven of the sample, so an unweighted model
    learns mostly from highly rated listings. Each row is weighted by the inverse
    share of its band in the training fold, scaled so the weights average 1.
    No rows are copied or invented, unlike oversampling.
    """
    y_train = np.asarray(y_train)
    band = np.digitize(y_train, [hi for _, hi, _ in config.RATING_BANDS[:-1]])
    share = np.bincount(band, minlength=len(config.RATING_BANDS)) / len(band)
    w = 1.0 / share[band]
    return w / w.mean()


def median_split(y_train, y):
    """Label 1 if the rating is above the training median, else 0.

    Many listings sit exactly on the median (4.81) or on 5, so 'above versus at
    or below' is used and the class shares are reported for each fold.
    """
    thr = float(np.median(y_train))
    return (np.asarray(y) > thr).astype(int), thr


# ── Cross validation ──────────────────────────────────────────
def run_cv(df, feature_set, model_name, folds, task="regression", target=config.TARGET, drop=(), weighted=False,
           tune=True):
    """Nested cross validation for one feature set and one model.

    weighted : if True, rating bands are balanced with band_weights, computed
               from the training fold only (robustness check in notebook 07b).
    tune     : if False, the model keeps its default settings (tuning check in notebook 05).
    Returns one row per outer fold with the metrics and the tuned settings.
    """
    numeric, categorical = get_feature_set(feature_set, df, drop=drop)
    X = df[numeric + categorical]
    y_cont = df[target].to_numpy()
    groups = df[config.GROUP_COL].to_numpy()
    rows = []
    for f in folds:
        tr, te = f["train"], f["test"]
        if task == "classification":
            y_tr, thr = median_split(y_cont[tr], y_cont[tr])
            y_te, _ = median_split(y_cont[tr], y_cont[te])
        else:
            y_tr, y_te, thr = y_cont[tr], y_cont[te], np.nan
        model, space = model_and_space(model_name, task)
        space = space if tune else {}
        pipe = make_pipeline(numeric, categorical, model)
        fit_kw = {"model__sample_weight": band_weights(y_tr)} if weighted else {}
        if space:
            search = RandomizedSearchCV(
                pipe, space, n_iter=config.N_ITER_RUN,
                cv=GroupKFold(n_splits=config.INNER_FOLDS_RUN),
                scoring="neg_root_mean_squared_error" if task == "regression" else "roc_auc",
                random_state=config.SEED + f["repeat"] * 100 + f["fold"], n_jobs=1, refit=True)
            search.fit(X.iloc[tr], y_tr, groups=groups[tr], **fit_kw)
            fitted, params = search.best_estimator_, search.best_params_
        else:
            fitted, params = pipe.fit(X.iloc[tr], y_tr, **fit_kw), {}
        row = {"feature_set": feature_set, "model": model_name, "weighted": weighted, "tuned": bool(space), "repeat": f["repeat"], "fold": f["fold"],
               "n_train": len(tr), "n_test": len(te), "params": str(params)}
        if task == "regression":
            p = fitted.predict(X.iloc[te])
            row.update(rmse=rmse(y_te, p), mae=float(mean_absolute_error(y_te, p)), r2=float(r2_score(y_te, p)),
                       **band_errors(y_te, p))
        else:
            prob = fitted.predict_proba(X.iloc[te])[:, 1]
            pred = (prob >= 0.5).astype(int)
            row.update(threshold=thr, share_high=float(y_te.mean()),
                       accuracy=float(accuracy_score(y_te, pred)), f1=float(f1_score(y_te, pred, zero_division=0)),
                       roc_auc=float(roc_auc_score(y_te, prob)) if len(np.unique(y_te)) > 1 else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def parse_params(text):
    """Turn a saved best_params_ string back into a dict (numpy floats written as np.float64(x))."""
    import ast, re
    if not isinstance(text, str) or text in ("{}", ""):
        return {}
    return ast.literal_eval(re.sub(r"np\.(?:float64|int64)\(([^)]*)\)", r"\1", text))


def refit_predictions(df, feature_set, model_name, folds, saved, task="regression", target=config.TARGET):
    """Refit every outer fold with the settings its own nested search chose, and return the predictions.

    No search is repeated, so the predictions match the original run. `saved` holds that run's rows
    for this configuration (repeat, fold, params). Returns one row per test row and fold, with the
    true value, the prediction and, for classification, the predicted probability.
    """
    numeric, categorical = get_feature_set(feature_set, df)
    X = df[numeric + categorical]
    y_cont = df[target].to_numpy()
    lookup = {(int(r.repeat), int(r.fold)): r.params for r in saved.itertuples()}
    out = []
    for f in folds:
        key = (f["repeat"], f["fold"])
        if key not in lookup:
            continue
        tr, te = f["train"], f["test"]
        model, _ = model_and_space(model_name, task)
        pipe = make_pipeline(numeric, categorical, model).set_params(**parse_params(lookup[key]))
        if task == "classification":
            y_tr, thr = median_split(y_cont[tr], y_cont[tr])
            y_te, _ = median_split(y_cont[tr], y_cont[te])
            pipe.fit(X.iloc[tr], y_tr)
            prob = pipe.predict_proba(X.iloc[te])[:, 1]
            out.append(pd.DataFrame({"repeat": f["repeat"], "fold": f["fold"], "row": te, "y": y_te,
                                     "prob": prob, "pred": (prob >= 0.5).astype(int)}))
        else:
            pipe.fit(X.iloc[tr], y_cont[tr])
            out.append(pd.DataFrame({"repeat": f["repeat"], "fold": f["fold"], "row": te, "y": y_cont[te],
                                     "pred": pipe.predict(X.iloc[te])}))
    return pd.concat(out, ignore_index=True)


def regression_metrics(y, p):
    """Every regression measure reported in Chapter 4, for one fold."""
    from sklearn.metrics import max_error, median_absolute_error, mean_absolute_percentage_error
    err = np.abs(p - y)
    return {"rmse": rmse(y, p), "mse": float(mean_squared_error(y, p)), "mae": float(mean_absolute_error(y, p)),
            "median_ae": float(median_absolute_error(y, p)), "mape": float(mean_absolute_percentage_error(y, p)),
            "r2": float(r2_score(y, p)), "max_error": float(max_error(y, p)),
            "within_0.10": float((err <= 0.10).mean()), "within_0.25": float((err <= 0.25).mean())}


def classification_metrics(y, pred, prob):
    """Every classification measure reported in Chapter 4, for one fold (positive class = above the median)."""
    from sklearn.metrics import balanced_accuracy_score, precision_score, recall_score, average_precision_score
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tp = int(((pred == 1) & (y == 1)).sum())
    two = len(np.unique(y)) > 1
    return {"accuracy": float(accuracy_score(y, pred)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)), "recall": float(recall_score(y, pred, zero_division=0)),
            "specificity": tn / (tn + fp) if tn + fp else np.nan, "f1": float(f1_score(y, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, prob)) if two else np.nan,
            "pr_auc": float(average_precision_score(y, prob)) if two else np.nan,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


# ── Significance ──────────────────────────────────────────────
def corrected_resampled_ttest(diffs, n_train, n_test):
    """Nadeau and Bengio (2003) corrected resampled t test.

    Fold scores share training data, so the plain t test is too confident.
    The variance is inflated by (1/J + n_test/n_train), with J the number of folds.
    Returns (mean difference, t statistic, two sided p value).
    """
    d = np.asarray(diffs, dtype=float)
    J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float(d.mean()), np.inf if d.mean() != 0 else 0.0, 0.0 if d.mean() != 0 else 1.0
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return float(d.mean()), float(t), float(p)


def equivalence_from_summary(gain, p, n_folds=15, margin=0.01, level=0.90, p_significance=None, alpha=0.05):
    """Two one sided tests (Lakens, 2017) for a corrected resampled t test.

    Rebuilds the corrected standard error from the reported mean gain and its
    two sided p value, then asks whether the 90% interval of the gain lies
    inside plus or minus `margin` stars. Equivalence and a significant
    difference are separate properties and can hold together: a gain can be
    real yet known to be smaller than the margin. `p_significance` is the p
    value used for the significance part, for example Holm adjusted within a
    family, and defaults to `p`.
    Returns (low, high, tost_p, reading).
    """
    df = n_folds - 1
    if p >= 1 or gain == 0:
        return np.nan, np.nan, np.nan, "inconclusive"
    t = stats.t.isf(p / 2, df) * np.sign(gain)
    se = abs(gain / t)
    q = stats.t.ppf(1 - (1 - level) / 2, df)
    low, high = gain - q * se, gain + q * se
    tost_p = max(stats.t.sf((gain + margin) / se, df), stats.t.cdf((gain - margin) / se, df))
    significant = (p if p_significance is None else p_significance) < alpha
    if -margin < low and high < margin:
        if significant:
            reading = "equivalent, and significantly " + ("better" if gain > 0 else "worse")
        else:
            reading = "equivalent, no significant difference"
    elif low >= margin:
        reading = "better by at least the margin"
    elif high <= -margin:
        reading = "worse by at least the margin"
    else:
        reading = "inconclusive"
    return float(low), float(high), float(tost_p), reading


def holm(pvalues):
    """Holm (1979) step down adjustment for a family of tests.

    Sort the p values, multiply the i th smallest by (m - i), keep the running
    maximum so the order is preserved, and cap at 1. Controls the chance of
    any false positive in the family at alpha without assuming independence.
    """
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def compare(results, a, b, metric="rmse"):
    """Test whether configuration a beats b on paired folds.

    a, b : (feature_set, model) tuples. For rmse and mae lower is better,
    and band errors lower is better, for accuracy, f1, r2 and roc_auc higher is better. 'gain' is positive when a is better.
    """
    ra = results[(results.feature_set == a[0]) & (results.model == a[1])].sort_values(["repeat", "fold"])
    rb = results[(results.feature_set == b[0]) & (results.model == b[1])].sort_values(["repeat", "fold"])
    sign = 1 if metric.startswith(("rmse", "mae")) else -1  # error metrics: lower is better
    diffs = sign * (rb[metric].to_numpy() - ra[metric].to_numpy())
    gain, t, p = corrected_resampled_ttest(diffs, ra["n_train"].mean(), ra["n_test"].mean())
    return {"a": f"{a[0]} / {a[1]}", "b": f"{b[0]} / {b[1]}", "metric": metric,
            "gain": gain, "t": t, "p": p, "significant": bool(p < config.ALPHA and gain > 0)}


# ── Resumable runs ────────────────────────────────────────────
def cached(key, fn, *args, **kwargs):
    """Run fn once and save its result table, so a long notebook can resume.

    Robustness notebooks run many configurations. If a run stops, finished
    configurations are read back instead of repeated. Results are identical
    either way because every step uses a fixed seed. Delete results/tables/cache
    to recompute everything.
    """
    folder = config.TABLES / "cache"
    folder.mkdir(exist_ok=True)
    path = folder / f"{key}{'_fast' if config.FAST_MODE else ''}.csv"
    if path.exists():
        return pd.read_csv(path)
    out = fn(*args, **kwargs)
    out.to_csv(path, index=False)
    return out


# ── Final fit and fast sample ─────────────────────────────────
def fit_final(df, feature_set, model_name, folds_for_tuning, drop=()):
    """Tune on the whole table with grouped folds, then refit on all rows."""
    numeric, categorical = get_feature_set(feature_set, df, drop=drop)
    model, space = model_and_space(model_name, "regression")
    pipe = make_pipeline(numeric, categorical, model)
    X, y, g = df[numeric + categorical], df[config.TARGET], df[config.GROUP_COL]
    if space:
        search = RandomizedSearchCV(pipe, space, n_iter=config.N_ITER_RUN,
                                    cv=GroupKFold(n_splits=config.INNER_FOLDS_RUN),
                                    scoring="neg_root_mean_squared_error",
                                    random_state=config.SEED, n_jobs=1)
        search.fit(X, y, groups=g)
        return search.best_estimator_, numeric, categorical, search.best_params_
    return pipe.fit(X, y), numeric, categorical, {}


def fast_sample(df, n=config.FAST_N_LISTINGS, seed=config.SEED):
    """All rows of a random set of listings, used only while FAST_MODE is on."""
    ids = pd.Series(df[config.GROUP_COL].unique()).sample(min(n, df[config.GROUP_COL].nunique()), random_state=seed)
    return df[df[config.GROUP_COL].isin(ids)].reset_index(drop=True)
