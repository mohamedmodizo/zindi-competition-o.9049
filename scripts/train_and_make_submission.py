import warnings
warnings.filterwarnings("ignore")

import os
from pathlib import Path
from datetime import datetime, timezone
from typing import Tuple

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.base import BaseEstimator, TransformerMixin


# Optional dependency for IEI dictionary aggregation
try:
    import duckdb  # type: ignore
except Exception:
    duckdb = None

class TargetEncoderMulticlass(BaseEstimator, TransformerMixin):
    """Leakage-safe multiclass target encoder for categorical columns.

    For each input categorical column, produces per-class conditional
    probabilities P(class | category). Works inside CV because each
    fold fits the encoder on its training split only.
    """

    def __init__(self, smoothing: float = 0.0, min_samples_leaf: int = 1, random_state: int | None = 42):
        self.smoothing = float(smoothing)
        self.min_samples_leaf = int(min_samples_leaf)
        self.random_state = random_state
        self.classes_ = None
        self.prior_ = None
        self.maps_ = None  # dict[col] -> dict[value] -> np.array([p_c])
        self.columns_ = None

    def fit(self, X, y=None):
        import numpy as np
        import pandas as pd
        if y is None:
            raise ValueError("TargetEncoderMulticlass requires y during fit.")
        if not hasattr(X, 'columns'):
            raise ValueError("TargetEncoderMulticlass expects a pandas DataFrame input.")
        y = pd.Series(y).astype(str)
        self.columns_ = list(X.columns)
        classes = np.sort(y.unique())
        self.classes_ = classes
        # Global priors
        prior = y.value_counts(normalize=True).reindex(classes).fillna(0.0).to_numpy()
        self.prior_ = prior
        maps = {}
        for col in self.columns_:
            s = X[col].astype(str)
            # counts per (value, class)
            ctab = pd.crosstab(s, y).reindex(columns=classes, fill_value=0)
            counts = ctab.sum(axis=1).astype(float)
            probs = ctab.div(counts.replace(0, np.nan), axis=0)
            # smoothing
            if self.smoothing > 0.0:
                lam = 1.0 / (1.0 + np.exp(-(counts - self.min_samples_leaf)))
                probs = probs.fillna(0.0)
                probs = (lam.to_numpy()[:, None] * probs.to_numpy()) + ((1 - lam.to_numpy())[:, None] * prior[None, :])
                probs = pd.DataFrame(probs, index=ctab.index, columns=ctab.columns)
            maps[col] = {val: probs.loc[val].to_numpy(dtype=float) for val in probs.index}
        self.maps_ = maps
        return self

    def transform(self, X):
        import numpy as np
        if not hasattr(X, 'columns'):
            raise ValueError("TargetEncoderMulticlass expects a pandas DataFrame input.")
        if self.classes_ is None or self.maps_ is None:
            raise RuntimeError("TargetEncoderMulticlass not fitted.")
        n = len(X)
        out_blocks = []
        for col in (self.columns_ or []):
            s = X[col].astype(str)
            mp = self.maps_.get(col, {})
            mat = np.vstack([mp.get(val, self.prior_) for val in s])
            out_blocks.append(mat)
        if not out_blocks:
            return np.empty((n, 0), dtype=float)
        return np.hstack(out_blocks)

    def get_feature_names_out(self, input_features=None):
        base = []
        for col in (self.columns_ or []):
            for cls in (self.classes_ or []):
                base.append(f"te__{col}__{cls}")
        return np.array(base, dtype=object)


def _moon_phase_fraction(dt_utc: datetime) -> float:
    """Approximate lunar phase fraction in [0,1]; 0=new, 0.5=full."""
    y, m, d = dt_utc.year, dt_utc.month, dt_utc.day
    if m < 3:
        y -= 1
        m += 12
    k1 = int(365.25 * (y + 4712))
    k2 = int(30.6 * (m + 1))
    ip = (k1 + k2 + d - 1524.5 - 2451550.1) / 29.53058867
    ip = ip - np.floor(ip)
    return float(ip)


def add_astronomy_features(df: pd.DataFrame, default_lat: float = 6.5) -> pd.DataFrame:
    out = df.copy()
    if 'prediction_time' not in out.columns:
        return out
    dt = pd.to_datetime(out['prediction_time'], errors='coerce', utc=True)
    out['moon_phase'] = dt.apply(lambda t: _moon_phase_fraction(t.to_pydatetime() if pd.notna(t) else datetime(2000, 1, 1, tzinfo=timezone.utc)))
    doy = dt.dt.dayofyear.fillna(1)
    out['doy_sin'] = np.sin(2 * np.pi * doy / 365.25)
    out['doy_cos'] = np.cos(2 * np.pi * doy / 365.25)
    lat_rad = np.radians(default_lat)
    decl = 0.409 * np.sin(2 * np.pi * (doy - 80) / 365.25)
    cos_omega = np.clip(-np.tan(lat_rad) * np.tan(decl), -1, 1)
    out['day_length_hours'] = (24 / np.pi) * np.arccos(cos_omega)
    return out


def add_iei_category_features_duckdb(df: pd.DataFrame, iei_dict_path: str) -> pd.DataFrame:
    if duckdb is None:
        print("DuckDB not available; skipping IEI category features.")
        return df
    dfd = df.copy()
    if 'ID' not in dfd.columns or 'indicator_description' not in dfd.columns:
        return dfd
    try:
        dict_df = pd.read_csv(iei_dict_path)
    except Exception as e:
        print(f"Could not read IEI dictionary at {iei_dict_path}: {e}")
        return dfd
    for col in ['regex', 'category']:
        if col not in dict_df.columns:
            print("IEI dictionary must contain 'regex' and 'category' columns. Skipping.")
            return dfd
    if 'weight' not in dict_df.columns:
        dict_df['weight'] = 1.0

    con = duckdb.connect()
    try:
        con.register('sub', dfd[['ID', 'indicator_description']].assign(
            indicator_description=lambda x: x['indicator_description'].fillna('').str.lower()
        ))
        con.register('dict', dict_df[['regex', 'category', 'weight']])
        long_df = con.execute(
            """
            WITH hits AS (
              SELECT s.ID, d.category, SUM(COALESCE(d.weight, 1.0)) AS wsum, COUNT(*) AS cnt
              FROM sub s
              JOIN dict d
                ON regexp_matches(s.indicator_description, d.regex)
              GROUP BY s.ID, d.category
            )
            SELECT s.ID, h.category, h.wsum, h.cnt
            FROM sub s
            LEFT JOIN hits h USING(ID)
            """
        ).fetch_df()
    finally:
        con.close()

    if long_df['category'].notna().any():
        cat_counts = long_df.pivot_table(index='ID', columns='category', values='cnt', aggfunc='sum', fill_value=0)
        cat_weights = long_df.pivot_table(index='ID', columns='category', values='wsum', aggfunc='sum', fill_value=0)
        cat_counts.columns = [f'iei_cnt__{c}' for c in cat_counts.columns]
        cat_weights.columns = [f'iei_wsum__{c}' for c in cat_weights.columns]
        wide = pd.concat([cat_counts, cat_weights], axis=1).reset_index()
        dfd = dfd.merge(wide, on='ID', how='left')
        for c in wide.columns:
            if c != 'ID':
                dfd[c] = dfd[c].fillna(0)
    return dfd


def enrich_with_db_features(train: pd.DataFrame, test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train = add_astronomy_features(train)
    test = add_astronomy_features(test)
    dict_path = Path('data/iei_dictionary.csv')
    if dict_path.exists():
        train = add_iei_category_features_duckdb(train, str(dict_path))
        test = add_iei_category_features_duckdb(test, str(dict_path))
    else:
        print("IEI dictionary not found at data/iei_dictionary.csv; skipping IEI category features.")
    return train, test


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if 'prediction_time' in df.columns:
        dt = pd.to_datetime(df['prediction_time'], errors='coerce')
        df['pt_hour'] = dt.dt.hour
        df['pt_wday'] = dt.dt.weekday
        df['pt_month'] = dt.dt.month
        df['pt_is_weekend'] = (df['pt_wday'] >= 5).astype('Int64')
        df['pt_hour_sin'] = np.sin(2 * np.pi * (df['pt_hour'].fillna(0) / 24))
        df['pt_hour_cos'] = np.cos(2 * np.pi * (df['pt_hour'].fillna(0) / 24))
    for c in ['community', 'district', 'indicator', 'indicator_description']:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip().str.lower().replace({'nan': np.nan, '': np.nan})
    if 'indicator_description' in df.columns:
        df['indicator_description'] = df['indicator_description'].fillna('')
    for c in ['confidence', 'predicted_intensity', 'forecast_length']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    if 'user_id' in df.columns:
        df['user_id'] = df['user_id'].astype('Int64').astype(str)
    if 'indicator' in df.columns and 'district' in df.columns:
        a = df['indicator'].fillna('')
        b = df['district'].fillna('')
        comb = a + '|' + b
        df['indicator__district'] = comb.replace({'|': np.nan})
    return df


def get_columns(df: pd.DataFrame):
    num_base = ['confidence', 'predicted_intensity', 'forecast_length', 'pt_hour', 'pt_wday', 'pt_month', 'pt_hour_sin', 'pt_hour_cos', 'community_freq', 'user_id_freq']
    extra_num = ['moon_phase', 'doy_sin', 'doy_cos', 'day_length_hours']
    num_cols = [c for c in num_base + extra_num if c in df.columns] + [c for c in df.columns if c.startswith('iei_cnt__') or c.startswith('iei_wsum__')]
    cat_cols = [c for c in ['community', 'district', 'indicator', 'user_id', 'pt_is_weekend', 'indicator__district'] if c in df.columns]
    drop_cols = [c for c in ['ID', 'prediction_time'] if c in df.columns]
    return num_cols, cat_cols, drop_cols


def make_cv(model: Pipeline, X: pd.DataFrame, y: np.ndarray, splits: int = 5, seed: int = 42, groups: np.ndarray | None = None):
    use_group = (os.getenv('USE_GROUP_CV', '0') == '1') and (groups is not None)
    if use_group:
        splitter = GroupKFold(n_splits=splits)
        split_iter = splitter.split(X, y, groups=groups)
    else:
        splitter = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(X, y)
    oof = np.empty_like(y, dtype=object)
    scores = []
    for fold, (tr, va) in enumerate(split_iter, 1):
        Xtr, Xva = X.iloc[tr], X.iloc[va]
        ytr, yva = y[tr], y[va]
        model.fit(Xtr, ytr)
        pred = model.predict(Xva)
        score = f1_score(yva, pred, average='macro')
        scores.append(score)
        oof[va] = pred
        print(f"Fold {fold}: macro F1 = {score:.5f}")
    mean_f1 = float(np.mean(scores))
    print(f"CV macro F1: {mean_f1:.5f} (+/- {np.std(scores):.5f})")
    return mean_f1, oof, scores


def cv_proba(model: Pipeline, X: pd.DataFrame, y: np.ndarray, splits: int = 5, seed: int = 42, groups: np.ndarray | None = None):
    use_group = (os.getenv('USE_GROUP_CV', '0') == '1') and (groups is not None)
    if use_group:
        splitter = GroupKFold(n_splits=splits)
        split_iter = splitter.split(X, y, groups=groups)
    else:
        splitter = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(X, y)
    oof_proba = None
    y_true = np.empty_like(y, dtype=object)
    classes_ = None
    for fold, (tr, va) in enumerate(split_iter, 1):
        Xtr, Xva = X.iloc[tr], X.iloc[va]
        ytr, yva = y[tr], y[va]
        model.fit(Xtr, ytr)
        if hasattr(model, 'predict_proba') or hasattr(model[-1], 'predict_proba'):
            proba = model.predict_proba(Xva)
        else:
            if hasattr(model, 'decision_function'):
                dec = model.decision_function(Xva)
                e = np.exp(dec - np.max(dec, axis=1, keepdims=True))
                proba = e / e.sum(axis=1, keepdims=True)
            else:
                raise RuntimeError('Model does not support predict_proba or decision_function')
        if oof_proba is None:
            oof_proba = np.zeros((len(y), proba.shape[1]), dtype=float)
        oof_proba[va] = proba
        y_true[va] = yva
        if classes_ is None:
            try:
                classes_ = model[-1].classes_
            except Exception:
                classes_ = np.unique(y)
    return y_true, oof_proba, classes_


def tune_class_multipliers(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray):
    grid = [0.5, 0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6]
    best_alpha = np.ones(len(classes))
    best_f1 = -1.0
    alpha = np.ones(len(classes))
    improved = True
    iters = 0
    while improved and iters < 10:
        improved = False
        iters += 1
        for k in range(len(classes)):
            best_k = alpha[k]
            best_k_f1 = -1.0
            for val in grid:
                alpha_try = alpha.copy()
                alpha_try[k] = val
                adj = proba * alpha_try[None, :]
                y_pred = classes[np.argmax(adj, axis=1)]
                f1 = f1_score(y_true, y_pred, average='macro')
                if f1 > best_k_f1 + 1e-8:
                    best_k_f1 = f1
                    best_k = val
            if best_k != alpha[k]:
                alpha[k] = best_k
                improved = True
        adj = proba * alpha[None, :]
        y_pred = classes[np.argmax(adj, axis=1)]
        f1 = f1_score(y_true, y_pred, average='macro')
        if f1 > best_f1 + 1e-8:
            best_f1 = f1
            best_alpha = alpha.copy()
    return best_alpha, best_f1


def main():
    wd = Path('.').resolve()
    train = pd.read_csv(wd / 'train.csv')
    test = pd.read_csv(wd / 'test.csv')

    # Enrich with astronomy + IEI dictionary features (local only)
    train, test = enrich_with_db_features(train, test)

    # Basic cleaning & features
    train = build_features(train)
    test = build_features(test)

    # Frequency encodings (label-free)
    if 'community' in train.columns:
        comm_freq = train['community'].value_counts(normalize=True)
        train['community_freq'] = train['community'].map(comm_freq).fillna(0.0)
        test['community_freq'] = test['community'].map(comm_freq).fillna(0.0)
    if 'user_id' in train.columns:
        user_freq = train['user_id'].value_counts(normalize=True)
        train['user_id_freq'] = train['user_id'].map(user_freq).fillna(0.0)
        test['user_id_freq'] = test['user_id'].map(user_freq).fillna(0.0)

    # Target
    if 'Target' not in train.columns:
        raise SystemExit("train.csv must contain 'Target' column")
    y = train['Target'].astype(str).values

    # Features table
    num_cols, cat_cols, drop_cols = get_columns(train)
    feature_cols = [c for c in train.columns if c not in set(drop_cols + ['Target'])]
    X = train[feature_cols]
    X_test = test[[c for c in feature_cols if c in test.columns]]

    # Preprocessors: sparse for linear (with TF-IDF), dense for tree boosting
    text_trs = []
    if 'indicator_description' in train.columns:
        text_trs = [
            ('txt_w', TfidfVectorizer(ngram_range=(1, 3), min_df=3, max_features=50000), 'indicator_description'),
            ('txt_c', TfidfVectorizer(analyzer='char', ngram_range=(3, 6), min_df=3, max_features=50000), 'indicator_description'),
        ]
    # OHE for sparse branch
    try:
        ohe_sparse = OneHotEncoder(handle_unknown='ignore', min_frequency=5)
    except TypeError:
        ohe_sparse = OneHotEncoder(handle_unknown='ignore')
    te_cols = [c for c in ['community', 'district', 'indicator', 'user_id'] if c in train.columns]
    trs_sparse = [
        ('num', Pipeline(steps=[('impute', SimpleImputer(strategy='median')), ('scaler', StandardScaler(with_mean=False))]), num_cols),
        ('cat', ohe_sparse, cat_cols),
        *text_trs,
    ]
    if te_cols:
        trs_sparse.insert(1, ('te', TargetEncoderMulticlass(), te_cols))
    pre_sparse = ColumnTransformer(
        transformers=trs_sparse, remainder='drop'
    )

    # OHE for dense branch
    try:
        ohe_dense = OneHotEncoder(handle_unknown='ignore', min_frequency=5, sparse_output=False)  # type: ignore
    except TypeError:
        ohe_dense = OneHotEncoder(handle_unknown='ignore', min_frequency=5, sparse=False)  # type: ignore
    # Exclude very high-cardinality identifiers like 'user_id' from dense OHE
    cat_cols_dense = [c for c in cat_cols if c != 'user_id']
    trs_dense = [
        ('num', Pipeline(steps=[('impute', SimpleImputer(strategy='median'))]), num_cols),
        ('cat', ohe_dense, cat_cols_dense),
    ]
    if te_cols:
        trs_dense.insert(1, ('te', TargetEncoderMulticlass(), te_cols))
    pre_dense = ColumnTransformer(
        transformers=trs_dense, remainder='drop'
    )

    # Models
    logreg = Pipeline([
        ('pre', pre_sparse),
        ('clf', LogisticRegression(max_iter=2000, class_weight='balanced', multi_class='multinomial', C=1.5, solver='saga', random_state=42))
    ])
    groups = train['user_id'].fillna('unknown').astype(str).values if 'user_id' in train.columns else None

    def make_hgb(learning_rate=0.07, max_leaf_nodes=31, min_samples_leaf=20, l2=0.0):
        return Pipeline([
            ('pre', pre_dense),
            ('clf', HistGradientBoostingClassifier(learning_rate=learning_rate, max_iter=400, max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf, l2_regularization=l2, random_state=42))
        ])

    hgb_grid = [
        {'learning_rate': 0.03, 'max_leaf_nodes': 31, 'min_samples_leaf': 20, 'l2': 0.0},
        {'learning_rate': 0.03, 'max_leaf_nodes': 63, 'min_samples_leaf': 50, 'l2': 0.1},
        {'learning_rate': 0.05, 'max_leaf_nodes': 31, 'min_samples_leaf': 20, 'l2': 0.0},
        {'learning_rate': 0.05, 'max_leaf_nodes': 63, 'min_samples_leaf': 20, 'l2': 0.0},
        {'learning_rate': 0.07, 'max_leaf_nodes': 31, 'min_samples_leaf': 50, 'l2': 0.0},
        {'learning_rate': 0.07, 'max_leaf_nodes': 63, 'min_samples_leaf': 50, 'l2': 0.1},
        {'learning_rate': 0.10, 'max_leaf_nodes': 31, 'min_samples_leaf': 50, 'l2': 0.0},
        {'learning_rate': 0.10, 'max_leaf_nodes': 63, 'min_samples_leaf': 20, 'l2': 0.1},
        {'learning_rate': 0.15, 'max_leaf_nodes': 127, 'min_samples_leaf': 100, 'l2': 0.1},
    ]

    print("Evaluating LogisticRegression...")
    print(f"Using {'GroupKFold' if (os.getenv('USE_GROUP_CV','0')=='1' and groups is not None) else 'StratifiedKFold'} for CV.")
    lr_f1, _, _ = make_cv(logreg, X, y, splits=5, groups=groups)

    print("Evaluating HGB candidates...")
    best_hgb = None
    best_hgb_f1 = -1.0
    best_params = None
    for p in hgb_grid:
        hgb = make_hgb(**p)
        f1, _, _ = make_cv(hgb, X, y, splits=5, groups=groups)
        if f1 > best_hgb_f1:
            best_hgb_f1 = f1
            best_hgb = hgb
            best_params = p
    print(f"Best HGB F1={best_hgb_f1:.5f} with params {best_params}")

    # OOF probabilities for blending and alpha tuning
    print("Computing OOF probabilities for blending and alpha tuning...")
    y_true_lr, oof_lr, classes_ = cv_proba(logreg, X, y, splits=5, groups=groups)
    y_true_hgb, oof_hgb, classes_hgb = cv_proba(best_hgb, X, y, splits=5, groups=groups)
    assert np.all(y_true_lr == y_true_hgb)
    y_true = y_true_lr
    if not np.array_equal(classes_, classes_hgb):
        idx_map = {c: i for i, c in enumerate(classes_hgb)}
        oof_hgb = oof_hgb[:, [idx_map[c] for c in classes_]]
    w_lr = max(lr_f1, 0)
    w_hgb = max(best_hgb_f1, 0)
    denom = w_lr + w_hgb if (w_lr + w_hgb) > 0 else 1.0
    blend_oof = (w_lr * oof_lr + w_hgb * oof_hgb) / denom
    tuned_alpha, tuned_oof_f1 = tune_class_multipliers(y_true, blend_oof, classes_)
    print(f"Blended OOF macro F1 (before alpha): {f1_score(y_true, classes_[np.argmax(blend_oof, axis=1)], average='macro'):.5f}")
    print(f"Tuned class multipliers (OOF macro F1={tuned_oof_f1:.5f}): {dict(zip(classes_, np.round(tuned_alpha, 3)))}")

    # Optional: per-forecast_length alpha tuning
    alpha_by_flen = {}
    if 'forecast_length' in train.columns:
        fl_vals = sorted(train['forecast_length'].dropna().unique().tolist())
        if len(fl_vals) >= 2:
            for fl in fl_vals:
                m = (train['forecast_length'].values == fl)
                if m.sum() > 0:
                    a_fl, f1_fl = tune_class_multipliers(y_true[m], blend_oof[m], classes_)
                    alpha_by_flen[fl] = (a_fl, f1_fl)
            if alpha_by_flen:
                desc = {int(k): np.round(v[0], 3).tolist() for k, v in alpha_by_flen.items()}
                print(f"Per-forecast_length tuned alphas: {desc}")

    # Optional: per-district alpha tuning (set TUNE_ALPHA_BY_DISTRICT=1)
    alpha_by_district = {}
    if os.getenv('TUNE_ALPHA_BY_DISTRICT', '0') == '1' and 'district' in train.columns:
        dvals = train['district'].astype(str).unique().tolist()
        for d in dvals:
            m = (train['district'].astype(str).values == d)
            if m.sum() >= 50:
                a_d, f1_d = tune_class_multipliers(y_true[m], blend_oof[m], classes_)
                alpha_by_district[d] = (a_d, f1_d)
        if alpha_by_district:
            print(f"Per-district tuned alphas for {len(alpha_by_district)} districts (min n=50)")

    # Fit on full data
    logreg.fit(X, y)
    best_hgb.fit(X, y)
    proba_lr = logreg.predict_proba(X_test)
    proba_hgb = best_hgb.predict_proba(X_test)
    try:
        classes_lr = logreg[-1].classes_
    except Exception:
        classes_lr = classes_
    try:
        classes_hgb = best_hgb[-1].classes_
    except Exception:
        classes_hgb = classes_
    if not np.array_equal(classes_lr, classes_):
        idx_map = {c: i for i, c in enumerate(classes_lr)}
        proba_lr = proba_lr[:, [idx_map[c] for c in classes_]]
    if not np.array_equal(classes_hgb, classes_):
        idx_map = {c: i for i, c in enumerate(classes_hgb)}
        proba_hgb = proba_hgb[:, [idx_map[c] for c in classes_]]
    blend_test = (w_lr * proba_lr + w_hgb * proba_hgb) / denom

    # Apply tuned alphas
    if alpha_by_flen and 'forecast_length' in test.columns:
        # Initialize with None to mark unassigned, then fill per-forecast_length
        test_pred = np.full(len(test), fill_value=None, dtype=object)
        for fl, (alph, _) in alpha_by_flen.items():
            mask = (test['forecast_length'].values == fl)
            if mask.any():
                adj = blend_test[mask] * alph[None, :]
                test_pred[mask] = classes_[np.argmax(adj, axis=1)]
        # Fill any remaining positions using global tuned alpha
        remain = pd.isna(test_pred)
        if remain.any():
            adj = blend_test[remain] * tuned_alpha[None, :]
            test_pred[remain] = classes_[np.argmax(adj, axis=1)]
    elif alpha_by_district and 'district' in test.columns:
        test_pred = np.full(len(test), fill_value=None, dtype=object)
        d_test = test['district'].astype(str).values
        for d, (alph, _) in alpha_by_district.items():
            mask = (d_test == d)
            if mask.any():
                adj = blend_test[mask] * alph[None, :]
                test_pred[mask] = classes_[np.argmax(adj, axis=1)]
        # Fill remainder with global
        remain = pd.isna(test_pred)
        if remain.any():
            adj = blend_test[remain] * tuned_alpha[None, :]
            test_pred[remain] = classes_[np.argmax(adj, axis=1)]
    else:
        adj = blend_test * tuned_alpha[None, :]
        test_pred = classes_[np.argmax(adj, axis=1)]

    # Write submission
    sub = pd.DataFrame({'ID': test['ID'].values, 'Target': test_pred})
    out = wd / 'submission.csv'
    sub.to_csv(out, index=False)
    print(f"Wrote {out} with {len(sub)} rows. Models: LR+HGB blend with tuned class multipliers.")

    # Permutation importances for HGB
    try:
        pre = best_hgb.named_steps['pre']
        clf = best_hgb.named_steps['clf']
        Xd = pre.transform(X)
        try:
            feat_names = pre.get_feature_names_out()
        except Exception:
            feat_names = np.array([f'f{i}' for i in range(Xd.shape[1])])
        pi = permutation_importance(clf, Xd, y, scoring='f1_macro', n_repeats=5, n_jobs=-1, random_state=42)
        imp_df = pd.DataFrame({'feature': feat_names, 'importance_mean': pi.importances_mean, 'importance_std': pi.importances_std}).sort_values('importance_mean', ascending=False)
        imp_path = wd / 'hgb_feature_importances.csv'
        imp_df.to_csv(imp_path, index=False)
        print(f"Saved all importances to {imp_path}")
    except Exception as e:
        print(f"Skipping HGB permutation importances due to: {e}")

    # Optional: SHAP explanations (set GENERATE_SHAP=1)
    try:
        if os.getenv('GENERATE_SHAP', '0') == '1':
            import shap  # type: ignore
            import matplotlib.pyplot as plt  # type: ignore
            pre_d = best_hgb.named_steps['pre']
            clf_d = best_hgb.named_steps['clf']
            Xd = pre_d.transform(X)
            if hasattr(Xd, 'toarray'):
                Xd = Xd.toarray()
            bg = Xd[: min(200, Xd.shape[0])]
            samp = Xd[: min(500, Xd.shape[0])]
            explainer = shap.Explainer(clf_d, bg)
            sh = explainer(samp)
            try:
                feat_names = pre_d.get_feature_names_out()
            except Exception:
                feat_names = np.array([f'f{i}' for i in range(Xd.shape[1])])
            plt.figure(figsize=(10, 6))
            shap.summary_plot(sh, features=samp, feature_names=feat_names, show=False)
            plt.tight_layout()
            shp_path = wd / 'shap_summary_hgb.png'
            plt.savefig(shp_path, dpi=150)
            plt.close()
            print(f"Saved SHAP summary for HGB to {shp_path}")
    except Exception as e:
        print(f"Skipping SHAP explanations due to: {e}")

    # Optional: ONNX export attempts (set EXPORT_ONNX=1)
    try:
        if os.getenv('EXPORT_ONNX', '0') == '1':
            from skl2onnx import convert_sklearn  # type: ignore
            from skl2onnx.common.data_types import FloatTensorType  # type: ignore
            try:
                X_sample = X.iloc[:200].copy()
                onx = convert_sklearn(best_hgb, initial_types=[('input', FloatTensorType([None, len(X_sample.columns)]))])
                onnx_path = wd / 'best_hgb_pipeline.onnx'
                with open(onnx_path, 'wb') as f:
                    f.write(onx.SerializeToString())
                print(f"Saved ONNX pipeline to {onnx_path}")
            except Exception as e1:
                print(f"Pipeline ONNX export failed: {e1}. Trying classifier-only export.")
                pre = best_hgb.named_steps['pre']
                clf = best_hgb.named_steps['clf']
                Xd = pre.transform(X)
                if hasattr(Xd, 'toarray'):
                    Xd = Xd.toarray()
                onx = convert_sklearn(clf, initial_types=[('input', FloatTensorType([None, Xd.shape[1]]))])
                onnx_path = wd / 'best_hgb_classifier.onnx'
                with open(onnx_path, 'wb') as f:
                    f.write(onx.SerializeToString())
                print(f"Saved classifier-only ONNX to {onnx_path} (preprocessing not included)")
    except Exception as e:
        print(f"Skipping ONNX export due to: {e}")


if __name__ == '__main__':
    main()
