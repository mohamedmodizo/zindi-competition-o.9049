import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

try:
    from skl2onnx import to_onnx  # type: ignore
except Exception:
    to_onnx = None


# ========= CONFIG (edit if names differ) =========
TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"
SAMPLE_SUB_PATH = "sample_submission.csv"
TARGET_COL = "rainfall_type"     # falls back to sample's target name if different
TIMESTAMP_COL = "timestamp"      # optional; ignored if missing


def clean_feature_strings(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.select_dtypes(include=["object"]).columns:
        out[c] = (
            out[c].astype(str)
            .str.strip()
            .str.lower()
            .str.replace(r"\s+", " ", regex=True)
        )
        # Use a list for replace mapping to ensure deterministic behavior
        out[c] = out[c].replace(["", "nan", "none", "missing"], "unknown")
    return out


def add_time_features(df: pd.DataFrame, ts_col: str) -> pd.DataFrame:
    if ts_col in df.columns:
        dt = pd.to_datetime(df[ts_col], errors="coerce")
        df = df.copy()
        df["hour"] = dt.dt.hour
        df["month"] = dt.dt.month
        df["doy"] = dt.dt.dayofyear
        df["hour_sin"] = np.sin(2 * np.pi * (df["hour"].fillna(0) / 24))
        df["hour_cos"] = np.cos(2 * np.pi * (df["hour"].fillna(0) / 24))
        df["month_sin"] = np.sin(2 * np.pi * (df["month"].fillna(1) / 12))
        df["month_cos"] = np.cos(2 * np.pi * (df["month"].fillna(1) / 12))
        df["doy_sin"] = np.sin(2 * np.pi * (df["doy"].fillna(1) / 365))
        df["doy_cos"] = np.cos(2 * np.pi * (df["doy"].fillna(1) / 365))
    return df


def build_pipeline(num_cols, cat_cols, C=1.5, random_state=42):
    # Numeric: impute median + scale (with_mean=False to support sparse)
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=False)),
    ])

    # Categorical: impute + one-hot (ignore unseen)
    # Support both new and old scikit-learn APIs: sparse_output (new) vs sparse (old)
    try:
        cat_enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True, min_frequency=5)  # type: ignore[arg-type]
    except TypeError:
        try:
            cat_enc = OneHotEncoder(handle_unknown="ignore", sparse=True, min_frequency=5)  # type: ignore[arg-type]
        except TypeError:
            cat_enc = OneHotEncoder(handle_unknown="ignore", sparse=True)  # type: ignore[arg-type]

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("onehot", cat_enc),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )

    clf = LogisticRegression(
        solver="saga",
        penalty="l2",
        C=C,
        max_iter=6000,
        class_weight="balanced",
        n_jobs=-1,
        multi_class="auto",
        random_state=random_state,
    )

    return Pipeline([("prep", preprocessor), ("clf", clf)])


def main():
    # ========= LOAD =========
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    # Load or synthesize sample submission structure (id, target)
    try:
        sample_sub = pd.read_csv(SAMPLE_SUB_PATH)
        if sample_sub.shape[1] != 2:
            raise ValueError("sample_submission.csv must have exactly 2 columns: [id, target]")
        sub_id_col = sample_sub.columns[0]
        sub_target_col = sample_sub.columns[1]
    except Exception:
        # Fallback: guess id and use standard Target
        if "ID" in test.columns:
            sub_id_col = "ID"
        else:
            # pick the first column as ID if present
            sub_id_col = test.columns[0]
        sub_target_col = "Target"
        sample_sub = pd.DataFrame({sub_id_col: test[sub_id_col], sub_target_col: [None] * len(test)})

    target_col = TARGET_COL
    if target_col not in train.columns:
        if sub_target_col in train.columns:
            target_col = sub_target_col
        else:
            raise ValueError(f"Target not found in train. Tried '{TARGET_COL}' and '{sub_target_col}'")

    # ========= CLEANING (features only) =========
    X = train.drop(columns=[target_col]).copy()
    y = train[target_col].copy()
    X_test = test.copy()

    X = clean_feature_strings(X)
    X_test = clean_feature_strings(X_test)

    X = add_time_features(X, TIMESTAMP_COL)
    X_test = add_time_features(X_test, TIMESTAMP_COL)

    # Drop obvious identifier columns to prevent leakage
    for id_col in ("ID", "id"):
        if id_col in X.columns:
            X = X.drop(columns=[id_col])
        if id_col in X_test.columns:
            X_test = X_test.drop(columns=[id_col])

    # Keep only columns present in both train and test
    common_cols = [c for c in X.columns if c in X_test.columns]
    X = X[common_cols].copy()
    X_test = X_test[common_cols].copy()

    # Column typing
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]  # treat rest as categorical strings

    # ========= CV to choose C =========
    labels = sorted(y.dropna().unique().tolist())
    label2id = {l: i for i, l in enumerate(labels)}
    y_idx = y.map(label2id)
    if y_idx.isna().any():
        raise ValueError(f"Unmappable labels: {y[y_idx.isna()].unique().tolist()}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    Cs = [0.75, 1.0, 1.5, 2.0, 3.0]

    best_score = -1.0
    best_C = Cs[0]
    oof_store = None

    for C in Cs:
        fold_proba = np.zeros((len(y), len(labels)))
        for fold, (tr, va) in enumerate(cv.split(X, y_idx)):
            model = build_pipeline(num_cols, cat_cols, C=C, random_state=42 + fold)
            model.fit(X.iloc[tr], y.iloc[tr])
            proba = model.predict_proba(X.iloc[va])
            # Align probabilities to global label order, filling missing classes with 0
            cls = model.named_steps["clf"].classes_
            col_map = {c: i for i, c in enumerate(cls)}
            aligned = np.zeros((len(va), len(labels)), dtype=float)
            for j, lbl in enumerate(labels):
                if lbl in col_map:
                    aligned[:, j] = proba[:, col_map[lbl]]
                else:
                    aligned[:, j] = 0.0
            fold_proba[va] = aligned
        oof = fold_proba.argmax(axis=1)
        acc = accuracy_score(y_idx, oof)
        f1m = f1_score(y_idx, oof, average="macro")
        print(f"C={C}: acc={acc:.4f}, f1_macro={f1m:.4f}")
        if f1m > best_score:
            best_score = f1m
            best_C = C
            oof_store = (fold_proba, oof)

    print(f"\nSelected C={best_C} (best CV macro F1={best_score:.4f})")
    if oof_store is not None:
        print("Confusion matrix (OOF):")
        print(confusion_matrix(y_idx, oof_store[1]))
        print(classification_report(y_idx, oof_store[1], target_names=labels, digits=4))

    # ========= Train final model =========
    final_model = build_pipeline(num_cols, cat_cols, C=best_C, random_state=1337)
    final_model.fit(X, y)

    # ========= Predict test and build submission =========
    # Prefer direct label prediction to avoid class-order mismatches
    test_pred_labels = final_model.predict(X_test)

    submission = sample_sub.copy()
    if sub_id_col in test.columns:
        submission[sub_id_col] = test[sub_id_col]
    submission[sub_target_col] = test_pred_labels
    submission = submission[[sub_id_col, sub_target_col]]
    submission.to_csv("submission.csv", index=False)
    print(f"\nSaved predictions to {Path('submission.csv').resolve()} with columns {list(submission.columns)}")
    print(f"Label values used (exact strings): {labels}")

    # ========= Export to ONNX =========
    if to_onnx is not None:
        try:
            sample_input = X.head(1)
            onnx_model = to_onnx(final_model, sample_input, target_opset=17)
            with open("model.onnx", "wb") as f:
                f.write(onnx_model.SerializeToString())
            print(f"Exported ONNX model to {Path('model.onnx').resolve()}")
        except Exception as e:
            print(f"Skipping ONNX export due to error: {e}")
    else:
        print("skl2onnx not available; skipping ONNX export.")

    # ========= Feature importance (coefficients) =========
    try:
        ohe = final_model.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"]
        ohe_feats = ohe.get_feature_names_out(cat_cols).tolist()
        all_feats = num_cols + ohe_feats

        coef = final_model.named_steps["clf"].coef_
        feat_importance = np.linalg.norm(coef, axis=0)
        top_idx = np.argsort(-feat_importance)[:20]
        top_pairs = [(all_feats[i], float(feat_importance[i])) for i in top_idx]

        print("\nTop 20 features by coefficient magnitude:")
        for name, val in top_pairs:
            print(f"{name}: {val:.4f}")
    except Exception as e:
        print(f"Skipping feature importance due to: {e}")


if __name__ == "__main__":
    main()
