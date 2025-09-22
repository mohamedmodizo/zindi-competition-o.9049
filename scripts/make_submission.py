import argparse
import sys
from typing import List, Optional

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import precision_recall_curve, f1_score
except Exception as e:
    precision_recall_curve = None
    f1_score = None


def _require_sklearn():
    if precision_recall_curve is None or f1_score is None:
        raise RuntimeError(
            "scikit-learn is required for F1/PR computations. Please install scikit-learn."
        )


def best_f1_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> (float, float):
    """Return (threshold, best_f1) maximizing F1 on validation via PR curve."""
    _require_sklearn()
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    # thresholds has length = len(precision) - 1
    # For argmax index beyond thresholds, clip
    ix = int(np.nanargmax(f1))
    thr = float(thresholds[ix]) if ix < len(thresholds) else 0.5
    return thr, float(f1[ix])


def best_thresholds_multilabel(Y_true: np.ndarray, P_val: np.ndarray) -> np.ndarray:
    """Find per-class thresholds to maximize per-class F1 on validation."""
    _require_sklearn()
    n_classes = P_val.shape[1]
    thrs = np.full(n_classes, 0.5, dtype=float)
    for k in range(n_classes):
        prec, rec, thr = precision_recall_curve(Y_true[:, k], P_val[:, k])
        f1 = 2 * prec * rec / (prec + rec + 1e-12)
        if len(thr) > 0:
            ix = int(np.nanargmax(f1))
            thrs[k] = float(thr[ix]) if ix < len(thr) else 0.5
        else:
            thrs[k] = 0.5
    return thrs


def infer_columns(df: pd.DataFrame, exclude: List[str]) -> List[str]:
    return [c for c in df.columns if c not in exclude]


def load_csv(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"Failed to read CSV at {path}: {e}", file=sys.stderr)
        raise


def run_binary(args):
    id_col = args.id_col
    target_col = args.target_col

    val_labels = load_csv(args.val_labels)
    if args.label_col is None:
        # infer the only non-id column as label
        label_cols = infer_columns(val_labels, [id_col])
        if len(label_cols) != 1:
            raise ValueError("Provide --label-col for validation labels (single column expected).")
        label_col = label_cols[0]
    else:
        label_col = args.label_col

    val_preds = load_csv(args.val_preds)
    test_preds = load_csv(args.test_preds)
    test_ids_df = load_csv(args.test_ids)

    if args.pred_col is None:
        pred_cols_val = infer_columns(val_preds, [id_col])
        pred_cols_test = infer_columns(test_preds, [id_col])
        if len(pred_cols_val) != 1 or len(pred_cols_test) != 1:
            raise ValueError("Provide --pred-col for predictions (single probability column expected).")
        pred_col = pred_cols_val[0]
        if pred_col != pred_cols_test[0]:
            raise ValueError("Validation and test prediction files must use the same probability column.")
    else:
        pred_col = args.pred_col

    # Align by ID
    val = val_labels[[id_col, label_col]].merge(val_preds[[id_col, pred_col]], on=id_col, how='inner')
    if len(val) != len(val_labels):
        print(f"Warning: aligned validation rows by {id_col}: {len(val)} of {len(val_labels)} retained.")
    test_join = test_ids_df[[id_col]].merge(test_preds[[id_col, pred_col]], on=id_col, how='left')
    if test_join[pred_col].isnull().any():
        print("Warning: some test IDs missing predictions; filling with 0.0.")
        test_join[pred_col] = test_join[pred_col].fillna(0.0)

    y_val = val[label_col].values.astype(int)
    p_val = val[pred_col].values.astype(float)
    p_test = test_join[pred_col].values.astype(float)
    test_ids = test_join[id_col].values

    thr, f1_val = best_f1_threshold(y_val, p_val)
    y_test_pred = (p_test >= thr).astype(int)

    sub = pd.DataFrame({id_col: test_ids, target_col: y_test_pred})
    sub.to_csv(args.out, index=False)
    print(f"[binary] threshold={thr:.6f} val_F1={f1_val:.6f} -> wrote {args.out}")


def run_multiclass(args):
    id_col = args.id_col
    target_col = args.target_col

    test_ids_df = load_csv(args.test_ids)
    test_preds = load_csv(args.test_preds)

    # If predictions already contain final labels in `target_col`, pass-through.
    if not args.class_cols and target_col in test_preds.columns:
        merged = test_ids_df[[id_col]].merge(test_preds[[id_col, target_col]], on=id_col, how='left')
        if merged[target_col].isnull().any():
            print("Warning: Some IDs in test_ids not found in test_preds; resulting Target is NaN for those rows.", file=sys.stderr)
        merged.to_csv(args.out, index=False)
        print(f"[multiclass] pass-through labels column '{target_col}' -> wrote {args.out}")
        return

    if args.class_cols:
        class_cols = [c.strip() for c in args.class_cols.split(',') if c.strip()]
    else:
        class_cols = infer_columns(test_preds, [id_col])
    if len(class_cols) < 2:
        raise ValueError("Multiclass requires 2+ class probability columns.")

    # Align test by ID
    merged = test_ids_df[[id_col]].merge(test_preds[[id_col] + class_cols], on=id_col, how='left')
    if merged[class_cols].isnull().any().any():
        print("Warning: some test IDs missing class probabilities; filling with 0.0.")
        merged[class_cols] = merged[class_cols].fillna(0.0)
    P_test = merged[class_cols].values
    y_idx = np.argmax(P_test, axis=1)
    classes = class_cols if args.class_labels is None else [c.strip() for c in args.class_labels.split(',')]
    if len(classes) != len(class_cols):
        raise ValueError("--class-labels length must match number of class columns.")
    y_pred = [classes[i] for i in y_idx]

    sub = pd.DataFrame({id_col: merged[id_col].values, target_col: y_pred})
    sub.to_csv(args.out, index=False)
    print(f"[multiclass] argmax over {len(class_cols)} classes -> wrote {args.out}")


def run_multilabel(args):
    id_col = args.id_col

    val_labels = load_csv(args.val_labels)
    val_preds = load_csv(args.val_preds)
    test_ids_df = load_csv(args.test_ids)
    test_preds = load_csv(args.test_preds)

    if args.label_cols:
        label_cols = [c.strip() for c in args.label_cols.split(',') if c.strip()]
    else:
        label_cols = infer_columns(val_labels, [id_col])

    if args.class_cols:
        class_cols = [c.strip() for c in args.class_cols.split(',') if c.strip()]
    else:
        class_cols = infer_columns(test_preds, [id_col])

    if len(label_cols) != len(class_cols):
        raise ValueError("Label columns (val) must match class columns (test preds) in count and order.")

    # Align by ID
    val = val_labels[[id_col] + label_cols].merge(val_preds[[id_col] + class_cols], on=id_col, how='inner')
    if len(val) != len(val_labels):
        print(f"Warning: aligned multilabel validation rows by {id_col}: {len(val)} of {len(val_labels)} retained.")
    test_join = test_ids_df[[id_col]].merge(test_preds[[id_col] + class_cols], on=id_col, how='left')
    if test_join[class_cols].isnull().any().any():
        print("Warning: some test IDs missing probabilities; filling with 0.0.")
        test_join[class_cols] = test_join[class_cols].fillna(0.0)

    Y_val = val[label_cols].values.astype(int)
    P_val = val[class_cols].values.astype(float)
    P_test = test_join[class_cols].values.astype(float)
    thrs = best_thresholds_multilabel(Y_val, P_val)
    Y_test_pred = (P_test >= thrs[None, :]).astype(int)

    sub = pd.DataFrame(Y_test_pred, columns=class_cols)
    sub.insert(0, id_col, test_join[id_col].values)
    sub.to_csv(args.out, index=False)
    # Optional: report micro/macro F1 on validation
    try:
        _require_sklearn()
        micro = f1_score(Y_val, (P_val >= thrs[None, :]).astype(int), average='micro')
        macro = f1_score(Y_val, (P_val >= thrs[None, :]).astype(int), average='macro')
        print(f"[multilabel] val_F1_micro={micro:.6f} val_F1_macro={macro:.6f} -> wrote {args.out}")
    except Exception:
        print(f"[multilabel] wrote {args.out}")


def parse_args(argv: Optional[List[str]] = None):
    p = argparse.ArgumentParser(description="Make Zindi submission CSV tuned for F1.")
    p.add_argument('--task', required=True, choices=['binary', 'multiclass', 'multilabel'], help='Task type')
    p.add_argument('--val-labels', type=str, help='Validation labels CSV path (binary, multilabel)')
    p.add_argument('--val-preds', type=str, help='Validation predictions CSV path (binary, multilabel)')
    p.add_argument('--test-ids', required=True, type=str, help='Test IDs CSV path')
    p.add_argument('--test-preds', required=True, type=str, help='Test predictions CSV path')

    p.add_argument('--id-col', default='ID', help='ID column name (Zindi expects "ID")')
    p.add_argument('--target-col', default='Target', help='Target column name (Zindi expects "Target")')

    # Binary-specific
    p.add_argument('--label-col', help='Validation label column (binary)')
    p.add_argument('--pred-col', help='Prediction probability column (binary)')

    # Multiclass/multilabel
    p.add_argument('--class-cols', help='Comma-separated class probability columns (multiclass/multilabel)')
    p.add_argument('--class-labels', help='Comma-separated class labels for output (multiclass)')
    p.add_argument('--label-cols', help='Comma-separated validation label columns (multilabel)')

    p.add_argument('--out', default='submission.csv', help='Output CSV file path')
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None):
    args = parse_args(argv)
    if args.task == 'binary':
        if not args.val_labels or not args.val_preds:
            raise ValueError('--val-labels and --val-preds are required for binary task.')
        run_binary(args)
    elif args.task == 'multiclass':
        run_multiclass(args)
    elif args.task == 'multilabel':
        if not args.val_labels or not args.val_preds:
            raise ValueError('--val-labels and --val-preds are required for multilabel task.')
        run_multilabel(args)
    else:
        raise ValueError('Unsupported task type')


if __name__ == '__main__':
    main()
