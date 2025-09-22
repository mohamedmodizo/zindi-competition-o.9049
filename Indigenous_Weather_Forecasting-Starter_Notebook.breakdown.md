# Line-by-Line Breakdown — Indigenous_Weather_Forecasting-Starter_Notebook.ipynb

This document provides a cell-by-cell, line-by-line walkthrough of the notebook, focusing on what each line does and why it exists. Cell numbering follows the order in the `.ipynb` file.

## Cell 1 — markdown
- Purpose: Title and problem statement for the competition task.
- Content summary: Introduces the goal — predicting rainfall type (heavy, moderate, small) using indigenous ecological indicators.

## Cell 2 — code (Setup and data loading)
001:  (blank)
- Separator/newline.
002:  `# === Setup ===`
- Section header for imports and configuration.
003:  `import os`
- Imports `os` for filesystem checks (e.g., asserts on file paths).
004:  `import pandas as pd`
- Imports pandas for data loading and manipulation.
005:  `import numpy as np`
- Imports NumPy for numerical operations.
006:  (blank)
- Spacing for readability.
007:  `from sklearn.model_selection import StratifiedKFold, cross_val_score`
- CV utilities: stratified splits and scoring across folds.
008:  `from sklearn.compose import ColumnTransformer`
- For feature preprocessing pipelines by column type.
009:  `from sklearn.pipeline import Pipeline`
- To chain preprocessing and model steps into a single estimator.
010:  `from sklearn.preprocessing import OneHotEncoder`
- Encoder for categorical features.
011:  `from sklearn.impute import SimpleImputer`
- Imputation for missing values (numeric/categorical).
012:  `from sklearn.metrics import accuracy_score, f1_score`
- Metrics used to evaluate models.
013:  `from sklearn.ensemble import RandomForestClassifier`
- Baseline classifier.
014:  (blank)
- Spacing.
015:  `import matplotlib.pyplot as plt`
- Plotting (class balance visualization).
016:  (blank)
- Spacing.
017:  `# Paths (adjust as needed)`
- Comment introducing dataset path constants.
018:  `TRAIN_PATH = "train.csv"`
- Path to training CSV.
019:  `TEST_PATH = "test.csv"`
- Path to test CSV.
020:  `SAMPLE_SUB_PATH = "SampleSubmission.csv"`
- Path to sample submission CSV (note capitalization).
021:  (blank)
- Spacing.
022:  `assert os.path.exists(TRAIN_PATH), f"Missing: {TRAIN_PATH}"`
- Validates that training CSV exists.
023:  `assert os.path.exists(TEST_PATH), f"Missing: {TEST_PATH}"`
- Validates that test CSV exists.
024:  `assert os.path.exists(SAMPLE_SUB_PATH), f"Missing: {SAMPLE_SUB_PATH}"`
- Validates that sample submission exists.
025:  (blank)
- Spacing.
026:  `train = pd.read_csv(TRAIN_PATH)`
- Loads training data into a DataFrame.
027:  `test = pd.read_csv(TEST_PATH)`
- Loads test data.
028:  `sample_sub = pd.read_csv(SAMPLE_SUB_PATH)`
- Loads sample submission structure and IDs.
029:  (blank)
- Spacing.
030:  `print("Train shape:", train.shape)`
- Logs train shape (rows, columns).
031:  `print("Test shape:", test.shape)`
- Logs test shape.
032:  `print("SampleSubmission columns:", list(sample_sub.columns))`
- Logs the columns in the sample submission file.
033:  `display(sample_sub.head())`
- Shows a preview of sample submission (notebook display).
034:  (blank)
- Spacing.
035:  `# Inspect columns`
- Comment.
036:  `train.head()`
- Displays the top rows of train for quick inspection.

## Cell 3 — markdown
- Purpose: Introduce basic time feature extraction section.
- Heading text indicates that time-derived features will be added.

## Cell 4 — code (Time feature engineering and column typing)
001:  (blank)
- Separator/newline.
002:  `def parse_time_features(df, time_col='prediction_time'):`
- Declares a helper to add time-derived features from a timestamp column.
003:  `    df = df.copy()`
- Avoids mutating the input DataFrame in place.
004:  `    if time_col in df.columns:`
- Only proceed if the timestamp column exists.
005:  `        dt = pd.to_datetime(df[time_col].astype(str), dayfirst=True, errors='coerce')`
- Parses the timestamp; coerces invalid into NaT; assumes day-first format.
006:  `        df['pred_hour'] = dt.dt.hour`
- Hour of day (0–23).
007:  `        df['pred_dow'] = dt.dt.dayofweek`
- Day of week (0=Mon … 6=Sun).
008:  `        df['pred_date'] = dt.dt.date.astype('str')`
- Date-only string (useful as categorical day ID if needed).
009:  `    return df`
- Returns the transformed DataFrame.
010:  (blank)
- Spacing.
011:  `train = parse_time_features(train)`
- Applies time features to train.
012:  `test  = parse_time_features(test)`
- Applies time features to test.
013:  (blank)
- Spacing.
014:  `TARGET = "Target"`
- Sets target column name expected in train.
015:  `ID_COL = "ID"`
- Sets ID column name expected in both splits.
016:  (blank)
- Spacing.
017:  `feature_cols = [c for c in train.columns if c not in [TARGET]]`
- Starts from all columns except the target.
018:  `drop_cols = ["prediction_time", "time_observed", "indicator_description"]`
- Candidate columns to exclude (timestamps/raw text to avoid leakage or text handling here).
019:  `feature_cols = [c for c in feature_cols if c not in drop_cols]`
- Final feature list excludes the drop candidates.
020:  (blank)
- Spacing.
021:  `numeric_cols = []`
- Initializes numeric feature list.
022:  `cat_cols = []`
- Initializes categorical feature list.
023:  (blank)
- Spacing.
024:  `for c in feature_cols:`
- Iterate over features to split by dtype.
025:  `    if c == ID_COL:`
- Skip the ID column from modeling features.
026:  `        continue`
- Continue loop for ID.
027:  `    if pd.api.types.is_numeric_dtype(train[c]):`
- Detects numeric columns via pandas type API.
028:  `        numeric_cols.append(c)`
- Adds numeric feature.
029:  `    else:`
- Otherwise treat as categorical.
030:  `        cat_cols.append(c)`
- Adds categorical feature.
031:  (blank)
- Spacing.
032:  `print("Numeric features:", numeric_cols)`
- Logs numeric feature names.
033:  `print("Categorical features:", cat_cols)`
- Logs categorical feature names.

## Cell 5 — markdown
- Purpose: Introduce class balance exploration section.
- Heading suggests visualizing label distribution.

## Cell 6 — code (Class balance visualization)
001:  (blank)
- Separator/newline.
002:  `if TARGET in train.columns:`
- Guard to ensure the expected target column exists.
003:  `    cls_pct = train[TARGET].value_counts(normalize=True).mul(100).round(2)`
- Computes class percentages (0–100) with 2 decimal places.
004:  `    print("Class distribution (%):\n", cls_pct)`
- Prints class distribution.
005:  (blank)
- Spacing.
006:  `    plt.figure(figsize=(8,4))`
- Sets up a figure for plotting.
007:  `    cls_pct.sort_values().plot(kind='bar')`
- Bar plot of class percentages.
008:  `    plt.title("rain_type distribution in TRAIN (%)")`
- Plot title (rain_type refers to target semantics).
009:  `    plt.ylabel("%")`
- Y-axis label.
010:  `    plt.tight_layout()`
- Adjusts layout to prevent clipping.
011:  `    plt.show()`
- Renders the plot in the notebook.
012:  `else:`
- If the target column is missing…
013:  `    print(f"Target '{TARGET}' not found in train (did you rename it?).")`
- Helpful message to debug mismatched column name.

## Cell 7 — markdown
- Purpose: Introduce the baseline modeling pipeline section.

## Cell 8 — code (Baseline preprocessing + model)
001:  (blank)
- Separator/newline.
002:  `numeric_transformer = Pipeline(steps=[`
- Begins numeric preprocessing pipeline.
003:  `    ('imputer', SimpleImputer(strategy='median')),`
- Median imputation for missing numeric values.
004:  `])`
- Ends numeric pipeline.
005:  (blank)
- Spacing.
006:  `categorical_transformer = Pipeline(steps=[`
- Begins categorical preprocessing pipeline.
007:  `    ('imputer', SimpleImputer(strategy='most_frequent')),`
- Most-frequent imputation for categorical values.
008:  `    ('onehot', OneHotEncoder(handle_unknown='ignore'))`
- One-hot encoding; ignore unseen categories at inference.
009:  `])`
- Ends categorical pipeline.
010:  (blank)
- Spacing.
011:  `preprocess = ColumnTransformer(`
- Combines numeric and categorical transformers.
012:  `    transformers=[`
- Start transformer list.
013:  `        ('num', numeric_transformer, numeric_cols),`
- Applies numeric pipeline to `numeric_cols`.
014:  `        ('cat', categorical_transformer, cat_cols)`
- Applies categorical pipeline to `cat_cols`.
015:  `    ]`
- End transformer list.
016:  `)`
- End ColumnTransformer definition.
017:  (blank)
- Spacing.
018:  `model = RandomForestClassifier(`
- Defines baseline classifier.
019:  `    n_estimators=300,`
- Number of trees.
020:  `    n_jobs=-1,`
- Use all available cores.
021:  `    random_state=42`
- Seeding for reproducibility.
022:  `)`
- End model definition.
023:  (blank)
- Spacing.
024:  `pipe = Pipeline(steps=[('preprocess', preprocess),`
- Wrap preprocessing and model into a single pipeline.
025:  `                      ('model', model)])`
- Model step.
026:  (blank)
- Spacing.
027:  `X = train[feature_cols].drop(columns=[ID_COL], errors='ignore')`
- Feature matrix; drops `ID` if present.
028:  `y = train[TARGET]`
- Target vector.

## Cell 9 — markdown
- Purpose: Introduce cross-validation evaluation section.

## Cell 10 — code (Cross-validation evaluation)
001:  (blank)
- Separator/newline.
002:  `skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- Defines 5-fold stratified CV.
003:  `f1_scores = cross_val_score(pipe, X, y, cv=skf, scoring='f1_macro', n_jobs=-1)`
- Computes macro F1 across folds using the pipeline.
004:  `acc_scores = cross_val_score(pipe, X, y, cv=skf, scoring='accuracy', n_jobs=-1)`
- Computes accuracy across folds.
005:  (blank)
- Spacing.
006:  `print(f"CV Macro F1: {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")`
- Logs mean ± std of macro F1 (note: notebook showed garbled unicode for ± in output, intended here).
007:  `print(f"CV Accuracy: {acc_scores.mean():.4f} ± {acc_scores.std():.4f}")`
- Logs mean ± std of accuracy.

## Cell 11 — markdown
- Purpose: Introduce full-train fit, prediction, and submission formatting section.

## Cell 12 — code (Fit, predict, conform to sample submission)
001:  (blank)
- Separator/newline.
002:  `def conform_to_sample(sample_df: pd.DataFrame, pred_df: pd.DataFrame, id_col: str = "id") -> pd.DataFrame:`
- Helper to ensure submission exactly matches sample’s schema and ID order (default id_col 'id' — note case-sensitivity vs `ID_COL`).
003:  `    """`
- Docstring begins.
004:  `    Return a DataFrame that has the exact columns and order of sample_df.`
- Describes purpose.
005:  `    - Aligns rows by id_col to match sample_df's order`
- Key behavior: alignment by IDs.
006:  `    - Fills predictions into the non-id target column(s)`
- Populates target(s) accordingly.
007:  `    - Keeps only sample columns, in order`
- Ensures columns and ordering match sample.
008:  `    """`
- Docstring ends.
009:  `    sample_cols = list(sample_df.columns)`
- Copies sample columns in order.
010:  `    assert id_col in sample_cols, f"'{id_col}' must be a column in SampleSubmission"`
- Validates existence of id column in the sample.
011:  (blank)
- Spacing.
012:  `    target_cols = [c for c in sample_cols if c != id_col]`
- Determines which columns are targets.
013:  `    if len(target_cols) == 0:`
- Ensures at least one target column exists.
014:  `        raise ValueError("SampleSubmission must contain at least one target column besides the id.")`
- Error if invalid sample.
015:  (blank)
- Spacing.
016:  `    merged = sample_df[[id_col]].merge(pred_df, on=id_col, how="left")`
- Left-joins predictions to preserve sample order and coverage.
017:  (blank)
- Spacing.
018:  `    for tcol in target_cols:`
- Iterates over target columns in sample.
019:  `        if tcol in pred_df.columns:`
- If predictions provide the exact target column…
020:  `            merged[tcol] = merged[tcol]`
- Keep it (already aligned by merge).
021:  `        else:`
- Otherwise try to infer a single prediction column.
022:  `            pred_only = [c for c in pred_df.columns if c != id_col]`
- All non-id columns from predictions.
023:  `            if len(pred_only) == 1:`
- If exactly one prediction column available…
024:  `                merged[tcol] = merged[pred_only[0]]`
- Use it as the target.
025:  `            else:`
- Otherwise ambiguous mapping.
026:  `                raise ValueError(f"Cannot map predictions to sample target column '{tcol}'. Provide a column named '{tcol}'.")`
- Raises to prompt correct mapping.
027:  (blank)
- Spacing.
028:  `    return merged[sample_cols]`
- Returns submission with columns exactly as sample.
029:  (blank)
- Spacing.
030:  `pipe.fit(X, y)`
- Trains the pipeline on the full training data.
031:  (blank)
- Spacing.
032:  `X_test = test[feature_cols].drop(columns=[ID_COL], errors='ignore')`
- Prepares test features, dropping the ID.
033:  `test_pred = pipe.predict(X_test)`
- Predicts class labels for test set.
034:  (blank)
- Spacing.
035:  `pred_df = pd.DataFrame({ID_COL: test[ID_COL].values, 'rain_type': test_pred})`
- Builds a predictions DataFrame. Note: uses column name `'rain_type'`, which must match the sample submission’s target name or be remapped by `conform_to_sample`.
036:  (blank)
- Spacing.
037:  `submission = conform_to_sample(sample_sub, pred_df, id_col=ID_COL)`
- Conforms predictions to sample schema using `'ID'`.
038:  (blank)
- Spacing.
039:  `save_path = "submission_baseline.csv"`
- Output file path.
040:  `submission.to_csv(save_path, index=False)`
- Writes submission CSV.
041:  `print(f"Saved submission to: {save_path}")`
- Logs output path.
042:  `display(submission.head())`
- Displays preview in the notebook.
043:  (blank)
- Spacing.
044:  `# Sanity checks`
- Comment.
045:  `assert list(submission.columns) == list(sample_sub.columns), "Column names/order mismatch vs SampleSubmission"`
- Ensures columns exactly match the sample.
046:  `assert submission.shape[0] == sample_sub.shape[0], "Row count mismatch vs SampleSubmission"`
- Ensures row count matches.
047:  `assert submission[ID_COL].equals(sample_sub[ID_COL]), "ID ordering mismatch vs SampleSubmission"`
- Ensures ID order matches sample.

---

Notes and potential pitfalls:
- The notebook expects `SampleSubmission.csv` with an uppercase ‘S’; ensure the filename matches your file system.
- `conform_to_sample` defaults to `id_col='id'` but is called with `ID_COL` (`'ID'`), which is correct for typical Zindi samples.
- The predictions DataFrame uses the column `'rain_type'`; if the sample’s target column is named differently (e.g., `'Target'`), `conform_to_sample` maps it when only one non-ID column is present. If multiple target columns exist, ensure `pred_df` provides matching names.
- Some printed unicode symbols in markdown headers and ± in print strings showed as garbled in our console dump; in Jupyter these render properly.
