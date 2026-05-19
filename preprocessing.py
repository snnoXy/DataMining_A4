"""
preprocessing.py – Data loading, cleaning, encoding, and splitting.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from config import NUM_COLS, CAT_COLS, TARGET, TEST_SIZE, RANDOM_STATE


def load_data(train_path, test_path, template_path):
    """Load and return raw train, test DataFrames and predictions template."""
    df_train = pd.read_csv(train_path)
    df_test  = pd.read_csv(test_path)
    template = pd.read_csv(template_path)

    print(f"Train shape : {df_train.shape}")
    print(f"Test  shape : {df_test.shape}")
    print(f"\nTarget distribution (train):\n{df_train[TARGET].value_counts()}\n")
    return df_train, df_test, template


def _encode_dataframe(df, num_cols, cat_cols, fit_encoders=None):
    """
    Fill missing values and label-encode categoricals.

    Parameters
    ----------
    df           : raw DataFrame (not modified in-place)
    fit_encoders : None  → fit on df and return encoders
                   dict  → apply pre-fitted encoders (for test set)

    Returns
    -------
    X            : numpy array  (rows x features)
    feature_names: list of column names in X
    encoders     : dict with keys 'medians', 'modes', 'le', 'scaler'
    """
    df = df.copy()
    encoders = {"medians": {}, "modes": {}, "le": {}}

    # ── Numeric: fill NaN with median ─────────────────────────────────────────
    for col in num_cols:
        if fit_encoders is None:
            med = df[col].median()
            encoders["medians"][col] = med
        else:
            med = fit_encoders["medians"][col]
        df[col] = df[col].fillna(med)

    # ── Categorical: fill NaN with mode → label-encode ────────────────────────
    for col in cat_cols:
        if fit_encoders is None:
            mode = df[col].mode()[0]
            le   = LabelEncoder()
            df[col] = df[col].fillna(mode)
            le.fit(df[col])
            encoders["modes"][col] = mode
            encoders["le"][col]    = le
        else:
            mode = fit_encoders["modes"][col]
            le   = fit_encoders["le"][col]
            df[col] = df[col].fillna(mode)
            # Map unseen categories to the first known class
            known   = set(le.classes_)
            df[col] = df[col].apply(lambda v: v if v in known else le.classes_[0])

        df[col] = le.transform(df[col]) if fit_encoders is None \
                  else fit_encoders["le"][col].transform(df[col])

    feature_names = num_cols + cat_cols
    X = df[feature_names].values.astype(float)
    return X, feature_names, encoders


def build_features(df_train, df_test, num_cols=NUM_COLS, cat_cols=CAT_COLS):
    """
    Full preprocessing pipeline for train and test sets.

    Returns
    -------
    X_scaled   : scaled train feature matrix
    y          : binary target array  (high=1, low=0)
    X_tr, X_val, y_tr, y_val : stratified train-val split (scaled)
    X_test_scaled : scaled test feature matrix
    feature_names : list of feature column names
    encoders      : fitted encoder dict (for reuse)
    scaler        : fitted StandardScaler
    """
    # Encode target
    y = (df_train[TARGET] == "high").astype(int).values

    # Encode features (fit on train)
    X_raw, feature_names, encoders = _encode_dataframe(df_train, num_cols, cat_cols)

    # Scale numeric columns
    scaler = StandardScaler()
    X_scaled = X_raw.copy()
    n_num = len(num_cols)
    X_scaled[:, :n_num] = scaler.fit_transform(X_raw[:, :n_num])
    encoders["scaler"] = scaler

    # Train / validation split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_scaled, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"Train size: {len(X_tr)}   Val size: {len(X_val)}")
    print(f"Class balance – high: {y.mean():.1%}  low: {1-y.mean():.1%}\n")

    # Encode and scale test set using fitted encoders
    X_test_raw, _, _ = _encode_dataframe(df_test, num_cols, cat_cols,
                                          fit_encoders=encoders)
    X_test_scaled = X_test_raw.copy()
    X_test_scaled[:, :n_num] = scaler.transform(X_test_raw[:, :n_num])

    return X_scaled, y, X_tr, X_val, y_tr, y_val, X_test_scaled, feature_names, encoders
