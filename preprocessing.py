"""Training-only shared preprocessing for the four regression models."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL_COLUMNS = ['hour', 'weekday', 'month']
NUMERIC_COLUMNS = ['lag_1', 'lag_24', 'lag_168', 'rolling_mean_24',
                   'temp_lag_1', 'hum_lag_1', 'windspeed_lag_1']
BINARY_COLUMNS = ['holiday', 'workingday'] + [
    f'{column}_missing' for column in NUMERIC_COLUMNS
]
FEATURE_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS + BINARY_COLUMNS


def _select_features(frame):
    missing = set(FEATURE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing predictors: {sorted(missing)}')
    result = frame[FEATURE_COLUMNS].copy().astype(float)
    if np.isinf(result.to_numpy()).any():
        raise ValueError('Infinite predictors are not allowed')
    if result[CATEGORICAL_COLUMNS + BINARY_COLUMNS].isna().any().any():
        raise ValueError('Calendar and binary predictors must be present')
    if not result[BINARY_COLUMNS].isin([0, 1]).all().all():
        raise ValueError('Binary predictors must be 0 or 1')
    for column in NUMERIC_COLUMNS:
        if not result[column].isna().eq(result[f'{column}_missing'].astype(bool)).all():
            raise ValueError(f'Inconsistent missing flag: {column}')
    return result


def fit_preprocessor(train_features):
    """Fit only on training rows, never on validation or test rows."""
    train = _select_features(train_features)
    if train.empty or train[NUMERIC_COLUMNS].isna().all().any():
        raise ValueError('Each numeric feature needs an observed training value')
    numeric = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])
    transformer = ColumnTransformer([
        ('calendar', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_COLUMNS),
        ('numeric', numeric, NUMERIC_COLUMNS),
        ('binary', 'passthrough', BINARY_COLUMNS),
    ], remainder='drop', verbose_feature_names_out=False)
    transformer.fit(train)
    return transformer


def transform_features(preprocessor, features):
    """Return the fixed, named representation without refitting."""
    frame = _select_features(features)
    values = preprocessor.transform(frame)
    return pd.DataFrame(values, index=frame.index,
                        columns=preprocessor.get_feature_names_out())


def training_medians(preprocessor):
    values = preprocessor.named_transformers_['numeric'].named_steps['imputer'].statistics_
    return dict(zip(NUMERIC_COLUMNS, map(float, values)))


def save_preprocessor(preprocessor, path='saved_models/preprocessor.joblib'):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, path)


def load_preprocessor(path='saved_models/preprocessor.joblib'):
    """Load a trusted locally saved transformer."""
    return joblib.load(path)
