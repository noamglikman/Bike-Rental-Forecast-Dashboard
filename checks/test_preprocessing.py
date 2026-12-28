import numpy as np
import pandas as pd
import pytest

from preprocessing import (
    NUMERIC_COLUMNS, BINARY_COLUMNS, fit_preprocessor, transform_features,
    training_medians, save_preprocessor, load_preprocessor,
)


@pytest.fixture
def train():
    frame = pd.DataFrame({'hour': [8, 9, 8], 'weekday': [1, 2, 1],
                          'month': [1, 1, 2], 'holiday': [0, 0, 1],
                          'workingday': [1, 1, 0]})
    for column in NUMERIC_COLUMNS:
        frame[column] = [10., 30., np.nan]
        frame[f'{column}_missing'] = [False, False, True]
    return frame


def test_training_median(train):
    fitted = fit_preprocessor(train)
    assert training_medians(fitted) == dict.fromkeys(NUMERIC_COLUMNS, 20.)
    transformed = transform_features(fitted, train)
    assert transformed.loc[2, NUMERIC_COLUMNS].eq(0).all()
    assert transformed.loc[2, 'lag_1_missing'] == 1


def test_numeric_scaling(train):
    result = transform_features(fit_preprocessor(train), train)
    np.testing.assert_allclose(result[NUMERIC_COLUMNS].mean(), 0, atol=1e-12)
    np.testing.assert_allclose(result[NUMERIC_COLUMNS].std(ddof=0), 1)


def test_binary_unchanged(train):
    result = transform_features(fit_preprocessor(train), train)
    np.testing.assert_array_equal(result[BINARY_COLUMNS], train[BINARY_COLUMNS].astype(float))


def test_unknown_category(train):
    fitted = fit_preprocessor(train)
    later = train.iloc[[0]].copy()
    later['hour'] = 23
    result = transform_features(fitted, later)
    assert result.filter(regex='^hour_').eq(0).all().all()
    assert list(result.columns) == list(transform_features(fitted, train).columns)


def test_no_leakage(train):
    fitted = fit_preprocessor(train)
    before = transform_features(fitted, train)
    medians = training_medians(fitted)
    later = train.copy()
    later.loc[0, NUMERIC_COLUMNS] = 1000000
    transform_features(fitted, later)
    assert training_medians(fitted) == medians
    pd.testing.assert_frame_equal(before, transform_features(fitted, train))


def test_constant_numeric(train):
    train['lag_1'] = 10.
    train['lag_1_missing'] = False
    result = transform_features(fit_preprocessor(train), train)
    assert result['lag_1'].eq(0).all()


def test_target_and_source_excluded(train):
    train['cnt'] = 999
    train['lag_1_source'] = pd.Timestamp('2011-01-01')
    result = transform_features(fit_preprocessor(train), train)
    assert 'cnt' not in result and 'lag_1_source' not in result


def test_persistence(train, tmp_path):
    fitted = fit_preprocessor(train)
    path = tmp_path / 'preprocessor.joblib'
    save_preprocessor(fitted, path)
    restored = load_preprocessor(path)
    pd.testing.assert_frame_equal(transform_features(fitted, train),
                                  transform_features(restored, train))


def test_missing_column(train):
    with pytest.raises(ValueError):
        fit_preprocessor(train.drop(columns='hour'))


def test_inconsistent_flag(train):
    train.loc[0, 'lag_1_missing'] = True
    with pytest.raises(ValueError):
        fit_preprocessor(train)


def test_all_missing_training_feature(train):
    train['lag_1'] = np.nan
    train['lag_1_missing'] = True
    with pytest.raises(ValueError):
        fit_preprocessor(train)


def test_single_row_and_order(train):
    fitted = fit_preprocessor(train)
    row = train.iloc[[1]].copy()
    result = transform_features(fitted, row[row.columns[::-1]])
    pd.testing.assert_frame_equal(result, transform_features(fitted, train).iloc[[1]])
