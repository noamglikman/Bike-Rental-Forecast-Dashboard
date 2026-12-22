
import numpy as np
import pandas as pd
import pytest

from models.baseline import SeasonalBaseline


@pytest.fixture
def training_data():
    return pd.DataFrame({
        "hr": [8, 8, 8, 8, 8],
        "workingday": [1, 1, 1, 0, 0],
        "cnt": [100, 120, 140, 20, 40],
    })


def test_workingday_prediction(training_data):
    model = SeasonalBaseline().fit(training_data)

    inputs = pd.DataFrame({
        "hr": [8],
        "workingday": [1],
    })

    assert model.predict(inputs)[0] == pytest.approx(120)


def test_non_workingday_prediction(training_data):
    model = SeasonalBaseline().fit(training_data)

    inputs = pd.DataFrame({
        "hr": [8],
        "workingday": [0],
    })

    assert model.predict(inputs)[0] == pytest.approx(30)


def test_global_mean_fallback(training_data):
    model = SeasonalBaseline().fit(training_data)

    inputs = pd.DataFrame({
        "hr": [15],
        "workingday": [1],
    })

    assert model.predict(inputs)[0] == pytest.approx(84)


def test_group_counts(training_data):
    model = SeasonalBaseline().fit(training_data)

    table = model.lookup_table.set_index(
        ["hr", "workingday"]
    )

    assert table.loc[(8, 1), "count"] == 3
    assert table.loc[(8, 0), "count"] == 2


def test_multiple_predictions(training_data):
    model = SeasonalBaseline().fit(training_data)

    inputs = pd.DataFrame({
        "hr": [8, 8, 15, 8],
        "workingday": [1, 0, 1, 1],
    })

    np.testing.assert_allclose(
        model.predict(inputs),
        [120, 30, 84, 120],
    )


def test_no_target_leakage(training_data):
    model = SeasonalBaseline().fit(training_data)

    inputs = pd.DataFrame({
        "hr": [8],
        "workingday": [1],
        "cnt": [100],
    })

    before = model.predict(inputs)

    inputs["cnt"] = 99999

    after = model.predict(inputs)

    np.testing.assert_allclose(before, after)


def test_frozen_lookup(training_data):
    model = SeasonalBaseline().fit(training_data)

    original_table = model.lookup_table.copy(deep=True)
    original_mean = model.global_mean

    later_data = pd.DataFrame({
        "hr": [8, 8],
        "workingday": [1, 0],
        "cnt": [9999, 9999],
    })

    model.predict(later_data)

    pd.testing.assert_frame_equal(
        model.lookup_table,
        original_table,
    )

    assert model.global_mean == original_mean


def test_predict_before_fit():
    model = SeasonalBaseline()

    inputs = pd.DataFrame({
        "hr": [8],
        "workingday": [1],
    })

    with pytest.raises(RuntimeError):
        model.predict(inputs)


def test_empty_training_data(training_data):
    with pytest.raises(ValueError):
        SeasonalBaseline().fit(training_data.iloc[:0])


def test_missing_training_columns(training_data):
    with pytest.raises(ValueError):
        SeasonalBaseline().fit(
            training_data.drop(columns=["cnt"])
        )


def test_missing_prediction_columns(training_data):
    model = SeasonalBaseline().fit(training_data)

    with pytest.raises(ValueError):
        model.predict(pd.DataFrame({"hr": [8]}))


def test_fractional_prediction():
    training_data = pd.DataFrame({
        "hr": [8, 8],
        "workingday": [1, 1],
        "cnt": [100, 101],
    })

    model = SeasonalBaseline().fit(training_data)

    inputs = pd.DataFrame({
        "hr": [8],
        "workingday": [1],
    })

    assert model.predict(inputs)[0] == pytest.approx(100.5)
