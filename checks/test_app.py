
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_app_starts():
    app = AppTest.from_file(str(APP_PATH)).run()

    assert len(app.exception) == 0
    assert app.title[0].value == "Dataset Overview"


@pytest.mark.parametrize("page, expected_title", [
    ("Overview", "Dataset Overview"),
    ("Forecast", "Forecast"),
    ("Compare Models", "Compare Models"),
    ("Inspect Model Behavior", "Inspect Model Behavior"),
])
def test_page_navigation(page, expected_title):
    app = AppTest.from_file(str(APP_PATH)).run()

    app.sidebar.radio[0].set_value(page).run()

    assert len(app.exception) == 0
    assert app.title[0].value == expected_title


def test_forecast_actual_count_section():
    app = AppTest.from_file(str(APP_PATH)).run()

    app.sidebar.radio[0].set_value("Forecast").run()

    headings = [item.value for item in app.subheader]

    assert "Prediction results" in headings
    assert "Actual rental count" in headings
