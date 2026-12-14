
import streamlit as st


st.set_page_config(
    page_title="Bike Rental Forecast Dashboard",
    page_icon="🚲",
    layout="wide",
)


def overview_page():
    st.title("Dataset Overview")
    st.write("Explore the bike rental dataset.")

    st.subheader("Data summary")
    st.info("Dataset statistics will be added here.")

    st.subheader("Data quality")
    st.info("Data audit results will be added here.")


def forecast_page():
    st.title("Forecast")
    st.write("Predict hourly bike rental demand.")

    st.subheader("Forecast settings")
    st.info("Forecast controls will be added here.")

    st.subheader("Prediction results")
    st.info("Model predictions will be added here.")

    st.subheader("Actual rental count")
    st.info("Actual observations will be revealed separately.")


def compare_models_page():
    st.title("Compare Models")
    st.write("Compare the performance of forecasting models.")

    st.subheader("Model performance")
    st.info("MAE and RMSE results will be added here.")

    st.subheader("Prediction intervals")
    st.info("Interval coverage and width will be added here.")


def model_behavior_page():
    st.title("Inspect Model Behavior")
    st.write("Explore and interpret model predictions.")

    st.subheader("Model coefficients")
    st.info("Model coefficients will be added here.")

    st.subheader("Prediction errors")
    st.info("Error analysis will be added here.")


st.sidebar.title("🚲 Bike Rental Forecast")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Forecast",
        "Compare Models",
        "Inspect Model Behavior",
    ],
)

st.sidebar.divider()
st.sidebar.caption("Foundations of Data Science")

if page == "Overview":
    overview_page()
elif page == "Forecast":
    forecast_page()
elif page == "Compare Models":
    compare_models_page()
elif page == "Inspect Model Behavior":
    model_behavior_page()
