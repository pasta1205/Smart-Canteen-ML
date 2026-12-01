
import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Smart Canteen",
    page_icon="🍽️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"


# =========================================================
# 2. LOAD MODELS AND METADATA
# =========================================================

@st.cache_resource
def load_models():

    demand_model = joblib.load(
        MODEL_DIR / "demand_linear_regression.joblib"
    )

    waste_model = joblib.load(
        MODEL_DIR / "waste_risk_full_logistic.joblib"
    )

    return demand_model, waste_model


@st.cache_data
def load_metadata():

    with open(
        BASE_DIR / "app_metadata.json",
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


try:
    demand_bundle, waste_bundle = load_models()
    metadata = load_metadata()

except Exception as error:
    st.error("Unable to load the application files.")
    st.exception(error)
    st.stop()


# =========================================================
# 3. HELPER FUNCTIONS
# =========================================================

def get_options(key, fallback):

    values = metadata.get(key, [])

    values = [
        str(value)
        for value in values
        if value is not None and str(value).strip()
    ]

    return values if values else fallback


def collect_prediction_inputs(form_prefix):

    # Food selection
    col1, col2 = st.columns(2)

    with col1:
        item = st.selectbox(
            "Select Food Item",
            metadata["items"],
            key=f"{form_prefix}_item"
        )

    with col2:
        meal = st.selectbox(
            "Meal Type",
            metadata["meal_types"],
            key=f"{form_prefix}_meal"
        )

    # Item metadata
    category = metadata["item_to_category"].get(
        item, "Unknown"
    )

    veg_type = metadata["item_to_veg_nonveg"].get(
        item, "Unknown"
    )

    default_price = float(
        metadata["item_to_price"].get(item, 0)
    )

    st.caption(
        f"Food Category: {category} | Food Type: {veg_type}"
    )

    # Date and price
    st.markdown("### Date and Food Details")

    col1, col2 = st.columns(2)

    with col1:
        prediction_date = st.date_input(
            "Prediction Date",
            value=date.today(),
            key=f"{form_prefix}_date"
        )

    with col2:
        price = st.number_input(
            "Food Price (₹)",
            min_value=0.0,
            value=max(0.0, default_price),
            step=5.0,
            key=f"{form_prefix}_price"
        )

    # Campus information
    st.markdown("### Campus Information")

    attendance_available = st.checkbox(
        "Student attendance estimate is available",
        value=True,
        key=f"{form_prefix}_attendance_available"
    )

    if attendance_available:

        attendance = st.number_input(
            "Approximate Student Attendance",
            min_value=0,
            value=1000,
            step=50,
            key=f"{form_prefix}_attendance"
        )

        attendance_missing = 0

    else:

        attendance = np.nan
        attendance_missing = 1

    academic_phase = st.selectbox(
        "Academic Phase",
        get_options("academic_phases", ["classes"]),
        key=f"{form_prefix}_academic"
    )

    is_exam_day = st.checkbox(
        "Is this an examination day?",
        key=f"{form_prefix}_exam"
    )

    is_holiday = st.checkbox(
        "Is this a holiday?",
        key=f"{form_prefix}_holiday"
    )

    if is_holiday:

        holiday_options = [
            value
            for value in get_options(
                "holiday_names",
                ["Holiday"]
            )
            if value.lower() != "no holiday"
        ]

        if holiday_options:

            holiday_name = st.selectbox(
                "Holiday Name",
                holiday_options,
                key=f"{form_prefix}_holiday_name"
            )

        else:

            holiday_name = st.text_input(
                "Holiday Name",
                value="Holiday",
                key=f"{form_prefix}_holiday_name"
            )

    else:

        holiday_name = "No Holiday"

    event_name = st.selectbox(
        "College Event",
        get_options("event_names", ["No Event"]),
        key=f"{form_prefix}_event"
    )

    # Weather
    st.markdown("### Weather Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        temp_max = st.number_input(
            "Maximum Temperature (°C)",
            value=30.0,
            key=f"{form_prefix}_temp_max"
        )

    with col2:
        temp_min = st.number_input(
            "Minimum Temperature (°C)",
            value=22.0,
            key=f"{form_prefix}_temp_min"
        )

    with col3:
        rainfall = st.number_input(
            "Rainfall (mm)",
            min_value=0.0,
            value=0.0,
            key=f"{form_prefix}_rain"
        )

    # Historical sales
    st.markdown("### Historical Sales Information")

    history_available = st.checkbox(
        "Previous sales history is available",
        value=False,
        key=f"{form_prefix}_history_available"
    )

    if history_available:

        col1, col2, col3 = st.columns(3)

        with col1:
            previous_sales = st.number_input(
                "Previous Recorded Sales",
                min_value=0.0,
                value=100.0,
                key=f"{form_prefix}_previous"
            )

        with col2:
            average_sales = st.number_input(
                "Average Previous 7 Records",
                min_value=0.0,
                value=100.0,
                key=f"{form_prefix}_average"
            )

        with col3:
            days_since = st.number_input(
                "Days Since Previous Record",
                min_value=1,
                value=1,
                key=f"{form_prefix}_days"
            )

    else:

        previous_sales = np.nan
        average_sales = np.nan
        days_since = np.nan

        st.caption(
            "Unavailable historical values will be handled "
            "by the model's trained imputation pipeline."
        )

    # Construct model input
    input_data = {

        "item_name": item,
        "food_category": category,
        "veg_nonveg": veg_type,
        "meal_type": meal,
        "price_inr": price,
        "approx_attendance": attendance,
        "academic_phase": academic_phase,
        "is_holiday": int(is_holiday),
        "holiday_name": holiday_name,
        "is_exam_day": int(is_exam_day),
        "event_name": event_name,
        "temp_max_c": temp_max,
        "temp_min_c": temp_min,
        "rain_mm": rainfall,
        "month": prediction_date.month,
        "day_of_week": prediction_date.strftime("%A"),
        "is_weekend": int(prediction_date.weekday() >= 5),
        "previous_record_sales": previous_sales,
        "avg_previous_7_records": average_sales,
        "days_since_previous_record": days_since,
        "attendance_missing": attendance_missing

    }

    return input_data


def prepare_model_input(input_data, required_features):

    input_df = pd.DataFrame([input_data])

    missing_features = [
        feature
        for feature in required_features
        if feature not in input_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model inputs: {missing_features}"
        )

    return input_df[required_features]


# =========================================================
# 4. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("🍽️ Smart Canteen")

st.sidebar.caption(
    "Food Demand and Waste-Risk Prediction"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Food Demand Prediction",
        "Waste-Risk Prediction"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Machine Learning Project"
)


# =========================================================
# 5. DASHBOARD
# =========================================================

if page == "Dashboard":

    st.title("🍽️ Smart Canteen Dashboard")

    st.write(
        "An ML-based system for predicting food demand "
        "and identifying potential food-waste risks."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Available Food Items",
        len(metadata["items"])
    )

    col2.metric(
        "ML Tasks",
        2
    )

    col3.metric(
        "Regression Features",
        len(demand_bundle["features"])
    )

    st.divider()

    st.subheader("Machine Learning Models")

    left, right = st.columns(2)

    with left:

        st.markdown("### 📈 Food Demand Prediction")

        st.write("**Algorithm:** Linear Regression")

        st.write("**Target:** `qty_sold`")

        st.write(
            "Predicts the expected quantity of a selected "
            "food item to be sold."
        )

    with right:

        st.markdown("### ⚠️ Waste-Risk Prediction")

        st.write(
            "**Algorithm:** Balanced Logistic Regression"
        )

        st.write("**Target:** `waste_risk`")

        st.write(
            "Predicts whether a selected food item has "
            "High or Low waste risk."
        )

    st.divider()

    st.subheader("Application Information")

    col1, col2 = st.columns(2)

    with col1:

        st.write(
            f"**Food Items:** {len(metadata['items'])}"
        )

        st.write(
            f"**Regression Inputs:** "
            f"{len(demand_bundle['features'])}"
        )

    with col2:

        st.write(
            f"**Classification Inputs:** "
            f"{len(waste_bundle['features'])}"
        )

        st.write(
            f"**Waste Risk Threshold:** "
            f"{waste_bundle['threshold']}"
        )

    st.info(
        "Select a prediction page from the sidebar to "
        "start using the machine learning models."
    )


# =========================================================
# 6. FOOD DEMAND PREDICTION
# =========================================================

elif page == "Food Demand Prediction":

    st.title("🍱 Food Demand Prediction")

    st.write(
        "Estimate how many portions of a selected food item "
        "are expected to be sold."
    )

    st.info(
        "The prediction is generated using the trained "
        "Linear Regression model."
    )

    with st.form("demand_prediction_form"):

        input_data = collect_prediction_inputs("demand")

        submitted = st.form_submit_button(
            "Predict Food Demand",
            use_container_width=True
        )

    if submitted:

        if input_data["temp_min_c"] > input_data["temp_max_c"]:

            st.error(
                "Minimum temperature cannot exceed "
                "maximum temperature."
            )

        else:

            try:

                model_input = prepare_model_input(
                    input_data,
                    demand_bundle["features"]
                )

                prediction = demand_bundle["pipeline"].predict(
                    model_input
                )[0]

                expected_quantity = max(
                    0,
                    int(round(float(prediction)))
                )

                st.divider()

                st.subheader("Demand Prediction Result")

                st.metric(
                    "Expected Quantity Sold",
                    f"{expected_quantity:,} portions"
                )

                st.success(
                    f"Expected demand for "
                    f"{input_data['item_name']}: "
                    f"{expected_quantity} portions."
                )

                st.caption(
                    "This is an estimate from the trained model. "
                    "Actual sales may differ."
                )

            except Exception as error:

                st.error("Unable to generate demand prediction.")
                st.exception(error)


# =========================================================
# 7. WASTE-RISK PREDICTION
# =========================================================

elif page == "Waste-Risk Prediction":

    st.title("⚠️ Food Waste-Risk Prediction")

    st.write(
        "Predict whether a food item has a High or Low "
        "risk of wastage based on the proposed preparation "
        "quantity and other conditions."
    )

    st.info(
        "Enter the quantity you are planning to prepare. "
        "The model uses this value to estimate waste risk."
    )

    with st.form("waste_prediction_form"):

        input_data = collect_prediction_inputs("waste")

        st.divider()

        st.markdown("### Preparation Details")

        qty_prepared = st.number_input(
            "Proposed Quantity to Prepare (Portions)",
            min_value=1,
            value=100,
            step=5
        )

        submitted = st.form_submit_button(
            "Predict Waste Risk",
            use_container_width=True
        )

    if submitted:

        if input_data["temp_min_c"] > input_data["temp_max_c"]:

            st.error(
                "Minimum temperature cannot exceed "
                "maximum temperature."
            )

        else:

            try:

                # Add preparation quantity
                input_data["qty_prepared"] = qty_prepared

                model_input = prepare_model_input(
                    input_data,
                    waste_bundle["features"]
                )

                # Get prediction probabilities
                probabilities = (
                    waste_bundle["pipeline"].predict_proba(
                        model_input
                    )[0]
                )

                classifier = (
                    waste_bundle["pipeline"].named_steps["model"]
                )

                classes = list(classifier.classes_)

                high_index = classes.index(
                    waste_bundle["positive_class"]
                )

                high_probability = float(
                    probabilities[high_index]
                )

                threshold = float(
                    waste_bundle["threshold"]
                )

                # Apply saved threshold
                if high_probability >= threshold:

                    risk = "High"

                else:

                    risk = "Low"

                st.divider()

                st.subheader("Waste-Risk Prediction Result")

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Predicted Waste Risk",
                        risk
                    )

                with col2:

                    st.metric(
                        "High-Risk Model Score",
                        f"{high_probability:.1%}"
                    )

                if risk == "High":

                    st.error(
                        "High waste risk detected. "
                        "Review the proposed preparation quantity."
                    )

                else:

                    st.success(
                        "Low waste risk predicted for the "
                        "proposed preparation quantity."
                    )

                st.caption(
                    f"Classification threshold: {threshold:.3f}. "
                    "The model score is an estimate, not a guarantee "
                    "of actual food wastage."
                )

                with st.expander("View prediction details"):

                    st.write(
                        f"**Food Item:** {input_data['item_name']}"
                    )

                    st.write(
                        f"**Meal Type:** {input_data['meal_type']}"
                    )

                    st.write(
                        f"**Quantity Proposed:** {qty_prepared}"
                    )

                    st.write(
                        f"**High-risk score:** "
                        f"{high_probability:.4f}"
                    )

                    st.write(
                        f"**Applied threshold:** {threshold:.3f}"
                    )

            except Exception as error:

                st.error("Unable to generate waste-risk prediction.")
                st.exception(error)
