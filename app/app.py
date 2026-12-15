import streamlit as st
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel

st.set_page_config(page_title="Taxi Fare Prediction", page_icon="🚕", layout="wide")
st.title("Taxi Fare Prediction System")
st.caption("Big Data + Spark ML educational project")

@st.cache_resource
def get_spark():
    return SparkSession.builder.appName("TaxiStreamlitApp").getOrCreate()

spark = get_spark()

model_choice = st.radio("Choose Model", ["Linear Regression", "Random Forest"], horizontal=True)
model_path = "models/lr_pipeline" if model_choice == "Linear Regression" else "models/rf_pipeline"

@st.cache_resource
def load_pipeline(path):
    return PipelineModel.load(path)

try:
    model = load_pipeline(model_path)
except Exception as error:
    st.error(f"Could not load the trained model at {model_path}. Run the preprocessing and training steps first. Details: {error}")
    st.stop()

st.divider()
st.subheader("Trip Information")
col1, col2 = st.columns(2)

with col1:
    distance = st.number_input("Trip Distance (km)", min_value=0.1, value=3.0, step=0.1)
    passengers = st.number_input("Passenger Count", min_value=1, max_value=6, value=1)

with col2:
    hour = st.slider("Pickup Hour", min_value=0, max_value=23, value=12)
    # Spark dayofweek uses 1=Sunday ... 7=Saturday.
    day_options = {
        "Sunday": 1,
        "Monday": 2,
        "Tuesday": 3,
        "Wednesday": 4,
        "Thursday": 5,
        "Friday": 6,
        "Saturday": 7,
    }
    day_name = st.selectbox("Pickup Day", list(day_options))
    day_of_week = day_options[day_name]

is_weekend = 1 if day_of_week in (1, 7) else 0
avg_speed = 40.0  # Simplifying assumption; not a route-based speed estimate.
trip_duration = (distance / avg_speed) * 60.0

st.info(
    f"Derived features: {'Weekend' if is_weekend else 'Weekday'}; "
    f"assumed duration {trip_duration:.2f} minutes; assumed average speed {avg_speed:.0f} km/h."
)

if st.button("Predict Fare", use_container_width=True):
    input_data = [(
        float(distance),
        float(trip_duration),
        int(hour),
        int(day_of_week),
        int(is_weekend),
        float(avg_speed),
        int(passengers),
    )]
    columns = [
        "trip_distance",
        "trip_duration",
        "hour",
        "day_of_week",
        "is_weekend",
        "avg_speed",
        "passenger_count",
    ]
    prediction_df = spark.createDataFrame(input_data, columns)
    prediction = float(model.transform(prediction_df).first()["prediction"])

    st.success(f"Estimated fare: ${prediction:.2f}")
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Estimated Fare", f"${prediction:.2f}")
    metric2.metric("Distance", f"{distance:.1f} km")
    metric3.metric("Estimated Duration", f"{trip_duration:.1f} min")

st.divider()
st.caption("Educational estimate only. Actual fares depend on route, traffic, fees, and other factors.")
