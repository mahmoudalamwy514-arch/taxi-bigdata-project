import streamlit as st
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel

st.set_page_config(page_title="Taxi Fare Estimation", page_icon="🚕", layout="wide")
st.title("Taxi Fare Estimation")
st.caption("A regression project using PySpark and NYC taxi trip records.")

@st.cache_resource
def get_spark():
    return SparkSession.builder.appName("TaxiFareApp").getOrCreate()

spark = get_spark()
model_choice = st.radio("Regression model", ["Linear Regression", "Random Forest"], horizontal=True)
model_path = "models/lr_pipeline" if model_choice == "Linear Regression" else "models/rf_pipeline"

@st.cache_resource
def load_pipeline(path):
    return PipelineModel.load(path)

try:
    model = load_pipeline(model_path)
except Exception as error:
    st.error(f"Could not load {model_choice}. Run preprocessing and training first. Details: {error}")
    st.stop()

st.subheader("Trip details")
left, right = st.columns(2)

with left:
    distance = st.number_input("Trip distance (miles, matching the source dataset)", min_value=0.1, value=3.0, step=0.1)
    duration = st.number_input("Trip duration (minutes)", min_value=0.5, value=15.0, step=0.5)
    passengers = st.number_input("Passenger count", min_value=1, max_value=6, value=1)

with right:
    hour = st.slider("Pickup hour", min_value=0, max_value=23, value=12)
    day_options = {
        "Sunday": 1, "Monday": 2, "Tuesday": 3, "Wednesday": 4,
        "Thursday": 5, "Friday": 6, "Saturday": 7,
    }
    day_name = st.selectbox("Pickup day", list(day_options))
    day_of_week = day_options[day_name]

is_weekend = 1 if day_of_week in (1, 7) else 0
avg_speed = distance / (duration / 60.0)
st.caption(f"Calculated average speed: {avg_speed:.1f} miles/hour.")

if st.button("Estimate fare", type="primary", use_container_width=True):
    if avg_speed >= 120:
        st.warning("The entered distance and duration imply an unusually high average speed.")
    else:
        input_data = [(
            float(distance), float(duration), int(hour), int(day_of_week),
            int(is_weekend), float(avg_speed), int(passengers),
        )]
        columns = [
            "trip_distance", "trip_duration", "hour", "day_of_week",
            "is_weekend", "avg_speed", "passenger_count",
        ]
        prediction_df = spark.createDataFrame(input_data, columns)
        prediction = float(model.transform(prediction_df).first()["prediction"])
        st.metric("Estimated fare", "$" + f"{prediction:.2f}")
        st.caption("Educational estimate only. The model requires trip duration as an input, so this is not a pre-trip fare quote.")
