# Taxi Fare Estimation with PySpark

This project uses NYC yellow taxi trip records to build and compare two regression models for estimating the recorded fare amount. It also includes a small Streamlit interface for trying the trained models.

## What the pipeline does

1. Reads taxi trip data from Parquet with PySpark.
2. Fills selected missing values and filters invalid fares, distances, timestamps, trip durations, and average speeds.
3. Creates trip duration, pickup hour, day of week, weekend flag, and average speed features.
4. Splits the processed data into training and test sets.
5. Trains Linear Regression and Random Forest regression pipelines.
6. Compares both models using test-set RMSE.

## Project layout

```text
taxi-bigdata-project/
├── app/app.py
├── notebook/EDA.ipynb
├── src/
│   ├── preprocessing.py
│   ├── model training.py
│   └── evaluate.py
├── data/             # Local input and generated Parquet files
├── models/           # Generated Spark ML pipelines
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10+
- Java 17+
- PySpark 4.1.1
- Streamlit

Install the packages:

```bash
python -m venv .venv
```

Activate the environment, then run:

```bash
# Windows
.venv\Scripts\activate

# Linux / WSL
source .venv/bin/activate

pip install -r requirements.txt
java -version
```

## Dataset

Place a compatible NYC yellow taxi Parquet file at `data/taxi.parquet`. It should contain the columns used by preprocessing, including `fare_amount`, `trip_distance`, `passenger_count`, `tpep_pickup_datetime`, and `tpep_dropoff_datetime`. The raw dataset is not included.

## Run the pipeline

Run commands from the repository root:

```bash
python src/preprocessing.py
python "src/model training.py"
python src/evaluate.py
```

The scripts create processed data, train/test splits, and model directories under `data/` and `models/`.

## Start the app

After training both models:

```bash
streamlit run app/app.py
```

Choose a model and enter trip details. The app derives average speed from the entered distance and duration and passes the same feature columns used during training.

## Important limitation

Trip duration and average speed are features in the current training pipeline. Trip duration is not known before a trip has happened, so this version is an educational fare estimator when duration is supplied; it should not be described as a real pre-trip fare prediction system. Actual taxi fares also depend on tolls, surcharges, route, traffic, and other factors not fully represented here.

## Evaluation

The evaluation script prints the test RMSE for both models. No performance score is stated here because the pipeline needs to be run against the dataset supplied by the user.
