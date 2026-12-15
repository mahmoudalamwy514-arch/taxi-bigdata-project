# Taxi Big Data Analytics and Fare Prediction

A PySpark project that cleans NYC taxi trip records, engineers trip-level features, trains regression models, evaluates them, and provides a Streamlit fare-estimation interface.

## Project Structure

```text
taxi-bigdata-project/
├── app/
│   └── app.py
├── notebook/
│   └── EDA.ipynb
├── src/
│   ├── preprocessing.py
│   ├── model training.py
│   └── evaluate.py
├── requirements.txt
└── data/                 # Local input and generated data; not committed
    ├── taxi.parquet
    ├── processed/
    ├── train/
    └── test/
```

## Requirements

- Python 3.10 or a Python version supported by your installed PySpark release
- Java 17
- Apache Spark / PySpark
- A NYC taxi Parquet dataset placed at `data/taxi.parquet`

Install the Python packages:

```bash
python -m venv .venv
```

Activate the environment, then run:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Make sure `java -version` works and reports Java 17 before starting Spark.

## Run the Pipeline

Run commands from the repository root so the relative data and model paths resolve:

```bash
python src/preprocessing.py
python "src/model training.py"
python src/evaluate.py
```

The pipeline writes processed data, train/test splits, and two Spark ML pipelines under `data/` and `models/`.

## Launch the App

After preprocessing and model training have completed:

```bash
streamlit run app/app.py
```

Choose Linear Regression or Random Forest, enter trip details, and request an estimated fare.

## Features

- Parquet input and distributed processing with PySpark
- Missing-value handling and basic trip-quality filters
- Trip duration, pickup hour, weekday, weekend, and average-speed features
- Linear Regression and Random Forest regression pipelines
- RMSE-based model comparison
- Streamlit interface for interactive fare estimation

## Data and Model Files

The raw dataset and generated Spark model directories are not included in this repository. You must supply the dataset and run the pipeline before launching the application.

## Important Notes

- This is an educational fare-estimation project. Predictions are approximate and depend on the source dataset and feature assumptions.
- The app estimates trip duration using an assumed average speed; this is a simplifying assumption, not a live route calculation.
- The project has not been presented here as independently benchmarked or production validated.
