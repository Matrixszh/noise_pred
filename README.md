# Urban Noise Prediction & Visual Analytics (MSc)

This repository contains a modular, research-oriented Python system for spatio-temporal analysis and prediction of environmental noise levels using open datasets, with a Streamlit visual analytics dashboard.

The current configured dataset in this workspace uses a monthly station dataset (`data/raw/station_month.csv`) derived from the Kaggle “Noise Monitoring Data in India” source. The pipeline also supports time-stamped point datasets (CSV/JSON/Parquet) that include latitude/longitude and noise measurements.

## Tech Stack

- Python, Pandas, NumPy
- GeoPandas, Shapely, PyProj
- Scikit-learn, XGBoost
- Matplotlib, Plotly
- Streamlit, Folium
- OpenStreetMap (Overpass API), OpenWeatherMap API

## Comprehensive Documentation

This README is the canonical documentation file for the project. It is written for:
- New users who want to run the system end-to-end
- Researchers who need clear definitions of parameters and metrics
- Developers who need to understand module responsibilities and data flow

### Table of Contents

1. Project overview and full feature breakdown
2. Glossary (abbreviations and project terms)
3. Visual color coding system (maps, grids, UI)
4. Model inventory (use case and purpose of each model)
5. `noise_db` parameter (definition, calculation, role, impact)
6. `pred_noise_db` parameter (definition, differences, role)
7. Model performance metrics (MAE, RMSE, R²) with formulas and interpretation
8. How to run (pipelines and dashboard)

## 1) Project Overview & Full Feature Breakdown

### What the system does

At a high level, the system:
- Loads and normalizes noise datasets into a unified, analysis-ready table
- Engineers time features for spatio-temporal analysis
- Trains regression models to predict noise levels (`pred_noise_db`)
- Visualizes observed and predicted noise on an interactive grid map
- Provides interactive filters (time/month, city, station) and charts

### End-to-end workflow (pipeline)

1. **Data ingestion / loading**
   - Reads noise datasets from CSV/JSON/Parquet.
   - For the station-month dataset, converts station-month records into timestamped observations.

2. **Preprocessing + feature engineering**
   - Standardizes timestamps to UTC.
   - Creates features such as hour of day, day of week, weekend indicator, rush-hour indicator.

3. **Model training**
   - Trains one or more regression models using engineered features and any additional columns.
   - Writes model artifacts and a training report.

4. **Dashboard (visual analytics)**
   - Loads the processed dataset.
   - Applies filters (city/station, month range, hour window).
   - Aggregates points to a grid and renders them as a choropleth-style map.
   - Optionally computes model predictions and maps them.

### Full feature list (enumerated)

**Data handling**
- Load tabular datasets from CSV/JSON/Parquet.
- Auto-detect and standardize timestamps (UTC).
- Auto-build a GeoDataFrame from latitude/longitude when present.
- Special support for `station_month.csv` schema (Station/Year/Month/Day/Night).
- Store processed datasets separately from raw inputs.

**Preprocessing**
- Missing-value handling via simple deterministic imputation (median for numeric, “unknown” for categorical).
- Time feature engineering: `hour`, `day_of_week`, `is_weekend`, `is_rush_hour`, `date`.

**EDA**
- Distribution plot of noise values.
- Daily/weekly patterns (when timestamps support them).
- Correlation matrix across numeric features.

**Models**
- Linear Regression (baseline)
- Random Forest Regressor (non-linear baseline)
- XGBoost Regressor (gradient boosted trees)

**Evaluation**
- MAE, RMSE, R² on a train/test split.
- JSON training report written to `artifacts/reports/training_report.json`.

**Dashboard**
- Interactive city + station filters (for station datasets).
- Month range filter for monthly datasets, date range filter for general datasets.
- Hour (UTC) filter.
- Spatial grid aggregation to produce a stable heatmap-like visualization.
- Time series chart for the selected value (observed or predicted).
- Toggle between mapping `noise_db` and `pred_noise_db` (if a model is selected).

## Project Structure

- `noisepred/` – core library (ingestion, preprocessing, modeling, EDA, spatial aggregation)
- `data/raw/` – downloaded raw datasets (kept separate from processed outputs)
- `data/processed/` – processed and unified datasets
- `artifacts/models/` – trained model bundles (`joblib`)
- `artifacts/reports/` – JSON reports (e.g., training metrics)
- `artifacts/figures/` – generated plots
- `streamlit_app.py` – Streamlit dashboard

Directories are created automatically by the pipeline.

## 2) Glossary (Abbreviations & Project Terms)

- **API** — Application Programming Interface. Used for optional data retrieval (OSM/Weather).
- **CRS** — Coordinate Reference System. Defines how coordinates map onto the Earth.
- **EDA** — Exploratory Data Analysis. Visual and statistical checks to understand data behavior.
- **EPSG** — Code system for CRS definitions (e.g., EPSG:4326).
- **Folium** — Python library for interactive leaflet.js maps in the dashboard.
- **GeoDataFrame (GDF)** — GeoPandas table that includes a geometry column.
- **GIS** — Geographic Information System. Broad term for spatial data + processing.
- **JSON** — JavaScript Object Notation. Common data-interchange format.
- **LAeq** — Equivalent continuous sound level over a period (often dB(A)). Related term; the project uses a generic `noise_db` field.
- **MAE** — Mean Absolute Error. Average absolute prediction error in dB.
- **RMSE** — Root Mean Squared Error. Penalizes large prediction errors more than MAE.
- **R²** — Coefficient of determination. Fraction of variance explained by the model.
- **OSM** — OpenStreetMap. Optional context source (roads/landuse).
- **Overpass API** — Query interface for OSM data.
- **UTC** — Coordinated Universal Time. All timestamps are normalized to UTC.
- **WGS84** — Common global CRS for latitude/longitude. Represented as EPSG:4326.
- **WKB** — Well-Known Binary. Used to store geometries in Parquet files.
- **`noise_db`** — Observed noise level field used as the main target variable in training.
- **`pred_noise_db`** — Model-predicted noise level produced during inference and mapping.

## 3) Visual Color Coding System (Maps, Grids, and UI)

### Spatial heatmap grid (map)

The dashboard renders a grid of square cells and colors each cell based on the selected value:
- `noise_db` (observed) or
- `pred_noise_db` (predicted)

**What the grid cells are**
- Each colored “box” is a grid cell (a polygon).
- Values are aggregated per cell using the **mean** of points in that cell.
- Each cell has a tooltip with `grid_id`, `n_obs`, and the mean value.

**Color meaning**
- The grid uses a blue → red gradient:
  - **Blue**: lower noise values (quieter)
  - **Red**: higher noise values (louder)
  - **Green-ish mid tones**: mid-range values
- The mapping uses percentile-based scaling (roughly the 5th to 95th percentile) so extreme outliers do not dominate the color range.

**Borders and transparency**
- Each grid cell has a thin border to make boundaries visible.
- Cells are semi-transparent so map context still shows through.

### UI elements (Streamlit)

Streamlit uses standard UI styling. The project does not assign semantic meaning to Streamlit widget colors; the semantics are in the **map grid colors** described above.

## 4) Model Inventory (Use Case & Purpose)

All models are regression models whose purpose is to predict noise levels in dB from engineered features and available covariates.

### Linear Regression (`linear`)
- **Use case**: baseline model for interpretability and quick sanity checks.
- **Purpose**: provides a simple linear relationship between features and `noise_db`.
- **Strengths**: fast, stable, easy to interpret.
- **Limitations**: cannot capture complex non-linear patterns.

### Random Forest Regressor (`rf`)
- **Use case**: non-linear baseline with minimal feature scaling requirements.
- **Purpose**: captures non-linear relationships and interactions.
- **Strengths**: robust, handles mixed feature types, less sensitive to outliers.
- **Limitations**: can be slower; less transparent than linear regression.

### XGBoost Regressor (`xgb`)
- **Use case**: high-performing tree-boosting model for structured/tabular data.
- **Purpose**: produces strong predictive performance via gradient boosting.
- **Strengths**: typically best performance on tabular problems; handles non-linearities well.
- **Limitations**: more hyperparameters; can overfit without careful evaluation.

## 5) `noise_db` Parameter (Definition, Calculation, Role, Impact)

### Definition

`noise_db` is the core numeric noise level measurement used throughout the project:
- It is the **target** used to train models.
- It is the primary value visualized when no model is selected in the dashboard.

### How it is calculated in this workspace

For `data/raw/station_month.csv`, the pipeline:
- reads `Day` and `Night` columns
- creates two observations per month per station:
  - `period="day"` → `noise_db = Day`
  - `period="night"` → `noise_db = Night`

This transformation is performed in `station_month_to_points_gdf`.

### Role in workflows

- **Preprocessing**: `noise_db` is cast to numeric and cleaned.
- **EDA**: plots and correlations use `noise_db` as the primary measurement.
- **Training**: models are trained to predict `noise_db` from features.
- **Dashboard**: grid mean of `noise_db` gives the observed “heatmap”.

### Practical impact on system performance

- `noise_db` scale directly affects MAE/RMSE magnitudes (both are in dB units).
- Inconsistent definitions of noise level (e.g., mixing LAeq vs Lden vs nightly averages) can reduce model validity. You should ensure the dataset has a consistent definition of noise measurement when comparing models.

## 6) `pred_noise_db` Parameter (Definition, Differences, Role)

### Definition

`pred_noise_db` is the model output: the predicted noise level in dB produced by a trained model for each row in the filtered dataset.

### How it differs from `noise_db`

- `noise_db` is **observed/measured** (ground truth).
- `pred_noise_db` is **estimated by the model** using features.

### Functional purpose

- Enables mapping and time-series visualization of predicted noise.
- Enables comparative analysis between observed and predicted patterns.
- Enables the creation of prediction reports (when using the inference utilities).

## 7) Model Performance Metrics (Definitions, Formulas, and Interpretation)

The project uses the following metrics on a test split:

### MAE (Mean Absolute Error)
- **Formula**:  
  MAE = (1/n) · Σ |yᵢ − ŷᵢ|
- **Meaning**: average absolute prediction error measured in dB.
- **Practical interpretation**:
  - Lower is better.
  - MAE is easy to interpret: “on average, predictions are off by X dB”.

### RMSE (Root Mean Squared Error)
- **Formula**:  
  RMSE = sqrt((1/n) · Σ (yᵢ − ŷᵢ)²)
- **Meaning**: like MAE but penalizes large errors more heavily.
- **Practical interpretation**:
  - Lower is better.
  - If RMSE is much larger than MAE, the model is making some large mistakes (outliers or difficult regions).

### R² (Coefficient of Determination)
- **Formula**:  
  R² = 1 − [Σ (yᵢ − ŷᵢ)² / Σ (yᵢ − ȳ)²]
- **Meaning**: fraction of variance in `noise_db` explained by the model.
- **Practical interpretation**:
  - 1.0 is perfect prediction.
  - 0.0 means “no better than predicting the mean”.
  - negative values mean “worse than predicting the mean”.

## 8) How To Run

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Optional: enable OpenWeatherMap ingestion (forecast endpoint).

```powershell
$env:OPENWEATHER_API_KEY="YOUR_KEY"
```

## Data Ingestion

The ingestion module includes optional OpenStreetMap and OpenWeatherMap fetchers. The currently configured station-month dataset does not use these APIs because it does not contain precise station coordinates suitable for reliable spatial joins.

## Building the Unified Dataset

### Option A: Build from `station_month.csv` (current workspace default)

```bash
python -m noisepred.cli build-dataset data/raw/station_month.csv --no-osm
```

This produces:
- `data/processed/unified_noise_dataset.parquet`

### Option B: Build from a time-stamped point dataset (recommended for real geospatial analysis)

Your noise observations file must contain (names can vary; the pipeline infers columns):
- a timestamp column (e.g., `timestamp`, `datetime`, `date_time`)
- latitude and longitude columns (`lat`/`latitude`, `lon`/`lng`/`longitude`)
- a noise level column (e.g., `laeq`, `noise_db`)

```bash
python -m noisepred.cli build-dataset path\to\noise_observations.csv
```

Outputs:
- `data/processed/unified_noise_dataset.parquet` (geometry stored as WKB)

## EDA

Generate core EDA outputs into `artifacts/figures/`:

```bash
python -m noisepred.cli eda --dataset-name unified_noise_dataset.parquet
```

## Model Training

Train baseline and non-linear models and generate `artifacts/reports/training_report.json`:

```bash
python -m noisepred.cli train --dataset-name unified_noise_dataset.parquet --models linear rf xgb
```

Saved models:
- `artifacts/models/linear_model.joblib`
- `artifacts/models/rf_model.joblib`
- `artifacts/models/xgb_model.joblib`

## Dashboard

Run the Streamlit dashboard:

```bash
streamlit run streamlit_app.py --server.port 8503
```

The dashboard provides:
- spatial heatmaps (grid aggregation)
- time-series summaries
- optional model-based predictions (when a trained model is available)
- city/station and time/month filters
