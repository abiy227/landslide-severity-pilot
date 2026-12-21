# Landslide Severity Pilot

Demonstration web app predicting landslide severity from terrain and rainfall features.
Trained on a synthetic dataset built from a documented risk model. Not for operational use.

## Run locally
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

## Features
Elevation, slope, 3-day and 30-day rainfall, soil moisture, NDVI, distance to fault, lithology.

## Target
Severity: None, Low, Medium, High.

## Limitations
Synthetic labels, no real inventory validation, hidden spatial factor not modelled.