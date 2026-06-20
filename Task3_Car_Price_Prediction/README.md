# Task 3: Car Price Prediction with Machine Learning

## Overview

Predicts car prices based on features like brand, horsepower, mileage, engine size, and more using regression models.

## Approach

1. Load/generate car dataset with relevant features
2. Exploratory Data Analysis
3. Feature preprocessing (encoding, scaling)
4. Train regression models: Linear, Ridge, Lasso, Random Forest, Gradient Boosting
5. Evaluate with RMSE, MAE, R² score
6. Feature importance analysis

## Features

- Brand, Year, KM Driven, Fuel Type, Transmission
- Owner Type, Mileage, Engine CC, Power, Seats

## Results

- Random Forest / Gradient Boosting achieve best performance
- Brand and Power are top predictors

## Output

- Model comparison charts
- Actual vs Predicted scatter plots
- Feature importance visualization
- Correlation heatmap

## How to Run

```bash
pip install -r requirements.txt
python car_price_prediction.py
```
