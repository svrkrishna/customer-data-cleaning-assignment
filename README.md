# Customer Data Cleaning Assignment

## Overview
This project demonstrates how to clean and prepare a raw customer dataset before training a machine learning model.

## Tasks Completed
- Imputed missing values in `age` using the median
- Imputed missing values in `city` using the mode
- Removed duplicate rows
- Applied One-Hot Encoding to `city`
- Applied Label Encoding to `gender`
- Scaled `age` and `annual_income` using:
  - MinMaxScaler
  - StandardScaler

## Files
- `customer_data_cleaning.ipynb`
- `README.md`
- `requirements.txt`

## Requirements
Install dependencies using:

```bash
pip install -r requirements.txt