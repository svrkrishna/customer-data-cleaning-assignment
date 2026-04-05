import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

# -----------------------------
# Create the synthetic dataset
# -----------------------------
df = pd.DataFrame({
    'customer_id': [1, 2, 3, 4, 2, 5],
    'age': [25, np.nan, 35, np.nan, np.nan, 40],
    'city': ['Mumbai', 'Delhi', np.nan, 'Mumbai', 'Delhi', np.nan],
    'gender': ['Male', 'Female', 'Female', 'Male', 'Female', 'Male'],
    'annual_income': [40000, 80000, 60000, 120000, 80000, 95000]
})

print("Original DataFrame:")
print(df)
print("\n" + "=" * 60 + "\n")

# -----------------------------
# Task 1: Clean the data
# -----------------------------

# Impute missing values in age with median
df['age'] = df['age'].fillna(df['age'].median())

# Impute missing values in city with mode
df['city'] = df['city'].fillna(df['city'].mode()[0])

# Remove duplicate rows
df_cleaned = df.drop_duplicates()

print("Cleaned DataFrame:")
print(df_cleaned)
print("\n" + "=" * 60 + "\n")

# -----------------------------
# Task 2: Encode categorical columns
# -----------------------------

# One-Hot Encoding for city
df_encoded = pd.get_dummies(df_cleaned, columns=['city'])

# Label Encoding for gender
label_encoder = LabelEncoder()
df_encoded['gender'] = label_encoder.fit_transform(df_encoded['gender'])

print("Encoded DataFrame:")
print(df_encoded)
print("\n" + "=" * 60 + "\n")

# -----------------------------
# Task 3: Scale numerical features
# -----------------------------

numerical_cols = ['age', 'annual_income']

# Min-Max Scaling
df_minmax = df_encoded.copy()
minmax_scaler = MinMaxScaler()
df_minmax[numerical_cols] = minmax_scaler.fit_transform(df_minmax[numerical_cols])

print("Min-Max Scaled DataFrame:")
print(df_minmax)
print("\n" + "=" * 60 + "\n")

# Standardisation
df_standardized = df_encoded.copy()
standard_scaler = StandardScaler()
df_standardized[numerical_cols] = standard_scaler.fit_transform(df_standardized[numerical_cols])

print("Standardized DataFrame:")
print(df_standardized)
print("\n" + "=" * 60 + "\n")

# -----------------------------
# Explanation
# -----------------------------
print("Explanation:")
print("Min-Max Scaling is useful when you want values in a fixed range like 0 to 1,")
print("especially for algorithms based on distance or neural networks.")
print("Standardisation is useful when features have different distributions and")
print("for models that work better with data centered around mean 0 and standard deviation 1.")