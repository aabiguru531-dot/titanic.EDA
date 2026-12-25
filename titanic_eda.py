import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load Titanic Dataset
df = sns.load_dataset("titanic")

# Display first 5 rows
print(df.head())
# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Dataset information
print("\nDataset Information:")
df.info()

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())
# Check missing values

print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate rows

print("\nDuplicate Rows:")
print(df.duplicated().sum())
# STEP 8: DATA CLEANING

# Fill missing age using median of passenger class and sex
df["age"] = df.groupby(
    ["pclass", "sex"]
)["age"].transform(
    lambda x: x.fillna(x.median())
)

# Fill missing embarked with most common value
df["embarked"] = df["embarked"].fillna(
    df["embarked"].mode()[0]
)

# Drop deck column because most values are missing
df = df.drop(columns=["deck"])

# Check missing values after cleaning
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nData Cleaning Completed Successfully!")
# STEP 9: SURVIVAL RATE ANALYSIS

print("\nSurvival Rate by Gender:")

gender_survival = df.groupby("sex")["survived"].mean()

print((gender_survival * 100).round(2))
# Survival rate by passenger class

print("\nSurvival Rate by Passenger Class:")

class_survival = df.groupby("pclass")["survived"].mean()

print((class_survival * 100).round(2))
# Survival rate by Age Group

df["age_band"] = pd.cut(
    df["age"],
    [0, 12, 18, 40, 60, 100],
    labels=["Child", "Teen", "Adult", "Middle-aged", "Senior"]
)

print("\nSurvival Rate by Age Group:")

age_survival = df.groupby(
    "age_band", observed=True
)["survived"].mean()

print((age_survival * 100).round(2))
# STEP 10: DATA VISUALIZATION

plt.figure(figsize=(8, 5))

sns.barplot(
    x="sex",
    y="survived",
    data=df
)

plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate")

plt.show()
plt.figure(figsize=(8, 5))

sns.barplot(
    x="pclass",
    y="survived",
    data=df
)

plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")

plt.show()
plt.figure(figsize=(8, 5))

sns.barplot(
    x="age_band",
    y="survived",
    data=df
)

plt.title("Survival Rate by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Survival Rate")

plt.show()
# STEP 11: FINAL PROJECT SUMMARY

print("\n========== TITANIC EDA PROJECT SUMMARY ==========")

print("Total Passengers:", len(df))

print("\nSurvival Rate by Gender:")
print((df.groupby("sex")["survived"].mean() * 100).round(2))

print("\nSurvival Rate by Passenger Class:")
print((df.groupby("pclass")["survived"].mean() * 100).round(2))

print("\nSurvival Rate by Age Group:")
print((df.groupby("age_band", observed=True)["survived"].mean() * 100).round(2))

print("\nRemaining Missing Values:")
print(df.isnull().sum())

print("\nProject Completed Successfully!")