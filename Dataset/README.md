# 📊 Dataset

This folder contains the heart disease dataset used for the ARI 510 Lab 1 experiments.

## 📁 Dataset File

The dataset used in this project is:

[heart_disease_uci.csv](heart_disease_uci.csv)

## 📋 Dataset Description

The dataset contains **920 samples** and **16 original columns**.

It includes patient information and clinical measurements such as:

- Age
- Sex
- Chest pain type
- Resting blood pressure
- Cholesterol
- Fasting blood sugar
- Resting ECG results
- Maximum heart rate
- Exercise-induced angina
- ST depression (`oldpeak`)
- Slope
- Number of major vessels (`ca`)
- Thalassemia (`thal`)

The dataset also contains a `dataset` column that identifies the source of each record.

## 🎯 Target Variable

The original target column is `num`, which contains values from **0 to 4**.

For this project, I converted it into a binary classification target:

- **0 = No heart disease**
- **1 = Heart disease**

All original `num` values greater than 0 were assigned to the heart disease class.

## 🔍 Missing Values

Several features contain missing values. The features with the largest amount of missing data are:

- `ca`
- `thal`
- `slope`

Missing numerical values were handled using median imputation, while missing categorical values were handled using the most frequent category. These preprocessing steps were learned from the training data.

## ⚠️ Cholesterol Values

The exploratory analysis showed that some records contain a cholesterol (`chol`) value of 0. These values were especially common in some of the source datasets.

The zero cholesterol values were kept in the main experiment because the available data did not clearly establish that they should be treated as missing values.
