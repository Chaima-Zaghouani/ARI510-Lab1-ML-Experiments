# ARI 510 Lab 1: First ML Experiments

## Overview

This project was completed for ARI 510 Lab 1 at the University of Michigan-Flint.

The goal of this lab is to compare different machine learning classifiers for predicting the presence or absence of heart disease. The experiments were completed using Python and scikit-learn in Google Colab.

## Dataset

The heart disease dataset provided for the course contains 920 samples.

The original target variable was converted into a binary target:

- 0 = No heart disease
- 1 = Heart disease

The data contains both numerical and categorical features. Some features also contain missing values.

## Models

Five machine learning classifiers were compared:

- Logistic Regression
- k-Nearest Neighbors (k-NN)
- Support Vector Machine (SVM)
- Random Forest
- Gradient Boosting

Two simple baselines were also included:

- Majority Class
- Random Guessing

## Data Split

The dataset was divided into:

- 70% training data
- 15% development data
- 15% test data

The training set was used to train the models, the development set was used to compare model settings, and the test set was kept for the final evaluation.

## Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score

F1-score was used as the main metric for selecting the best model.

## Main Results

Random Forest had the highest development-set F1-score of 0.8608.

The selected Random Forest model achieved the following results on the test set:

- Accuracy: 0.8043
- Precision: 0.8356
- Recall: 0.8026
- F1-score: 0.8188

The project also includes an error analysis and an experiment studying how the amount of training data affects model performance.

## Repository Structure

- `Code/` - Google Colab notebook containing the experiments
- `Dataset/` - Dataset used for the lab
- `Results/` - Figures generated from the experiments

## Tools

- Python
- Google Colab
- scikit-learn
- Pandas
- NumPy
- Matplotlib
