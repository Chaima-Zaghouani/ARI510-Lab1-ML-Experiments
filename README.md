# 🎓 ARI 510 Lab 1: First ML Experiments

**Student:** Chaima Zaghouani  
**Program:** Graduate Student  
**Course:** ARI 510  
**University:** University of Michigan-Flint  
**Semester:** Fall 2026  

## 📌 Overview

This project was completed for ARI 510 Lab 1.

The goal of this lab is to compare different machine learning classifiers for predicting the presence or absence of heart disease. I completed the experiments using Python and scikit-learn in Google Colab.

## 📊 Dataset

The heart disease dataset used in this project contains 920 samples and includes both numerical and categorical features. Some features also contain missing values.

The original target variable was converted into a binary target:

- `0` = No heart disease
- `1` = Heart disease

The dataset used in the experiments is available here:

[View the dataset](Dataset/heart_disease_uci.csv)

## 🤖 Models

I compared five machine learning classifiers:

- Logistic Regression
- k-Nearest Neighbors (k-NN)
- Support Vector Machine (SVM)
- Random Forest
- Gradient Boosting

I also included two simple baselines:

- Majority Class
- Random Guessing

Multiple hyperparameter configurations were tested for each classifier. In total, **64 model configurations** were evaluated using the development set.

## ✂️ Data Split

The dataset was divided into:

- 70% training data
- 15% development data
- 15% test data

The training set was used to train the models. The development set was used to compare model configurations and select the best hyperparameters. The test set was reserved for the final evaluation of the selected model.

## 📏 Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score

F1-score was used as the main metric for selecting the best model.

## 📈 Results

Random Forest achieved the highest development-set F1-score of **0.8608**.

The selected Random Forest model achieved the following results on the test set:

- Accuracy: **0.8043**
- Precision: **0.8356**
- Recall: **0.8026**
- F1-score: **0.8188**

### 📊 Development-Set Model Comparison

The following figure compares the F1-score of the five classifiers and the two baseline models.

![Development-Set Model Comparison](Results/development_model_f1_comparison.png)

### 📈 Effect of Training-Set Size

I also tested the selected Random Forest model using **10%, 25%, 50%, 75%, and 100%** of the training data.

![Effect of Training-Set Size](Results/training_size_learning_curve.png)

The development F1-score was highest when the full training set was used. Test performance did not increase consistently with training-set size. Because each smaller training set was a subset of the full training data, these results should not be interpreted as showing that less training data is generally better.

## 📁 Repository Structure

- `Code/` - Google Colab notebook containing the experiments
- `Dataset/` - CSV dataset used in the project
- `Results/` - Figures generated from the experiments
- `Report/` - Final written report

## 💻 Code

The complete Google Colab notebook is available here:

[View the notebook](Code/ARI510_Lab1_Heart_Disease.ipynb)

## 📄 Report

The complete written report, including the methodology, results, error analysis, discussion, and Generative AI use statement, is available here:

[View the report](Report/Report.md)

## 🛠️ Tools

The main tools and libraries used in this project were:

- Python
- Google Colab
- scikit-learn
- Pandas
- NumPy
- Matplotlib
