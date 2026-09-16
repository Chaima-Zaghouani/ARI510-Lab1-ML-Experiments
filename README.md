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

- 0 = No heart disease
- 1 = Heart disease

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

## ✂️ Data Split

The dataset was divided into:

- 70% training data
- 15% development data
- 15% test data

The training set was used to train the models. The development set was used to compare the different model settings. The test set was kept for the final evaluation.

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

I also tested the selected Random Forest model using different amounts of training data.

![Effect of Training-Set Size](Results/training_size_learning_curve.png)

The results show that increasing the amount of training data did not always increase the F1-score. The performance changed depending on the size and composition of the training subset.

## 📁 Repository Structure

- `Code/` - Google Colab notebook containing the experiments
- `Dataset/` - CSV dataset used in the project
- `Results/` - Figures generated from the experiments

## 💻 Code

The complete Google Colab notebook is available here:

[View the notebook](Code/ARI510_Lab1_Heart_Disease.ipynb)

## 🛠️ Tools

The main tools and libraries used in this project were:

- Python
- Google Colab
- scikit-learn
- Pandas
- NumPy
- Matplotlib
