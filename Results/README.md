# 📈 Results

This folder contains the figures generated from the experiments conducted for ARI 510 Lab 1.

## 📊 Development-Set Model Comparison

This figure compares the F1-score of the five machine learning classifiers and the two baseline models on the development set.

![Development-Set Model Comparison](development_model_f1_comparison.png)

The Random Forest achieved the highest development-set F1-score of **0.8608**.

## 📈 Effect of Training-Set Size

This figure shows the development and test F1-scores of the selected Random Forest model when different amounts of training data were used.

![Effect of Training-Set Size](training_size_learning_curve.png)

The experiment used **10%, 25%, 50%, 75%, and 100%** of the training data. The results show that performance did not increase consistently as more training data was added.
