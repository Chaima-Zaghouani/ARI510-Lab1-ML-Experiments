# 📈 Results

This folder contains the figures generated from the experiments conducted for ARI 510 Lab 1.

## 📊 Development-Set Model Comparison

This figure compares the F1-score of the five machine learning classifiers and the two baseline models on the development set.

![Development-Set Model Comparison](development_model_f1_comparison.png)

Random Forest achieved the highest development-set F1-score of **0.8608**, followed closely by Gradient Boosting and k-NN.

## 📈 Effect of Training-Set Size

This figure shows the development and test F1-scores of the selected Random Forest model when different amounts of training data were used.

![Effect of Training-Set Size](training_size_learning_curve.png)

The experiment used **10%, 25%, 50%, 75%, and 100%** of the training data.

The development F1-score was highest when **100%** of the training data was used, while the test F1-score was highest at **50%**. Performance did not increase consistently as more training data was added. Because each smaller training set was a single subset of the full training data, these results should not be interpreted as showing that using less training data is generally better.
