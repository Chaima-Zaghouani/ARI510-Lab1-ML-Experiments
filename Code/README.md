# 💻 Code

This folder contains the Google Colab notebook used for the ARI 510 Lab 1 experiments.

## 📓 Notebook

The complete notebook is available here:

[ARI510_Lab1_Heart_Disease.ipynb](ARI510_Lab1_Heart_Disease.ipynb)

The notebook contains all steps of the machine learning experiment, from loading and exploring the dataset to the final model evaluation.

## 🔄 Main Steps

The notebook includes:

- Loading and exploring the heart disease dataset
- Checking missing values and data distributions
- Creating the binary target variable
- Splitting the data into training, development, and test sets
- Preprocessing numerical and categorical features
- Creating majority-class and random-guessing baselines
- Training five machine learning classifiers
- Testing different hyperparameter configurations
- Comparing models using accuracy, precision, recall, and F1-score
- Selecting the best model using development-set F1-score
- Evaluating the selected model on the test set
- Performing error analysis
- Studying the effect of different training-set sizes
- Generating the final result figures

## 🤖 Models

The following machine learning classifiers were tested:

- Logistic Regression
- k-Nearest Neighbors (k-NN)
- Support Vector Machine (SVM)
- Random Forest
- Gradient Boosting

## ⚙️ Preprocessing

The preprocessing pipeline includes:

- Median imputation for missing numerical values
- Most-frequent imputation for missing categorical values
- One-hot encoding for categorical features
- Standardization of numerical features

The preprocessing steps are fitted using the training data to reduce the risk of data leakage.

## 📏 Model Selection

F1-score was used as the main metric for model selection.

The best development-set result was obtained by Random Forest with:

- `n_estimators = 100`
- `max_depth = None`
- `min_samples_split = 5`

Development F1-score: **0.8608**

## 🧪 Final Test Results

The selected Random Forest model achieved:

- Accuracy: **0.8043**
- Precision: **0.8356**
- Recall: **0.8026**
- F1-score: **0.8188**

## ▶️ Running the Notebook

The notebook was developed and tested using Google Colab.

To run it:

1. Open the `.ipynb` file in Google Colab.
2. Make sure the heart disease CSV file is available to the notebook.
3. Run the cells in order from top to bottom.

The dataset used by the notebook is available in the [`Dataset`](../Dataset/) folder.
