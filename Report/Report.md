# ARI 510 Lab 1: First ML Experiments

## Heart Disease Classification Using Machine Learning

**Student:** Chaima Zaghouani  
**Program:** Graduate Student  
**Course:** ARI 510  
**University:** University of Michigan-Flint  
**Semester:** Fall 2026  

---

## 1. Introduction

The goal of this lab was to compare different machine learning classifiers for predicting whether a patient has heart disease. The heart disease dataset provided for the assignment contains 920 samples and includes both numerical and categorical clinical features. The original target variable, `num`, has values from 0 to 4. For this experiment, I converted it into a binary classification problem, where 0 represents no heart disease and 1 represents the presence of heart disease.

I compared five machine learning classifiers: Logistic Regression, k-Nearest Neighbors (k-NN), Support Vector Machine (SVM), Random Forest, and Gradient Boosting. I also used two simple baseline models, a majority-class baseline and a random-guessing baseline, to have reference points for the trained models.

### 1.1 Hypothesis

Before running the model comparison, I expected the nonlinear ensemble models, especially Random Forest and Gradient Boosting, to perform well on this dataset. The dataset contains a mixture of numerical and categorical variables, missing values, and relationships between clinical features that may not be completely linear. I therefore expected the tree-based ensemble methods to capture some of these relationships well. I also expected SVM to be competitive after the numerical features were scaled.

### 1.2 Evaluation Metric

I used F1-score as the main metric for selecting the best model. F1-score considers both precision and recall, so it provides a balance between identifying heart disease cases and limiting incorrect positive predictions.

I also reported accuracy, precision, and recall so that the models could be compared from more than one perspective.

## 2. Approach

### 2.1 Data Preparation

The dataset contains 920 samples and 16 original columns. I first explored the dataset to understand the feature types, missing values, target distribution, and possible data quality issues.

The original `num` column contains values from 0 to 4. I converted this into a binary target called `target`:

- `0` = No heart disease
- `1` = Heart disease

After this conversion, there were 411 samples without heart disease and 509 samples with heart disease.

The `id` column was not used as a predictor because it only identifies individual records. The original `num` column was also excluded after the binary target was created. This left 14 predictor features.

The predictors were divided into six numerical features:

- `age`
- `trestbps`
- `chol`
- `thalch`
- `oldpeak`
- `ca`

and eight categorical features:

- `sex`
- `dataset`
- `cp`
- `fbs`
- `restecg`
- `exang`
- `slope`
- `thal`

### 2.2 Missing Values and Data Quality

The dataset contains missing values in several features. The largest amounts of missing data were found in `ca`, `thal`, and `slope`.

For numerical features, I used median imputation. For categorical features, I used the most frequent category. Categorical variables were then converted using one-hot encoding, and numerical features were standardized.

These preprocessing steps were included in a scikit-learn pipeline so that they were learned from the training data instead of the complete dataset. This helped avoid using information from the development or test sets during training.

During the initial data exploration, I also found zero values in `trestbps` and `chol`. There was one zero value for resting blood pressure and 172 zero cholesterol values. The cholesterol zeros were concentrated in the Switzerland and VA Long Beach subsets. I examined this pattern before training the models and kept the values in the main experiment rather than making an unsupported assumption about how they should be replaced.

### 2.3 Train, Development, and Test Split

I divided the dataset into three parts:

- 70% training set: 644 samples
- 15% development set: 138 samples
- 15% test set: 138 samples

I used stratified splitting so that the proportion of the two target classes remained similar across the three sets.

The training set was used to fit the models. The development set was used to compare model configurations and select the best hyperparameters. The test set was reserved for the final evaluation of the selected model.

This separation was important because using the test set during model selection could make the final performance estimate overly optimistic.

### 2.4 Baseline Models

Before comparing the machine learning classifiers, I evaluated two simple baselines.

The majority-class baseline always predicted the most common class in the training data. It achieved a development F1-score of 0.7163.

The random-guessing baseline achieved a development F1-score of 0.5535.

These baselines provided simple reference points for evaluating whether the trained classifiers were learning useful patterns from the data.

### 2.5 Classifiers and Hyperparameter Search

I compared five classifiers:

1. Logistic Regression
2. k-Nearest Neighbors (k-NN)
3. Support Vector Machine (SVM)
4. Random Forest
5. Gradient Boosting

For each classifier, I tested multiple hyperparameter settings instead of relying on only the default configuration.

The search included:

- 5 Logistic Regression configurations
- 12 k-NN configurations
- 8 SVM configurations
- 12 Random Forest configurations
- 27 Gradient Boosting configurations

In total, I evaluated 64 model configurations.

I selected the hyperparameters to test different levels of model complexity while keeping the search manageable. For Logistic Regression, I varied the regularization parameter `C` to compare different levels of regularization. For k-NN, I varied the number of neighbors and the weighting strategy to examine how neighborhood size and distance-based weighting affected the predictions. For SVM, I tested different values of `C` and linear and RBF kernels to compare linear and nonlinear decision boundaries. For Random Forest, I varied the number of trees, maximum tree depth, and minimum number of samples required to split a node. For Gradient Boosting, I varied the number of estimators, learning rate, and maximum tree depth to explore different combinations of learning rate and model complexity.

Each configuration was trained using the training set and evaluated using the development set. Accuracy, precision, recall, and F1-score were recorded. F1-score was used as the main criterion for selecting the best configuration.

After selecting the best configuration for each classifier, I compared the five best models on the development set. The model with the highest development F1-score was selected for the final test-set evaluation.

## 3. Results

### 3.1 Development-Set Model Comparison

After evaluating all 64 configurations, I selected the best configuration of each classifier based on its development-set F1-score.

The results are shown below.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Random Forest | 0.8406 | 0.8395 | 0.8831 | **0.8608** |
| Gradient Boosting | 0.8261 | 0.7912 | **0.9351** | 0.8571 |
| k-NN | 0.8333 | 0.8293 | 0.8831 | 0.8553 |
| SVM | 0.8261 | 0.8193 | 0.8831 | 0.8500 |
| Logistic Regression | 0.8043 | 0.8125 | 0.8442 | 0.8280 |
| Majority Class | 0.5580 | 0.5580 | 1.0000 | 0.7163 |
| Random Guessing | 0.4855 | 0.5366 | 0.5714 | 0.5535 |

All five trained classifiers achieved a higher development F1-score than the two baseline models.

Random Forest achieved the highest development F1-score at **0.8608**, followed closely by Gradient Boosting at **0.8571** and k-NN at **0.8553**.

The comparison is also shown in the following figure.

![Development-Set Model Comparison](../Results/development_model_f1_comparison.png)

**Figure 1.** Development-set F1-score comparison of the five selected classifiers and two baseline models.

### 3.2 Best Hyperparameters

The best hyperparameter settings found for each classifier are shown below.

| Model | Best Hyperparameters | Development F1 |
|---|---|---:|
| Random Forest | `n_estimators=100`, `max_depth=None`, `min_samples_split=5` | **0.8608** |
| Gradient Boosting | `n_estimators=100`, `learning_rate=0.01`, `max_depth=3` | 0.8571 |
| k-NN | `n_neighbors=3`, `weights=uniform` | 0.8553 |
| SVM | `C=0.1`, `kernel=linear` | 0.8500 |
| Logistic Regression | `C=10` | 0.8280 |

Based on the predefined F1-score criterion, Random Forest was selected as the final model.

### 3.3 Final Test-Set Evaluation

After model selection was completed, the selected Random Forest configuration was evaluated on the held-out test set.

The final test results were:

| Metric | Test Score |
|---|---:|
| Accuracy | 0.8043 |
| Precision | 0.8356 |
| Recall | 0.8026 |
| F1-score | **0.8188** |

The test F1-score was lower than the development F1-score of 0.8608, but the model still maintained a balance between precision and recall on the held-out data.

### 3.4 Confusion Matrix

The confusion matrix for the final Random Forest model was:

| | Predicted: No Heart Disease | Predicted: Heart Disease |
|---|---:|---:|
| **Actual: No Heart Disease** | 50 | 12 |
| **Actual: Heart Disease** | 15 | 61 |

This corresponds to:

- True Negatives (TN): 50
- False Positives (FP): 12
- False Negatives (FN): 15
- True Positives (TP): 61

The model correctly classified **111 of the 138 test samples** and misclassified **27 samples**.

### 3.5 Error Analysis

The 27 incorrect predictions consisted of 12 false positives and 15 false negatives.

Some differences were observed between the two error groups. False negative cases had a lower average age than false positive cases (48.73 vs. 57.92 years). They also had a higher average maximum heart rate (`thalch`) of 148.60 compared with 123.50 for false positives, and a higher average cholesterol value of 278.07 compared with 206.00.

The source datasets also showed different distributions of errors. Eight of the 15 false negatives came from the Hungary subset, while 6 of the 12 false positives came from VA Long Beach. Asymptomatic chest pain was common in both groups, appearing in 8 false negatives and 7 false positives.

Missing information was also common among the misclassified cases. Six false negatives and seven false positives had missing `slope` values. Seven cases in each group had missing `thal` values.

These observations describe patterns in the test errors, but they do not show that any individual feature or missing value caused the model to make an incorrect prediction.

### 3.6 Effect of Training-Set Size

I also studied how the amount of training data affected the selected Random Forest model. I used 10%, 25%, 50%, 75%, and 100% of the original training set while keeping the development and test sets fixed.

| Training Data | Training Samples | Development F1 | Test F1 |
|---|---:|---:|---:|
| 10% | 64 | 0.8364 | 0.8428 |
| 25% | 161 | 0.8258 | 0.8435 |
| 50% | 322 | 0.8516 | **0.8533** |
| 75% | 483 | 0.8481 | 0.8299 |
| 100% | 644 | **0.8608** | 0.8188 |

The relationship between training-set size and F1-score is shown below.

![Effect of Training-Set Size](../Results/training_size_learning_curve.png)

**Figure 2.** Development and test F1-scores of the selected Random Forest model at different training-set sizes.

The development F1-score reached its highest value when the full training set was used. Test F1-score did not increase consistently with the amount of training data. It reached 0.8533 at the 50% training subset and then decreased to 0.8188 when the full training set was used.

## 4. Discussion

### 4.1 Model Selection

In this experiment, I defined the best model as the configuration with the highest F1-score on the development set. I chose F1-score before the final model selection because it considers both precision and recall instead of focusing only on the total number of correct predictions.

Random Forest had the highest development F1-score of 0.8608. However, the difference between the top models was small. Gradient Boosting reached 0.8571 and k-NN reached 0.8553. This shows that several models performed similarly on this dataset, even though Random Forest was selected according to the predefined criterion.

The final Random Forest model achieved an F1-score of 0.8188 on the test set. This was lower than its development F1-score, showing that performance on the development set did not transfer exactly to the unseen test data.

### 4.2 Revisiting the Hypothesis

My initial hypothesis was that nonlinear ensemble methods, especially Random Forest and Gradient Boosting, would perform well because the dataset contains numerical and categorical features and may include nonlinear relationships between the predictors.

The results generally supported this hypothesis. Random Forest had the highest development F1-score, and Gradient Boosting was a close second. However, the results also showed that the difference between model types was not large. k-NN and SVM also performed well.

One result that I did not initially expect was that the best SVM configuration used a linear kernel. This suggests that a more complex nonlinear decision boundary was not always necessary to obtain competitive performance on this dataset after preprocessing.

Overall, the experiment showed me that choosing a more complex model does not automatically produce a large improvement. Testing several model families and comparing them using the same data split and metric was more useful than assuming one model would clearly dominate.

### 4.3 Error Analysis

The final model made 27 incorrect predictions on the test set: 12 false positives and 15 false negatives.

The error analysis showed some differences between these groups. False negatives were younger on average and had higher average maximum heart rate and cholesterol values than false positives. The errors also differed across the source datasets. Hungary contained more false negatives, while VA Long Beach contained more false positives.

Missing values were also common among the errors, especially for `slope` and `thal`. However, missing values were common in the original dataset as well, so I cannot conclude from this analysis that missing information caused the incorrect predictions.

The error analysis helped show that the model's mistakes were not explained by one simple feature. The errors appeared across different patient characteristics and source datasets. Because there were only 27 errors in the test set, I treated these observations as patterns to investigate rather than strong conclusions.

### 4.4 Value of More Training Data

The training-size experiment produced an interesting result. Increasing the number of training samples did not lead to a steady increase in F1-score.

Development F1 was highest with the complete training set, reaching 0.8608. Test F1, however, reached its highest value of 0.8533 with the 50% training subset and then decreased as more training samples were added.

I do not interpret this result as evidence that using only half of the available training data is better. Each smaller training set was one stratified subset of the full training data, so its exact composition could affect the result. With a dataset of only 920 samples, changing which observations are included in training can have a noticeable effect on the measured performance.

This experiment suggests that the final result depended on both the model configuration and the data available to the model. More data did not automatically improve every measured score in this particular experiment.

### 4.5 Challenges and Decisions

One challenge was handling the missing values. Some variables had a large amount of missing information, especially `ca`, `thal`, and `slope`. I handled numerical and categorical missing values separately and included the preprocessing inside the model pipeline.

Another issue was the presence of zero values in some numerical features. In particular, 172 records had a cholesterol value of zero. When I examined these values by source dataset, all 123 Switzerland records had zero cholesterol, and another 49 zero values came from VA Long Beach. Because this pattern appeared to be connected to the source data and I did not have enough information to determine the correct replacement, I kept these values rather than changing them based on an assumption.

Another challenge was making a fair comparison between different classifiers. The models require different hyperparameters and do not all work in the same way. I therefore created a separate search space for each classifier and evaluated 64 configurations in total. I used the same training and development sets and the same F1 selection criterion for all models.

Finally, I had to be careful not to use the test set to choose the best model. The model and its hyperparameters were selected using development performance. The held-out test set was then used for the final evaluation and the required post-selection training-size study.

### 4.6 What I Learned

This lab helped me understand the full train, tune, and test workflow more clearly. The model with the best development result did not achieve exactly the same performance on the test set, which showed why a separate test set is important.

I also learned that model comparison should include simple baselines. All five trained classifiers performed better than the majority-class and random-guessing baselines, which provided evidence that the models were learning useful patterns beyond simple prediction strategies.

The error analysis was also useful because a single F1-score does not explain what kinds of mistakes a model makes. Looking at false positives and false negatives gave a clearer view of the model's behavior.

Finally, the training-size experiment showed that the relationship between the amount of data and model performance can vary, especially with a relatively small dataset. More training data is useful in general, but the composition and quality of the available data also matter.

## 5. Generative AI Use Statement

I used ChatGPT as a support tool during this assignment.

| Phase | Used AI? | How (Mode + What I Asked) | How I Checked / Corrected / Overrode the Output |
|---|---|---|---|
| Planning & understanding | No | — | — |
| Coding and debugging | Yes | **Advice / feedback:** I used ChatGPT to help identify and correct errors in my Python code when I encountered problems. | I ran the corrected code in Google Colab and checked the outputs and results. |
| Analysis & interpretation | No | — | — |
| Report writing, formatting, editing | Yes | **Advice / feedback:** I used ChatGPT to help correct grammar and improve the clarity of some sentences. | I reviewed the changes and made sure the final text matched what I did in the experiment. |
