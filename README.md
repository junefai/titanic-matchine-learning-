# Titanic Survival Prediction Using Machine Learning

## Project Overview

This project compares different machine learning classification models for predicting passenger survival on the Titanic dataset. The objective was to determine which model achieved the highest prediction accuracy and to analyze the importance of different features in predicting survival.

## Dataset

The project uses the Titanic dataset, which contains information about passengers, including:

* Passenger Class (Pclass)
* Sex
* Age
* Number of Siblings/Spouses (SibSp)
* Number of Parents/Children (Parch)
* Fare
* Embarked
* Survival Status (Target Variable)

Target Variable:

* **Survived**

  * 0 = Did not survive
  * 1 = Survived

## Data Preprocessing

The following preprocessing steps were performed:

* Removed unnecessary columns:

  * PassengerId
  * Name
  * Ticket
  * Cabin
* Filled missing values:

  * Age
  * Fare
  * Embarked
* Converted numerical columns to integer type.
* Encoded categorical variables (Sex and Embarked) using LabelEncoder.
* Split the dataset into training and testing sets.
* Standardized the Fare feature using StandardScaler.

## Machine Learning Models

Three classification models were trained and evaluated.

### 1. Logistic Regression

**Accuracy:** **79.8%**

Logistic Regression achieved the highest accuracy among the tested models. The coefficients showed that the **Sex** feature had the greatest influence on predicting passenger survival. Removing the Sex feature reduced the model accuracy significantly, demonstrating that it is one of the most important predictors in the dataset.

### 2. Random Forest

**Accuracy:** **76.0%**

Random Forest combined multiple decision trees to make predictions. Feature importance analysis indicated that **Age** was the most important feature, followed by **Sex**. Although the model performed well, its accuracy was lower than Logistic Regression.

### 3. XGBoost

**Accuracy:** **78.6%**

XGBoost produced strong predictive performance and achieved an accuracy close to Logistic Regression. Feature importance analysis was used to identify the variables that contributed most to the predictions. Despite its strong performance, it did not outperform Logistic Regression on this dataset.

## Model Comparison

| Model               |  Accuracy |
| ------------------- | --------: |
| Logistic Regression | **79.8%** |
| XGBoost             | **78.6%** |
| Random Forest       | **76.0%** |

## Conclusion

Among the evaluated models, **Logistic Regression** achieved the highest accuracy of **79.8%**, making it the best-performing model for this Titanic survival prediction task.

The experiments also showed that passenger characteristics such as **Sex** and **Age** played important roles in predicting survival. Logistic Regression identified **Sex** as the strongest predictor, while Random Forest assigned the highest importance to **Age**, followed by **Sex**. This demonstrates that different machine learning algorithms can rank feature importance differently while attempting to solve the same prediction problem.

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn
* XGBoost

## Libraries

* pandas
* numpy
* matplotlib
* scikit-learn
* xgboost

## Future Improvements

* Tune model hyperparameters using GridSearchCV or RandomizedSearchCV.
* Evaluate models using precision, recall, F1-score, and ROC-AUC in addition to accuracy.
* Perform cross-validation for more robust performance estimates.
* Explore additional feature engineering techniques.
* Compare results with other classification algorithms such as Support Vector Machine (SVM) and K-Nearest Neighbors (KNN).
