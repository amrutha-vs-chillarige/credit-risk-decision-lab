
# Credit Risk Decision Lab - Project Methodology

## Project Overview

Credit Risk Decision Lab is an educational machine learning application that analyses historical credit-card customer data and explores credit default prediction.

It is built using Python, Pandas, Scikit-learn, Plotly and Streamlit.

## Dataset

The project uses the UCI Default of Credit Card Clients dataset.

The dataset contains historical information about credit-card customers in Taiwan.

The target variable is Default Payment Next Month.

- 1 represents recorded default.
- 0 represents no recorded default.

## Data Preprocessing

The application:
- Removes the customer ID field.
- Handles certain undocumented education category values.
- Handles an undocumented marriage category value.
- Separates input features and the target variable.

## Train-Test Split

The application uses:
- Training proportion: 80%.
- Testing proportion: 20%.
- Random state: 42.
- Stratification based on the target variable.

## Classification Models

Three models are compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest

Logistic Regression uses StandardScaler through a Scikit-learn pipeline.

The Decision Tree uses a maximum depth of 8 and minimum leaf size of 20.

The Random Forest uses 200 estimators, maximum depth of 10 and minimum leaf size of 5.

All three models use class_weight="balanced".

## Model Evaluation

The models are evaluated using:
- Accuracy
- Precision
- Recall
- F1-score

The initial model comparison uses a classification threshold of 0.50.

## Threshold Analysis

The application explores how changing the probability threshold affects classification results.

The Random Forest model is used for the interactive threshold analysis.

## Review Capacity Analysis

The application simulates reviewing a limited proportion of customers.

Customers are prioritised using their predicted Random Forest default probabilities.

The analysis explores how many actual defaulters can be identified when only a limited number of customers can be reviewed.

## Limitations

The project uses historical data and is intended for educational decision support.

It is not a validated lending system.

Its test-set performance does not guarantee future performance or suitability for real-world credit decisions.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Streamlit

Original project:
https://github.com/amrutha-vs-chillarige/credit-risk-decision-lab

Dataset:
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
