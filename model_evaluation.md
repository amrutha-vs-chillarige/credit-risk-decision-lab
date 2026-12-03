
# Model Evaluation Methodologies

## Training and Testing

A dataset is commonly divided into training and testing subsets.

The training set is used to fit the model. The testing set evaluates how well the trained model performs on previously unseen observations.

## Train-Test Split

A train-test split separates the dataset into two subsets.

A stratified split preserves approximately the same target-class proportions in both subsets.

## Overfitting

Overfitting occurs when a model learns patterns specific to its training data, including noise, and performs poorly on unseen data.

## Underfitting

Underfitting occurs when a model is too simple to capture important patterns in the dataset.

## Cross-Validation

Cross-validation evaluates a model across multiple training and validation splits.

It provides a more robust assessment of performance than relying on one split alone.

## Model Comparison

Models should be compared using consistent datasets, preprocessing procedures and evaluation criteria.

In credit-risk applications, model comparison should consider precision, recall, F1-score, class imbalance, interpretability and operational requirements.

## Limitations

A good test-set score does not guarantee future performance.

Changes in customer behaviour, economic conditions and data distributions can reduce model effectiveness.

Source: Scikit-learn Model Evaluation Documentation.
https://scikit-learn.org/stable/modules/model_evaluation.html
