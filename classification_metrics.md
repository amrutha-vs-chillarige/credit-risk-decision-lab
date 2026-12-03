
# Classification Metrics

## Confusion Matrix

A confusion matrix describes the relationship between actual and predicted classes.

- True Positive (TP): Actual default correctly predicted as default.
- True Negative (TN): Actual non-default correctly predicted as non-default.
- False Positive (FP): Non-default incorrectly predicted as default.
- False Negative (FN): Default incorrectly predicted as non-default.

## Accuracy

Accuracy measures the proportion of all predictions that are correct.

Accuracy = (TP + TN) / (TP + TN + FP + FN)

Accuracy can be misleading when the dataset has imbalanced classes.

## Precision

Precision measures the proportion of predicted positive cases that are actually positive.

Precision = TP / (TP + FP)

In credit-risk modelling, higher precision means fewer non-defaulters are incorrectly flagged.

## Recall

Recall measures the proportion of actual positive cases correctly identified.

Recall = TP / (TP + FN)

Higher recall means fewer actual defaulters are missed.

## F1 Score

F1-score is the harmonic mean of precision and recall.

F1 = 2 * (Precision * Recall) / (Precision + Recall)

It balances precision and recall but does not account for true negatives or the financial cost of classification errors.

## Metric Selection

The appropriate metric depends on the business objective.

- Accuracy: Overall correctness.
- Precision: Reliability of positive predictions.
- Recall: Ability to identify actual defaulters.
- F1-score: Balance between precision and recall.

No single metric is sufficient to establish that a credit-risk model is suitable for real-world lending.

Source: Scikit-learn Model Evaluation Documentation.
https://scikit-learn.org/stable/modules/model_evaluation.html
