
# Credit Risk Fundamentals

## What is credit risk?

Credit risk is the possibility that a borrower or counterparty will fail to meet their financial obligations. In lending, this may involve missed repayments, delayed payments or complete default.

## Probability of Default

Probability of Default (PD) represents the likelihood that a borrower will default within a specified time horizon.

A machine learning classification model can estimate PD using historical customer information and repayment behaviour.

A predicted probability is an estimate, not a guarantee that a customer will default.

## Credit Risk Modelling

Credit risk models use historical financial and customer information to identify patterns associated with default.

Common approaches include:
- Logistic Regression
- Decision Trees
- Random Forests
- Gradient Boosting

## Classification Threshold

A classification threshold converts a predicted probability into a class label.

For example, using a threshold of 0.50:
- Probability >= 0.50: predict default.
- Probability < 0.50: predict non-default.

Changing the threshold changes the number of customers flagged.

A lower threshold generally increases recall but may reduce precision.

## Important distinction

A credit-risk prediction model provides an estimate of risk. It should not independently determine whether an individual receives credit.

Source: Basel Committee on Banking Supervision, Principles for the Management of Credit Risk.
https://www.bis.org/publ/bcbs75.htm
