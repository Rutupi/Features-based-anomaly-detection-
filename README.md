# Features-based-anomaly-detection-
Build features, identified anomalies and tested them on the test data to get results.

# Sensor-Based Anomaly Detection using Machine Learning

## Project Overview

This project focuses on detecting anomalies from sensor readings using machine learning techniques on highly imbalanced tabular data.

The objective is to build a robust anomaly detection pipeline capable of identifying rare anomalous events from large-scale sensor observations.

The project includes:

* Exploratory Data Analysis (EDA)
* Outlier and imbalance analysis
* Feature engineering
* Classical and ensemble machine learning models
* Model evaluation using imbalance-aware metrics
* Final prediction generation on unseen test data

---

# Problem Statement

The task is to predict whether a given sensor reading corresponds to a normal event or an anomaly.

The dataset contains multiple sensor-based numerical features collected over time. The target variable is binary:

* `0` → Normal Reading
* `1` → Anomalous Reading

The dataset is highly imbalanced, with anomalies occurring very rarely.

The challenge therefore focuses not only on accuracy but also on achieving a strong balance between:

* Precision
* Recall
* F1-score

for the minority anomaly class.

---

# Dataset Overview

The dataset contains the following columns:

| Column | Description                 |
| ------ | --------------------------- |
| Date   | Timestamp of sensor reading |
| X1     | Sensor Feature 1            |
| X2     | Sensor Feature 2            |
| X3     | Sensor Feature 3            |
| X4     | Sensor Feature 4            |
| X5     | Sensor Feature 5            |
| target | Binary anomaly label        |

## Key Observations

* The dataset contains more than 1.6 million training samples.
* The anomaly class represents less than 1% of the total dataset.
* Features X3 and X4 contain extremely large values and severe skewness.
* Several features exhibit nonlinear relationships with the target.

---

# Exploratory Data Analysis (EDA)

## 1. Class Imbalance Analysis

The target distribution showed a severe imbalance:

| Target | Percentage |
| ------ | ---------- |
| 0      | ~99.14%    |
| 1      | ~0.86%     |

This made accuracy an unreliable evaluation metric.

Therefore, the primary optimization metric selected was:

* F1-score

along with:

* Precision
* Recall

---

## 2. Feature Distribution Analysis

### X1

* Moderately right-skewed
* Anomalies tend to have slightly higher values

### X2

* Approximately bell-shaped
* Small but visible shift between normal and anomaly distributions

### X3 and X4

* Extremely skewed distributions
* Contain very large outlier-like values
* Strong relationship with anomalies

### X5

* Clustered around specific values
* Certain value regions showed higher anomaly probabilities

---

## 3. Outlier Analysis

Instead of directly removing outliers, deeper analysis revealed:

* Extreme values in X3 and X4 strongly correlated with anomalies
* Rows where both X3 and X4 were extreme had very high anomaly probability

Therefore, these values were treated as informative signals rather than noise.

This became one of the most important insights of the project.

---

## 4. Correlation Analysis

Feature interactions showed that:

* X3 and X4 jointly influenced anomaly behavior
* Extreme-value interactions carried stronger predictive power than isolated feature values

This motivated the creation of interaction-based engineered features.

---

# Data Preprocessing

## 1. Missing Value Handling

The dataset did not contain missing values.

---

## 2. Datetime Processing

The `Date` column was converted into datetime format.

The following temporal features were extracted:

* Year
* Month
* Day
* Day of Week

The original Date column was removed before model training.

---

## 3. Log Transformations

Because X3 and X4 exhibited extreme skewness, log transformations were applied:

* X3_log
* X4_log

These transformations:

* reduced skewness,
* stabilized variance,
* improved model learning.

---

# Feature Engineering

Feature engineering played a major role in improving anomaly detection performance.

## 1. Extreme Value Indicators

Binary indicators were created:

* X3_extreme
* X4_extreme

These features identify whether X3 or X4 exceeded a predefined threshold.

---

## 2. Combined Extreme Feature

A combined interaction feature:

* both_extreme

was created to identify rows where both X3 and X4 were simultaneously extreme.

This feature became one of the strongest predictors of anomalies.

---

## 3. Nonzero Indicators

Additional features:

* X3_nonzero
* X4_nonzero

were created to capture minimum-value behavior.

---

## 4. X5 Cluster Features

Based on distribution analysis, the following engineered features were created:

* X5_near_0
* X5_mid_cluster
* X5_near_3

These captured regions of X5 associated with higher anomaly probability.

---

## 5. Zero Count Feature

A count-based feature:

* zero_count

was created to count how many minimum-like values appeared in a row.

---

# Machine Learning Models Used

The following models were implemented and compared.

## Classical Models

### 1. Logistic Regression

Used as a baseline linear classifier.

Advantages:

* Fast
* Interpretable
* Good baseline for imbalance-aware learning

Limitations:

* Unable to capture strong nonlinear feature interactions

---

### 2. K-Nearest Neighbors (KNN)

Used to evaluate distance-based anomaly separation.

Limitations:

* Computationally expensive on large datasets
* Sensitive to scaling and imbalance
* Performed poorly compared to ensemble methods

---

### 3. Support Vector Machine (SVM)

Tested for nonlinear decision boundaries.

Limitations:

* Extremely expensive on large datasets
* Poor scalability for millions of rows

---

### 4. Decision Tree

Advantages:

* Handles nonlinear relationships
* Interpretable
* Captures threshold-based anomaly behavior

Limitations:

* High variance
* Overfitting tendency

---

# Ensemble Models

## 1. Random Forest

Random Forest significantly improved performance by:

* reducing overfitting,
* averaging multiple trees,
* capturing nonlinear interactions.

It achieved one of the best balances between:

* precision,
* recall,
* F1-score.

---

## 2. XGBoost

XGBoost was used because:

* it performs exceptionally well on tabular datasets,
* handles nonlinear interactions effectively,
* and works well with imbalance-aware learning.

Key tuning parameter:

* `scale_pos_weight`

was used to handle severe class imbalance.

Threshold tuning was additionally performed to improve F1-score.

---

# Model Evaluation

The primary evaluation metric selected was:

## F1-score

because:

* the dataset is highly imbalanced,
* anomaly detection requires balancing precision and recall.

Additional metrics used:

* Accuracy
* Precision
* Recall
* Confusion Matrix

---

# Key Findings

## Most Important Features

Feature importance analysis showed that the strongest predictors were:

* both_extreme
* X3_extreme
* X4_extreme
* X3_log
* X4_log

This confirmed that extreme sensor behavior was highly correlated with anomalies.

---

# Final Model Selection

Among all evaluated models:

* Random Forest achieved the best overall F1-score balance.
* XGBoost showed strong potential after threshold tuning.

The final prediction pipeline used ensemble-based learning due to its superior ability to:

* model nonlinear relationships,
* handle imbalance,
* and capture interaction-based anomaly behavior.

---

# Final Testing Pipeline

The final inference pipeline included:

1. Loading unseen test dataset
2. Applying identical preprocessing
3. Applying identical feature engineering
4. Aligning train and test features
5. Generating predictions
6. Exporting submission CSV

---

# Project Structure

```
project/
│
├── train.parquet
├── test.parquet
├── anomaly_detection.ipynb
├── submission.csv
├── README.md
```

---

# How to Run

## 1. Install Dependencies

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn pyarrow
```

---

## 2. Run Notebook

Open and execute:

```bash
anomaly_detection.ipynb
```

---

## 3. Generate Submission

The notebook generates:

```bash
submission.csv
```

containing:

* ID
* predicted target label

---

# Conclusion

This project demonstrates a complete end-to-end anomaly detection workflow using machine learning on highly imbalanced tabular sensor data.

The project combined:

* statistical analysis,
* outlier reasoning,
* imbalance-aware modeling,
* and advanced feature engineering.

The most significant improvement came from identifying that extreme-value interactions between X3 and X4 strongly indicated anomalous behavior.

Ensemble-based tree models successfully leveraged these engineered features to achieve strong anomaly detection performance.
