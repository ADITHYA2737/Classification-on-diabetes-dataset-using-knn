# 🩺 Diabetes Prediction using K-Nearest Neighbors (KNN)

## 📌 Project Overview

This project implements a **machine learning model** using the **K-Nearest Neighbors (KNN)** algorithm to predict whether a patient has diabetes based on medical attributes.

The dataset used is the **Pima Indians Diabetes Dataset**, which contains health-related features of patients.

---

## 🎯 Objective

* To classify patients as **diabetic (1)** or **non-diabetic (0)**
* To understand preprocessing, feature scaling, and hyperparameter tuning
* To determine the optimal value of **K** using multiple methods

---

## 📊 Dataset Description

The dataset contains **768 samples** and the following features:

| Feature                  | Description                            |
| ------------------------ | -------------------------------------- |
| Pregnancies              | Number of times pregnant               |
| Glucose                  | Plasma glucose concentration           |
| BloodPressure            | Diastolic blood pressure               |
| SkinThickness            | Skin fold thickness                    |
| Insulin                  | Serum insulin level                    |
| BMI                      | Body Mass Index                        |
| DiabetesPedigreeFunction | Genetic diabetes score                 |
| Age                      | Age of the patient                     |
| Outcome                  | Target (0 = No diabetes, 1 = Diabetes) |

---

## ⚙️ Project Workflow

### 1️⃣ Import Libraries

```python
import pandas as pd
import numpy as np
```

---

### 2️⃣ Load Dataset

```python
data = pd.read_csv("diabetes.csv")
```

---

### 3️⃣ Data Preprocessing

#### ✔ Replace invalid values (0 → NaN)

```python
cols = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
data[cols] = data[cols].replace(0, np.nan)
```

#### ✔ Fill missing values using median

```python
for col in cols:
    data[col].fillna(data[col].median(), inplace=True)
```

---

### 4️⃣ Outlier Removal (IQR Method)

```python
Q1 = data.quantile(0.25)
Q3 = data.quantile(0.75)
IQR = Q3 - Q1

data = data[~((data < (Q1 - 1.5 * IQR)) | (data > (Q3 + 1.5 * IQR))).any(axis=1)]
```

---

### 5️⃣ Feature and Target Split

```python
X = data.drop('Outcome', axis=1)
y = data['Outcome']
```

---

### 6️⃣ Train-Test Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

---

### 7️⃣ Feature Scaling

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

---

### 8️⃣ Train KNN Model

```python
from sklearn.neighbors import KNeighborsClassifier

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
```

---

### 9️⃣ Prediction

```python
y_pred = model.predict(X_test)
```

---

### 🔟 Model Evaluation

```python
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("Accuracy:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
```

---

## 🔍 Hyperparameter Tuning

### ✔ Method 1: Square Root Rule

```python
import math

k = int(math.sqrt(len(X_train)))
if k % 2 == 0:
    k -= 1
```

---

### ✔ Method 2: Cross Validation

```python
from sklearn.model_selection import cross_val_score

k_values = range(1, 21)
scores = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    score = cross_val_score(model, X_train, y_train, cv=5)
    scores.append(score.mean())
```

---

### ✔ Best K Selection

```python
best_k = k_values[scores.index(max(scores))]
```

---

## 📈 Visualization (K vs Accuracy)

```python
import matplotlib.pyplot as plt

plt.plot(k_values, scores)
plt.xlabel("K value")
plt.ylabel("Accuracy")
plt.title("K vs Accuracy")
plt.show()
```

---

## 📌 Results

* Typical accuracy achieved: **~75% – 78%**
* Best K value found: **17 (example)**
* Both **Square Root Rule** and **Cross Validation** produced similar accuracy due to stable dataset patterns

---

## ⚡ Key Concepts Used

* K-Nearest Neighbors (KNN)
* Feature Scaling
* Missing Value Handling
* Outlier Detection (IQR)
* Hyperparameter Tuning
* Cross Validation

---

## ❗ Limitations

* Sensitive to feature scaling
* Computationally expensive for large datasets
* Choosing optimal K is challenging

---

## 🚀 Future Improvements

* Try different distance metrics (Manhattan, Minkowski)
* Use GridSearchCV for better tuning
* Compare with other models (Logistic Regression, Random Forest)

---

## 🧠 Conclusion

This project demonstrates how KNN can be used for classification problems. Proper preprocessing and hyperparameter tuning significantly impact model performance.

---

## 🙌 Author

Adithya C
Machine Learning Project – KNN Classification
