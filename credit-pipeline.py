# ==============================
# 1. Import Libraries
# ==============================
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

import matplotlib.pyplot as plt
import seaborn as sns


# ==============================
# 2. Load Dataset
# ==============================
df = pd.read_csv("/Users/ananyaaaa/Downloads/creditcard.csv")

print("Dataset Shape:", df.shape)
print(df.head())


# ==============================
# 3. Basic EDA
# ==============================
print("\nClass Distribution:")
print(df['Class'].value_counts())

# Visualize imbalance
sns.countplot(x='Class', data=df)
plt.title("Class Distribution (0 = Legit, 1 = Fraud)")
plt.show()


# ==============================
# 4. Preprocessing
# ==============================

# Separate features & target
X = df.drop('Class', axis=1)
y = df['Class']

# Scale 'Amount'
scaler = StandardScaler()
X['Amount'] = scaler.fit_transform(X[['Amount']])

# Drop 'Time' (not useful)
X = X.drop(['Time'], axis=1)


# ==============================
# 5. Train-Test Split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nBefore SMOTE:", y_train.value_counts())


# ==============================
# 6. Handle Imbalance (SMOTE)
# ==============================
smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)

print("After SMOTE:", pd.Series(y_train).value_counts())


# ==============================
# 7. Model Training (XGBoost)
# ==============================
model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    scale_pos_weight=10,
    use_label_encoder=False,
    eval_metric='logloss'
)

model.fit(X_train, y_train)


# ==============================
# 8. Predictions
# ==============================
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]


# ==============================
# 9. Evaluation
# ==============================
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

roc_score = roc_auc_score(y_test, y_prob)
print("ROC-AUC Score:", roc_score)


# ==============================
# 10. Confusion Matrix
# ==============================
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# ==============================
# 11. Feature Importance
# ==============================
importance = model.feature_importances_

plt.figure()
plt.bar(range(len(importance)), importance)
plt.title("Feature Importance")
plt.show()


# ==============================
# 12. Experiment: Parameter Change
# ==============================
# Try changing max_depth and observe effect

model2 = XGBClassifier(
    n_estimators=200,
    max_depth=8,  # increased depth
    learning_rate=0.05,
    scale_pos_weight=10,
    use_label_encoder=False,
    eval_metric='logloss'
)

model2.fit(X_train, y_train)

y_pred2 = model2.predict(X_test)
print("\nPerformance with higher max_depth:\n")
print(classification_report(y_test, y_pred2))