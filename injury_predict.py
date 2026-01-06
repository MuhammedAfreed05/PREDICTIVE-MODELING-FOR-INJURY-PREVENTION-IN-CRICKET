import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.linear_model import SGDClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC, NuSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv("injury_data.csv")

# Feature Engineering
df['BMI'] = df['Player_Weight'] / ((df['Player_Height'] * 0.01) ** 2)
df['Workload'] = df['Training_Intensity'] * (7 - df['Recovery_Time'])

# Player Age Distribution with labels
counts, bins, patches = plt.hist(df['Player_Age'], bins=10, alpha=0.5, color='blue', label='Player Age', edgecolor='black')
plt.title('Player Age Distribution')
plt.xlabel('Age')
plt.ylabel('Count')
for count, bin_edge in zip(counts, bins[:-1]):
    plt.text(bin_edge + (bins[1] - bins[0]) / 4, count + 1, str(int(count)), fontsize=9, ha='center')
plt.show()

# BMI Distribution with labels
counts, bins, patches = plt.hist(df['BMI'], bins=10, alpha=0.5, color='red', label='BMI', edgecolor='black')
plt.title('BMI Distribution')
plt.xlabel('BMI')
plt.ylabel('Count')
for count, bin_edge in zip(counts, bins[:-1]):
    plt.text(bin_edge + (bins[1] - bins[0]) / 4, count + 1, str(int(count)), fontsize=9, ha='center')
plt.show()

# Workload Distribution with labels
counts, bins, patches = plt.hist(df['Workload'], bins=10, alpha=0.5, color='green', label='Workload', edgecolor='black')
plt.title('Workload Distribution')
plt.xlabel('Workload')
plt.ylabel('Count')
for count, bin_edge in zip(counts, bins[:-1]):
    plt.text(bin_edge + (bins[1] - bins[0]) / 4, count + 1, str(int(count)), fontsize=9, ha='center')
plt.show()




df['Age_x_Intensity'] = df['Player_Age'] * df['Training_Intensity']
df['Injury_Risk_Index'] = df['Previous_Injuries'] * df['Workload']

# Binning and Encoding
df['Age_Bin'] = pd.cut(df['Player_Age'], bins=[18, 24, 25, 35, 50], labels=['<18', '18-24', '25-35', '35+']).cat.codes
df['BMI_Bin'] = pd.cut(df['BMI'], bins=[0, 18.5, 24.9, 29.9, 40], labels=['Underweight', 'Normal', 'Overweight', 'Obese']).cat.codes
df['Workload_Bin'] = pd.cut(df['Workload'], bins=[0, 1, 3, 6], labels=['Low', 'Medium', 'High']).cat.codes

# Features and Target
X = df.drop(columns=['Likelihood_of_Injury'])
y = df['Likelihood_of_Injury']

# SMOTE for imbalance
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Define models
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "NuSVC": NuSVC(probability=True, random_state=42),
    "SVC": SVC(probability=True, random_state=42),
    "Logistic Regression": SGDClassifier(loss='log_loss', random_state=42),
    "Naive Bayes": GaussianNB()
}

# Evaluate models
fig, axes = plt.subplots(1, len(models), figsize=(20, 4))

for ax, (name, model) in zip(axes, models.items()):
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    cm = confusion_matrix(y_test, preds)

    print(f"\nModel: {name}")
    print("Accuracy:", accuracy_score(y_test, preds))
    print("Precision:", precision_score(y_test, preds))
    print("Recall:", recall_score(y_test, preds))
    print("F1 Score:", f1_score(y_test, preds))

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    

plt.tight_layout()
plt.show()

# XGBoost Evaluation
xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
xgb_model.fit(X_train, y_train)
xgb_preds = xgb_model.predict(X_test)

print("\nModel: XGBoost")
print("Accuracy:", accuracy_score(y_test, xgb_preds))
print("Precision:", precision_score(y_test, xgb_preds))
print("Recall:", recall_score(y_test, xgb_preds))
print("F1 Score:", f1_score(y_test, xgb_preds))
