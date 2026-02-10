

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# ==========================================
# 1. LOAD DATA
# ==========================================
df = pd.read_csv(
    r"C:\Users\Acer\Desktop\Raji\Job_Acceptance_ prediction_system\HR_Job_Placement_Dataset.csv"
)

print("✅ Dataset Loaded Successfully!")
print("Shape:", df.shape)
print(df.head())
print(df.info())




# ============================================================
# 2) BASIC CHECKS
# ============================================================

print("\n Duplicate Rows:", df.duplicated().sum())


df.columns = df.columns.str.strip().str.replace(" ", "_").str.lower()

print("Dataset Shape:", df.shape)



# ==========================================
# MISSING VALUE HANDLING
# ==========================================

print("\nMissing values BEFORE handling:")
print(df.isnull().sum())

# Identify numeric and categorical columns
num_cols = df.select_dtypes(include=["int64", "float64"]).columns
cat_cols = df.select_dtypes(include=["object"]).columns

# Fill numeric columns with median
for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)

# Fill categorical columns with mode
for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

# Remove duplicate rows
df.drop_duplicates(inplace=True)

print("\nMissing values AFTER handling:")
print(df.isnull().sum())

print("Dataset Shape:", df.shape)
print("\nColumns:\n", df.columns)




# ==========================================
#  DATA CLEANING
# ==========================================
num_cols = df.select_dtypes(include=["int64", "float64"]).columns
cat_cols = df.select_dtypes(include=["object"]).columns

for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)

for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)
    df[col] = df[col].str.strip().str.lower()

df.drop_duplicates(inplace=True)

print("\nData Cleaning Completed!")

# ==========================================
#  FEATURE ENGINEERING
# ==========================================

# ---- Interview Score ----
df["interview_score"] = (
    df["technical_score"] +
    df["aptitude_score"] +
    df["communication_score"]
) / 3

# ---- Skills Match Percent (AUTO-DETECTION) ----
skill_keywords = ["skill", "python", "sql", "java", "ml", "cloud", "ai"]

skill_cols = [
    col for col in df.columns
    if any(keyword in col for keyword in skill_keywords)
]

print("Detected skill columns:", skill_cols)

if len(skill_cols) == 0:
    df["skills_match_percent"] = df["technical_score"]
else:
    df["skills_match_percent"] = df[skill_cols].mean(axis=1)

# ---- Experience Column Detection ----
experience_keywords = ["experience", "exp", "work", "years"]

experience_cols = [
    col for col in df.columns
    if any(keyword in col for keyword in experience_keywords)
]

print("Detected experience columns:", experience_cols)

experience_col = experience_cols[0]

def experience_category(exp):
    if exp < 1:
        return "fresher"
    elif exp <= 5:
        return "junior"
    else:
        return "senior"

df["experience_category"] = df[experience_col].apply(experience_category)

# ---- Academic Band ----
df["academic_band"] = pd.cut(
    df["degree_percentage"],
    bins=[0, 60, 75, 100],
    labels=["low", "medium", "high"]
)

# ---- Skills Level ----
df["skills_level"] = pd.cut(
    df["skills_match_percent"],
    bins=[0, 50, 75, 100],
    labels=["low", "medium", "high"]
)

# ---- Interview Level ----
df["interview_level"] = pd.cut(
    df["interview_score"],
    bins=[0, 50, 75, 100],
    labels=["poor", "average", "excellent"]
)

print("\nFeature Engineering Completed!")

# ==========================================
# FINAL ENCODING (ONE-HOT)
# ==========================================

# Separate target
y = df["status"]

# Drop target from features
X = df.drop("status", axis=1)

# One-hot encode categorical columns
X = pd.get_dummies(X, drop_first=True)

print("Final feature shape after encoding:", X.shape)


# ==========================================
#  FINAL ENCODING + SCALING
# ==========================================

# Separate target
y = df["status"]
X = df.drop("status", axis=1)

# One-hot encode categorical features
X = pd.get_dummies(X, drop_first=True)

print("Feature shape after encoding:", X.shape)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(type(X_scaled), X_scaled.shape)


# ==========================================
#  TRAIN–TEST SPLIT
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)



# ==========================================
#  EDA
# ==========================================
plt.figure(figsize=(6,4))
sns.countplot(x="status", data=df)
plt.title("Job Acceptance Distribution")
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x="status", y="interview_score", data=df)
plt.title("Interview Score vs Job Acceptance")
plt.show()

plt.figure(figsize=(6,4))
sns.scatterplot(
    x="skills_match_percent",
    y="interview_score",
    hue="status",
    data=df,
    alpha=0.6
)
plt.title("Skills Match vs Interview Score")
plt.show()

num_cols = df.select_dtypes(include=["int64", "float64"]).columns
plt.figure(figsize=(12,8))
sns.heatmap(df[num_cols].corr(), cmap="coolwarm", annot=False)
plt.title("Correlation Heatmap")
plt.show()
print("Non-numeric columns before scaling:")
print(X.select_dtypes(include=["object"]).columns)


le = LabelEncoder()
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = le.fit_transform(df[col])



 

# ==========================================
# 7. MACHINE LEARNING MODELS
# ==========================================

# Logistic Regression
lr = LogisticRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

print("\nLogistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))

# Random Forest
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("\nRandom Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

# ==========================================
# 8. FEATURE IMPORTANCE
# ==========================================
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nTop 10 Important Features:")
print(feature_importance.head(10))

plt.figure(figsize=(8,5))
sns.barplot(
    x="Importance",
    y="Feature",
    data=feature_importance.head(10)
)
plt.title("Top 10 Feature Importance")
plt.show()

# ==========================================
# 9. SAVE CLEANED DATA
# ==========================================
df.to_csv("cleaned_job_acceptance_dataset.csv", index=False)
print("\nCleaned dataset saved successfully!")


total_candidates = len(df)
placement_rate = df["status"].mean() * 100
job_acceptance_rate = df[df["status"]==1].shape[0] / total_candidates * 100
avg_interview_score = df["interview_score"].mean()
avg_skills_match = df["skills_match_percent"].mean()
offer_dropout_rate = 100 - job_acceptance_rate
high_risk_candidates = df[(df["skills_match_percent"] < 50) & (df["interview_score"] < 50)].shape[0]

print("\n--- KPIs ---")
print("Total Candidates:", total_candidates)
print("Placement Rate (%):", round(placement_rate,2))
print("Job Acceptance Rate (%):", round(job_acceptance_rate,2))
print("Average Interview Score:", round(avg_interview_score,2))
print("Average Skills Match %:", round(avg_skills_match,2))
print("Offer Dropout Rate (%):", round(offer_dropout_rate,2))
print("High Risk Candidate %:", round((high_risk_candidates/total_candidates)*100,2))
