# ==========================================
# ProAct Framework – Predict + Act Integration (Fixed & Clean)
# ==========================================

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score
import joblib

# 1️⃣ Synthetic Data (same as before)
np.random.seed(42)
n = 2000

age = np.random.randint(22, 56, size=n)
years_at_company = np.random.poisson(lam=3, size=n)
trainings_completed = np.random.poisson(lam=2, size=n)
recent_promotion = (np.random.rand(n) < (0.08 + 0.02 * (years_at_company > 3))).astype(int)
performance_rating = np.clip(np.random.normal(loc=3.5, scale=0.7, size=n), 1, 5)
engagement_score = np.clip(np.random.normal(loc=70, scale=15, size=n), 20, 100).astype(int)
absences = np.random.poisson(lam=3, size=n)
reddit_sentiment = np.clip(
    (engagement_score - 70)/30 + (performance_rating - 3.5)/2 + np.random.normal(scale=0.2, size=n),
    -1, 1
)

# Stronger attrition pattern
logit = (
    -0.7 * trainings_completed +
    1.2 * (recent_promotion == 0).astype(float) +
    -0.08 * (engagement_score - 60) +
    0.12 * absences +
    -1.2 * reddit_sentiment +
    np.random.normal(scale=0.4, size=n)
)
prob = 1 / (1 + np.exp(-logit))
attrition = (prob > 0.5).astype(int)

df = pd.DataFrame({
    'EmpID': range(1, n+1),
    'Age': age,
    'YearsAtCompany': years_at_company,
    'TrainingsCompleted': trainings_completed,
    'RecentPromotion': recent_promotion,
    'PerformanceRating': performance_rating,
    'EngagementScore': engagement_score,
    'Absences': absences,
    'RedditSentiment': reddit_sentiment,
    'Attrition': attrition
})

# 2️⃣ Train-Test Split
X = df.drop(['Attrition', 'EmpID'], axis=1)
y = df['Attrition']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
emp_ids_test = df.loc[X_test.index, 'EmpID']

# 3️⃣ Model
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

rf_model = RandomForestClassifier(
    n_estimators=400,
    max_depth=8,
    min_samples_split=4,
    min_samples_leaf=2,
    class_weight='balanced_subsample',
    random_state=42
)
rf_model.fit(X_train_scaled, y_train)

y_prob = rf_model.predict_proba(X_test_scaled)[:, 1]
y_pred = (y_prob > 0.5).astype(int)

# 4️⃣ Performance
print("\n✅ Model Performance Report")
print(classification_report(y_test, y_pred, digits=3))
print(f"ROC AUC: {roc_auc_score(y_test, y_prob):.3f}")
print(f"Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")

# 5️⃣ Risk & Action Mapping
risk_df = X_test.copy()
risk_df['EmpID'] = emp_ids_test
risk_df['Predicted_Prob'] = y_prob
risk_df['RiskLevel'] = pd.cut(
    y_prob, bins=[-0.01, 0.35, 0.65, 1.0],
    labels=['Low', 'Medium', 'High']
)
risk_df['ActualAttrition'] = y_test.values

# 🎯 Action Mapping
def assign_action(row):
    if row['RiskLevel'] == 'High':
        if row['EngagementScore'] < 60:
            return "Personalized Growth Roadmap – Career Path & Learning Plan"
        elif row['TrainingsCompleted'] < 2:
            return "Upskill Boost Program – Targeted Training Sessions"
        elif row['RecentPromotion'] == 0 and row['YearsAtCompany'] > 3:
            return "Mentorship + Promotion Readiness Coaching"
        elif row['Absences'] > 5:
            return "Work-Life Balance & Wellness Plan"
        else:
            return "Recognition & Reward Program – Visibility Boost"
    elif row['RiskLevel'] == 'Medium':
        return "Monthly Feedback Check-In + Team Engagement Activities"
    else:
        return "Maintain Engagement – Continue Recognition & Learning"

risk_df['RecommendedAction'] = risk_df.apply(assign_action, axis=1)

# 6️⃣ Output
sample = risk_df[['EmpID','EngagementScore','TrainingsCompleted','YearsAtCompany',
                  'Predicted_Prob','RiskLevel','RecommendedAction']]

print("\n🔍 Sample High-Risk Employee Recommendations:")
print(sample[sample['RiskLevel']=="High"].head(10))

# 7️⃣ Save
risk_df.to_csv("proact_predictive_action_output_fixed.csv", index=False)
joblib.dump(rf_model, "proact_rf_model_fixed.pkl")

print("\n💾 Files Saved: proact_predictive_action_output_fixed.csv, proact_rf_model_fixed.pkl")
print("\n✅ PRO + ACT Integrated Model Completed Successfully!")
