import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

# =========================
# 1. LOAD DATASET
# =========================
df = pd.read_csv("data.csv")

# Convert diagnosis (M/B → 0/1)
df["diagnosis"] = df["diagnosis"].map({"M": 0, "B": 1})

# =========================
# 2. FEATURES & TARGET
# =========================
X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

# =========================
# 3. TRAIN-TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 4. FEATURE SCALING
# =========================
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# 5. DEFINE MODELS
# =========================
models = {
    "Logistic Regression": LogisticRegression(max_iter=500),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),
    "SVM": SVC(probability=True),
    "KNN": KNeighborsClassifier()
}

# =========================
# 6. TRAIN MODELS
# =========================
trained_models = {}

print("🚀 Training models...\n")

for name, model in models.items():
    model.fit(X_train, y_train)
    trained_models[name] = model
    print(f"✅ {name} trained successfully")

# =========================
# 7. SAVE FILES
# =========================
joblib.dump(trained_models, "models.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(X.columns.tolist(), "features.pkl")

print("\n🎯 All models saved successfully!")
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

results = []

for name, model in trained_models.items():
    preds = model.predict(X_test)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds),
        "Recall": recall_score(y_test, preds),
        "F1 Score": f1_score(y_test, preds)
    })

results_df = pd.DataFrame(results)

# Save results
joblib.dump(results_df, "results.pkl")

print("\n📊 Model evaluation saved!")