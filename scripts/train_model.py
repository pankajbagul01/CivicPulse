# ==========================================
# FINAL TRAINING: CATEGORY + PRIORITY SVM
# ==========================================

from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

FULL_DATA_PATH = DATA_DIR / "english_complaints_clean.csv"
ORIGINAL_DATA_PATH = DATA_DIR / "english_complaints_clean_original.csv"

required = ["complaint_text", "category", "priority"]
full_df = pd.read_csv(FULL_DATA_PATH)
original_df = pd.read_csv(ORIGINAL_DATA_PATH)

# Identify the added rows by comparing all original fields.
original_keys = set(
    original_df[required].astype(str).itertuples(index=False, name=None)
)
full_keys = full_df[required].astype(str).itertuples(index=False, name=None)
added_mask = [key not in original_keys for key in full_keys]
added_df = full_df.loc[added_mask].copy()

# Fair evaluation: split only the original dataset, then add new rows
# to training. The test set remains untouched original complaints.
original_train, original_test = train_test_split(
    original_df,
    test_size=0.2,
    random_state=42,
    stratify=original_df["category"]
)
train_df = pd.concat([original_train, added_df], ignore_index=True)
test_df = original_test.copy()

X_train = train_df["complaint_text"].astype(str)
X_test = test_df["complaint_text"].astype(str)

print("Full cleaned dataset:", len(full_df))
print("Original training records:", len(original_train))
print("Newly added training records:", len(added_df))
print("Final training records:", len(train_df))
print("Held-out original testing records:", len(test_df))

def create_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2)
        )),
        ("classifier", LinearSVC(random_state=42))
    ])

def evaluate_model(name, model, X_eval, y_true):
    predictions = model.predict(X_eval)
    accuracy = accuracy_score(y_true, predictions)
    macro_f1 = f1_score(
        y_true, predictions, average="macro", zero_division=0
    )

    print(f"\n========== {name.upper()} RESULTS ==========")
    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("\nClassification Report:")
    print(classification_report(y_true, predictions, zero_division=0))

    labels = sorted(y_true.unique())
    print("Confusion Matrix (labels:", labels, ")")
    print(confusion_matrix(y_true, predictions, labels=labels))

    return predictions, accuracy, macro_f1

category_model = create_model()
priority_model = create_model()

print("\nTraining category SVM...")
category_model.fit(X_train, train_df["category"].astype(str))

print("Training priority SVM...")
priority_model.fit(X_train, train_df["priority"].astype(str))

cat_predictions, cat_accuracy, cat_f1 = evaluate_model(
    "Category", category_model, X_test,
    test_df["category"].astype(str)
)
pri_predictions, pri_accuracy, pri_f1 = evaluate_model(
    "Priority", priority_model, X_test,
    test_df["priority"].astype(str)
)

# Save predictions on the original holdout for reproducible analysis.
test_results = pd.DataFrame({
    "complaint_text": X_test.reset_index(drop=True),
    "actual_category": test_df["category"].reset_index(drop=True),
    "predicted_category": cat_predictions,
    "actual_priority": test_df["priority"].reset_index(drop=True),
    "predicted_priority": pri_predictions
})
test_results.to_csv(RESULTS_DIR / "svm_test_predictions.csv", index=False)

evaluation = pd.DataFrame([
    {
        "Task": "Category", "Model": "SVM",
        "Accuracy": cat_accuracy, "Macro F1": cat_f1,
        "Evaluation": "Held-out original complaints",
        "Training Records": len(train_df), "Testing Records": len(test_df)
    },
    {
        "Task": "Priority", "Model": "SVM",
        "Accuracy": pri_accuracy, "Macro F1": pri_f1,
        "Evaluation": "Held-out original complaints",
        "Training Records": len(train_df), "Testing Records": len(test_df)
    }
])
evaluation.to_csv(RESULTS_DIR / "final_model_evaluation.csv", index=False)

# After evaluation, refit on every cleaned record for deployment.
X_all = full_df["complaint_text"].astype(str)
y_category_all = full_df["category"].astype(str)
y_priority_all = full_df["priority"].astype(str)

final_category_model = create_model()
final_priority_model = create_model()

final_category_model.fit(X_all, y_category_all)
final_priority_model.fit(X_all, y_priority_all)

joblib.dump(
    final_category_model, MODEL_DIR / "category_svm_pipeline.pkl"
)
joblib.dump(
    final_priority_model, MODEL_DIR / "priority_svm_pipeline.pkl"
)

print("\nFinal deployment models trained on all", len(full_df), "cleaned complaints.")
print("Saved category model:", MODEL_DIR / "category_svm_pipeline.pkl")
print("Saved priority model:", MODEL_DIR / "priority_svm_pipeline.pkl")
print("Saved original-holdout predictions:", RESULTS_DIR / "svm_test_predictions.csv")
print("Saved evaluation metrics:", RESULTS_DIR / "final_model_evaluation.csv")

# Quick example prediction using the deployment models.
sample = ["A large pothole near the school is causing traffic problems."]
print("\n========== SAMPLE PREDICTION ==========")
print("Complaint:", sample[0])
print("Predicted category:", final_category_model.predict(sample)[0])
print("Predicted priority:", final_priority_model.predict(sample)[0])
