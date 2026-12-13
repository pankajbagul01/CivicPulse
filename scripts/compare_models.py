# ==========================================
# FAIR MODEL COMPARISON: TF-IDF + CLASSIFIERS
# ==========================================

from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

FULL_DATA_PATH = DATA_DIR / "english_complaints_clean.csv"
ORIGINAL_DATA_PATH = DATA_DIR / "english_complaints_clean_original.csv"

required = ["complaint_text", "category", "priority"]
full_df = pd.read_csv(FULL_DATA_PATH)
original_df = pd.read_csv(ORIGINAL_DATA_PATH)

# Find the newly added records. They can be used for training,
# but never enter the original holdout test set.
original_keys = set(
    original_df[required].astype(str).itertuples(index=False, name=None)
)
full_keys = full_df[required].astype(str).itertuples(index=False, name=None)
added_mask = [key not in original_keys for key in full_keys]
added_df = full_df.loc[added_mask].copy()

# Create one fixed holdout from the original dataset.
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

print("Training records:", len(train_df))
print("Held-out original test records:", len(test_df))
print("Newly added records used only for training:", len(added_df))

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "SVM": LinearSVC(max_iter=5000, random_state=42)
}

def create_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2)
        )),
        ("classifier", classifier)
    ])

results = []

for model_name, classifier in models.items():
    for task_name, target in [
        ("Category", "category"),
        ("Priority", "priority")
    ]:
        y_train = train_df[target].astype(str)
        y_test = test_df[target].astype(str)

        pipeline = create_pipeline(classifier)
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        macro_f1 = f1_score(
            y_test, predictions, average="macro", zero_division=0
        )

        print("\n" + "=" * 65)
        print("TASK:", task_name)
        print("MODEL:", model_name)
        print("EVALUATION: Held-out original complaints")
        print("=" * 65)
        print("Accuracy:", round(accuracy, 4))
        print("Macro F1:", round(macro_f1, 4))
        print("\nClassification Report:")
        print(classification_report(y_test, predictions, zero_division=0))

        labels = sorted(y_test.unique())
        cm = confusion_matrix(y_test, predictions, labels=labels)
        print("Confusion Matrix:")
        print(pd.DataFrame(cm, index=labels, columns=labels))

        results.append({
            "Task": task_name,
            "Model": model_name,
            "Accuracy": accuracy,
            "Macro F1": macro_f1,
            "Evaluation": "Held-out original complaints",
            "Training Records": len(train_df),
            "Testing Records": len(test_df)
        })

results_df = pd.DataFrame(results).sort_values(
    by=["Task", "Macro F1"],
    ascending=[True, False]
)

output_path = RESULTS_DIR / "model_comparison_results.csv"
results_df.to_csv(output_path, index=False)

print("\n========== FINAL MODEL COMPARISON ==========")
print(results_df.to_string(
    index=False,
    formatters={
        "Accuracy": "{:.4f}".format,
        "Macro F1": "{:.4f}".format
    }
))
print("\nSaved:", output_path)
