import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.preprocessing import FunctionTransformer

DATA_PATH = "multilingual_complaints_v2.csv"
df = pd.read_csv(DATA_PATH, encoding="utf-8-sig").dropna(
    subset=["complaint_text", "language", "category"]
)
X = df["complaint_text"].astype(str)
y = df["category"].astype(str)
lang = df["language"].astype(str)

# Hold out 25%; stratify by category. Same rows used for both experiments.
train_idx, test_idx = train_test_split(
    df.index, test_size=0.25, random_state=42, stratify=y
)
X_train, X_test = X.loc[train_idx], X.loc[test_idx]
y_train, y_test = y.loc[train_idx], y.loc[test_idx]
lang_test = lang.loc[test_idx]

word_model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))
])

combined_model = Pipeline([
    ("features", FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1,
                                 sublinear_tf=True, max_features=20000)),
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(2, 5),
                                 min_df=1, sublinear_tf=True, max_features=30000))
    ])),
    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))
])

for name, model in [("Word TF-IDF", word_model),
                    ("Word + Character TF-IDF", combined_model)]:
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print("\\n" + "=" * 65)
    print(name)
    print("Accuracy:", round(accuracy_score(y_test, pred), 4))
    print("Macro F1:", round(f1_score(y_test, pred, average="macro"), 4))
    print(classification_report(y_test, pred, zero_division=0))

    results = pd.DataFrame({
        "complaint_text": X_test.values,
        "language": lang_test.values,
        "actual": y_test.values,
        "predicted": pred
    })
    errors = results[results["actual"] != results["predicted"]]
    print("Errors by language:")
    if len(errors):
        print(errors.groupby("language").size().to_string())
        print("\\nSample errors:")
        print(errors.head(12).to_string(index=False))
    else:
        print("No errors in this test split (still check on new real examples).")

# Fit final combined model on all available rows and save for the demo.
combined_model.fit(X, y)
import joblib
joblib.dump(combined_model, "complaint_category_model.joblib")
print("\\nSaved final model: complaint_category_model.joblib")
