
import joblib
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 1. LOAD MODEL AND DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(
    BASE_DIR / "models" / "category_svm_pipeline.pkl"
)

df = pd.read_csv(
    BASE_DIR / "data" / "english_complaints_clean.csv"
)

complaint = "A large pothole near the school is causing accidents."

print("=" * 65)
print("CIVIC COMPLAINT MODEL DEBUGGING")
print("=" * 65)


# ==========================================
# 2. PREDICT CATEGORY AND SHOW SCORES
# ==========================================

prediction = model.predict([complaint])[0]

print("\nComplaint:")
print(complaint)

print("\nPredicted category:", prediction)

scores = model.decision_function([complaint])[0]

print("\nDecision scores (higher = stronger class score):")

for category, score in sorted(
    zip(model.classes_, scores),
    key=lambda item: item[1],
    reverse=True
):
    print(f"{category:<15}: {score:.4f}")


# ==========================================
# 3. IDENTIFY TF-IDF VECTORIZER
# ==========================================

steps = model.named_steps

print("\nPipeline steps:", list(steps.keys()))

vectorizer = next(
    step for step in steps.values()
    if hasattr(step, "vocabulary_")
    and hasattr(step, "get_feature_names_out")
)

print("Vectorizer:", type(vectorizer).__name__)


# ==========================================
# 4. FIND SIMILAR TRAINING COMPLAINTS
# ==========================================

X_train = vectorizer.transform(
    df["complaint_text"].fillna("").astype(str)
)

X_input = vectorizer.transform([complaint])

similarities = cosine_similarity(
    X_input,
    X_train
).flatten()

top_indices = similarities.argsort()[-10:][::-1]

print("\n" + "=" * 65)
print("10 MOST SIMILAR TRAINING COMPLAINTS")
print("=" * 65)

for rank, i in enumerate(top_indices, start=1):
    print(f"\nRank: {rank}")
    print(f"Similarity: {similarities[i]:.4f}")
    print(f"Category: {df.iloc[i]['category']}")
    print(f"Text: {df.iloc[i]['complaint_text']}")


# ==========================================
# 5. IDENTIFY THE LINEAR SVM CLASSIFIER
# ==========================================

classifier = next(
    step for step in steps.values()
    if hasattr(step, "coef_")
    and hasattr(step, "classes_")
)

print("\n" + "=" * 65)
print("FEATURE CONTRIBUTION ANALYSIS")
print("=" * 65)

print("Classifier:", type(classifier).__name__)

# This explanation expects a linear classifier
# with one coefficient row per class.
if classifier.coef_.shape[0] != len(classifier.classes_):
    raise ValueError(
        "This script expects a one-vs-rest linear classifier "
        "with one coefficient row per class."
    )


# ==========================================
# 6. COMPARE SANITATION VS ROAD
# ==========================================

sanitation_idx = list(classifier.classes_).index("Sanitation")
road_idx = list(classifier.classes_).index("Road")

sanitation_weights = classifier.coef_[sanitation_idx]
road_weights = classifier.coef_[road_idx]

X = vectorizer.transform([complaint])
feature_names = vectorizer.get_feature_names_out()

active_features = X.nonzero()[1]

contributions = []

for idx in active_features:
    tfidf_value = float(X[0, idx])

    sanitation_effect = (
        tfidf_value * sanitation_weights[idx]
    )

    road_effect = (
        tfidf_value * road_weights[idx]
    )

    difference = sanitation_effect - road_effect

    contributions.append((
        feature_names[idx],
        tfidf_value,
        sanitation_effect,
        road_effect,
        difference
    ))

# Sort by the size of the difference
contributions.sort(
    key=lambda item: abs(item[4]),
    reverse=True
)

print("\nPositive difference = favors Sanitation")
print("Negative difference = favors Road")

print(
    f"\n{'Feature':<22}"
    f"{'TF-IDF':>9}"
    f"{'Sanitation':>13}"
    f"{'Road':>11}"
    f"{'Difference':>13}"
)

print("-" * 68)

for feature, tfidf, san, road, diff in contributions:
    print(
        f"{feature:<22}"
        f"{tfidf:>9.3f}"
        f"{san:>13.3f}"
        f"{road:>11.3f}"
        f"{diff:>13.3f}"
    )


# ==========================================
# 7. SHOW THE FINAL COMPARISON
# ==========================================

print("\n" + "=" * 65)
print("SUMMARY")
print("=" * 65)

print("Actual expected category: Road")
print("Model predicted category:", prediction)

if prediction == "Road":
    print("Result: Correct for this example.")
else:
    print("Result: Incorrect for this example.")
    print(
        "Use the scores and feature contributions above "
        "to investigate the prediction."
    )

print("\nDebugging completed.")