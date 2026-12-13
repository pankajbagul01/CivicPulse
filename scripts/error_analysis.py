
# Import pandas to create and display a table of errors.
import pandas as pd

# Load the original cleaned dataset.
df = pd.read_csv("english_complaints_clean.csv")

# Recreate the same train-test split used during training.
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

X = df["complaint_text"]
y_category = df["category"]
y_priority = df["priority"]

# Keep the same random seed and split settings so the
# test examples match those used in train_model.py.
X_train, X_test, y_category_train, y_category_test = train_test_split(
    X, y_category, test_size=0.2,
    random_state=42, stratify=y_category
)

# Split priority labels using the same row allocation.
_, _, y_priority_train, y_priority_test = train_test_split(
    X, y_priority, test_size=0.2,
    random_state=42, stratify=y_category
)

# Rebuild the priority model with the same settings.
priority_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train the model again on the training portion only.
priority_model.fit(X_train, y_priority_train)

# Predict priority for each held-out complaint.
predictions = priority_model.predict(X_test)

# Put the actual and predicted labels beside each complaint.
results = pd.DataFrame({
    "complaint_text": X_test.values,
    "actual_priority": y_priority_test.values,
    "predicted_priority": predictions
})

# Keep only rows where the prediction was incorrect.
errors = results[
    results["actual_priority"] != results["predicted_priority"]
]

# Display the number of mistakes and the first examples.
print("Total incorrect predictions:", len(errors))
print("\nMisclassified complaints:")
print(errors.to_string(index=False))

# Save the mistakes so we can inspect them later.
errors.to_csv("priority_errors.csv", index=False)
print("\nSaved mistakes to priority_errors.csv")