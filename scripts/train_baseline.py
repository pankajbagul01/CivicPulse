
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load dataset
df = pd.read_csv("english_complaints_dataset.csv")

# 2. Separate input and output
X = df["complaint_text"]
y = df["category"]

# 3. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# 4. Build ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(
        max_iter=1000
    ))
])

# 5. Train
model.fit(X_train, y_train)

# 6. Predict
y_pred = model.predict(X_test)

# 7. Evaluate
print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
labels = sorted(y.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)
print(pd.DataFrame(cm, index=labels, columns=labels))

# 8. Try a new complaint
sample = [
    "There is a deep pothole near the school entrance "
    "and vehicles are slowing down."
]

print("\nSample prediction:", model.predict(sample)[0])

# 9. Test on manually written complaints
new_complaints = [
    "Cars are swerving to avoid a large hole outside the school.",
    "The tap water has a strange smell and looks brown.",
    "Our entire block has had no power since last night.",
    "The clinic has run out of essential medicines.",
    "Garbage has been piling up beside the bus stop for a week.",
    "A broken bench in the park needs to be replaced.",
    "Water is leaking from a pipe and flooding the street.",
    "The streetlight near my house does not turn on.",
    "Patients are waiting for hours because there is only one doctor.",
    "The public toilet has not been cleaned for several days.",
    "A traffic sign is missing at a busy intersection.",
    "The community center notice board is damaged."
]

predictions = model.predict(new_complaints)

print("\nManual test predictions:")
for complaint, prediction in zip(new_complaints, predictions):
    print(f"\nComplaint: {complaint}")
    print(f"Predicted category: {prediction}")


# 10. Show important words for each category

vectorizer = model.named_steps["tfidf"]
classifier = model.named_steps["classifier"]

feature_names = vectorizer.get_feature_names_out()
classes = classifier.classes_

for i, category in enumerate(classes):
    top_indices = classifier.coef_[i].argsort()[-10:][::-1]
    top_words = feature_names[top_indices]

    print(f"\nTop words for {category}:")
    print(", ".join(top_words))