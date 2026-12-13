
# ==========================================
# CLEAN AND AUDIT ENGLISH CIVIC COMPLAINTS
# ==========================================

import pandas as pd
import re
from pathlib import Path

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

INPUT_FILE = DATA_DIR / "english_complaints_dataset.csv"
CLEAN_FILE = DATA_DIR / "english_complaints_clean.csv"
REVIEW_FILE = RESULTS_DIR / "complaints_need_review.csv"
INVALID_FILE = RESULTS_DIR / "complaints_invalid.csv"

DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

VALID_CATEGORIES = {
    "Road", "Water", "Electricity",
    "Health", "Sanitation", "Other"
}
VALID_PRIORITIES = {"Low", "Medium", "High"}

# 1. Load original dataset
df = pd.read_csv(INPUT_FILE)

print("Original dataset shape:", df.shape)

required_columns = ["complaint_text", "category", "priority"]

missing_columns = [
    col for col in required_columns if col not in df.columns
]
if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

df = df[required_columns].copy()

# 2. Normalize text and labels
df["complaint_text"] = (
    df["complaint_text"]
    .fillna("")
    .astype(str)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

df["category"] = (
    df["category"].fillna("").astype(str).str.strip().str.title()
)
df["priority"] = (
    df["priority"].fillna("").astype(str).str.strip().str.title()
)

# 3. Separate structurally invalid rows
valid_mask = (
    df["complaint_text"].ne("")
    & df["category"].isin(VALID_CATEGORIES)
    & df["priority"].isin(VALID_PRIORITIES)
)

invalid_df = df[~valid_mask].copy()
df = df[valid_mask].copy()

# 4. Remove exact duplicate records
before = len(df)

df = df.drop_duplicates(
    subset=["complaint_text", "category", "priority"]
).copy()

duplicates_removed = before - len(df)

# 5. Detect suspicious text for manual review
def find_issues(text):
    issues = []
    lower_text = text.lower()

    # Repeated consecutive words, e.g. "the the"
    if re.search(r"\b(\w+)\s+\1\b", lower_text):
        issues.append("Repeated word")

    # Very short complaints may lack useful context
    if len(text.split()) < 5:
        issues.append("Very short")

    # Flag lowercase beginnings for inspection, not automatic removal
    if text and text[0].islower():
        issues.append("Lowercase beginning")

    # Unusually long complaints may need a quick check
    if len(text.split()) > 60:
        issues.append("Unusually long")

    return ", ".join(issues)

df["cleaning_issue"] = df["complaint_text"].apply(find_issues)

# 6. Detect same complaint text with different labels
# These are potential label conflicts, not automatically removed.
df["normalized_text"] = (
    df["complaint_text"]
    .str.lower()
    .str.replace(r"[^\w\s]", "", regex=True)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

label_counts = df.groupby("normalized_text").agg(
    category_count=("category", "nunique"),
    priority_count=("priority", "nunique")
)

conflict_texts = label_counts[
    (label_counts["category_count"] > 1)
    | (label_counts["priority_count"] > 1)
].index

df["cleaning_issue"] = df.apply(
    lambda row: (
        row["cleaning_issue"] + "; "
        if row["cleaning_issue"] else ""
    ) + "Same text has conflicting labels"
    if row["normalized_text"] in conflict_texts
    else row["cleaning_issue"],
    axis=1
)

# 7. Save all structurally valid, deduplicated rows.
# Suspicious wording stays in the clean file until reviewed.
clean_df = df[required_columns].copy()

# 8. Save rows that need human inspection
review_df = df[df["cleaning_issue"] != ""].copy()
review_df = review_df[
    required_columns + ["cleaning_issue"]
]

# Save outputs
clean_df.to_csv(CLEAN_FILE, index=False)
review_df.to_csv(REVIEW_FILE, index=False)
invalid_df.to_csv(INVALID_FILE, index=False)

# 9. Summary
print("\n========== CLEANING SUMMARY ==========")
print("Original rows:", len(pd.read_csv(INPUT_FILE)))
print("Invalid rows removed:", len(invalid_df))
print("Exact duplicate rows removed:", duplicates_removed)
print("Rows saved for modeling:", len(clean_df))
print("Rows flagged for review:", len(review_df))
print("Potential conflicting-text groups:", len(conflict_texts))

print("\nCategory counts:")
print(clean_df["category"].value_counts())

print("\nPriority counts:")
print(clean_df["priority"].value_counts())

print("\nFiles saved:")
print(CLEAN_FILE)
print(REVIEW_FILE)
print(INVALID_FILE)