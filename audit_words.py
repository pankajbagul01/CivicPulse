
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(
    BASE_DIR / "data" / "english_complaints_clean.csv"
)

terms = ["large", "causing", "pothole", "accidents"]

for term in terms:
    mask = df["complaint_text"].str.contains(
        rf"\b{term}\b",
        case=False,
        na=False,
        regex=True
    )
    matches = df[mask]

    print(f"\n{'=' * 50}")
    print(f"TERM: {term}")
    print("Total:", len(matches))
    print("\nCategory counts:")
    print(matches["category"].value_counts().to_string())

    print("\nExamples:")
    for _, row in matches.head(12).iterrows():
        print(f"[{row['category']}] {row['complaint_text']}")