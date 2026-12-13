
# ==========================================
# STEP 1: IMPORT LIBRARIES
# ==========================================

# pandas is used to load and analyze our dataset.
import pandas as pd

# matplotlib is used to create graphs.
import matplotlib.pyplot as plt

# seaborn makes statistical graphs easier to create.
import seaborn as sns


# ==========================================
# STEP 2: LOAD THE CLEANED DATASET
# ==========================================

# Load the dataset that passed our automatic cleaning checks.
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "data" / "english_complaints_clean.csv")

# Display the number of rows and columns.
print("Dataset shape:", df.shape)

# Display the first five complaints to understand the data.
print("\nFirst 5 complaints:")
print(df.head())


# ==========================================
# STEP 3: CHECK DATASET INFORMATION
# ==========================================

# Show column names, data types, and non-null counts.
# This helps us check whether the dataset has the expected structure.
print("\nDataset information:")
df.info()

# Count missing values in each column.
print("\nMissing values:")
print(df.isnull().sum())


# ==========================================
# STEP 4: ANALYZE CATEGORY DISTRIBUTION
# ==========================================

# Count how many complaints belong to each category.
category_counts = df["category"].value_counts()

print("\nComplaints per category:")
print(category_counts)

# Draw a bar chart to compare category sizes.
plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="category", order=category_counts.index)

# Add a title and axis labels so the graph is understandable.
plt.title("Number of Complaints per Category")
plt.xlabel("Complaint Category")
plt.ylabel("Number of Complaints")

# Rotate labels to prevent category names from overlapping.
plt.xticks(rotation=30)

# Adjust spacing and display the graph.
plt.tight_layout()
plt.show()


# ==========================================
# STEP 5: ANALYZE PRIORITY DISTRIBUTION
# ==========================================

# Count how many complaints have each priority.
priority_counts = df["priority"].value_counts()

print("\nComplaints per priority:")
print(priority_counts)

# Draw a bar chart for Low, Medium, and High priority.
plt.figure(figsize=(7, 5))
sns.countplot(
    data=df,
    x="priority",
    order=["Low", "Medium", "High"]
)

plt.title("Number of Complaints per Priority")
plt.xlabel("Priority")
plt.ylabel("Number of Complaints")

plt.tight_layout()
plt.show()


# ==========================================
# STEP 6: ANALYZE COMPLAINT LENGTH
# ==========================================

# Count the number of words in each complaint.
# This helps us understand how long the text examples are.
df["word_count"] = df["complaint_text"].apply(
    lambda text: len(str(text).split())
)

# Print basic statistics about complaint length.
print("\nComplaint word-count statistics:")
print(df["word_count"].describe())

# Draw a histogram to show the distribution of word counts.
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="word_count", bins=15, kde=True)

plt.title("Distribution of Complaint Lengths")
plt.xlabel("Number of Words")
plt.ylabel("Number of Complaints")

plt.tight_layout()
plt.show()


# ==========================================
# STEP 7: CATEGORY VS PRIORITY
# ==========================================

# Create a table showing priority counts within each category.
# This helps us see how priorities are distributed across categories.
cross_table = pd.crosstab(
    df["category"],
    df["priority"]
)

print("\nCategory vs Priority:")
print(cross_table)

# Visualize the table as a heatmap.
plt.figure(figsize=(8, 5))
sns.heatmap(cross_table, annot=True, fmt="d", cmap="Blues")

plt.title("Category vs Priority")
plt.xlabel("Priority")
plt.ylabel("Category")

plt.tight_layout()
plt.show()


# ==========================================
# STEP 8: FINISH
# ==========================================

print("\nEDA completed successfully!")