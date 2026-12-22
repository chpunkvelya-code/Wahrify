
import pandas as pd
from pathlib import Path

print("WAHRIFY - DATA EXPLORATION")

# 1. Define dataset paths

fake_path = Path("data/raw/Fake.csv")
real_path = Path("data/raw/True.csv")


# 2. Check whether files exist

if not fake_path.exists() or not real_path.exists():
    raise FileNotFoundError(
        "Dataset files were not found! "
        "Check the data/raw folder."
    )


# 3. Load datasets

fake_news = pd.read_csv(fake_path)
real_news = pd.read_csv(real_path)


# 4. Display dataset dimensions

print("\nFAKE NEWS DATASET")
print("Shape:", fake_news.shape)

print("\nREAL NEWS DATASET")
print("Shape:", real_news.shape)


# 5. Display column names

print("\nFAKE NEWS COLUMNS:")
print(fake_news.columns.tolist())

print("\nREAL NEWS COLUMNS:")
print(real_news.columns.tolist())


# 6. Display first five records

print("\nFAKE NEWS EXAMPLES:")
print(fake_news.head())

print("\nREAL NEWS EXAMPLES:")
print(real_news.head())


print("\nMISSING VALUES:")

print("\nFake news:")
print(fake_news.isnull().sum())

print("\nReal news:")
print(real_news.isnull().sum())


# 8. Check duplicate records

print("\nDUPLICATE RECORDS:")

print("Fake:", fake_news.duplicated().sum())
print("Real:", real_news.duplicated().sum())


# 9. Add classification labels

# 0 = Fake news
# 1 = Real news

fake_news["label"] = 0
real_news["label"] = 1


# 10. Combine both datasets

news_data = pd.concat(
    [fake_news, real_news],
    ignore_index=True
)

print("\nCOMBINED DATASET")
print("Shape:", news_data.shape)


# 11. Analyse class distribution

print("\nCLASS DISTRIBUTION:")
print(news_data["label"].value_counts())

print("\nCLASS PERCENTAGES:")

print(
    news_data["label"].value_counts(normalize=True) * 100
)


# 12. Check duplicate articles

print("\nDUPLICATE TITLES:")
print(news_data["title"].duplicated().sum())

print("\nDUPLICATE TEXTS:")
print(news_data["text"].duplicated().sum())


# 13. Check whether identical text has conflicting labels

conflicting_articles = (
    news_data.groupby("text")["label"]
    .nunique()
)

number_of_conflicts = (
    conflicting_articles > 1
).sum()

print(
    "\nARTICLES WITH CONFLICTING LABELS:",
    number_of_conflicts
)


# 14. Investigate conflicting articles

conflicting_texts = conflicting_articles[
    conflicting_articles > 1
].index

print("\nCONFLICTING ARTICLES:")

for number, article in enumerate(
    conflicting_texts, start=1
):

    rows = news_data[
        news_data["text"] == article
    ]

    print(f"\nCONFLICT {number}")

    print("Number of records:", len(rows))

    print("Titles:")
    print(rows["title"].tolist())

    print("Labels:")
    print(rows["label"].tolist())

    print("Article preview:")
    print(article[:500])


# 15. Check empty article texts

empty_texts = news_data[
    news_data["text"].fillna("").str.strip() == ""
]

print("\nEMPTY ARTICLE TEXTS:")
print("Number of empty records:", len(empty_texts))

print("\nLabels of empty records:")
print(empty_texts["label"].value_counts())



# 16. Clean the dataset

print("\nSTARTING DATA CLEANING...")

# Make sure text values are strings and remove surrounding spaces
news_data["text"] = news_data["text"].fillna("").astype(str).str.strip()

# Remove records with empty article text
cleaned_data = news_data[news_data["text"] != ""].copy()

print("Records after removing empty texts:", len(cleaned_data))

# Find articles that have conflicting labels
conflict_counts = (
    cleaned_data.groupby("text")["label"].nunique()
)

conflicting_texts = conflict_counts[
    conflict_counts > 1
].index

# Remove articles with conflicting labels
cleaned_data = cleaned_data[
    ~cleaned_data["text"].isin(conflicting_texts)
].copy()

print("Records after removing conflicting labels:", len(cleaned_data))

# Remove duplicate article texts
cleaned_data = cleaned_data.drop_duplicates(
    subset=["text"],
    keep="first"
)

print("Records after removing duplicates:", len(cleaned_data))

# Save the cleaned dataset
output_path = Path("data/processed/cleaned_news.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

cleaned_data.to_csv(output_path, index=False)

print("\nCLEANING COMPLETED!")
print("Final dataset shape:", cleaned_data.shape)
print("Saved to:", output_path)


# 17. Validate cleaned dataset

print("\nFINAL DATASET VALIDATION")

print("\nMissing values:")
print(cleaned_data.isnull().sum())

print("\nDuplicate article texts:")
print(cleaned_data["text"].duplicated().sum())

print("\nLabel distribution:")
print(cleaned_data["label"].value_counts())

print("\nLabel percentages:")
print(cleaned_data["label"].value_counts(normalize=True) * 100)

# Final message

print("\nWAHRIFY: DATA EXPLORATION COMPLETED!")


