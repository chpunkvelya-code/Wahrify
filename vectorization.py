
import pandas as pd
import joblib

from pathlib import Path
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


print("WAHRIFY - TF-IDF VECTORIZATION")


# 1. Load normalized dataset

data_path = Path("data/processed/normalized_news.csv")

if not data_path.exists():
    raise FileNotFoundError("Normalized dataset not found!")

news_data = pd.read_csv(data_path)

print("\nDataset successfully loaded!")
print("Dataset shape:", news_data.shape)


# 2. Remove records with missing or empty text

news_data["clean_text"] = news_data["clean_text"].fillna("")

news_data = news_data[
    news_data["clean_text"].str.strip() != ""
].copy()

# Prepare features and labels

X = news_data["clean_text"]
y = news_data["label"]

print("\nMissing text values:", X.isna().sum())
print("Empty text values:", (X.str.strip() == "").sum())
print("Articles remaining:", len(X))

print("\nFeatures and labels prepared!")
print("Number of articles:", len(X))
print("Number of labels:", len(y))


# 3. Split dataset into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nDATASET SPLIT COMPLETED!")
print("Training articles:", len(X_train))
print("Testing articles:", len(X_test))


# 4. Initialize TF-IDF vectorizer

tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    stop_words="english",
    min_df=2,
    max_df=0.95
)


# 5. Check data types

print("\nDATA TYPE CHECK:")
print(X_train.apply(type).value_counts())

print("\nNON-STRING VALUES:")
print(
    X_train[
        X_train.apply(lambda x: not isinstance(x, str))
    ].head()
)


# 6. Learn vocabulary and transform data

X_train_tfidf = tfidf.fit_transform(X_train)

X_test_tfidf = tfidf.transform(X_test)

print("\nTF-IDF VECTORIZATION COMPLETED!")
print("Training matrix shape:", X_train_tfidf.shape)
print("Testing matrix shape:", X_test_tfidf.shape)
print("Vocabulary size:", len(tfidf.vocabulary_))


# 7. Save TF-IDF matrices and labels

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

save_npz(
    output_dir / "X_train_tfidf.npz",
    X_train_tfidf
)

save_npz(
    output_dir / "X_test_tfidf.npz",
    X_test_tfidf
)

y_train.to_csv(
    output_dir / "y_train.csv",
    index=False
)

y_test.to_csv(
    output_dir / "y_test.csv",
    index=False
)

print("\nTF-IDF DATA SAVED SUCCESSFULLY!")


# 8. Save the fitted TF-IDF vectorizer

model_dir = Path("models")
model_dir.mkdir(parents=True, exist_ok=True)

vectorizer_path = model_dir / "tfidf_vectorizer.pkl"

joblib.dump(tfidf, vectorizer_path)

print("\nTF-IDF VECTORIZER SAVED SUCCESSFULLY!")
print("Location:", vectorizer_path)


# 9. Final confirmation

print("\nWAHRIFY VECTORIZATION COMPLETED!")



