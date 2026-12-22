from pathlib import Path
import re
import pandas as pd
from pathlib import Path

# 1. Define the dataset path
DATA_PATH = Path("data/processed/cleaned_news.csv")

# 2. Check whether the dataset exists
if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Cleaned dataset not found. "
        "Run data_exploration_fixed.py first."
    )

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
# 3. Load the cleaned dataset
news_data = pd.read_csv(DATA_PATH)

# Apply text normalization
news_data["clean_text"] = news_data["text"].apply(clean_text)

print("\nTEXT NORMALIZATION EXAMPLES:")

for index in range(3):
    print("\nOriginal:")
    print(news_data["text"].iloc[index][:200])

    print("\nCleaned:")
    print(news_data["clean_text"].iloc[index][:200])

# 4. Check required columns
required_columns = {"text", "label"}

if not required_columns.issubset(news_data.columns):
    raise ValueError("Required columns are missing!")

# 5. Display basic information
print("WAHRIFY - NLP PREPROCESSING")

print("\nDataset shape:")
print(news_data.shape)

print("\nAvailable columns:")
print(news_data.columns.tolist())

print("\nLabel distribution:")
print(news_data["label"].value_counts())

print("\nDataset successfully loaded!")




# 1. Define a text cleaning function
def clean_text(text):
    # Convert text to lowercase
    text = text.lower()

    # Remove website URLs
    text = re.sub(r"https?://\S+|www\.\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text

# Save processed dataset



output_path = Path("data/processed/normalized_news.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

news_data.to_csv(output_path, index=False)

print("\nNORMALIZED DATASET SAVED!")
print("Saved to:", output_path)
print("Final shape:", news_data.shape)

# Apply text normalization
news_data["clean_text"] = news_data["text"].apply(clean_text)

print("\nTEXT NORMALIZATION EXAMPLES:")

for index in range(3):
    print("\nORIGINAL:")
    print(news_data["text"].iloc[index][:200])

    print("\nCLEANED:")
    print(news_data["clean_text"].iloc[index][:200])

print(news_data["clean_text"].iloc[index][:200])