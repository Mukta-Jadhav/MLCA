import pandas as pd

print("------------------One-Hot Encoding---------------------")
data = {'Color': ['Red', 'Blue', 'Green', 'Blue']}  # Dictionary use to create data
df = pd.DataFrame(data)  # Convert dictionary to dataframe

# pd.get_dummies() converts the categorical values into binary columns (0/1)
df_encoded = pd.get_dummies(df, columns=['Color'], prefix='Color')
print(df_encoded)
print("\n ---------------------------------------------\n")
# To create 0 and 1 instead of True/False, use.
df_encoded = pd.get_dummies(df, columns=['Color'], prefix='Color', dtype=int)
print(df_encoded)

print("------------------Binning---------------------")
data = {'Age': [21, 42, 16, 55, 32, 63, 50, 25, 72, 82]}
df = pd.DataFrame(data)
bins = [0, 20, 40, 60, 100]
labels = ['0-20', '21-40', '41-60', '61+']
df['Age_Group'] = pd.cut(df['Age'], bins=bins, labels=labels, right=False)
print(df)

print("------------------Text Data Processing---------------------")
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


nltk.download("stopwords")

texts = ["This is the testing sentence.", "Text data preprocessing is important."]
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


# --- Text Preprocessing Function ---
def preprocess_text(text):
    # Strip basic punctuation so words match perfectly
    for char in [".", ",", "!", "?"]:
        text = text.replace(char, "")

    words = text.split()
    words = [
        stemmer.stem(word) for word in words if word.lower() not in stop_words
    ]
    return " ".join(words)


cleaned_texts = [preprocess_text(text) for text in texts]

# --- Pure Python Replacement for CountVectorizer ---
# 1. Gather all unique words across all processed texts to form the vocabulary
all_words = []
for text in cleaned_texts:
    all_words.extend(text.split())
vocabulary = sorted(list(set(all_words)))

# 2. Count the occurrences of each vocabulary word in each text string
vectorized_matrix = []
for text in cleaned_texts:
    words_in_text = text.split()
    # Create a frequency row matching the sorted vocabulary
    row = [words_in_text.count(vocab_word) for vocab_word in vocabulary]
    vectorized_matrix.append(row)

print("Cleaned Texts:", cleaned_texts)
print("Vocabulary Features:", vocabulary)
print("Vectorized Text (Manual Array):", vectorized_matrix)
print("-------------------Feature Splitting-------------------------")

# --- Pandas Feature Splitting (Works Exactly The Same) ---
data = {
    "Complete_Address": [
        "123 Elm St, Springfield, 12345",
        "456 Oak Rd, Shelbyville, 67890",
    ]
}
df = pd.DataFrame(data)

# Extracts the elements using the regex groups
df[["Street", "City", "Zipcode"]] = df["Complete_Address"].str.extract(
    r"([0-9]+\s[\w\s]+),\s([\w\s]+),\s(\d+)"
)
print(df)
