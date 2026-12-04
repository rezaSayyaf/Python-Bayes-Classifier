import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


df = pd.read_csv("emails.csv") 

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    words = text.split()
    return [
        lemmatizer.lemmatize(w, pos='v')
        for w in words
        if w not in stop_words and len(w) > 1
    ]


df['processed_text'] = df.iloc[:, 0].apply(preprocess_text)

vocab = sorted(set(word for words in df['processed_text'] for word in words))
word_to_idx = {word: idx for idx, word in enumerate(vocab)}

bow_matrix = np.zeros((len(df), len(vocab)), dtype=np.int8)

for row_idx, words in enumerate(df['processed_text']):
    for word in set(words):
        bow_matrix[row_idx, word_to_idx[word]] = 1

email_labels = [f"Email {i + 1}" for i in range(len(df))]
bow_df = pd.DataFrame(bow_matrix, index=email_labels, columns=vocab)

print(f"BoW Matrix Shape: {bow_df.shape} (Emails x Vocabulary)\n")
print("Bag of Words Matrix (first 5 rows, first 10 columns):\n")
print(bow_df.iloc[:5, :10])