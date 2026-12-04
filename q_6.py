import pandas as pd
import re
from collections import Counter

df = pd.read_csv("emails.csv")

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    return text.split()

df['processed_text'] = df.iloc[:, 0].apply(preprocess_text)
labels = df.iloc[:, 1].astype(int)

vocab = sorted(set(w for words in df['processed_text'] for w in words))

spam_counts = Counter()
notspam_counts = Counter()

for words, label in zip(df['processed_text'], labels):
    unique_words = set(words)
    if label == 1:
        spam_counts.update(unique_words)
    else:
        notspam_counts.update(unique_words)

total_spam = (labels == 1).sum()
total_notspam = (labels == 0).sum()

prob_df = pd.DataFrame({
    'P(x|spam)': [spam_counts[w] / total_spam for w in vocab],
    'P(x|not spam)': [notspam_counts[w] / total_notspam for w in vocab]
}, index=vocab)

prob_df.to_csv("word_probabilities.csv", index=True, float_format="%.12f")

print("Top 5 most probable words in SPAM emails:")
print(prob_df['P(x|spam)'].nlargest(5))

print("\nTop 5 most probable words in NOT SPAM emails:")
print(prob_df['P(x|not spam)'].nlargest(5))