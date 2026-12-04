import pandas as pd
import numpy as np
import re
from collections import Counter

df = pd.read_csv("emails.csv")
prob_df = pd.read_csv("word_probabilities.csv", index_col=0)

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    return text.split()

df['processed_text'] = df.iloc[:, 0].apply(preprocess_text)
labels = df.iloc[:, 1].astype(int)

vocab = list(prob_df.index)
V = len(vocab)
m = 5

spam_counts = Counter()
notspam_counts = Counter()

for words, label in zip(df['processed_text'], labels):
    unique_words = set(words)
    if label == 1:
        spam_counts.update(unique_words)
    else:
        notspam_counts.update(unique_words)

n_spam = pd.Series([spam_counts[w] for w in vocab], index=vocab)
n_notspam = pd.Series([notspam_counts[w] for w in vocab], index=vocab)

prob_df['P_m(x|spam)'] = (n_spam + 1) / (V + m)
prob_df['P_m(x|not spam)'] = (n_notspam + 1) / (V + m)
prob_df['log_P_m(x|spam)'] = np.log(prob_df['P_m(x|spam)'])
prob_df['log_P_m(x|not spam)'] = np.log(prob_df['P_m(x|not spam)'])

prob_df.to_csv("word_probabilities.csv", index=True, float_format="%.12f")
print(prob_df.head())