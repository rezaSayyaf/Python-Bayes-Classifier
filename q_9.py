import pandas as pd
import numpy as np
import re
from collections import Counter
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
    return [
        lemmatizer.lemmatize(w, pos='v')
        for w in text.split()
        if w not in stop_words and len(w) > 1
    ]

processed_sets = [set(preprocess_text(t)) for t in df.iloc[:, 0]]
labels = df.iloc[:, 1].astype(int).values

def compute_metrics(y_true, y_pred):
    acc = np.mean(y_true == y_pred)
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return acc, prec, rec, f1

m = 5
n_runs = 10
np.random.seed(123)

accuracies, precisions, recalls, f1s = [], [], [], []
n_samples = len(df)
split = int(0.9 * n_samples)

for i in range(n_runs):
    indices = np.random.permutation(n_samples)
    train_idx, test_idx = indices[:split], indices[split:]

    spam_counts = Counter()
    notspam_counts = Counter()
    N_spam = 0
    N_notspam = 0
    vocab = set()

    for idx in train_idx:
        words = processed_sets[idx]
        vocab.update(words)
        if labels[idx] == 1:
            N_spam += 1
            spam_counts.update(words)
        else:
            N_notspam += 1
            notspam_counts.update(words)

    V = len(vocab)
    denom = V + m
    log_oov = np.log(1.0 / denom)

    log_prior_spam = np.log(N_spam / (N_spam + N_notspam))
    log_prior_notspam = np.log(N_notspam / (N_spam + N_notspam))

    log_pm_spam = {w: np.log((spam_counts[w] + 1) / denom) for w in vocab}
    log_pm_notspam = {w: np.log((notspam_counts[w] + 1) / denom) for w in vocab}

    y_true = labels[test_idx]
    y_pred = np.empty(len(test_idx), dtype=int)

    for j, idx in enumerate(test_idx):
        score_spam = log_prior_spam
        score_notspam = log_prior_notspam

        for w in processed_sets[idx]:
            score_spam += log_pm_spam.get(w, log_oov)
            score_notspam += log_pm_notspam.get(w, log_oov)

        y_pred[j] = 1 if score_spam > score_notspam else 0

    acc, prec, rec, f1 = compute_metrics(y_true, y_pred)
    accuracies.append(acc)
    precisions.append(prec)
    recalls.append(rec)
    f1s.append(f1)

    print(f"Run {i+1:2d}: Accuracy={acc:.4f}, Precision={prec:.4f}, Recall={rec:.4f}, F1={f1:.4f}")

print("\nAverage results over 10 runs:")
print(f"Accuracy : {np.mean(accuracies):.4f} ± {np.std(accuracies):.4f}")
print(f"Precision: {np.mean(precisions):.4f} ± {np.std(precisions):.4f}")
print(f"Recall   : {np.mean(recalls):.4f} ± {np.std(recalls):.4f}")
print(f"F1-score : {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")