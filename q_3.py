import pandas as pd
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
    
    cleaned = [
        lemmatizer.lemmatize(w, pos='v')
        for w in words
        if w not in stop_words and len(w) > 1
    ]
    return cleaned

df['processed_text'] = df.iloc[:, 0].apply(preprocess_text)

print("Original email:\n", df.iloc[0, 0])
print("\nProcessed words:\n", df.iloc[0]['processed_text'])