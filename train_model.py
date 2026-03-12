import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Load dataset

data = pd.read_csv("dementia_dataset.csv")

X = data["text"].astype(str)
y = data["label"]

# TF-IDF

vectorizer = TfidfVectorizer(ngram_range=(1,2))
X_vector = vectorizer.fit_transform(X)

# Split

X_train, X_test, y_train, y_test = train_test_split(X_vector, y, test_size=0.2, random_state=42)

# Model

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Save

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("ML Model trained successfully")
