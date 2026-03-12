import pandas as pd
import pickle

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

# Load dataset

df = pd.read_csv("dementia_dataset.csv")

texts = df["text"].astype(str)
labels = df["label"]

# Tokenizer

tokenizer = Tokenizer(num_words=3000, oov_token="<OOV>")
tokenizer.fit_on_texts(texts)

sequences = tokenizer.texts_to_sequences(texts)
max_len = 20
padded = pad_sequences(sequences, maxlen=max_len)

# Model

model = Sequential()
model.add(Embedding(input_dim=3000, output_dim=64, input_length=max_len))
model.add(LSTM(64))
model.add(Dense(1, activation="sigmoid"))

model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])

# Train

model.fit(padded, labels, epochs=20, batch_size=4)

# Save

model.save("lstm_model.h5")
pickle.dump(tokenizer, open("tokenizer.pkl", "wb"))

print("LSTM Model trained successfully")
