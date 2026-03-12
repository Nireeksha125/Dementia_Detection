from flask import Flask, render_template
import speech_recognition as sr
import pickle

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

import nltk
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download required NLTK resources
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')

lemmatizer = WordNetLemmatizer()

app = Flask(__name__)

# Load trained models (CSV-based)
lstm_model = load_model("lstm_model.h5")
tokenizer = pickle.load(open("tokenizer.pkl", "rb"))

ml_model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

max_len = 20


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    recognizer = sr.Recognizer()

    try:
        with sr.Microphone() as source:
            print("Speak Now...")
            recognizer.adjust_for_ambient_noise(source, duration=1)
            audio = recognizer.listen(source, timeout=5)

        text = recognizer.recognize_google(audio)
        print("You said:", text)

        text_lower = text.lower()

        # -----------------------------
        # IMPORTANT FIX
        # -----------------------------
        # Use ORIGINAL text for model (same as CSV training)
        processed_text = text_lower

        # Use lemmatized text only for keyword checking
        words = word_tokenize(text_lower)
        lemmatized_words = [lemmatizer.lemmatize(w, pos='v') for w in words]
        lemma_text = " ".join(lemmatized_words)

        print("Processed for model:", processed_text)
        print("Processed for keywords:", lemma_text)

        # -------- KEYWORD SUPPORT --------
        rule_score = 0

        dementia_keywords = [
            "forget", "forgot", "forgetting",
            "lose", "lost",
            "memory", "memory loss",

            "confuse", "confused",

            "cannot recognise",
            "cannot recognize",
            "unable recognise",
            "unable recognize",
            "recognise",
            "recognize",

            "cannot remember",
        ]

        for word in dementia_keywords:
            if word in lemma_text:
                rule_score = 1
                break

        print("Rule score:", rule_score)

        # -------- LSTM MODEL --------
        seq = tokenizer.texts_to_sequences([processed_text])
        padded = pad_sequences(seq, maxlen=max_len)
        lstm_score = lstm_model.predict(padded)[0][0]

        print("LSTM score:", lstm_score)

        # -------- ML MODEL --------
        ml_vector = vectorizer.transform([processed_text])
        ml_score = ml_model.predict_proba(ml_vector)[0][1]

        print("ML score:", ml_score)

        # -------- FINAL DECISION --------

        # Model is main authority
        model_score = (lstm_score * 0.6) + (ml_score * 0.4)

        print("Model score:", model_score)

        if model_score > 0.6:
            result = "⚠️ Dementia Detected"

        elif rule_score == 1 and model_score > 0.3:
            result = "⚠️ Dementia Detected"

        else:
            result = "✅ No Dementia"

    except Exception as e:
        print("ERROR:", e)
        result = "Error: " + str(e)

    return render_template("index.html", prediction_text=result)


if __name__ == "__main__":
    app.run(debug=True)