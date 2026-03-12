# Dementia Detection using Speech

## Project Description

This project is an AI-based system that detects early signs of dementia using speech input. The user speaks through a microphone, and the system converts the speech into text. The text is then analyzed using machine learning and deep learning models to predict whether the speech indicates dementia or normal cognitive condition.

## Technologies Used

* Python
* Flask (Backend)
* HTML, CSS (Frontend)
* SpeechRecognition
* NLTK (Natural Language Processing)
* Scikit-learn
* TensorFlow / Keras

## Algorithms Used

* TF-IDF (Feature Extraction)
* Logistic Regression (Machine Learning Model)
* LSTM (Deep Learning Model)
* Rule-based Keyword Detection

## How the System Works

1. User gives speech input through the microphone.
2. Speech is converted to text using speech recognition.
3. Text is preprocessed using NLP techniques.
4. The text is analyzed using TF-IDF + Logistic Regression and LSTM models.
5. A rule-based keyword check is also performed.
6. The results are combined to produce the final prediction: **Dementia Detected** or **No Dementia**.

## How to Run the Project

1. Clone the repository
2. Install required libraries
3. Run the application using:

```
python app.py
```

4. Open the browser and go to:

```
http://127.0.0.1:5000
```

## Output

The system will display one of the following results:

* No Dementia
* Dementia Detected
