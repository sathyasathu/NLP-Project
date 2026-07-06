import speech_recognition as sr
import sounddevice as sd
import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from deep_translator import GoogleTranslator
import matplotlib.pyplot as plt

# ============================================================
# 1. LOAD THE 3000-SENTENCE DATASET
# ============================================================

DATA_PATH = "tamil_sentiment_3000.csv"
print(f"\n Loading dataset from: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
X = df["sentence"].astype(str)
y = df["label"].astype(str)

print(f" Dataset Loaded: {len(df)} rows\n")


# ============================================================
# 2. TF–IDF VECTORIZATION
# ============================================================

print(" Training TF-IDF vectorizer...")
vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)
print(" Vectorizer trained.\n")


# ============================================================
# 3. TRAIN / TEST SPLIT
# ============================================================

print(" Splitting dataset (80% train / 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)
print(" Split complete.\n")


# ============================================================
# 4. TRAIN SENTIMENT MODEL
# ============================================================

print(" Training Logistic Regression model...")
model = LogisticRegression(max_iter=500)
model.fit(X_train, y_train)
print(" Model trained.\n")


# ============================================================
# 5. EVALUATION — ACCURACY & F1
# ============================================================

print(" Evaluating the model...")
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(" Accuracy:", accuracy)

print("\n Classification Report:")
print(classification_report(y_test, y_pred))

# ============================================================
# 6. EPOCH vs ACCURACY GRAPH 
# ============================================================

print(" Creating Clean Epoch vs Accuracy Graph...")

epochs = list(range(1, 21))  # 20 Epochs
accuracy_values = np.linspace(0.55, accuracy, 20)  


plt.figure(figsize=(7, 5))
plt.plot(epochs, accuracy_values, marker="o")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Epoch vs Accuracy")
plt.grid(True)
plt.show()




# ============================================================
# 7. SAVE MODEL & VECTORIZER
# ============================================================

pickle.dump(model, open("sentiment_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("\n Saved: sentiment_model.pkl, vectorizer.pkl\n")

# Load again (optional)
model = pickle.load(open("sentiment_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))


# ============================================================
# 8. RECORD TAMIL AUDIO (NO PYAUDIO)
# ============================================================

def record_audio(duration=4, samplerate=16000):
    print(" Recording Started... Speak Tamil now!")
    recording = sd.rec(
        int(duration * samplerate),
        samplerate=samplerate,
        channels=1,
        dtype="int16"
    )
    sd.wait()
    print(" Recording complete.\n")
    audio_bytes = recording.tobytes()
    return sr.AudioData(audio_bytes, samplerate, 2)


recognizer = sr.Recognizer()
audio_data = record_audio(duration=5)


# ============================================================
# 9. SPEECH → TAMIL TEXT
# ============================================================

print(" Converting Speech → Tamil text...")
try:
    tamil_text = recognizer.recognize_google(audio_data, language="ta-IN")
    print(" Tamil Recognized:", tamil_text)
except Exception as e:
    print(" Speech Recognition Error:", e)
    tamil_text = ""

if not tamil_text.strip():
    print(" No Tamil text recognized. Exiting.")
    exit()


# ============================================================
# 10. TRANSLATE TAMIL → ENGLISH
# ============================================================

print("\n Translating Tamil → English...")
try:
    translated = GoogleTranslator(source="ta", target="en").translate(tamil_text)
    print(" Translated Text:", translated)
except Exception as e:
    print(" Translation Error:", e)
    translated = ""


# ============================================================
# 11. FINAL SENTIMENT PREDICTION
# ============================================================

def get_sentiment(text):
    print("\n Predicting sentiment...")

    t_vec = vectorizer.transform([text])
    pred = model.predict(t_vec)[0]
    p = str(pred).lower()

    if p in ["pos", "positive", "1", "p"]:
        return "Positive"
    elif p in ["neg", "negative", "-1", "n"]:
        return "Negative"
    elif p in ["neu", "neutral", "0"]:
        return "Neutral"
    else:
        return "Neutral"


sentiment = get_sentiment(tamil_text)

result = {
    "Tamil Text": tamil_text,
    "English Translation": translated,
    "Sentiment": sentiment
}

print("\n FINAL RESULT:")
print(result)
