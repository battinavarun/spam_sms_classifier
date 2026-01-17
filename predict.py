import pandas as pd
import re
import joblib  # new: to save/load model

# Step 1: Load/train model (runs once)
print("Loading dataset...")
df = pd.read_csv('spam.csv', encoding='latin-1', usecols=['v1', 'v2'])
df.columns = ['label', 'message']
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Clean function
def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower().strip()
    return text

df['clean_message'] = df['message'].apply(clean_text)

# Vectorize
from sklearn.feature_extraction.text import CountVectorizer
vectorizer = CountVectorizer(stop_words='english', max_features=3000)
X = vectorizer.fit_transform(df['clean_message'])
y = df['label']

# Train
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = MultinomialNB()
model.fit(X_train, y_train)
print("Model trained! Accuracy:", model.score(X_test, y_test))

# Save model & vectorizer (for future fast use)
joblib.dump(model, 'spam_model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')
print("Saved model!")

# Interactive prediction
while True:
    msg = input("\nEnter message (or 'quit'): ")
    if msg.lower() == 'quit':
        break
    clean = clean_text(msg)
    vec = vectorizer.transform([clean])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0][1]  # spam prob
    print(f"Prediction: {'SPAM' if pred else 'HAM'} (confidence: {prob:.2%})")
