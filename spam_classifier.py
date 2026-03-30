!pip install nltk
import pandas as pd

df = pd.read_csv("spam.csv", encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'message']
df['label'] = df['label'].map({'ham': 0, 'spam': 1})
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label'], test_size=0.2, random_state=42
)
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)
from sklearn.naive_bayes import MultinomialNB

model = MultinomialNB()
model.fit(X_train_tfidf, y_train)
from sklearn.metrics import accuracy_score

y_pred = model.predict(X_test_tfidf)
print("Accuracy:", accuracy_score(y_test, y_pred))
def classify_message(text):
    text_tfidf = vectorizer.transform([text])
    prob = model.predict_proba(text_tfidf)[0][1]  # spam probability

    promo_words = ["offer", "discount", "sale", "buy"]
    spam_words = ["win", "won", "free", "prize", "click", "urgent"]

    # Priority 1: Spam (high probability OR suspicious words)
    if prob > 0.6 or any(word in text.lower() for word in spam_words):
        label = "Spam"
        reason = "High spam probability or suspicious keywords"

    # Priority 2: Promotion
    elif any(word in text.lower() for word in promo_words):
        label = "Promotion"
        reason = "Contains promotional keywords"

    # Otherwise Normal
    else:
        label = "Normal"
        reason = "Looks like regular message"

    # Risk level
    if prob > 0.7:
        risk = "High"
    elif prob > 0.4:
        risk = "Medium"
    else:
        risk = "Low"

    return label, reason, risk, prob
msg = "You won a free iPhone! Click now"

print(classify_message(msg))
