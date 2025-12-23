import streamlit as st
import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

st.title("Email Spam Classifier")
st.write("A Machine Learning app using Naive Bayes and TF_IDF")

def load_data():
    df = pd.read_csv("spam.csv", encoding="latin-1")
    df = df[['v1', 'v2']]
    df.columns = ['label', 'message']
    df['label'] = df['label'].map({'ham': 0, 'spam':1})
    return df

df = load_data()
st.write(df.columns)
print(df.columns)



def train_model():
    X = df['message']
    y = df['label'] 

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    tfidf = TfidfVectorizer(stop_words='english')
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test_tfidf))
    return model, tfidf, accuracy

model, tfidf, accuracy = train_model()

st.subheader("📊 Model Performance")
st.write(f"Accuracy: **{accuracy:.2f}**")

st.subheader("✉️ Enter an Email Message")
user_input = st.text_area("Paste your email/message here:")
if st.button("Check Spam"):
    if user_input.strip() == " ":
        st.warning("Please enter a message.")
    else:
        input_tfidf = tfidf.transform([user_input])
        prediction = model.predict(input_tfidf)

        if prediction[0] == 1:
            st.error("🚨 This message is SPAM")
        else:
            st.success("✅ This message is NOT SPAM")