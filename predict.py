import pickle


model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

def predict_sentiment(text):
    X = vectorizer.transform([text])
    prediction = model.predict(X)[0]
    return "Positive 😀" if prediction == 1 else "Negative 😡"

print(predict_sentiment("I love this new phone!"))
print(predict_sentiment("This service is terrible and frustrating."))
