import nltk
import random
import string

from nltk.corpus import twitter_samples
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

 
nltk.download('twitter_samples')

all_positive_tweets=twitter_samples.strings('positive_tweets.json')
all_negative_tweets=twitter_samples.strings('negative_tweets.json')
print('Number of positive tweets: ',len(all_positive_tweets))
print('Number of negative tweets: ',len(all_negative_tweets))


nltk.download('punkt')
nltk.download('stopwords')


stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def clean_tweet(tweet):
   
    tokens = word_tokenize(tweet.lower())

   
    cleaned = [
        stemmer.stem(word)                  
        for word in tokens
        if word.isalpha() and word not in stop_words
    ]

    return ' '.join(cleaned)


nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('twitter_samples')


pos_tweets = twitter_samples.strings('positive_tweets.json')
neg_tweets = twitter_samples.strings('negative_tweets.json')


pos_cleaned = [clean_tweet(tweet) for tweet in pos_tweets]
neg_cleaned = [clean_tweet(tweet) for tweet in neg_tweets]


print("Original:", pos_tweets[0])
print("Cleaned:", pos_cleaned[0])


X = pos_cleaned + neg_cleaned
y = [1] * len(pos_cleaned) + [0] * len(neg_cleaned)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

sample_indices = random.sample(range(len(X_test)), 5)
for idx in sample_indices:
    tweet = X_test[idx]
    vector = vectorizer.transform([tweet])
    prediction = model.predict(vector)[0]
    sentiment = "Positive" if prediction == 1 else "Negative"

    print(f"\nTweet: {tweet}")
    print(f"Predicted Sentiment: {sentiment}")