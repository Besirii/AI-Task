# Twitter Sentiment Analysis
A machine learning project that classifies Twitter tweets as positive or negative using Natural Language Processing (NLP) and Logistic Regression.


## 📌 Overview
This project classifies tweets as **Positive 😀** or **Negative 😡** using Natural Language Processing (NLP) and Machine Learning.

## 📌 Features
Text Preprocessing: Tokenization, stopword removal, and stemming
Two Vectorization Methods: CountVectorizer and TF-IDF
Model Training: Logistic Regression classifier
Model Evaluation: Classification reports and confusion matrices


Demo Script: Interactive testing with sample tweets
## 📊 Dataset
We used the NLTK `twitter_samples` dataset containing:
- 5,000 positive tweets
- 5,000 negative tweets  
Source: [NLTK Twitter Samples](https://www.nltk.org/nltk_data/)

## ⚙️ Approach
1. Data Cleaning (punctuation removal, stopwords, stemming)
2. Feature Extraction with **TF-IDF**
3. Models:
   - Logistic Regression
   - Naive Bayes
   - Support Vector Machine (SVM)
4. Evaluation with accuracy, precision, recall, F1-score
5. Confusion Matrix & Accuracy Visualization
6. Prediction function & Flask API (bonus)

## 📈 Results
| Model               | Accuracy |
|----------------------|----------|
| Logistic Regression  | ~0.86    |
| Naive Bayes          | ~0.83    |
| SVM                  | ~0.87    |

- **SVM performed best overall.**

## 🚀 How to Run
```bash
# Install dependencies
pip install -r requirements.txt

# Train and evaluate models
python train.py

# Predict sample tweets
python predict.py

# Run Tweets
python app.py

