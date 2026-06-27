import csv
import re
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# NLTK Setup
nltk.download('stopwords', quiet=True)
_stop_words = set(stopwords.words('english'))
_stemmer = PorterStemmer()

def _preprocess(text: str) -> list:
    text = text.lower()
    tokens = re.findall(r'\b[a-z]+\b', text)
    tokens = [t for t in tokens if t not in _stop_words]
    tokens = [_stemmer.stem(t) for t in tokens]
    return tokens

print("Loading dataset...")

X = []
y = []

# Step 1: Read data from the CSV file
with open('training_data.csv', mode='r', encoding='utf-8') as file:
    reader = csv.DictReader(file)
    for row in reader:
        X.append(row['text'])
        y.append(row['category'])

# Step 2: Split data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Convert text to numerical vectors
vectorizer = TfidfVectorizer(tokenizer=_preprocess, token_pattern=None)
X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

# Step 4: Train the model and calculate accuracy percentage
nb_classifier = MultinomialNB()
nb_classifier.fit(X_train_vectorized, y_train)

y_pred = nb_classifier.predict(X_test_vectorized)
acc_score = accuracy_score(y_test, y_pred) * 100

print(f"\nModel Accuracy Score: {acc_score:.2f}%\n")

# Step 5: Retrain on the entire dataset for optimal live performance
print("Performing final training on the complete dataset...")
X_full_vectorized = vectorizer.fit_transform(X)
final_model = MultinomialNB()
final_model.fit(X_full_vectorized, y)

# Save the optimized models
with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

with open('nb_model.pkl', 'wb') as f:
    pickle.dump(final_model, f)

print("Optimization complete. Models saved successfully.")