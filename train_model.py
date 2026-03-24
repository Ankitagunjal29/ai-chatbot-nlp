print("Running file.....")

import json
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
with open('data/intents.json') as file:
    data = json.load(file)

patterns = []
tags = []

# Extract patterns and tags
for intent in data['intents']:
    for pattern in intent['patterns']:
        patterns.append(pattern)
        tags.append(intent['tag'])

# Convert text to numbers
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(patterns)

# Train model
model = LogisticRegression()
model.fit(X, tags)

# Save model and vectorizer
pickle.dump(model, open('model/chatbot_model.pkl','wb'))
pickle.dump(vectorizer, open('model/vectorizer.pkl','wb'))

print("Model trained successfully!")