import pickle
import json
import random

# Load model and vectorizer
model = pickle.load(open('model/chatbot_model.pkl','rb'))
vectorizer = pickle.load(open('model/vectorizer.pkl','rb'))

# Load intents
with open('data/intents.json') as file:
    data = json.load(file)

def get_response(user_input):
    X = vectorizer.transform([user_input])
    tag = model.predict(X)[0]

    for intent in data['intents']:
        if intent['tag'] == tag:
            return random.choice(intent['responses'])




while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break
    response = get_response(user_input)
    print("Bot:", response)

