import pickle

model = pickle.load(open("model.pkl","rb"))
vectorizer = pickle.load(open("vectorizer.pkl","rb"))

resume = input("Paste Resume:\n")

data = vectorizer.transform([resume])

prediction = model.predict(data)

print("Predicted Category:", prediction[0])