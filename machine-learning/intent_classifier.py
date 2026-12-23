from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Step 1: Create training data
messages = [
    "What is my account balance",
    "How much money is in my account",
    "Check my savings balance",
    "Show my checking account balance",

    "How do I apply for a loan",
    "I need a personal loan",
    "What are the loan requirements",
    "Can I get an auto loan",

    "Someone used my account without permission",
    "I see an unauthorized transaction",
    "Report a fraudulent transaction",
    "I noticed suspicious activity",

    "My debit card is not working",
    "I lost my credit card",
    "How do I replace my card",
    "Activate my new debit card"
]

# Step 2: Create corresponding labels
labels = [
    "BALANCE", "BALANCE", "BALANCE", "BALANCE",
    "LOAN", "LOAN", "LOAN", "LOAN",
    "FRAUD", "FRAUD", "FRAUD", "FRAUD",
    "CARD", "CARD", "CARD", "CARD"
]

# Step 3: Create the machine learning pipeline
model = Pipeline([
    ("vectorizer", CountVectorizer()),
    ("classifier", MultinomialNB())
])

# Step 4: Train the model
model.fit(messages, labels)

# Step 5: Predict new messages
new_messages = [
    "I want to apply for a personal loan",
    "My debit card is lost",
    "Check my account balance",
    "Report a suspicious transaction",
    "I need a new loan"
]

predictions = model.predict(new_messages)

# Step 6: Display results
for message, prediction in zip(new_messages, predictions):
    print(f"Message: {message}")
    print(f"Intent: {prediction}")
    print("-" * 40)

message = ["I lost my debit card"]

probabilities = model.predict_proba(message)[0]

categories = model.classes_

for category, probability in zip(categories, probabilities):
    print(f"{category}: {probability:.2%}")