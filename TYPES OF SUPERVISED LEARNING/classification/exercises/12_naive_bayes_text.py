"""Exercise 12: classify short text messages using word counts."""

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

messages = [
    "free prize win now",
    "claim your free gift today",
    "limited offer click here",
    "urgent win a voucher",
    "are we meeting tomorrow",
    "please send the project notes",
    "lunch at noon sounds good",
    "can you review my report",
]
labels = ["spam", "spam", "spam", "spam", "ham", "ham", "ham", "ham"]

X_train, X_test, y_train, y_test = train_test_split(
    messages, labels, test_size=0.25, random_state=42, stratify=labels
)

# CountVectorizer turns text into a numeric count table; MultinomialNB learns
# word probabilities for each class.
model = make_pipeline(CountVectorizer(), MultinomialNB())
model.fit(X_train, y_train)

print("Test accuracy:", round(model.score(X_test, y_test), 3))
new_messages = ["free gift for you", "send the notes please"]
print("Predictions:", list(model.predict(new_messages)))
