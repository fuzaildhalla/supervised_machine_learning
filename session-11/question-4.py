"""
Build text classification with fetch_20newsgroups(categories=['sci.space','rec.autos'], remove=('headers','footers','quotes')) for the train and test subsets, CountVectorizer(stop_words='english') fitted on the training texts only, and MultinomialNB. Report test accuracy, and print the predicted category for 3 sentences you write yourself.
"""

from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


categories = ["sci.space", "rec.autos"]
train_data = fetch_20newsgroups(subset="train", categories=categories, remove=("headers", "footers", "quotes"))
test_data = fetch_20newsgroups(subset="test", categories=categories, remove=("headers", "footers", "quotes"))

vectorizer = CountVectorizer(stop_words="english")
X_train = vectorizer.fit_transform(train_data.data)
X_test = vectorizer.transform(test_data.data)

model = MultinomialNB()
model.fit(X_train, train_data.target)

preds = model.predict(X_test)
print(f"Test accuracy: {accuracy_score(test_data.target, preds):.4f}")

sentences = [
    "NASA launched a new telescope into orbit around the Earth.",
    "My sedan needs new brake pads and an engine oil change.",
    "Astronauts walked outside the space station to repair the solar panel."
]
sent_preds = model.predict(vectorizer.transform(sentences))
for s, p in zip(sentences, sent_preds):
    print(f"{train_data.target_names[p]} -> {s}")
