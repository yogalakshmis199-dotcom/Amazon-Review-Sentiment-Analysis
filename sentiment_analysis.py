import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Create Output Folder
os.makedirs("output", exist_ok=True)


# =====================================
# 1. LOAD DATASET
# =====================================

train_df = pd.read_csv("datasets/train.csv")
test_df = pd.read_csv("datasets/test.csv")

print("\n========== TRAINING DATA ==========")
print(train_df.head())

print("\n========== TESTING DATA ==========")
print(test_df.head())

print("\n========== TRAIN DATA INFORMATION ==========")
train_df.info()

print("\n========== COLUMN NAMES ==========")
print(train_df.columns)

print("\n========== SENTIMENT DISTRIBUTION ==========")
print(train_df["label"].value_counts())

print("\nTraining Dataset Shape:", train_df.shape)
print("Testing Dataset Shape:", test_df.shape)


# =====================================
# 2. TEXT DATA CLEANING
# =====================================

print("\n========== TEXT DATA CLEANING ==========")

print("Training Missing Values:")
print(train_df.isnull().sum())

print("\nTesting Missing Values:")
print(test_df.isnull().sum())

train_df = train_df.dropna(
    subset=["review_text", "label"]
).copy()

test_df = test_df.dropna(
    subset=["review_text", "label"]
).copy()


def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


train_df["cleaned_text"] = train_df["review_text"].apply(clean_text)
test_df["cleaned_text"] = test_df["review_text"].apply(clean_text)

print("\n========== CLEANED REVIEWS ==========")
print(train_df[["review_text", "cleaned_text"]].head())

train_df.to_csv("output/cleaned_train.csv", index=False)
test_df.to_csv("output/cleaned_test.csv", index=False)

print("\nText Cleaning Completed Successfully!")


# =====================================
# 3. TF-IDF FEATURE EXTRACTION
# =====================================

print("\n========== TF-IDF FEATURE EXTRACTION ==========")

vectorizer = TfidfVectorizer(max_features=5000)

X_train = vectorizer.fit_transform(train_df["cleaned_text"])
X_test = vectorizer.transform(test_df["cleaned_text"])

y_train = train_df["label"]
y_test = test_df["label"]

print("Training Features Shape:", X_train.shape)
print("Testing Features Shape:", X_test.shape)

print("\nTF-IDF Feature Extraction Completed Successfully!")


# =====================================
# 4. MACHINE LEARNING MODEL TRAINING
# =====================================

print("\n========== MODEL TRAINING ==========")

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("Model Training Completed Successfully!")

y_pred = model.predict(X_test)


# =====================================
# 5. MODEL EVALUATION
# =====================================

accuracy = accuracy_score(y_test, y_pred)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)

print("\n========== MODEL EVALUATION ==========")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("F1 Score:", round(f1, 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)


# =====================================
# 6. CONFUSION MATRIX VISUALIZATION
# =====================================

print("\n========== CONFUSION MATRIX GRAPH ==========")

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    cmap="Blues"
)

plt.title("Amazon Review Sentiment - Confusion Matrix")
plt.tight_layout()

plt.savefig("output/confusion_matrix.png")

plt.show()


# =====================================
# 7. MODEL PERFORMANCE CHART
# =====================================

print("\n========== MODEL PERFORMANCE CHART ==========")

metrics = ["Accuracy", "F1 Score"]

values = [
    accuracy * 100,
    f1 * 100
]

plt.figure(figsize=(7, 5))

plt.bar(metrics, values)

plt.title("Sentiment Analysis Model Performance")
plt.ylabel("Score (%)")
plt.ylim(0, 100)

for i, value in enumerate(values):
    plt.text(
        i,
        value + 1,
        f"{value:.2f}%",
        ha="center"
    )

plt.tight_layout()

plt.savefig("output/model_performance.png")

plt.show()


# =====================================
# 8. NEW REVIEW SENTIMENT PREDICTION
# =====================================

print("\n========== AMAZON REVIEW SENTIMENT PREDICTION ==========")

while True:

    user_review = input(
        "\nEnter a product review (or type 'exit' to stop): "
    )

    if user_review.lower() == "exit":

        print("Thank you for using Sentiment Analyzer!")
        break

    cleaned_review = clean_text(user_review)

    review_vector = vectorizer.transform([cleaned_review])

    prediction = model.predict(review_vector)[0]

    print("\nReview:", user_review)

    print("Predicted Sentiment:", str(prediction).upper())


# =====================================
# PROJECT COMPLETED
# =====================================

print("\nAmazon Review Sentiment Analysis Completed!")
print("Check the output folder for generated files.")