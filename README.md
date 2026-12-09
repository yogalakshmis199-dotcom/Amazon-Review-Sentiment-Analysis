# Amazon Product Review Sentiment Analysis

## Project Overview
This project analyzes Amazon product reviews and predicts whether a review expresses positive or negative sentiment using Machine Learning.

## Features
- Loads training and testing datasets.
- Cleans and preprocesses review text.
- Extracts text features using TF-IDF.
- Trains a Logistic Regression model.
- Evaluates model performance.
- Displays a confusion matrix.
- Generates a model performance chart.
- Predicts sentiment for new product reviews.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Machine Learning
- TF-IDF

## Project Structure

Amazon-Review-Sentiment-Analysis/
- datasets/
- output/
- sentiment_analysis.py
- README.md

## How to Run

1. Install the required libraries:

   pip install pandas numpy matplotlib scikit-learn

2. Place train.csv and test.csv inside the datasets folder.

3. Run the Python file:

   py sentiment_analysis.py

## Output
- Cleaned training and testing datasets.
- Confusion matrix visualization.
- Model performance chart.
- Sentiment prediction for new reviews.

## Machine Learning Algorithm
Logistic Regression

## Feature Extraction
TF-IDF (Term Frequency-Inverse Document Frequency)

## Conclusion
This project demonstrates how Machine Learning and Natural Language Processing can be used to analyze product reviews and predict customer sentiment.