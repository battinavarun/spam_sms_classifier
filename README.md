# Spam SMS Classifier

A Machine Learning project that classifies SMS messages as either "Spam" or "Ham" (legitimate) using a Naive Bayes classifier.

## 🚀 Features

- **Text Preprocessing**: Cleans and normalizes text data (removes special characters, converts to lowercase).
- **Vectorization**: Uses `CountVectorizer` to convert text into numerical features.
- **Model**: Implements `MultinomialNB` (Naive Bayes) for efficient text classification.
- **Persistence**: Saves the trained model and vectorizer (`spam_model.pkl`, `vectorizer.pkl`) for faster future predictions.
- **Interactive Mode**: Allows users to input custom messages and get real-time predictions with confidence scores.

## 📋 Requirements

- Python 3.x
- pandas
- scikit-learn
- joblib

See `requirements.txt` for specific versions.

## 🛠️ Installation

1.  **Clone the repository** (if applicable) or download the project files.
2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## 📖 Usage

1.  **Run the prediction script**:
    ```bash
    python predict.py
    ```
    *Note: On the first run, the script will train the model using `spam.csv` and save the artifacts. On subsequent runs, it can load the saved model (if logic is added to check for existence, otherwise it retrains).*

2.  **Interactive Prediction**:
    The script will prompt you to enter a message:
    ```text
    Enter message (or 'quit'): 
    ```
    Type your message and hit Enter to see if it's SPAM or HAM.

    Type `quit` to exit.

## 📂 Project Structure

- `predict.py`: Main script for training and prediction.
- `spam.csv`: Dataset containing SMS messages labeled as spam or ham.
- `requirements.txt`: List of Python dependencies.
- `spam_model.pkl`: Saved trained model (generated after running `predict.py`).
- `vectorizer.pkl`: Saved vectorizer (generated after running `predict.py`).
