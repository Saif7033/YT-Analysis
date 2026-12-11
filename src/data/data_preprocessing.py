# src/data/data_preprocessing.py
import numpy as np
import pandas as pd
import os
import re
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import logging

# logging configuration
logger = logging.getLogger('data_preprocessing')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

file_handler = logging.FileHandler('preprocessing_errors.log')
file_handler.setLevel('ERROR')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def ensure_nltk_data():
    """Download required NLTK corpora only if missing locally."""
    for resource, lookup_path in [("wordnet", "corpora/wordnet"), ("stopwords", "corpora/stopwords")]:
        try:
            nltk.data.find(lookup_path)
        except LookupError:
            nltk.download(resource, quiet=True)


def preprocess_comment(comment):
    """Apply preprocessing transformations to a comment."""

    try:
        if not isinstance(comment, str):
            return ""

        # Convert to lowercase
        comment = comment.lower()

        # Remove leading/trailing whitespaces
        comment = comment.strip()

        # Remove newline characters
        comment = re.sub(r'\n+', ' ', comment)

        # Handle common contractions BEFORE removing punctuation
        contractions = {
            "don't": "do not",
            "doesn't": "does not",
            "didn't": "did not",
            "isn't": "is not",
            "wasn't": "was not",
            "weren't": "were not",
            "can't": "can not",
            "couldn't": "could not",
            "won't": "will not",
            "wouldn't": "would not",
            "shouldn't": "should not",
            "haven't": "have not",
            "hasn't": "has not",
            "hadn't": "had not",
            "mustn't": "must not",
            "mightn't": "might not",
            "needn't": "need not"
        }

        for contraction, replacement in contractions.items():
            comment = comment.replace(contraction, replacement)

        # Remove non-alphanumeric characters, except punctuation
        comment = re.sub(r'[^A-Za-z0-9\s!?.,]', '', comment)

        # Remove stopwords but retain important sentiment words
        try:
            stop_words = set(stopwords.words('english')) - {'not', 'but', 'however', 'no', 'yet'}
            comment = ' '.join(word for word in comment.split() if word not in stop_words)
        except LookupError:
            comment = ' '.join(comment.split())

        # Lemmatize
        lemmatizer = WordNetLemmatizer()
        try:
            comment = ' '.join(lemmatizer.lemmatize(word) for word in comment.split())
        except LookupError:
            pass

        return comment

    except Exception as e:
        logger.error(f"Error in preprocessing comment: {e}")
        return comment


def normalize_text(df):
    """Apply preprocessing to the text data in the dataframe."""

    try:
        df['clean_comment'] = df['clean_comment'].apply(preprocess_comment)

        logger.debug('Text normalization completed')

        return df

    except Exception as e:
        logger.error(f"Error during text normalization: {e}")
        raise

def save_data(train_data: pd.DataFrame, test_data: pd.DataFrame, data_path: str) -> None:
    """Save the processed train and test datasets."""
    try:
        interim_data_path = os.path.join(data_path, 'interim')
        logger.debug(f"Creating directory {interim_data_path}")
        
        os.makedirs(interim_data_path, exist_ok=True)  # Ensure the directory is created
        logger.debug(f"Directory {interim_data_path} created or already exists")

        train_data.to_csv(os.path.join(interim_data_path, "train_processed.csv"), index=False)
        test_data.to_csv(os.path.join(interim_data_path, "test_processed.csv"), index=False)
        
        logger.debug(f"Processed data saved to {interim_data_path}")
    except Exception as e:
        logger.error(f"Error occurred while saving data: {e}")
        raise

def main():
    try:
        ensure_nltk_data()
        logger.debug("Starting data preprocessing...")
        
        # Fetch the data from data/raw
        train_data = pd.read_csv('./data/raw/train.csv')
        test_data = pd.read_csv('./data/raw/test.csv')
        logger.debug('Data loaded successfully')

        # Preprocess the data
        train_processed_data = normalize_text(train_data)
        test_processed_data = normalize_text(test_data)

        # Save the processed data
        save_data(train_processed_data, test_processed_data, data_path='./data')
    except Exception as e:
        logger.error('Failed to complete the data preprocessing process: %s', e)
        print(f"Error: {e}")

if __name__ == '__main__':
    main()