import re
import string
from typing import List
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')

class TextPreprocessor:
    @staticmethod
    def preprocess(text: str) -> str:
        """
        Preprocess text for emotion analysis.
        
        Args:
            text: Raw input text
            
        Returns:
            Preprocessed text
        """
        if not text:
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove numbers
        text = re.sub(r'\d+', '', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords
        stop_words = set(stopwords.words('english'))
        tokens = [token for token in tokens if token not in stop_words]
        
        # Lemmatize
        lemmatizer = WordNetLemmatizer()
        tokens = [lemmatizer.lemmatize(token) for token in tokens]
        
        # Join back to string
        return ' '.join(tokens)
    
    @staticmethod
    def extract_emotion_keywords(text: str, emotion_dict: dict) -> dict:
        """
        Extract keywords related to emotions.
        
        Args:
            text: Input text
            emotion_dict: Dictionary mapping emotions to keywords
            
        Returns:
            Dictionary of emotion keyword counts
        """
        text_lower = text.lower()
        emotion_counts = {}
        
        for emotion, keywords in emotion_dict.items():
            count = sum(1 for keyword in keywords if keyword in text_lower)
            emotion_counts[emotion] = count
        
        return emotion_counts
