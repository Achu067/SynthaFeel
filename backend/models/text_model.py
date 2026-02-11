import numpy as np
import joblib
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import Dict, List
import json

class TextEmotionPredictor:
    def __init__(self, model_path='trained_models/text_model'):
        """
        Initialize text emotion predictor.
        For demo purposes, we'll use a mock model.
        In production, load your actual trained model.
        """
        self.emotions = [
            "happy", "joyful", "excited", "content", "hopeful", 
            "proud", "grateful", "love", "sad", "angry", 
            "fearful", "anxious", "disgusted", "ashamed", 
            "lonely", "guilty", "calm", "surprised", 
            "curious", "bored"
        ]
        
        # Keywords for each emotion (simple rule-based approach for demo)
        self.emotion_keywords = {
            "happy": ["happy", "good", "great", "wonderful", "fantastic", "amazing"],
            "sad": ["sad", "unhappy", "depressed", "miserable", "cry", "tears"],
            "angry": ["angry", "mad", "furious", "annoyed", "irritated", "rage"],
            # Add more keywords for other emotions...
        }
        
        # Load model files if available
        try:
            self.model = joblib.load(f'{model_path}/classifier.pkl')
            self.vectorizer = joblib.load(f'{model_path}/vectorizer.pkl')
            self.model_loaded = True
            print("Text model loaded successfully")
        except:
            self.model_loaded = False
            print("Using mock text model")
    
    def predict(self, text: str) -> Dict[str, float]:
        """
        Predict emotion probabilities from text.
        
        Args:
            text: Input text string
            
        Returns:
            Dictionary of emotion probabilities
        """
        if self.model_loaded:
            # Use actual model
            X = self.vectorizer.transform([text])
            probabilities = self.model.predict_proba(X)[0]
            return dict(zip(self.emotions, probabilities))
        else:
            # Mock prediction for demo
            return self._mock_predict(text)
    
    def _mock_predict(self, text: str) -> Dict[str, float]:
        """Generate mock predictions for demo purposes"""
        # Base probabilities (neutral bias)
        probs = {emotion: 0.01 for emotion in self.emotions}
        
        text_lower = text.lower()
        
        # Rule-based scoring
        if "happy" in text_lower or "good" in text_lower:
            probs["happy"] += 0.3
            probs["joyful"] += 0.2
        if "sad" in text_lower or "bad" in text_lower:
            probs["sad"] += 0.3
            probs["lonely"] += 0.1
        if "angry" in text_lower or "mad" in text_lower:
            probs["angry"] += 0.3
            probs["disgusted"] += 0.1
        if "love" in text_lower or "heart" in text_lower:
            probs["love"] += 0.3
            probs["happy"] += 0.2
        if "scared" in text_lower or "fear" in text_lower:
            probs["fearful"] += 0.3
            probs["anxious"] += 0.2
        if "excited" in text_lower or "wow" in text_lower:
            probs["excited"] += 0.3
            probs["surprised"] += 0.1
        
        # Normalize to sum to 1
        total = sum(probs.values())
        if total > 0:
            probs = {k: v/total for k, v in probs.items()}
        
        return probs
