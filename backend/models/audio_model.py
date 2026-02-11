import numpy as np
import joblib
import librosa
from typing import Dict, List
import json

class AudioEmotionPredictor:
    def __init__(self, model_path='trained_models/audio_model'):
        """
        Initialize audio emotion predictor.
        For demo purposes, we'll use a mock model.
        """
        self.emotions = [
            "happy", "joyful", "excited", "content", "hopeful", 
            "proud", "grateful", "love", "sad", "angry", 
            "fearful", "anxious", "disgusted", "ashamed", 
            "lonely", "guilty", "calm", "surprised", 
            "curious", "bored"
        ]
        
        # Load model files if available
        try:
            self.model = joblib.load(f'{model_path}/audio_classifier.pkl')
            self.scaler = joblib.load(f'{model_path}/scaler.pkl')
            self.model_loaded = True
            print("Audio model loaded successfully")
        except:
            self.model_loaded = False
            print("Using mock audio model")
    
    def predict(self, features: np.ndarray) -> Dict[str, float]:
        """
        Predict emotion probabilities from audio features.
        
        Args:
            features: Extracted audio features array
            
        Returns:
            Dictionary of emotion probabilities
        """
        if self.model_loaded:
            # Scale features
            features_scaled = self.scaler.transform(features.reshape(1, -1))
            # Predict
            probabilities = self.model.predict_proba(features_scaled)[0]
            return dict(zip(self.emotions, probabilities))
        else:
            # Mock prediction for demo
            return self._mock_predict()
    
    def _mock_predict(self) -> Dict[str, float]:
        """Generate mock predictions for demo purposes"""
        # Generate random probabilities (with some bias)
        np.random.seed(hash(str(self.emotions)) % 10000)
        
        # Base random probabilities
        probs = np.random.dirichlet(np.ones(len(self.emotions)) * 0.5)
        
        # Add some bias for common emotions
        emotion_indices = {emo: i for i, emo in enumerate(self.emotions)}
        
        # Increase probability of common emotions
        common_emotions = ["happy", "sad", "calm", "angry"]
        for emo in common_emotions:
            if emo in emotion_indices:
                idx = emotion_indices[emo]
                probs[idx] += 0.1
        
        # Normalize
        probs = probs / probs.sum()
        
        return dict(zip(self.emotions, probs))
