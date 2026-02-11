from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import json
import os
import tempfile
import random
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')

app = Flask(__name__)
CORS(app)

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg', 'm4a'}

# Define 20 emotions hierarchy
EMOTIONS_HIERARCHY = {
    "primary": ["positive", "negative", "neutral"],
    "secondary": {
        "positive": ["happy", "joyful", "excited", "content", "hopeful", "proud", "grateful", "love"],
        "negative": ["sad", "angry", "fearful", "anxious", "disgusted", "ashamed", "lonely", "guilty"],
        "neutral": ["calm", "surprised", "curious", "bored"]
    },
    "all_emotions": [
        "happy", "joyful", "excited", "content", "hopeful", 
        "proud", "grateful", "love", "sad", "angry", 
        "fearful", "anxious", "disgusted", "ashamed", 
        "lonely", "guilty", "calm", "surprised", 
        "curious", "bored"
    ]
}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

class AdvancedTextPreprocessor:
    @staticmethod
    def preprocess(text):
        """Advanced text preprocessing"""
        if not text:
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove mentions and hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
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
        
        # Remove short tokens
        tokens = [token for token in tokens if len(token) > 2]
        
        return ' '.join(tokens)

class EnhancedTextEmotionPredictor:
    def __init__(self):
        self.emotions = EMOTIONS_HIERARCHY['all_emotions']
        
        # Enhanced keyword mapping with weights and context
        self.keyword_map = {
            'happy': {
                'words': ['happy', 'joy', 'glad', 'delighted', 'cheerful', 'pleased', 'content', 'bliss'],
                'weight': 0.3,
                'context_words': ['very', 'so', 'extremely', 'really']
            },
            'sad': {
                'words': ['sad', 'unhappy', 'depressed', 'miserable', 'sorrow', 'grief', 'tearful', 'heartbroken'],
                'weight': 0.3,
                'negators': ['not', "isn't", "aren't", "wasn't", "weren't"]
            },
            'angry': {
                'words': ['angry', 'mad', 'furious', 'irritated', 'annoyed', 'frustrated', 'rage', 'outraged'],
                'weight': 0.25,
                'intensifiers': ['very', 'extremely', 'really', 'so']
            },
            'fearful': {
                'words': ['scared', 'afraid', 'fear', 'terrified', 'frightened', 'panicked', 'anxious', 'worried'],
                'weight': 0.25,
                'context': ['of', 'about', 'that']
            },
            'anxious': {
                'words': ['anxious', 'nervous', 'worried', 'stressed', 'tense', 'uneasy', 'apprehensive', 'concerned'],
                'weight': 0.2
            },
            'excited': {
                'words': ['excited', 'thrilled', 'eager', 'enthusiastic', 'pumped', 'energized', 'anticipating'],
                'weight': 0.25,
                'context_words': ['about', 'for', 'to']
            },
            'love': {
                'words': ['love', 'adore', 'cherish', 'affection', 'fond', 'care', 'passion', 'romance'],
                'weight': 0.3
            },
            'surprised': {
                'words': ['surprised', 'amazed', 'shocked', 'astonished', 'astounded', 'stunned', 'bewildered'],
                'weight': 0.2
            },
            'calm': {
                'words': ['calm', 'peaceful', 'relaxed', 'serene', 'tranquil', 'quiet', 'still', 'composed'],
                'weight': 0.2
            },
            'bored': {
                'words': ['bored', 'uninterested', 'indifferent', 'apathetic', 'weary', 'tired', 'dull', 'tedious'],
                'weight': 0.15
            },
            'joyful': {
                'words': ['joyful', 'delighted', 'ecstatic', 'jubilant', 'elated', 'overjoyed', 'gleeful'],
                'weight': 0.25
            },
            'content': {
                'words': ['content', 'satisfied', 'pleased', 'fulfilled', 'gratified', 'comfortable', 'at ease'],
                'weight': 0.2
            },
            'hopeful': {
                'words': ['hopeful', 'optimistic', 'expectant', 'confident', 'positive', 'encouraged', 'upbeat'],
                'weight': 0.2
            },
            'proud': {
                'words': ['proud', 'accomplished', 'achievement', 'triumph', 'success', 'victory', 'honor'],
                'weight': 0.2
            },
            'grateful': {
                'words': ['grateful', 'thankful', 'appreciative', 'obliged', 'indebted', 'appreciation'],
                'weight': 0.2
            },
            'disgusted': {
                'words': ['disgusted', 'revolted', 'sickened', 'repulsed', 'nauseated', 'horrified', 'appalled'],
                'weight': 0.2
            },
            'ashamed': {
                'words': ['ashamed', 'embarrassed', 'humiliated', 'mortified', 'sheepish', 'guilty', 'remorseful'],
                'weight': 0.2
            },
            'lonely': {
                'words': ['lonely', 'alone', 'isolated', 'solitary', 'lonesome', 'forsaken', 'abandoned'],
                'weight': 0.2
            },
            'guilty': {
                'words': ['guilty', 'remorseful', 'regretful', 'contrite', 'sorry', 'apologetic', 'penitent'],
                'weight': 0.2
            },
            'curious': {
                'words': ['curious', 'inquisitive', 'interested', 'intrigued', 'fascinated', 'eager', 'questioning'],
                'weight': 0.15
            }
        }
        
        # Load or create TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
        
        # Enhanced emotion patterns
        self.emotion_patterns = {
            'happy': r'\b(?:very\s+)?(?:happy|joyful|glad|delighted)\b',
            'sad': r'\b(?:feeling\s+)?(?:sad|unhappy|depressed|miserable)\b',
            'angry': r'\b(?:so|very|extremely)\s+(?:angry|mad|furious)\b',
            'love': r'\b(?:i\s+)?love\s+(?:you|it|this|that|everything)\b'
        }
    
    def extract_features(self, text):
        """Extract features from text"""
        features = {}
        text_lower = text.lower()
        words = text_lower.split()
        
        # Word count features
        features['word_count'] = len(words)
        features['char_count'] = len(text)
        
        # Emotion word counts
        for emotion, data in self.keyword_map.items():
            count = sum(1 for word in data['words'] if word in text_lower)
            features[f'{emotion}_count'] = count
        
        # Sentiment indicators
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['uppercase_ratio'] = sum(1 for c in text if c.isupper()) / max(1, len(text))
        
        # Negation handling
        negation_words = ['not', "don't", "can't", "won't", "isn't", "aren't", "wasn't", "weren't"]
        features['negation_count'] = sum(1 for word in negation_words if word in text_lower)
        
        return features
    
    def predict_with_keywords(self, text):
        """Improved keyword-based prediction with context"""
        text_lower = text.lower()
        words = text_lower.split()
        scores = {emotion: 0.01 for emotion in self.emotions}
        
        # Check for each emotion
        for emotion, data in self.keyword_map.items():
            base_score = 0
            
            # Check for emotion words
            for keyword in data['words']:
                if keyword in text_lower:
                    base_score += data['weight']
                    
                    # Check for intensifiers
                    if 'intensifiers' in data:
                        for i, word in enumerate(words):
                            if word == keyword and i > 0:
                                if words[i-1] in data['intensifiers']:
                                    base_score += 0.1
                    
                    # Check for context words
                    if 'context_words' in data:
                        for i, word in enumerate(words):
                            if word == keyword and i < len(words) - 1:
                                if words[i+1] in data['context_words']:
                                    base_score += 0.05
            
            # Check for negators (e.g., "not happy")
            if 'negators' in data:
                for i, word in enumerate(words):
                    if word in data['words'] and i > 0:
                        if words[i-1] in data['negators']:
                            base_score -= 0.2  # Reduce score for negated emotions
            
            scores[emotion] += max(0, base_score)
        
        # Pattern matching
        for emotion, pattern in self.emotion_patterns.items():
            if re.search(pattern, text_lower, re.IGNORECASE):
                scores[emotion] += 0.15
        
        # Sentence structure analysis
        if text_lower.startswith('i feel') or text_lower.startswith('i am feeling'):
            # Extract emotion after "I feel"
            feeling_part = text_lower.split('feel')[-1].strip() if 'feel' in text_lower else ''
            if feeling_part:
                for emotion in self.emotions:
                    if emotion in feeling_part:
                        scores[emotion] += 0.2
        
        # Check for contradictory statements
        if 'but' in text_lower or 'however' in text_lower or 'although' in text_lower:
            # Reduce scores for mixed emotions
            for emotion in scores:
                scores[emotion] *= 0.8
        
        # Normalize scores
        total = sum(scores.values())
        if total > 0:
            scores = {k: v/total for k, v in scores.items()}
        
        return scores
    
    def predict_with_ml(self, text):
        """Machine learning based prediction (placeholder for actual model)"""
        # This would use a trained model in production
        # For now, we'll enhance the keyword approach
        
        preprocessed = AdvancedTextPreprocessor.preprocess(text)
        features = self.extract_features(text)
        
        # Start with keyword scores
        scores = self.predict_with_keywords(text)
        
        # Adjust based on features
        if features['exclamation_count'] > 2:
            # More exclamations → likely stronger emotions
            for emotion in ['excited', 'happy', 'angry', 'surprised']:
                if emotion in scores:
                    scores[emotion] *= 1.2
        
        if features['question_count'] > 1:
            # More questions → likely curious or anxious
            scores['curious'] = scores.get('curious', 0) * 1.3
            scores['anxious'] = scores.get('anxious', 0) * 1.2
        
        if features['negation_count'] > 0:
            # Negations present
            scores['sad'] = scores.get('sad', 0) * 1.1
            scores['angry'] = scores.get('angry', 0) * 1.1
        
        # Re-normalize
        total = sum(scores.values())
        if total > 0:
            scores = {k: v/total for k, v in scores.items()}
        
        return scores
    
    def predict(self, text):
        """Main prediction method"""
        return self.predict_with_ml(text)

class AudioEmotionPredictor:
    def __init__(self):
        self.emotions = EMOTIONS_HIERARCHY['all_emotions']
    
    def predict(self, file_path=None):
        """Mock audio emotion prediction"""
        if file_path and os.path.exists(file_path):
            try:
                file_size = os.path.getsize(file_path)
                np.random.seed(file_size % 10000)
            except:
                np.random.seed(42)
        else:
            np.random.seed(42)
        
        # Create more realistic distribution
        base_probs = np.random.dirichlet(np.ones(len(self.emotions)) * 0.5)
        
        # Common emotions in speech
        common_weights = {
            'calm': 0.3, 'happy': 0.2, 'content': 0.15,
            'excited': 0.1, 'anxious': 0.1, 'sad': 0.05
        }
        
        for emotion, weight in common_weights.items():
            if emotion in self.emotions:
                idx = self.emotions.index(emotion)
                base_probs[idx] += weight
        
        # Normalize
        base_probs = base_probs / base_probs.sum()
        
        return dict(zip(self.emotions, base_probs))

# Initialize predictors
print("Initializing enhanced emotion predictors...")
text_predictor = EnhancedTextEmotionPredictor()
audio_predictor = AudioEmotionPredictor()
print("Predictors initialized successfully!")

@app.route('/')
def home():
    return jsonify({
        "message": "Enhanced Emotion Detection API",
        "version": "2.0.0",
        "endpoints": {
            "/predict/text": "POST - Analyze text emotion",
            "/predict/audio": "POST - Analyze audio emotion",
            "/predict/both": "POST - Analyze both text and audio",
            "/emotions": "GET - Get emotion hierarchy"
        }
    })

@app.route('/emotions', methods=['GET'])
def get_emotions():
    """Return the complete emotion hierarchy"""
    return jsonify(EMOTIONS_HIERARCHY)

@app.route('/predict/text', methods=['POST'])
def predict_text():
    """Predict emotion from text input"""
    try:
        data = request.json
        if not data or 'text' not in data:
            return jsonify({'error': 'No text provided'}), 400
        
        text = data['text']
        
        if not text.strip():
            return jsonify({'error': 'Text is empty'}), 400
        
        print(f"Analyzing text: {text[:100]}...")
        
        # Predict emotions
        emotion_scores = text_predictor.predict(text)
        
        # Debug output
        print(f"Raw scores: {sorted(emotion_scores.items(), key=lambda x: x[1], reverse=True)[:3]}")
        
        # Ensure all emotions are present
        full_output = {emotion: 0.0 for emotion in EMOTIONS_HIERARCHY['all_emotions']}
        full_output.update(emotion_scores)
        
        # Calculate primary categories
        primary_scores = {
            "positive": sum(full_output[emo] for emo in EMOTIONS_HIERARCHY['secondary']['positive']),
            "negative": sum(full_output[emo] for emo in EMOTIONS_HIERARCHY['secondary']['negative']),
            "neutral": sum(full_output[emo] for emo in EMOTIONS_HIERARCHY['secondary']['neutral'])
        }
        
        # Normalize primary scores
        total = sum(primary_scores.values())
        if total > 0:
            primary_scores = {k: v/total for k, v in primary_scores.items()}
        
        # Find dominant emotion
        dominant_emotion = max(full_output.items(), key=lambda x: x[1])
        
        response = {
            'text': text,
            'predictions': full_output,
            'primary_emotions': primary_scores,
            'dominant_emotion': dominant_emotion[0],
            'dominant_score': float(dominant_emotion[1]),
            'analysis': {
                'word_count': len(text.split()),
                'has_negation': any(word in text.lower() for word in ['not', "don't", "can't"]),
                'has_intensifier': any(word in text.lower() for word in ['very', 'so', 'extremely', 'really'])
            }
        }
        
        return jsonify(response)
    
    except Exception as e:
        print(f"Error in predict_text: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/predict/audio', methods=['POST'])
def predict_audio():
    """Predict emotion from audio file"""
    try:
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400
        
        audio_file = request.files['audio']
        
        if audio_file.filename == '':
            return jsonify({'error': 'No selected file'}), 400
        
        if not allowed_file(audio_file.filename):
            return jsonify({'error': 'File type not allowed'}), 400
        
        # Save temporary file
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
        audio_file.save(temp_file.name)
        
        # Predict using audio predictor
        emotion_scores = audio_predictor.predict(temp_file.name)
        
        # Clean up temp file
        os.unlink(temp_file.name)
        
        # Ensure all emotions are present
        full_output = {emotion: 0.0 for emotion in EMOTIONS_HIERARCHY['all_emotions']}
        full_output.update(emotion_scores)
        
        # Calculate primary categories
        primary_scores = {
            "positive": sum(full_output[emo] for emo in EMOTIONS_HIERARCHY['secondary']['positive']),
            "negative": sum(full_output[emo] for emo in EMOTIONS_HIERARCHY['secondary']['negative']),
            "neutral": sum(full_output[emo] for emo in EMOTIONS_HIERARCHY['secondary']['neutral'])
        }
        
        # Normalize
        total = sum(primary_scores.values())
        if total > 0:
            primary_scores = {k: v/total for k, v in primary_scores.items()}
        
        response = {
            'filename': audio_file.filename,
            'predictions': full_output,
            'primary_emotions': primary_scores,
            'dominant_emotion': max(full_output.items(), key=lambda x: x[1])[0]
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting Enhanced Emotion Detection API...")
    print("Server running on http://localhost:5000")
    print("Press Ctrl+C to stop")
    app.run(debug=True, host='0.0.0.0', port=5000)
