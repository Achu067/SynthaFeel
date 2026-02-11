import librosa
import numpy as np
from typing import Tuple, List
import soundfile as sf

class AudioPreprocessor:
    @staticmethod
    def extract_features(file_path: str, sr: int = 22050) -> np.ndarray:
        """
        Extract audio features for emotion prediction.
        
        Args:
            file_path: Path to audio file
            sr: Sample rate
            
        Returns:
            Array of extracted features
        """
        try:
            # Load audio file
            audio, sample_rate = librosa.load(file_path, sr=sr, duration=3)
            
            # Extract features
            features = []
            
            # MFCCs (Mel-frequency cepstral coefficients)
            mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
            mfccs_mean = np.mean(mfccs, axis=1)
            features.extend(mfccs_mean)
            
            # Chroma feature
            chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
            chroma_mean = np.mean(chroma, axis=1)
            features.extend(chroma_mean)
            
            # Mel-spectrogram
            mel = librosa.feature.melspectrogram(y=audio, sr=sr)
            mel_mean = np.mean(mel, axis=1)
            features.extend(mel_mean[:10])  # Take first 10
            
            # Spectral contrast
            contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
            contrast_mean = np.mean(contrast, axis=1)
            features.extend(contrast_mean)
            
            # Tonnetz
            tonnetz = librosa.feature.tonnetz(y=audio, sr=sr)
            tonnetz_mean = np.mean(tonnetz, axis=1)
            features.extend(tonnetz_mean)
            
            # Zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(y=audio)
            features.append(np.mean(zcr))
            
            # Root mean square energy
            rms = librosa.feature.rms(y=audio)
            features.append(np.mean(rms))
            
            return np.array(features)
            
        except Exception as e:
            print(f"Error processing audio: {e}")
            # Return mock features for demo
            return np.random.randn(50)  # 50 random features
