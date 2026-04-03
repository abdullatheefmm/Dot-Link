import numpy as np
import tensorflow as tf
from collections import deque
import json
import os

class BlinkClassifier:
    """Real-time blink classification using trained LSTM model"""
    
    def __init__(self, model_path='app/data/models/blink_classifier.h5', 
                 metadata_path='app/data/models/model_metadata.json',
                 buffer_size=60):
        """
        Initialize the blink classifier
        
        Args:
            model_path: Path to trained model
            metadata_path: Path to model metadata
            buffer_size: Number of frames to buffer (should match training)
        """
        self.buffer_size = buffer_size
        self.ear_buffer = deque(maxlen=buffer_size)
        self.enabled = False
        self.model = None
        self.label_map = None
        
        # Try to load model
        if os.path.exists(model_path) and os.path.exists(metadata_path):
            try:
                self.model = tf.keras.models.load_model(model_path)
                
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                    self.label_map = metadata['reverse_label_map']
                
                self.enabled = True
                print(f"✓ ML Classifier loaded: {model_path}")
            except Exception as e:
                print(f"⚠️  Could not load ML model: {e}")
                print("   Falling back to manual threshold detection")
        else:
            print("⚠️  ML model not found. Using manual threshold detection.")
            print(f"   Expected: {model_path}")
            print("   Run: python train_model.py")
    
    def add_ear_value(self, ear):
        """Add EAR value to buffer"""
        self.ear_buffer.append(ear)
    
    def reset_buffer(self):
        """Clear the buffer"""
        self.ear_buffer.clear()
    
    def classify_blink(self, ear_threshold=0.21):
        """
        Classify the current blink in buffer
        
        Returns:
            dict with 'class' and 'confidence', or None if not enough data
        """
        if not self.enabled or self.model is None:
            return None
        
        # Need enough data
        if len(self.ear_buffer) < 3:
            return None
        
        # Check if this looks like a blink (EAR went below threshold)
        min_ear = min(self.ear_buffer)
        if min_ear > ear_threshold:
            return None  # Eyes never closed enough
        
        # Prepare sequence for model
        sequence = list(self.ear_buffer)
        
        # Pad or truncate to buffer_size
        if len(sequence) < self.buffer_size:
            # Pad with last value
            sequence = sequence + [sequence[-1]] * (self.buffer_size - len(sequence))
        else:
            # Truncate
            sequence = sequence[:self.buffer_size]
        
        # Reshape for model: (1, timesteps, features)
        X = np.array(sequence).reshape(1, self.buffer_size, 1)
        
        # Predict
        predictions = self.model.predict(X, verbose=0)[0]
        
        # Get class and confidence
        class_idx = int(np.argmax(predictions))
        confidence = float(predictions[class_idx])
        class_name = self.label_map[str(class_idx)]
        
        return {
            'class': class_name,
            'confidence': confidence,
            'all_probs': {
                self.label_map[str(i)]: float(predictions[i]) 
                for i in range(len(predictions))
            }
        }
    
    def get_buffer_info(self):
        """Get information about current buffer state"""
        if len(self.ear_buffer) == 0:
            return None
        
        return {
            'size': len(self.ear_buffer),
            'min': float(min(self.ear_buffer)),
            'max': float(max(self.ear_buffer)),
            'mean': float(np.mean(self.ear_buffer)),
            'current': float(self.ear_buffer[-1]) if self.ear_buffer else None
        }