import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import pickle
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

class BlinkModelTrainer:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_map = {'DOT': 0, 'DASH': 1, 'NOISE': 2}
        self.reverse_label_map = {0: 'DOT', 1: 'DASH', 2: 'NOISE'}
        
        os.makedirs('app/data/processed', exist_ok=True)
        os.makedirs('app/data/models', exist_ok=True)
    
    def load_raw_data(self):
        """Load all JSON files from raw data directory"""
        print("="*60)
        print("📂 LOADING RAW DATA")
        print("="*60)
        all_samples = []
        
        raw_dir = 'app/data/raw'
        if not os.path.exists(raw_dir):
            raise FileNotFoundError(f"Directory '{raw_dir}' not found. Run data collection first!")
        
        json_files = [f for f in os.listdir(raw_dir) if f.endswith('.json')]
        
        if not json_files:
            raise FileNotFoundError(f"No JSON files found in '{raw_dir}'. Run data collection first!")
        
        print(f"\nFound {len(json_files)} data files:\n")
        
        for filename in json_files:
            filepath = os.path.join(raw_dir, filename)
            print(f"  📄 Loading: {filename}")
            with open(filepath, 'r') as f:
                session_data = json.load(f)
                
                # Debug: Show label distribution in this file
                labels_in_file = [sample.get('label', 'UNKNOWN') for sample in session_data]
                label_counts = {label: labels_in_file.count(label) for label in set(labels_in_file)}
                
                # Format label counts
                label_str = ", ".join([f"{k}: {v}" for k, v in sorted(label_counts.items())])
                print(f"     Labels: {label_str}")
                
                all_samples.extend(session_data)
        
        print(f"\n✓ Loaded {len(all_samples)} total samples from {len(json_files)} sessions")
        return all_samples
    
    def preprocess_data(self, samples):
        """Convert raw samples to model-ready format"""
        print("\n" + "="*60)
        print("⚙️  PREPROCESSING DATA")
        print("="*60)
        
        X = []
        y = []
        
        for sample in samples:
            # Pad or truncate EAR sequences to fixed length (60 frames = 2 seconds)
            ear_seq = sample['ear_sequence']
            target_length = 60
            
            if len(ear_seq) < target_length:
                # Pad with last value
                ear_seq = ear_seq + [ear_seq[-1]] * (target_length - len(ear_seq))
            else:
                # Truncate
                ear_seq = ear_seq[:target_length]
            
            X.append(ear_seq)
            y.append(self.label_map[sample['label']])
        
        X = np.array(X)
        y = np.array(y)
        
        # Find unique classes actually present in the data
        self.unique_classes = np.unique(y)
        self.num_classes = len(self.unique_classes)
        
        print(f"\n✓ Classes found: {[self.reverse_label_map[c] for c in self.unique_classes]}")
        
        # Reshape for LSTM: (samples, timesteps, features)
        X = X.reshape(X.shape[0], X.shape[1], 1)
        
        # One-hot encode labels (still use 3 classes for model compatibility)
        y = keras.utils.to_categorical(y, num_classes=3)
        
        print(f"✓ Data shape: {X.shape}")
        print(f"\n📊 Label distribution:")
        for label, idx in self.label_map.items():
            count = int(np.sum(y[:, idx]))
            percentage = (count / len(y) * 100) if len(y) > 0 else 0
            if count > 0:
                print(f"  {label:>5}: {count:>4} samples ({percentage:>5.1f}%)")
        
        # Check for missing classes
        missing_classes = []
        for label, idx in self.label_map.items():
            if np.sum(y[:, idx]) == 0:
                missing_classes.append(label)
        
        if missing_classes:
            print(f"\n⚠️  WARNING: Missing classes: {missing_classes}")
            print("  The model will train, but these classes will have 0% accuracy")
            print("  Recommendation: Collect data for missing classes!")
        
        # Check for class imbalance
        class_counts = [int(np.sum(y[:, idx])) for idx in range(3)]
        if max(class_counts) > 0 and min([c for c in class_counts if c > 0]) > 0:
            imbalance_ratio = max(class_counts) / min([c for c in class_counts if c > 0])
            if imbalance_ratio > 3:
                print(f"\n⚠️  WARNING: Class imbalance detected (ratio: {imbalance_ratio:.1f}:1)")
                print("  Consider collecting more data for underrepresented classes")
        
        return X, y
    
    def augment_data(self, X, y, augmentation_factor=2):
        """
        Augment training data to improve model robustness
        
        Techniques:
        - Add small Gaussian noise
        - Scale EAR values slightly
        - Time warping (stretch/compress sequences)
        """
        print("\n" + "="*60)
        print("🔄 DATA AUGMENTATION")
        print("="*60)
        
        X_aug = []
        y_aug = []
        
        for _ in range(augmentation_factor):
            for i in range(len(X)):
                seq = X[i].copy()
                
                # Random augmentation choice
                aug_type = np.random.randint(0, 3)
                
                if aug_type == 0:
                    # Add Gaussian noise (±5%)
                    noise = np.random.normal(0, 0.05, seq.shape)
                    seq = seq + noise
                    seq = np.clip(seq, 0, 1)  # Keep in valid range
                
                elif aug_type == 1:
                    # Scale EAR values (90%-110%)
                    scale = np.random.uniform(0.9, 1.1)
                    seq = seq * scale
                    seq = np.clip(seq, 0, 1)
                
                elif aug_type == 2:
                    # Time warping (stretch/compress by 10%)
                    factor = np.random.uniform(0.9, 1.1)
                    new_length = int(len(seq) * factor)
                    indices = np.linspace(0, len(seq)-1, new_length)
                    seq_interp = np.interp(indices, np.arange(len(seq)), seq.flatten())
                    
                    # Pad or truncate to original length
                    if len(seq_interp) < len(seq):
                        seq = np.pad(seq_interp, (0, len(seq) - len(seq_interp)), 
                                    mode='edge').reshape(-1, 1)
                    else:
                        seq = seq_interp[:len(seq)].reshape(-1, 1)
                
                X_aug.append(seq)
                y_aug.append(y[i])
        
        X_combined = np.vstack([X, np.array(X_aug)])
        y_combined = np.vstack([y, np.array(y_aug)])
        
        print(f"✓ Original samples: {len(X)}")
        print(f"✓ Augmented samples: {len(X_aug)}")
        print(f"✓ Total samples: {len(X_combined)}")
        
        return X_combined, y_combined
    
    def build_model(self, input_shape):
        """Build LSTM model for blink classification"""
        print("\n" + "="*60)
        print("🏗️  BUILDING MODEL")
        print("="*60)
        
        model = Sequential([
            LSTM(64, input_shape=input_shape, return_sequences=True),
            BatchNormalization(),
            Dropout(0.3),
            
            LSTM(32, return_sequences=False),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(16, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),
            
            Dense(3, activation='softmax')  # DOT, DASH, NOISE
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("\n✓ Model architecture:")
        model.summary()
        
        return model
    
    def cross_validate(self, X, y, k_folds=5):
        """
        Perform k-fold cross-validation to assess model stability
        """
        print("\n" + "="*60)
        print(f"🔄 {k_folds}-FOLD CROSS-VALIDATION")
        print("="*60)
        
        kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
        fold_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
            print(f"\n--- Fold {fold}/{k_folds} ---")
            
            X_train_fold = X[train_idx]
            X_val_fold = X[val_idx]
            y_train_fold = y[train_idx]
            y_val_fold = y[val_idx]
            
            # Build fresh model for this fold
            model = self.build_model((X_train_fold.shape[1], 1))
            
            # Train quietly
            history = model.fit(
                X_train_fold, y_train_fold,
                validation_data=(X_val_fold, y_val_fold),
                epochs=30,
                batch_size=16,
                verbose=0
            )
            
            # Evaluate
            _, acc = model.evaluate(X_val_fold, y_val_fold, verbose=0)
            fold_scores.append(acc)
            print(f"Fold {fold} Accuracy: {acc*100:.2f}%")
        
        print("\n" + "="*60)
        print("📊 CROSS-VALIDATION RESULTS")
        print("="*60)
        print(f"Mean Accuracy: {np.mean(fold_scores)*100:.2f}%")
        print(f"Std Deviation: {np.std(fold_scores)*100:.2f}%")
        print(f"Min Accuracy: {np.min(fold_scores)*100:.2f}%")
        print(f"Max Accuracy: {np.max(fold_scores)*100:.2f}%")
        
        if np.std(fold_scores) > 0.1:
            print("\n⚠️  High variance detected. Model may be unstable.")
            print("   Consider collecting more data or adjusting model architecture.")
        else:
            print("\n✅ Low variance - model appears stable across folds.")
        
        return fold_scores
    
    def plot_training_history(self, history):
        """Visualize training progress"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Accuracy plot
        axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
        axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
        axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Loss plot
        axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
        axes[1].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
        axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('app/data/models/training_history.png', dpi=150)
        print(f"📊 Training plot saved: data/models/training_history.png")
        plt.show(block=False)
        plt.pause(3)
        plt.close()
    
    def train(self, epochs=50, batch_size=32, use_augmentation=True, use_cv=False):
        """Complete training pipeline with enhancements"""
        
        # Load and preprocess
        samples = self.load_raw_data()
        X, y = self.preprocess_data(samples)
        
        # Optional: Cross-validation first
        if use_cv:
            cv_scores = self.cross_validate(X, y, k_folds=5)
        
        # Optional: Data augmentation
        if use_augmentation and len(X) < 200:
            aug_factor = max(1, 200 // len(X))  # Augment to reach ~200 samples
            X, y = self.augment_data(X, y, augmentation_factor=aug_factor)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=np.argmax(y, axis=1)
        )
        
        print("\n" + "="*60)
        print("📊 DATA SPLIT")
        print("="*60)
        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        # Build model
        self.model = self.build_model((X_train.shape[1], 1))
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        # Train
        print("\n" + "="*60)
        print("🚀 TRAINING MODEL")
        print("="*60)
        print(f"Epochs: {epochs}, Batch size: {batch_size}\n")
        
        history = self.model.fit(
            X_train, y_train,
            validation_split=0.15,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate
        print("\n" + "="*60)
        print("📈 EVALUATION")
        print("="*60)
        test_loss, test_acc = self.model.evaluate(X_test, y_test, verbose=0)
        print(f"\n✓ Test Loss: {test_loss:.4f}")
        print(f"✓ Test Accuracy: {test_acc*100:.2f}%")
        
        # Detailed metrics
        y_pred = self.model.predict(X_test, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(y_test, axis=1)
        
        # Get labels for only the classes that exist in test set
        test_unique_classes = np.unique(y_true_classes)
        active_labels = [self.reverse_label_map[c] for c in sorted(test_unique_classes)]
        
        print("\n" + "="*60)
        print("📋 CLASSIFICATION REPORT")
        print("="*60)
        print(f"(Classes present in test set: {', '.join(active_labels)})\n")
        
        try:
            report = classification_report(
                y_true_classes, 
                y_pred_classes,
                labels=list(test_unique_classes),
                target_names=active_labels,
                zero_division=0
            )
            print(report)
        except Exception as e:
            print(f"⚠️  Could not generate classification report: {e}")
        
        print("\n" + "="*60)
        print("🎯 CONFUSION MATRIX")
        print("="*60)
        try:
            cm = confusion_matrix(y_true_classes, y_pred_classes, labels=list(test_unique_classes))
            
            # Format confusion matrix nicely
            print("\n" + " " * 12 + "Predicted")
            header = " " * 8 + "  ".join([f"{label:>6}" for label in active_labels])
            print(header)
            print(" " * 8 + "-" * (len(active_labels) * 8))
            
            for i, label in enumerate(active_labels):
                row = f"Actual {label:>4}  " + "  ".join([f"{cm[i][j]:>6}" for j in range(len(active_labels))])
                print(row)
        except Exception as e:
            print(f"⚠️  Could not generate confusion matrix: {e}")
        
        # Per-class accuracy
        print("\n" + "="*60)
        print("📊 PER-CLASS ACCURACY")
        print("="*60)
        for class_idx in sorted(test_unique_classes):
            class_name = self.reverse_label_map[class_idx]
            mask = y_true_classes == class_idx
            if np.sum(mask) > 0:
                class_acc = np.mean(y_pred_classes[mask] == y_true_classes[mask])
                class_count = np.sum(mask)
                correct = np.sum(y_pred_classes[mask] == y_true_classes[mask])
                print(f"  {class_name:>5}: {class_acc*100:>6.2f}% ({correct}/{class_count} correct)")
        
        # Additional insights
        print("\n" + "="*60)
        print("🔍 MODEL PREDICTIONS DISTRIBUTION")
        print("="*60)
        for class_idx in range(3):
            class_name = self.reverse_label_map[class_idx]
            pred_count = np.sum(y_pred_classes == class_idx)
            true_count = np.sum(y_true_classes == class_idx)
            if true_count > 0 or pred_count > 0:
                print(f"  {class_name:>5}: {pred_count:>4} predicted, {true_count:>4} actual")
        
        # Training history summary
        print("\n" + "="*60)
        print("📈 TRAINING HISTORY")
        print("="*60)
        final_train_acc = history.history['accuracy'][-1]
        final_val_acc = history.history['val_accuracy'][-1]
        best_val_acc = max(history.history['val_accuracy'])
        print(f"  Final training accuracy   : {final_train_acc*100:.2f}%")
        print(f"  Final validation accuracy : {final_val_acc*100:.2f}%")
        print(f"  Best validation accuracy  : {best_val_acc*100:.2f}%")
        print(f"  Total epochs trained      : {len(history.history['accuracy'])}")
        
        # Overfitting check
        if final_train_acc - final_val_acc > 0.15:
            print("\n⚠️  Warning: Possible overfitting detected!")
            print("   Training accuracy is much higher than validation accuracy.")
            print("   Consider: collecting more data, adding dropout, or reducing model complexity.")
        
        # Save model
        self.save_model()
        
        # Save training history
        self.save_history(history)
        
        # Plot training history
        self.plot_training_history(history)
        
        return history
    
    def save_model(self):
        """Save trained model and metadata"""
        model_path = 'app/data/models/blink_classifier.h5'
        self.model.save(model_path)
        
        # Save label mappings
        metadata = {
            'label_map': self.label_map,
            'reverse_label_map': self.reverse_label_map,
            'unique_classes': self.unique_classes.tolist() if hasattr(self, 'unique_classes') else [0, 1, 2],
            'input_shape': [60, 1],
            'model_version': '1.0'
        }
        
        metadata_path = 'app/data/models/model_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print("\n" + "="*60)
        print("💾 MODEL SAVED")
        print("="*60)
        print(f"✓ Model: {model_path}")
        print(f"✓ Metadata: {metadata_path}")
    
    def save_history(self, history):
        """Save training history for later analysis"""
        history_path = 'app/data/models/training_history.json'
        
        history_dict = {
            'accuracy': [float(x) for x in history.history['accuracy']],
            'val_accuracy': [float(x) for x in history.history['val_accuracy']],
            'loss': [float(x) for x in history.history['loss']],
            'val_loss': [float(x) for x in history.history['val_loss']]
        }
        
        with open(history_path, 'w') as f:
            json.dump(history_dict, f, indent=2)
        
        print(f"✓ Training history: {history_path}")

# Main execution
if __name__ == "__main__":
    print("\n" + "="*60)
    print("🤖 BLINK CLASSIFIER TRAINING")
    print("="*60)
    
    trainer = BlinkModelTrainer()
    
    # Training options
    print("\n📋 Training Options:")
    print("  1. Quick training (default settings)")
    print("  2. Advanced training (with augmentation)")
    print("  3. Full training (augmentation + cross-validation)")
    
    choice = input("\nEnter choice (1/2/3, default=2): ").strip()
    
    if choice == '1':
        use_aug = False
        use_cv = False
    elif choice == '3':
        use_aug = True
        use_cv = True
    else:  # Default is 2
        use_aug = True
        use_cv = False
    
    try:
        # Train model with selected options
        print(f"\n🚀 Starting training...")
        print(f"   Augmentation: {'ON' if use_aug else 'OFF'}")
        print(f"   Cross-validation: {'ON' if use_cv else 'OFF'}")
        
        history = trainer.train(
            epochs=50, 
            batch_size=16,
            use_augmentation=use_aug,
            use_cv=use_cv
        )
        
        print("\n" + "="*60)
        print("✅ TRAINING COMPLETE!")
        print("="*60)
        print("\n🎯 Next Steps:")
        print("  1. Check model accuracy above")
        print("  2. If accuracy is low (<70%), collect more data")
        print("  3. Ensure all 3 classes (DOT, DASH, NOISE) have data")
        print("  4. Run main.py to use the trained model")
        print("\n📂 Files created:")
        print("  - app/data/models/blink_classifier.h5 (trained model)")
        print("  - app/data/models/model_metadata.json (model info)")
        print("  - app/data/models/training_history.json (training metrics)")
        print("  - app/data/models/training_history.png (training plots)")
        print("\n🚀 Model is ready for inference!")
        print("\n💡 To test the model, run: python main.py")
        print("   Choose option 3 (calibration + practice) for best results!")
        
    except FileNotFoundError as e:
        print("\n" + "="*60)
        print("❌ ERROR: DATA NOT FOUND")
        print("="*60)
        print(f"\n{e}")
        print("\n📋 Please collect data first:")
        print("  1. Run: python data_collection.py")
        print("  2. Select mode 1 (Complete dataset)")
        print("  3. Follow on-screen instructions")
        print("  4. Then run this training script again")
        
    except ValueError as e:
        print("\n" + "="*60)
        print("❌ ERROR: INVALID DATA")
        print("="*60)
        print(f"\n{e}")
        print("\n💡 Common issues:")
        print("  - Not enough samples (need at least 20 per class)")
        print("  - Missing one or more classes")
        print("  - Corrupted JSON files")
        print("\n🔧 Solution: Re-collect data using:")
        print("  python data_collection.py")
        
    except Exception as e:
        print("\n" + "="*60)
        print("❌ UNEXPECTED ERROR")
        print("="*60)
        print(f"\n{e}")
        import traceback
        print("\n📋 Full traceback:")
        traceback.print_exc()
        print("\n💡 If the error persists:")
        print("  1. Check your data files in data/raw/")
        print("  2. Ensure all JSON files are valid")
        print("  3. Try deleting old data and re-collecting")
        print("  4. Check that TensorFlow is installed correctly")