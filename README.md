# 👁️ Blink-to-Morse Communication System

An advanced eye-blink controlled communication system using Computer Vision and Machine Learning to translate blinks into Morse code and text.

## 🌟 Features

### Core Functionality
- **Two Communication Modes:**
  - 🔤 **Custom Morse Mode**: Blink DOT/DASH to type any message
  - 💬 **Short Message Mode**: Quick-select pre-defined messages

### Enhanced Features (NEW!)
- 🎯 **Calibration Mode**: Personalized threshold calibration for accuracy
- 🎓 **Practice Mode**: Test ML accuracy before actual use
- 🤖 **ML Classification**: LSTM-based intelligent blink detection
- 🔊 **Audio Feedback**: Different sounds for DOT, DASH, and actions
- 📊 **Data Visualization**: Quality analysis of training data
- 🔄 **Data Augmentation**: Improved model robustness with limited data
- ✅ **Quality Validation**: Automatic detection of poor data collection

## 📋 Requirements

### System Requirements
- Python 3.8 or higher
- Webcam (720p or higher recommended)
- Windows (for `winsound` audio feedback)

### Python Dependencies
```bash
pip install opencv-python
pip install mediapipe
pip install numpy
pip install tensorflow
pip install scikit-learn
pip install matplotlib
pip install pyttsx3
```

## 📁 Project Structure

```
project/
├── check_setup.py                   # Setup verification script
├── run.ps1                          # Easy-run shortcut
├── app/
│   ├── main.py                      # Main application
│   ├── data_collection.py           # Data collection for ML training
│   ├── train_model.py               # Model training script
│   └── utils/
│       ├── blink_classifier.py      # ML classifier wrapper
│       ├── morse_utils.py           # Morse decoder
│       └── predictor.py             # Word prediction
├── app/data/
│   ├── raw/                         # Collected blink data
│   ├── models/                      # Trained ML models
│   └── calibration_config.json      # User calibration settings
└── README.md
```

## 🚀 Quick Start Guide

### Step 1: Data Collection (Required for ML)

```bash
python -m app.data_collection
```

**Follow the interactive prompts:**
1. Enter a user ID (e.g., "001")
2. Choose "Complete dataset" (option 1) - **Recommended**
3. Complete three 60-second sessions:
   - **DOT Session**: Perform quick, sharp blinks (50-60 blinks)
   - **DASH Session**: Perform slow, deliberate blinks (40-50 blinks)
   - **MIXED Session**: Random movements for noise detection

**Tips for Good Data:**
- ✅ Sit in well-lit area
- ✅ Keep face centered in camera
- ✅ Fully close eyes for each blink
- ✅ Follow timing instructions carefully
- ✅ Generate visualizations to check quality

### Step 2: Train the Model

```bash
python -m app.train_model
```

**Training Options:**
1. **Quick training**: Default settings (5 min)
2. **Advanced training**: With data augmentation (8 min) - **Recommended**
3. **Full training**: Augmentation + cross-validation (15 min)

**What to expect:**
- Training takes 5-15 minutes depending on options
- Target accuracy: **>80%** for good performance
- Training plots saved automatically

**If accuracy is low (<70%):**
- Collect more data (aim for 50+ samples per class)
- Ensure all 3 classes (DOT, DASH, NOISE) have data
- Check data visualizations for quality issues

### Step 3: Run the Application

```bash
python -m app.main
# OR run using Windows shortcut:
.\run.ps1
```

**First-time Setup (Recommended):**
1. Choose option **3**: "Run calibration + practice mode"
2. **Calibration** (~2 minutes):
   - Keep eyes open for 5 seconds
   - Keep eyes closed for 5 seconds
   - Perform 3 quick blinks (DOT)
   - Perform 3 long blinks (DASH)
3. **Practice Mode** (~3 minutes):
   - Test DOT, DASH, and random blinks
   - System shows accuracy feedback
4. System saves your calibration for future use

**Regular Usage:**
- Choose option **1**: "Use existing calibration"
- Keep eyes open for 5 seconds to activate
- Choose mode:
  - **1 blink** → Short Message Mode
  - **2 blinks** → Custom Morse Mode

## 🎮 How to Use

### Short Message Mode
1. **Quick blink**: Cycle through messages
2. **Hold 2.5s**: Select current message
3. **Hold 5s**: Exit to mode selection

**Available Messages:**
- Yes, No, Help, Thank you
- I am fine, Call doctor
- Water, Pain

### Custom Morse Mode

**Morse Code Basics:**
- **DOT (·)**: Quick blink (~0.2-0.3s)
- **DASH (─)**: Long blink (~0.5-1.0s)
- **Letter pause**: 1.2s silence
- **Word pause**: 3.0s silence

**Special Controls:**
- **Hold 5s**: Exit to mode selection

**Visual Aids:**
- Real-time EAR display
- ML classification confidence
- Morse code reference panel
- Word suggestions (auto-complete)

**Example - Typing "SOS":**
1. Blink: · · · (S)
2. Wait 1.2s
3. Blink: ─ ─ ─ (O)
4. Wait 1.2s
5. Blink: · · · (S)
6. Wait 3.0s (word complete)

## 🎯 Calibration Guide

### Why Calibrate?
Different users have different:
- Eye sizes and shapes
- Blink speeds
- Webcam setups
- Lighting conditions

Calibration personalizes the system for **maximum accuracy**.

### When to Recalibrate?
- First time using the system
- After changing webcam or lighting
- If accuracy drops
- When switching users

### Calibration Process
1. **EAR Threshold Calibration**:
   - Determines when eyes are "closed"
   - Measures both open and closed eye states
   - Calculates optimal threshold

2. **DOT/DASH Timing Calibration**:
   - Learns your natural blink speeds
   - Adapts to your quick vs. long blinks
   - Improves classification accuracy

## 📊 Understanding the Metrics

### Data Collection Metrics
- **Duration**: How long each blink lasted
- **Min EAR**: Lowest eye aspect ratio (how closed)
- **Label Distribution**: DOT/DASH/NOISE counts

**Good Data Characteristics:**
- DOT average: 0.2-0.3s
- DASH average: 0.5-1.0s
- Min EAR < 0.15 (full closure)
- Balanced class distribution

### Training Metrics
- **Accuracy**: % of correct classifications
  - **>90%**: Excellent
  - **80-90%**: Good
  - **70-80%**: Acceptable
  - **<70%**: Needs more data
  
- **Precision**: How many predicted DOT/DASH are correct
- **Recall**: How many actual DOT/DASH were detected
- **F1-Score**: Balance of precision and recall

## 🔧 Troubleshooting

### "No ML model found"
**Solution:** Run training first
```bash
python -m app.train_model
```

### Low ML Accuracy (<70%)
**Possible causes:**
1. Not enough training data
2. Poor data quality (lighting, face position)
3. Missing NOISE class samples

**Solutions:**
1. Collect more data (aim for 50+ per class)
2. Recalibrate with better lighting
3. Ensure MIXED session has varied movements
4. Generate visualizations to check data quality

### System Not Activating
**Check:**
- ✅ Camera is connected and working
- ✅ Face is visible and well-lit
- ✅ MediaPipe is detecting face (check console)
- ✅ Eyes are clearly visible (no glasses glare)

### Blinks Not Detected
**Solutions:**
1. Run calibration mode
2. Adjust lighting (avoid backlighting)
3. Move closer to camera
4. Blink more deliberately

### Wrong Classifications (DOT vs DASH)
**Solutions:**
1. Recalibrate timing thresholds
2. Exaggerate blink durations
3. Collect more training data
4. Check practice mode accuracy

## 🎨 Customization

### Adjust Timing Thresholds
Edit in `main.py`:
```python
EAR_THRESHOLD = 0.21      # Eye closure threshold
DOT_DASH_TIME = 0.38      # DOT vs DASH threshold
LETTER_PAUSE = 1.2        # Time between letters
WORD_PAUSE = 3.0          # Time between words
```

### Modify Short Messages
Edit in `main.py`:
```python
short_messages = [
    "Yes", "No", "Help", "Thank you",
    "I am fine", "Call doctor", "Water", "Pain"
]
```

### Change ML Model Architecture
Edit in `train_model.py` → `build_model()`:
- Adjust LSTM units (currently 64 → 32)
- Add/remove layers
- Modify dropout rates
- Change activation functions

### Adjust Data Augmentation
Edit in `train_model.py` → `augment_data()`:
- Noise level (currently ±5%)
- Scaling range (currently 90-110%)
- Time warping factor (currently ±10%)

## 📈 Performance Optimization

### For Better Accuracy
1. **Collect more data**: 50+ samples per class minimum
2. **Balanced dataset**: Equal DOT, DASH, NOISE samples
3. **Quality over quantity**: Good lighting, clear blinks
4. **Use calibration**: Personalized thresholds
5. **Practice mode**: Test before actual use

### For Faster Processing
1. **Lower camera resolution**: 640x480 instead of 1280x720
2. **Reduce buffer size**: 30 frames instead of 60
3. **Disable visualizations**: Comment out visualization code
4. **Use CPU-only TensorFlow**: If GPU causes lag

### For Better User Experience
1. **Adjust audio feedback**: Modify `winsound.Beep()` frequencies
2. **Customize UI colors**: Edit OpenCV `cv2.putText()` colors
3. **Add more shortcuts**: Implement gesture controls
4. **Enhance TTS**: Use different voice/speed settings

## 🧪 Advanced Features

### Cross-Validation
Test model stability across different data splits:
```bash
python -m app.train_model
# Choose option 3: Full training
```

### Data Visualization
Analyze data quality after collection:
```python
# In app/data_collection.py
collector.visualize_session_data(blinks, 'DOT')
```

**What to look for:**
- Bell curve in duration histogram
- Tight clustering in scatter plot
- Clear separation between DOT/DASH
- Low min EAR values (<0.15)

### Model Inspection
Check saved model details:
```python
import json
with open('app/data/models/model_metadata.json', 'r') as f:
    metadata = json.load(f)
    print(metadata)
```

## 🔬 Technical Details

### Eye Aspect Ratio (EAR)
Formula used to detect blinks:
```
EAR = (|p2 - p5| + |p3 - p6|) / (2 * |p1 - p4|)
```

Where p1-p6 are eye landmark points from MediaPipe.

**Typical values:**
- Open eye: ~0.25-0.35
- Closed eye: ~0.05-0.15
- Threshold: ~0.20-0.22 (varies by person)

### LSTM Model Architecture
```
Layer 1: LSTM(64) + BatchNorm + Dropout(0.3)
Layer 2: LSTM(32) + BatchNorm + Dropout(0.3)
Layer 3: Dense(16, relu) + BatchNorm + Dropout(0.2)
Output:  Dense(3, softmax) → [DOT, DASH, NOISE]
```

**Input:** Sequence of 60 EAR values (~2 seconds @ 30fps)
**Output:** Classification probabilities

### Classification Logic

**Without ML (Manual):**
```python
if duration < 0.38 seconds:
    → DOT
else:
    → DASH
```

**With ML (Intelligent):**
```python
sequence → LSTM → probabilities
if confidence > 0.7:
    use ML classification
else:
    fallback to manual
```

### State Machine Design
```
SYSTEM_OFF → (eyes open 5s) → MODE_SELECTION
MODE_SELECTION → (1 blink) → SHORT_MODE
MODE_SELECTION → (2 blinks) → CUSTOM_MODE
ANY_MODE → (hold 5s) → MODE_SELECTION
MODE_SELECTION → (hold 5s) → SYSTEM_OFF
```

## 📚 Code Documentation

### Key Classes

#### `VideoBlinkCollector` (app/data_collection.py)
- Records video sessions
- Extracts EAR timeline
- Detects and classifies blinks
- Validates data quality
- Generates visualizations

#### `BlinkModelTrainer` (app/train_model.py)
- Loads raw data
- Preprocesses sequences
- Augments data
- Trains LSTM model
- Evaluates performance
- Saves model and history

#### `BlinkClassifier` (blink_classifier.py)
- Loads trained model
- Buffers real-time EAR values
- Classifies blinks
- Returns confidence scores

#### `CalibrationManager` (app/main.py)
- Collects user-specific data
- Calculates optimal thresholds
- Saves/loads calibration
- Validates settings

#### `PracticeMode` (app/main.py)
- Interactive testing
- Real-time feedback
- Accuracy reporting
- Confidence building

### Key Functions

#### `eye_aspect_ratio()`
Calculates EAR from facial landmarks.

#### `extract_blinks_from_timeline()`
Detects blink events from continuous EAR stream.

#### `classify_blink()`
Determines if blink is DOT, DASH, or NOISE.

#### `validate_session_quality()`
Checks if collected data meets quality standards.

#### `augment_data()`
Generates synthetic training samples.

## 🎓 Morse Code Reference

### Letters
```
A .-    B -...  C -.-.  D -..   E .     F ..-.
G --.   H ....  I ..    J .---  K -.-   L .-..
M --    N -.    O ---   P .--.  Q --.-  R .-.
S ...   T -     U ..-   V ...-  W .--   X -..-
Y -.--  Z --..
```

### Numbers
```
1 .----  2 ..---  3 ...--  4 ....-  5 .....
6 -....  7 --...  8 ---..  9 ----.  0 -----
```

### Common Words
```
SOS:     ... --- ...
HELLO:   .... . .-.. .-.. ---
YES:     -.-- . ...
NO:      -. ---
OK:      --- -.-
```

## 🤝 Contributing

Feel free to enhance this project:
1. Add more short messages
2. Implement new gestures
3. Improve ML architecture
4. Add language support
5. Create mobile version

## 📄 License

This project is open source. Use freely for educational and assistive technology purposes.

## 🙏 Acknowledgments

- **MediaPipe**: Real-time face landmark detection
- **TensorFlow**: Machine learning framework
- **OpenCV**: Computer vision library
- **Morse Code**: Historical communication system

## 📞 Support

### Common Issues

**Q: Can I use this with glasses?**
A: Yes, but avoid glare. Anti-glare coating helps.

**Q: Does it work in low light?**
A: Best with good lighting. Minimum: desk lamp level.

**Q: How long does training take?**
A: 5-15 minutes depending on data size and options.

**Q: Can multiple people use it?**
A: Yes! Each user should calibrate separately.

**Q: Does it work on Mac/Linux?**
A: Yes, but replace `winsound` with `playsound` or `pygame`.

**Q: Can I use it for other applications?**
A: Absolutely! Adapt for gaming, accessibility, etc.

### Performance Benchmarks

**Recommended specs:**
- CPU: Intel i5 or equivalent
- RAM: 8GB minimum
- Camera: 720p @ 30fps
- Python: 3.8-3.11

**Typical performance:**
- Frame rate: 25-30 fps
- ML inference: <50ms
- End-to-end latency: <100ms
- Detection accuracy: 80-95%

## 🚦 Quick Command Reference

```bash
# Data collection
python -m app.data_collection

# Model training
python -m app.train_model

# Run application
python -m app.main
# OR run using Windows shortcut:
.\run.ps1

# Check Python version
python --version

# Install all dependencies
pip install -r requirements.txt

# Test camera
python -c "import cv2; print(cv2.VideoCapture(0).read())"

# Check TensorFlow
python -c "import tensorflow as tf; print(tf.__version__)"
```

## 📝 Version History

### v2.0 (Current)
- ✅ Added calibration mode
- ✅ Added practice mode
- ✅ Enhanced audio feedback
- ✅ Data quality validation
- ✅ Training visualizations
- ✅ Data augmentation
- ✅ Cross-validation support

### v1.0
- Basic blink detection
- Morse code translation
- ML classification
- Short message mode

## 🎯 Future Roadmap

- [ ] Mobile app version
- [ ] Cloud-based training
- [ ] Multi-language support
- [ ] Emoji support
- [ ] Voice command integration
- [ ] Gesture combinations
- [ ] Remote communication
- [ ] Medical integration

---