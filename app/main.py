import sys
import os
# Ensure root directory is in sys.path so 'app' module imports work when running directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import mediapipe as mp
import time
import pyttsx3
import difflib
import winsound
import threading
import numpy as np
import json

from app.utils.morse_utils import MorseDecoder
from app.utils.predictor import WordPredictor
from app.utils.blink_classifier import BlinkClassifier


# ===============================
# Setup
# ===============================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
blink_classifier = BlinkClassifier()

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def eye_aspect_ratio(landmarks, eye_indices, w, h):
    p1 = (int(landmarks[eye_indices[0]].x * w), int(landmarks[eye_indices[0]].y * h))
    p2 = (int(landmarks[eye_indices[1]].x * w), int(landmarks[eye_indices[1]].y * h))
    p3 = (int(landmarks[eye_indices[2]].x * w), int(landmarks[eye_indices[2]].y * h))
    p4 = (int(landmarks[eye_indices[3]].x * w), int(landmarks[eye_indices[3]].y * h))
    p5 = (int(landmarks[eye_indices[4]].x * w), int(landmarks[eye_indices[4]].y * h))
    p6 = (int(landmarks[eye_indices[5]].x * w), int(landmarks[eye_indices[5]].y * h))

    ear = (abs(p2[1] - p5[1]) + abs(p3[1] - p6[1])) / (2.0 * abs(p1[0] - p4[0]) + 1e-6)
    return ear

# ===============================
# Thread-safe TTS wrapper
# ===============================
class TTSManager:
    def __init__(self):
        self.engine = pyttsx3.init()
        self.lock = threading.Lock()
        
    def speak(self, text, wait=True):
        """Thread-safe speech with optional async"""
        def _speak():
            with self.lock:
                self.engine.say(text)
                self.engine.runAndWait()
        
        if wait:
            _speak()
        else:
            threading.Thread(target=_speak, daemon=True).start()

# ===============================
# Calibration Manager
# ===============================
class CalibrationManager:
    def __init__(self):
        self.config_file = 'app/data/calibration_config.json'
        self.ear_threshold = 0.21
        self.dot_dash_time = 0.38
        self.load_config()
    
    def load_config(self):
        """Load saved calibration config"""
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    config = json.load(f)
                    self.ear_threshold = config.get('ear_threshold', 0.21)
                    self.dot_dash_time = config.get('dot_dash_time', 0.38)
                print(f"✓ Loaded calibration: EAR={self.ear_threshold:.3f}, DOT/DASH={self.dot_dash_time:.2f}s")
            except Exception as e:
                print(f"⚠️  Could not load calibration: {e}")
    
    def save_config(self):
        """Save calibration config"""
        os.makedirs('data', exist_ok=True)
        config = {
            'ear_threshold': self.ear_threshold,
            'dot_dash_time': self.dot_dash_time
        }
        with open(self.config_file, 'w') as f:
            json.dump(config, f, indent=2)
        print(f"✓ Calibration saved: {self.config_file}")
    
    def calibrate(self, cap, face_mesh, tts):
        """Interactive calibration process"""
        print("\n" + "="*60)
        print("🎯 CALIBRATION MODE")
        print("="*60)
        tts.speak("Starting calibration. Follow the instructions on screen.")
        
        # Step 1: Calibrate EAR threshold
        print("\nStep 1: Calibrating eye closure threshold...")
        tts.speak("Step 1. Look at the camera with eyes fully open.")
        time.sleep(2)
        
        open_ear_values = []
        closed_ear_values = []
        
        # Collect open eye samples
        print("Collecting open eye samples (5 seconds)...")
        tts.speak("Keep your eyes open for 5 seconds.")
        start_time = time.time()
        
        while time.time() - start_time < 5:
            ret, frame = cap.read()
            if not ret:
                continue
            
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)
            
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
                right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
                ear = (left_ear + right_ear) / 2.0
                open_ear_values.append(ear)
                
                # Visual feedback
                remaining = 5 - (time.time() - start_time)
                cv2.putText(frame, "Keep eyes OPEN", (w//2 - 150, h//2 - 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
                cv2.putText(frame, f"{remaining:.1f}s remaining", (w//2 - 120, h//2 + 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
                cv2.putText(frame, f"EAR: {ear:.3f}", (w//2 - 80, h//2 + 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            
            cv2.imshow("Calibration", frame)
            cv2.waitKey(1)
        
        # Collect closed eye samples
        print("Collecting closed eye samples...")
        tts.speak("Now close your eyes and hold for 5 seconds.")
        time.sleep(1)
        
        start_time = time.time()
        while time.time() - start_time < 5:
            ret, frame = cap.read()
            if not ret:
                continue
            
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)
            
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
                right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
                ear = (left_ear + right_ear) / 2.0
                closed_ear_values.append(ear)
                
                # Visual feedback
                remaining = 5 - (time.time() - start_time)
                cv2.putText(frame, "Keep eyes CLOSED", (w//2 - 170, h//2 - 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                cv2.putText(frame, f"{remaining:.1f}s remaining", (w//2 - 120, h//2 + 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
                cv2.putText(frame, f"EAR: {ear:.3f}", (w//2 - 80, h//2 + 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            
            cv2.imshow("Calibration", frame)
            cv2.waitKey(1)
        
        # Calculate optimal threshold
        if open_ear_values and closed_ear_values:
            avg_open = np.mean(open_ear_values)
            avg_closed = np.mean(closed_ear_values)
            self.ear_threshold = (avg_open + avg_closed) / 2.0
            
            print(f"\n✓ Average OPEN EAR: {avg_open:.3f}")
            print(f"✓ Average CLOSED EAR: {avg_closed:.3f}")
            print(f"✓ Calculated threshold: {self.ear_threshold:.3f}")
            tts.speak(f"Threshold calibrated to {self.ear_threshold:.2f}")
        
        time.sleep(1)
        
        # Step 2: Calibrate DOT/DASH timing
        print("\nStep 2: Calibrating DOT/DASH timing...")
        tts.speak("Step 2. Perform 3 quick blinks for DOT, then 3 long blinks for DASH.")
        
        blink_durations = []
        blink_types = []
        blink_count = 0
        target_blinks = 6
        
        instruction_phase = "DOT"  # Start with DOT
        blink_start = None
        
        while blink_count < target_blinks:
            ret, frame = cap.read()
            if not ret:
                continue
            
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)
            
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
                right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
                ear = (left_ear + right_ear) / 2.0
                
                # Detect blinks
                if ear < self.ear_threshold:
                    if blink_start is None:
                        blink_start = time.time()
                else:
                    if blink_start is not None:
                        duration = time.time() - blink_start
                        if duration > 0.1:  # Valid blink
                            blink_durations.append(duration)
                            blink_types.append(instruction_phase)
                            blink_count += 1
                            
                            # Play feedback sound
                            winsound.Beep(800 if instruction_phase == "DOT" else 400, 100)
                            
                            print(f"Blink {blink_count}/{target_blinks}: {duration:.2f}s ({instruction_phase})")
                            
                            # Switch to DASH after 3 DOTs
                            if blink_count == 3:
                                instruction_phase = "DASH"
                                tts.speak("Good. Now perform 3 long blinks for DASH.", wait=False)
                        
                        blink_start = None
                
                # Visual feedback
                color = (0, 255, 0) if instruction_phase == "DOT" else (255, 100, 0)
                cv2.putText(frame, f"Perform {instruction_phase} blinks", (w//2 - 200, h//2 - 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
                cv2.putText(frame, f"Progress: {blink_count}/{target_blinks}", (w//2 - 120, h//2 + 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                cv2.putText(frame, f"EAR: {ear:.3f}", (w//2 - 80, h//2 + 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            
            cv2.imshow("Calibration", frame)
            cv2.waitKey(1)
        
        # Calculate optimal DOT/DASH threshold
        dot_durations = [blink_durations[i] for i in range(len(blink_durations)) if blink_types[i] == "DOT"]
        dash_durations = [blink_durations[i] for i in range(len(blink_durations)) if blink_types[i] == "DASH"]
        
        if dot_durations and dash_durations:
            avg_dot = np.mean(dot_durations)
            avg_dash = np.mean(dash_durations)
            self.dot_dash_time = (avg_dot + avg_dash) / 2.0
            
            print(f"\n✓ Average DOT duration: {avg_dot:.3f}s")
            print(f"✓ Average DASH duration: {avg_dash:.3f}s")
            print(f"✓ Calculated DOT/DASH threshold: {self.dot_dash_time:.3f}s")
            tts.speak(f"Timing calibrated to {self.dot_dash_time:.2f} seconds")
        
        # Save configuration
        self.save_config()
        
        print("\n" + "="*60)
        print("✅ CALIBRATION COMPLETE!")
        print("="*60)
        tts.speak("Calibration complete. Starting main system.")
        time.sleep(2)
        
        return self.ear_threshold, self.dot_dash_time

# ===============================
# Practice Mode
# ===============================
class PracticeMode:
    def __init__(self, cap, face_mesh, tts, calibration, blink_classifier):
        self.cap = cap
        self.face_mesh = face_mesh
        self.tts = tts
        self.calibration = calibration
        self.blink_classifier = blink_classifier
        self.practice_complete = False
    
    def run_practice(self):
        """Interactive practice mode to test ML accuracy"""
        print("\n" + "="*60)
        print("🎓 PRACTICE MODE")
        print("="*60)
        
        if not self.blink_classifier.enabled:
            print("⚠️  ML classifier not available. Skipping practice mode.")
            self.tts.speak("ML classifier not available. Skipping practice.")
            return
        
        self.tts.speak("Practice mode. Follow the prompts to test the system.")
        
        exercises = [
            ("DOT", 3, "Quick blinks"),
            ("DASH", 3, "Long blinks"),
            ("MIXED", 3, "Random blinks")
        ]
        
        results = []
        
        for blink_type, count, description in exercises:
            print(f"\n--- {description.upper()} ---")
            self.tts.speak(f"Practice {description}. Perform {count} {blink_type} blinks.")
            time.sleep(2)
            
            detected = 0
            attempts = 0
            
            blink_start = None
            blink_state = "IDLE"
            blink_ear_sequence = []
            
            while detected < count and attempts < count * 2:
                ret, frame = self.cap.read()
                if not ret:
                    continue
                
                h, w, _ = frame.shape
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results_fm = self.face_mesh.process(rgb_frame)
                
                if results_fm.multi_face_landmarks:
                    landmarks = results_fm.multi_face_landmarks[0].landmark
                    left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
                    right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
                    ear = (left_ear + right_ear) / 2.0
                    
                    # Blink detection state machine
                    if ear < self.calibration.ear_threshold:
                        if blink_state == "IDLE":
                            blink_state = "CLOSING"
                            blink_start = time.time()
                            blink_ear_sequence = [ear]
                        else:
                            blink_ear_sequence.append(ear)
                    else:
                        if blink_state == "CLOSING" and blink_start:
                            blink_ear_sequence.append(ear)
                            duration = time.time() - blink_start
                            
                            # Classify with ML
                            for ear_val in blink_ear_sequence:
                                self.blink_classifier.add_ear_value(ear_val)
                            
                            result = self.blink_classifier.classify_blink()
                            self.blink_classifier.reset_buffer()
                            
                            if result:
                                predicted = result['class']
                                confidence = result['confidence']
                                
                                # Check if correct
                                is_correct = predicted == blink_type or (blink_type == "MIXED")
                                
                                if is_correct or blink_type == "MIXED":
                                    detected += 1
                                    winsound.Beep(1200, 150)  # Success sound
                                    print(f"✓ Detected {predicted} ({confidence:.2%} confidence)")
                                else:
                                    winsound.Beep(400, 200)  # Error sound
                                    print(f"✗ Expected {blink_type}, got {predicted} ({confidence:.2%})")
                                
                                results.append({
                                    'expected': blink_type,
                                    'predicted': predicted,
                                    'confidence': confidence,
                                    'duration': duration
                                })
                            
                            attempts += 1
                            blink_state = "IDLE"
                            blink_ear_sequence = []
                    
                    # Visual feedback
                    color = (0, 255, 0) if blink_type == "DOT" else (255, 100, 0) if blink_type == "DASH" else (100, 100, 255)
                    cv2.putText(frame, f"Practice: {description}", (w//2 - 180, h//2 - 50),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
                    cv2.putText(frame, f"Progress: {detected}/{count}", (w//2 - 120, h//2 + 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                    
                    if blink_state == "CLOSING":
                        cv2.putText(frame, "BLINKING...", (w//2 - 100, h//2 + 80),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                
                cv2.imshow("Practice Mode", frame)
                cv2.waitKey(1)
        
        # Show results summary
        print("\n" + "="*60)
        print("📊 PRACTICE RESULTS")
        print("="*60)
        
        if results:
            correct = sum(1 for r in results if r['expected'] == r['predicted'] or r['expected'] == 'MIXED')
            accuracy = (correct / len(results)) * 100
            avg_confidence = np.mean([r['confidence'] for r in results])
            
            print(f"Accuracy: {accuracy:.1f}% ({correct}/{len(results)})")
            print(f"Average Confidence: {avg_confidence:.2%}")
            
            if accuracy >= 80:
                print("\n✅ Great! System is working well.")
                self.tts.speak(f"Practice complete. Accuracy: {accuracy:.0f} percent. Ready to use.")
            elif accuracy >= 60:
                print("\n⚠️  System is working but may need improvement.")
                self.tts.speak(f"Practice complete. Accuracy: {accuracy:.0f} percent. Consider recalibrating.")
            else:
                print("\n❌ Low accuracy. Consider recalibrating or collecting more training data.")
                self.tts.speak("Low accuracy detected. Consider recalibrating the system.")
        
        time.sleep(2)
        self.practice_complete = True

# ===============================
# Morse code dictionary
# ===============================
MORSE_DICT = {
    'A': '.-',    'B': '-...',  'C': '-.-.', 'D': '-..', 'E': '.',
    'F': '..-.',  'G': '--.',   'H': '....', 'I': '..',  'J': '.---',
    'K': '-.-',   'L': '.-..',  'M': '--',   'N': '-.',  'O': '---',
    'P': '.--.',  'Q': '--.-',  'R': '.-.',  'S': '...', 'T': '-',
    'U': '..-',   'V': '...-',  'W': '.--',  'X': '-..-', 'Y': '-.--',
    'Z': '--..',
    '1': '.----', '2': '..---', '3': '...--', '4': '....-', '5': '.....',
    '6': '-....', '7': '--...', '8': '---..', '9': '----.', '0': '-----',
    ' ': ' '
}

# ===============================
# Helper function to draw progress bar
# ===============================
def draw_progress_bar(frame, x, y, width, height, progress, color=(0, 255, 0), bg_color=(100, 100, 100)):
    """Draw a progress bar for visual feedback"""
    cv2.rectangle(frame, (x, y), (x + width, y + height), bg_color, 2)
    fill_width = int(width * min(progress, 1.0))
    if fill_width > 0:
        cv2.rectangle(frame, (x+2, y+2), (x + fill_width-2, y + height-2), color, -1)

# ===============================
# Initialize tools
# ===============================
decoder = MorseDecoder()
predictor = WordPredictor()
tts = TTSManager()
calibration = CalibrationManager()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Ask user for calibration
print("\n" + "="*60)
print("🎬 BLINK→MORSE COMMUNICATION SYSTEM")
print("="*60)
print("\nOptions:")
print("  1. Use existing calibration")
print("  2. Run calibration wizard")
print("  3. Run calibration + practice mode")

choice = input("\nEnter choice (1/2/3, default=1): ").strip()

if choice == '2':
    EAR_THRESHOLD, DOT_DASH_TIME = calibration.calibrate(cap, face_mesh, tts)
elif choice == '3':
    EAR_THRESHOLD, DOT_DASH_TIME = calibration.calibrate(cap, face_mesh, tts)
    practice = PracticeMode(cap, face_mesh, tts, calibration, blink_classifier)
    practice.run_practice()
else:
    EAR_THRESHOLD = calibration.ear_threshold
    DOT_DASH_TIME = calibration.dot_dash_time
    print(f"Using saved calibration: EAR={EAR_THRESHOLD:.3f}, DOT/DASH={DOT_DASH_TIME:.2f}s")

# Timing thresholds
LETTER_PAUSE = 1.2
WORD_PAUSE = 3.0
HOLD_TO_EXIT = 5.0
SHORT_MSG_SELECT_TIME = 2.5
MODE_SELECTION_WAIT = 2.0
SYSTEM_START_TIME = 5.0

# State variables
blink_start = None
last_blink_time = time.time()
current_morse = ""
decoded_text = ""

# Blink detection state machine
blink_state = "IDLE"  # IDLE, CLOSING, CLOSED
blink_ear_sequence = []
blink_seq_start_time = None

# Delete & confirmation states
delete_letter_prompt = False
delete_word_prompt = False
blink_count = 0
prompt_start = None

# Prediction state
prediction_active = False
predictions = []
prediction_start = None

# System control states
system_active = False
awaiting_mode_selection = False
mode = None
no_activity_start = time.time()

# Short messages
short_messages = ["Yes", "No", "Help", "Thank you", "I am fine", "Call doctor", "Water", "Pain"]
short_index = 0
short_selection_active = False
short_hold_start = None

# Hold-to-exit state
eyes_closed_start = None
hold_action_triggered = False
last_mode_selection_blink_count = 0
last_mode_blink_time = None

# Voice feedback flags
system_start_announced = False
mode_selection_announced = False

# Stability tracking for system activation
stability_start_time = None

# ML classification display
last_ml_result = None
ml_result_time = None

print("\nStarting Blink→Morse Communication System")
print("System is OFF. Keep your eyes open for 5 seconds to start.")
tts.speak("System ready. Keep eyes open for 5 seconds to activate.")

# ===============================
# Main loop
# ===============================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
        right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
        ear = (left_ear + right_ear) / 2.0
        
        # ===============================
        # Hold-to-exit detection (5 seconds) - ALWAYS SHOW AT TOP CENTER WHEN EYES CLOSED
        # ===============================
        if ear < EAR_THRESHOLD:
            if eyes_closed_start is None:
                eyes_closed_start = time.time()
                hold_action_triggered = False
            
            hold_duration = time.time() - eyes_closed_start
            
            # Draw hold-to-back bar at TOP CENTER
            progress = hold_duration / HOLD_TO_EXIT
            bar_width = 300
            bar_x = (w - bar_width) // 2
            bar_y = 20
            
            cv2.putText(frame, "Hold to go back", (bar_x + 70, bar_y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 0), 2)
            draw_progress_bar(frame, bar_x, bar_y, bar_width, 20, progress, (255, 100, 0))
            
            # Trigger action once when threshold reached
            if hold_duration >= HOLD_TO_EXIT and not hold_action_triggered:
                hold_action_triggered = True
                winsound.Beep(600, 300)  # Exit sound
                
                if mode == "short":
                    mode = None
                    awaiting_mode_selection = True
                    short_selection_active = False
                    blink_count = 0
                    last_mode_selection_blink_count = 0
                    mode_selection_announced = False
                    tts.speak("Exiting short message mode.")
                elif mode == "custom":
                    mode = None
                    awaiting_mode_selection = True
                    blink_count = 0
                    last_mode_selection_blink_count = 0
                    mode_selection_announced = False
                    blink_classifier.reset_buffer()
                    blink_state = "IDLE"
                    tts.speak("Exiting custom message mode.")
                elif awaiting_mode_selection:
                    system_active = False
                    awaiting_mode_selection = False
                    no_activity_start = time.time()
                    stability_start_time = None
                    blink_count = 0
                    system_start_announced = False
                    mode_selection_announced = False
                    tts.speak("System deactivated.")
        else:
            eyes_closed_start = None
            hold_action_triggered = False

        # ===============================
        # System activation
        # ===============================
        if not system_active:
            eyes_open = ear > EAR_THRESHOLD
            
            if eyes_open:
                if stability_start_time is None:
                    stability_start_time = time.time()
                
                elapsed = time.time() - stability_start_time
                
                # Show activation progress at CENTER
                progress = elapsed / SYSTEM_START_TIME
                bar_width = 400
                bar_x = (w - bar_width) // 2
                bar_y = (h // 2) - 30
                
                cv2.putText(frame, "Keep eyes open to activate", (bar_x + 50, bar_y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                draw_progress_bar(frame, bar_x, bar_y, bar_width, 25, progress, (0, 255, 0))
                
                if elapsed > SYSTEM_START_TIME and not system_start_announced:
                    system_active = True
                    awaiting_mode_selection = True
                    blink_count = 0
                    system_start_announced = True
                    stability_start_time = None
                    winsound.Beep(1000, 200)  # Activation sound
                    tts.speak("System activated. One blink for short message, two blinks for custom message.")
            else:
                stability_start_time = None

        # ===============================
        # Mode selection
        # ===============================
        elif awaiting_mode_selection and not hold_action_triggered:
            if not mode_selection_announced:
                mode_selection_announced = True
            
            if ear < EAR_THRESHOLD:
                if blink_start is None:
                    blink_start = time.time()
            else:
                if blink_start is not None:
                    blink_duration = time.time() - blink_start
                    blink_start = None
                    
                    if blink_duration < 0.8:
                        last_mode_selection_blink_count += 1
                        last_mode_blink_time = time.time()
                        winsound.Beep(800, 100)  # Blink registered sound

            if last_mode_blink_time is not None:
                time_since_blink = time.time() - last_mode_blink_time
                
                if time_since_blink >= MODE_SELECTION_WAIT:
                    if last_mode_selection_blink_count == 1:
                        mode = "short"
                        awaiting_mode_selection = False
                        short_selection_active = True
                        short_index = 0
                        winsound.Beep(1200, 300)
                        tts.speak(f"Short message mode. Current: {short_messages[short_index]}")
                    elif last_mode_selection_blink_count >= 2:
                        mode = "custom"
                        awaiting_mode_selection = False
                        blink_classifier.reset_buffer()
                        blink_state = "IDLE"
                        winsound.Beep(1000, 300)
                        tts.speak("Custom message mode. Start blinking Morse code.")
                    
                    last_mode_selection_blink_count = 0
                    last_mode_blink_time = None

        # ===============================
        # Short Message Mode
        # ===============================
        elif mode == "short" and short_selection_active and not hold_action_triggered:
            if ear < EAR_THRESHOLD:
                if blink_start is None:
                    blink_start = time.time()
                    short_hold_start = time.time()
            else:
                if blink_start is not None:
                    blink_duration = time.time() - blink_start
                    blink_start = None
                    
                    if blink_duration < 0.5:
                        short_index = (short_index + 1) % len(short_messages)
                        winsound.Beep(800, 100)  # Navigation sound
                        tts.speak(short_messages[short_index], wait=False)
                        short_hold_start = None
                    elif blink_duration >= SHORT_MSG_SELECT_TIME and blink_duration < HOLD_TO_EXIT:
                        selected_msg = short_messages[short_index]
                        decoded_text += selected_msg + " "
                        winsound.Beep(1200, 400)  # Selection sound
                        tts.speak(f"Selected: {selected_msg}")
                        short_hold_start = None

            if short_hold_start is not None:
                hold_duration = time.time() - short_hold_start
                if hold_duration >= SHORT_MSG_SELECT_TIME:
                    cv2.putText(frame, "SELECTING...", (w//2 - 120, h//2),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

            cv2.rectangle(frame, (20, h - 120), (w - 20, h - 20), (50, 50, 50), -1)
            cv2.putText(frame, f"Message: {short_messages[short_index]}", 
                       (40, h - 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            cv2.putText(frame, "Quick blink: Next | Hold 2.5s: Select | Hold 5s: Exit",
                       (40, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
            
            if decoded_text:
                cv2.putText(frame, f"Sent: {decoded_text}", (40, h - 150),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 255, 100), 2)

        # ===============================
        # Custom Message Mode (WITH ENHANCED ML INTEGRATION)
        # ===============================
        elif mode == "custom" and not hold_action_triggered:
            # State machine for blink detection
            if ear < EAR_THRESHOLD:
                if blink_state == "IDLE":
                    blink_state = "CLOSING"
                    blink_seq_start_time = time.time()
                    blink_ear_sequence = [ear]
                    blink_start = time.time()
                elif blink_state == "CLOSING":
                    blink_ear_sequence.append(ear)
                    blink_state = "CLOSED"
                else:  # CLOSED
                    blink_ear_sequence.append(ear)
            else:
                if blink_state == "CLOSED":
                    # Blink just completed - classify it now!
                    blink_ear_sequence.append(ear)
                    blink_duration = time.time() - blink_seq_start_time
                    
                    # Only process if not in special modes
                    if not (delete_letter_prompt or delete_word_prompt or prediction_active):
                        symbol = None
                        
                        if blink_classifier.enabled and len(blink_ear_sequence) >= 3:
                            # Feed the actual blink sequence to classifier
                            for ear_val in blink_ear_sequence:
                                blink_classifier.add_ear_value(ear_val)
                            
                            result = blink_classifier.classify_blink()
                            
                            if result and result['confidence'] > 0.7:
                                if result['class'] == 'DOT':
                                    symbol = "."
                                    winsound.Beep(1200, 100)  # High pitch for DOT
                                elif result['class'] == 'DASH':
                                    symbol = "-"
                                    winsound.Beep(600, 200)  # Low pitch for DASH
                                # NOISE is ignored
                                
                                # Store for display
                                last_ml_result = result
                                ml_result_time = time.time()
                                
                                print(f"ML: {result['class']} ({result['confidence']:.2f}) | "
                                      f"DOT:{result['all_probs']['DOT']:.2f} "
                                      f"DASH:{result['all_probs']['DASH']:.2f} "
                                      f"NOISE:{result['all_probs']['NOISE']:.2f}")
                            else:
                                # Fallback to manual
                                symbol = "." if blink_duration < DOT_DASH_TIME else "-"
                                winsound.Beep(1200 if symbol == "." else 600, 100)
                                print(f"ML: Low confidence, manual={symbol}")
                            
                            blink_classifier.reset_buffer()
                        else:
                            # Manual classification
                            symbol = "." if blink_duration < DOT_DASH_TIME else "-"
                            winsound.Beep(1200 if symbol == "." else 600, 100)
                        
                        # Add symbol if valid
                        if symbol:
                            decoder.add_symbol(symbol)
                            current_morse += symbol
                            last_blink_time = time.time()
                    elif delete_letter_prompt or delete_word_prompt:
                        blink_count += 1
                        winsound.Beep(800, 100)
                    elif prediction_active:
                        blink_count += 1
                        winsound.Beep(800, 100)
                    
                    # Reset state
                    blink_state = "IDLE"
                    blink_ear_sequence = []
                    blink_start = None
                elif blink_state == "CLOSING":
                    # Blink was too short
                    blink_state = "IDLE"
                    blink_ear_sequence = []
                    blink_start = None

            if delete_letter_prompt and time.time() - prompt_start > 2:
                if blink_count == 1:
                    decoder.backspace()
                    decoded_text = decoder.get_message()
                    winsound.Beep(600, 200)
                    tts.speak("Letter deleted")
                else:
                    tts.speak("Cancelled")
                delete_letter_prompt = False

            if delete_word_prompt and time.time() - prompt_start > 2:
                if blink_count == 1:
                    words = decoder.get_message().split()
                    if words:
                        words.pop()
                        decoder.set_message(" ".join(words))
                        decoded_text = decoder.get_message()
                    winsound.Beep(600, 200)
                    tts.speak("Word deleted")
                else:
                    tts.speak("Cancelled")
                delete_word_prompt = False

            if prediction_active and time.time() - prediction_start > 3:
                if 1 <= blink_count <= len(predictions):
                    chosen = predictions[blink_count - 1]
                    words = decoded_text.split()
                    words[-1] = chosen
                    decoded_text = " ".join(words) + " "
                    decoder.set_message(decoded_text)
                    winsound.Beep(1200, 300)
                    tts.speak(f"Selected {chosen}")
                else:
                    tts.speak("No suggestion")
                    winsound.Beep(400, 200)
                prediction_active = False
                blink_count = 0

            if not (delete_letter_prompt or delete_word_prompt or prediction_active):
                silence_time = time.time() - last_blink_time
                
                if silence_time > LETTER_PAUSE and current_morse:
                    letter = decoder.decode()
                    if letter:
                        decoded_text += letter
                        winsound.Beep(1000, 150)  # Letter completion sound
                        tts.speak(letter, wait=False)
                    current_morse = ""

                if silence_time > WORD_PAUSE and decoded_text and not decoded_text.endswith(" "):
                    words = decoded_text.split()
                    if words:
                        last_word = words[-1]
                        matches = difflib.get_close_matches(last_word, predictor.word_list, n=1, cutoff=0.8)
                        if matches:
                            words[-1] = matches[0]
                            decoded_text = " ".join(words)

                        tts.speak(last_word, wait=False)

                        predictions = predictor.predict(decoded_text, top_n=3)
                        if predictions:
                            prediction_active = True
                            prediction_start = time.time()
                            blink_count = 0
                            winsound.Beep(1400, 200)
                            tts.speak("Suggestions: " + ", ".join(f"{i+1} {w}" for i, w in enumerate(predictions)))

                    decoded_text += " "

            # Display overlays
            ear_color = (0, 255, 0) if ear > EAR_THRESHOLD else (0, 0, 255)
            cv2.putText(frame, f"EAR: {ear:.2f}", (30, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(frame, f"EAR: {ear:.2f}", (30, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, ear_color, 2)
            
            # Display ML classification result
            if last_ml_result and ml_result_time and (time.time() - ml_result_time < 2):
                ml_text = f"ML: {last_ml_result['class']} ({last_ml_result['confidence']:.0%})"
                ml_color = (0, 255, 0) if last_ml_result['confidence'] > 0.8 else (0, 255, 255)
                cv2.putText(frame, ml_text, (30, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                cv2.putText(frame, ml_text, (30, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, ml_color, 2)
            
            morse_display = current_morse if current_morse else "..."
            cv2.putText(frame, f"Morse: {morse_display}", (30, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 5)
            cv2.putText(frame, f"Morse: {morse_display}", (30, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 0), 3)
            
            text_display = decoded_text
            max_chars = 90
            if len(text_display) > max_chars:
                text_display = text_display[-max_chars:]
            
            text_y = h - 50
            text_bg_width = w - 330
            text_bg_x = 150
            text_bg_height = 50
            
            cv2.rectangle(frame, (text_bg_x, text_y - 35), (text_bg_x + text_bg_width, text_y + text_bg_height - 35), (40, 40, 40), -1)
            cv2.rectangle(frame, (text_bg_x, text_y - 35), (text_bg_x + text_bg_width, text_y + text_bg_height - 35), (100, 200, 100), 2)
            
            cv2.putText(frame, text_display, (text_bg_x + 10, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

            if not prediction_active:
                instr_width = 240
                instr_height = 100
                instr_x = 10
                instr_y = 190
                
                cv2.rectangle(frame, (instr_x, instr_y), 
                            (instr_x + instr_width, instr_y + instr_height), (40, 40, 40), -1)
                cv2.rectangle(frame, (instr_x, instr_y), 
                            (instr_x + instr_width, instr_y + instr_height), (100, 150, 200), 2)
                
                instructions = [
                    "QUICK BLINK: DOT",
                    "LONG BLINK: DASH",
                    "HOLD 5s: EXIT",
                    f"ML: {'ON' if blink_classifier.enabled else 'OFF'}"
                ]
                
                for idx, instruction in enumerate(instructions):
                    cv2.putText(frame, instruction, (instr_x + 10, instr_y + 20 + idx * 22),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 2)
            
            if current_morse and last_blink_time:
                silence = time.time() - last_blink_time
                if silence < LETTER_PAUSE:
                    pause_progress = silence / LETTER_PAUSE
                    bar_width = 200
                    bar_x = (w - bar_width) // 2
                    bar_y = 190
                    
                    cv2.putText(frame, "Letter pause...", (bar_x, bar_y - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
                    draw_progress_bar(frame, bar_x, bar_y, bar_width, 15, pause_progress, (255, 200, 0))

            # Morse reference
            left_panel_width = 140
            cv2.rectangle(frame, (10, 310), (10 + left_panel_width, h - 110), (30, 30, 30), -1)
            cv2.rectangle(frame, (10, 310), (10 + left_panel_width, h - 110), (80, 80, 80), 2)
            
            right_panel_width = 150
            right_panel_x = w - right_panel_width - 10
            cv2.rectangle(frame, (right_panel_x, 50), (w - 10, h - 35), (30, 30, 30), -1)
            cv2.rectangle(frame, (right_panel_x, 50), (w - 10, h - 35), (80, 80, 80), 2)
            
            letters = {k: v for k, v in MORSE_DICT.items() if k.isalpha()}
            numbers = {k: v for k, v in MORSE_DICT.items() if k.isdigit()}

            x_left = 20
            y_left = 330
            cv2.putText(frame, "NUMBERS", (x_left, y_left), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 200, 255), 2)
            cv2.line(frame, (x_left, y_left + 5), (x_left + 130, y_left + 5), (100, 200, 255), 1)
            y_left += 28
            
            for idx, (num, code) in enumerate(numbers.items()):
                color = (0, 255, 0) if decoder.current_symbol == code else (200, 200, 200)
                cv2.putText(frame, f"{num}:", (x_left, y_left + idx * 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.putText(frame, code, (x_left + 30, y_left + idx * 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            x_right = right_panel_x + 12
            y_right = 75
            cv2.putText(frame, "ALPHABETS", (x_right, y_right), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 200, 255), 2)
            cv2.line(frame, (x_right, y_right + 5), (x_right + 140, y_right + 5), (100, 200, 255), 1)
            y_right += 25
            
            for idx, (letter, code) in enumerate(letters.items()):
                color = (0, 255, 0) if decoder.current_symbol == code else (200, 200, 200)
                cv2.putText(frame, f"{letter}:", (x_right, y_right + idx * 23),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                cv2.putText(frame, code, (x_right + 28, y_right + idx * 23),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            if prediction_active:
                pred_bg_height = 75
                pred_y = 550
                pred_x_start = left_panel_width + 30
                pred_x_end = right_panel_x - 25
                
                cv2.rectangle(frame, (pred_x_start, pred_y), 
                            (pred_x_end, pred_y + pred_bg_height), (60, 60, 100), -1)
                cv2.rectangle(frame, (pred_x_start, pred_y), 
                            (pred_x_end, pred_y + pred_bg_height), (100, 100, 255), 3)
                
                cv2.putText(frame, "WORD SUGGESTIONS - Blink to select:", 
                           (pred_x_start + 15, pred_y + 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                predictions_text = "   ".join([f"[{idx}] {word}" for idx, word in enumerate(predictions, 1)])
                (text_width, _), _ = cv2.getTextSize(predictions_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                x_center = pred_x_start + ((pred_x_end - pred_x_start) - text_width) // 2
                
                cv2.putText(frame, predictions_text, (x_center, pred_y + 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # ===============================
    # Status display
    # ===============================
    status_text = ""
    circle_color = (0, 0, 255)

    if not system_active:
        status_text = "SYSTEM OFF"
        circle_color = (0, 0, 255)
    elif awaiting_mode_selection:
        status_text = f"MODE SELECT (Blinks: {last_mode_selection_blink_count})"
        circle_color = (0, 255, 255)
    elif mode == "short":
        status_text = "SHORT MESSAGE MODE"
        circle_color = (0, 255, 0)
    elif mode == "custom":
        ml_status = "ML" if blink_classifier.enabled else "MANUAL"
        status_text = f"CUSTOM MORSE MODE ({ml_status})"
        circle_color = (0, 255, 0)

    # Draw status with black outline
    circle_radius = 12
    circle_x = 30
    circle_y = 30
    text_x = circle_x + circle_radius + 15
    
    cv2.circle(frame, (circle_x, circle_y), circle_radius, circle_color, -1)
    cv2.putText(frame, status_text, (text_x, circle_y + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
    cv2.putText(frame, status_text, (text_x, circle_y + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, circle_color, 2)

    cv2.imshow("Blink Morse Communication", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()