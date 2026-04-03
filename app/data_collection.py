import cv2
import mediapipe as mp
import time
import json
import os
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Use TkAgg backend for better compatibility
import matplotlib.pyplot as plt

class VideoBlinkCollector:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(refine_landmarks=True)
        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]
        
        # Create data directory
        os.makedirs('app/data/raw', exist_ok=True)
    
    def eye_aspect_ratio(self, landmarks, eye_indices, w, h):
        """Calculate eye aspect ratio"""
        p1 = (int(landmarks[eye_indices[0]].x * w), int(landmarks[eye_indices[0]].y * h))
        p2 = (int(landmarks[eye_indices[1]].x * w), int(landmarks[eye_indices[1]].y * h))
        p3 = (int(landmarks[eye_indices[2]].x * w), int(landmarks[eye_indices[2]].y * h))
        p4 = (int(landmarks[eye_indices[3]].x * w), int(landmarks[eye_indices[3]].y * h))
        p5 = (int(landmarks[eye_indices[4]].x * w), int(landmarks[eye_indices[4]].y * h))
        p6 = (int(landmarks[eye_indices[5]].x * w), int(landmarks[eye_indices[5]].y * h))
        
        ear = (abs(p2[1] - p5[1]) + abs(p3[1] - p6[1])) / (2.0 * abs(p1[0] - p4[0]) + 1e-6)
        return ear
    
    def validate_session_quality(self, blinks, session_type):
        """
        Validate that collected session has good quality data
        
        Returns: (is_valid, issues, recommendations)
        """
        issues = []
        recommendations = []
        
        if len(blinks) == 0:
            issues.append("No blinks detected")
            recommendations.append("Ensure face is visible and well-lit")
            return False, issues, recommendations
        
        durations = [b['duration'] for b in blinks]
        min_ears = [b['min_ear'] for b in blinks]
        
        # Check for too few samples
        if session_type in ['DOT', 'DASH']:
            if len(blinks) < 30:
                issues.append(f"Only {len(blinks)} blinks (recommended: 30+)")
                recommendations.append("Try to blink more consistently")
        
        # Check if eyes actually closed
        avg_min_ear = np.mean(min_ears)
        if avg_min_ear > 0.15:
            issues.append(f"Eyes may not be closing fully (avg min EAR: {avg_min_ear:.3f})")
            recommendations.append("Close eyes completely during blinks")
        
        # Check duration distribution
        if session_type == 'DOT':
            too_long = sum(1 for d in durations if d > 0.5)
            if too_long > len(blinks) * 0.3:
                issues.append(f"{too_long} blinks were too long for DOT")
                recommendations.append("Make blinks quicker and sharper")
        elif session_type == 'DASH':
            too_short = sum(1 for d in durations if d < 0.3)
            if too_short > len(blinks) * 0.3:
                issues.append(f"{too_short} blinks were too short for DASH")
                recommendations.append("Hold blinks longer (0.5-1 second)")
        
        is_valid = len(issues) == 0
        
        return is_valid, issues, recommendations
    
    def visualize_session_data(self, blinks, session_type):
        """
        Create a visual plot of the collected session
        Useful for debugging and understanding data quality
        """
        if not blinks:
            print("No blinks to visualize")
            return
        
        # Extract data
        durations = [b['duration'] for b in blinks]
        min_ears = [b['min_ear'] for b in blinks]
        labels = [b['label'] for b in blinks]
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle(f'{session_type} Session Analysis', fontsize=16, fontweight='bold')
        
        # Duration histogram
        axes[0, 0].hist(durations, bins=20, color='skyblue', edgecolor='black')
        axes[0, 0].set_title('Blink Duration Distribution')
        axes[0, 0].set_xlabel('Duration (seconds)')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].axvline(0.35, color='r', linestyle='--', label='DOT/DASH threshold', linewidth=2)
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Min EAR distribution
        axes[0, 1].hist(min_ears, bins=20, color='lightcoral', edgecolor='black')
        axes[0, 1].set_title('Minimum EAR Distribution')
        axes[0, 1].set_xlabel('Min EAR')
        axes[0, 1].set_ylabel('Count')
        axes[0, 1].axvline(0.15, color='r', linestyle='--', label='Closure threshold', linewidth=2)
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Scatter: Duration vs Min EAR
        colors = {'DOT': 'green', 'DASH': 'blue', 'NOISE': 'red'}
        for label in set(labels):
            mask = [l == label for l in labels]
            d = [durations[i] for i, m in enumerate(mask) if m]
            e = [min_ears[i] for i, m in enumerate(mask) if m]
            axes[1, 0].scatter(d, e, c=colors.get(label, 'gray'), 
                              label=label, alpha=0.6, s=50)
        axes[1, 0].set_title('Duration vs Min EAR')
        axes[1, 0].set_xlabel('Duration (seconds)')
        axes[1, 0].set_ylabel('Min EAR')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Label distribution
        label_counts = {label: labels.count(label) for label in set(labels)}
        axes[1, 1].bar(label_counts.keys(), label_counts.values(), 
                       color=[colors.get(l, 'gray') for l in label_counts.keys()])
        axes[1, 1].set_title('Label Distribution')
        axes[1, 1].set_ylabel('Count')
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        filename = f'app/data/raw/session_{session_type}_{datetime.now().strftime("%Y%m%d_%H%M%S")}_analysis.png'
        plt.savefig(filename, dpi=150)
        print(f"📊 Visualization saved: {filename}")
        plt.show(block=False)
        plt.pause(3)
        plt.close()
    
    def record_video_session(self, user_id, session_type='DOT', duration=60):
        """
        Record a video session and extract EAR values
        
        Args:
            user_id: User identifier
            session_type: 'DOT', 'DASH', or 'MIXED'
            duration: Recording duration in seconds
        """
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("\n" + "="*60)
        print(f"VIDEO RECORDING MODE - USER: {user_id}")
        print("="*60)
        
        if session_type == 'DOT':
            print("\n📍 DOT SESSION - QUICK BLINKS")
            print("="*60)
            print("Instructions:")
            print("  ✓ Perform QUICK, SHARP blinks")
            print("  ✓ Blink and immediately open eyes")
            print("  ✓ Duration: ~0.2-0.3 seconds per blink")
            print("  ✓ Target: 50-60 blinks in 60 seconds")
            print("  ✓ Keep eyes fully open between blinks")
        elif session_type == 'DASH':
            print("\n➖ DASH SESSION - LONG BLINKS")
            print("="*60)
            print("Instructions:")
            print("  ✓ Perform SLOW, DELIBERATE blinks")
            print("  ✓ Close eyes and HOLD for 0.5-1 second")
            print("  ✓ Duration: ~0.5-1.2 seconds per blink")
            print("  ✓ Target: 40-50 blinks in 60 seconds")
            print("  ✓ Keep eyes fully open between blinks")
        elif session_type == 'MIXED':
            print("\n🌀 MIXED SESSION - NOISE DETECTION")
            print("="*60)
            print("Instructions (do ALL of these randomly):")
            print("  ✓ Look around (left, right, up, down)")
            print("  ✓ Squint your eyes (half-close)")
            print("  ✓ Slowly close and open (drowsy look)")
            print("  ✓ Wink (one eye at a time)")
            print("  ✓ Move head while eyes closed")
            print("  ✓ Do some quick blinks (DOT)")
            print("  ✓ Do some long blinks (DASH)")
            print("  ✓ Partial closures (don't fully close)")
            print("  ✓ Very fast flutters")
            print("  ✓ Hold eyes closed for 2+ seconds")
        
        print(f"\n⏱️  Recording will auto-start in 5 seconds...")
        time.sleep(1)
        print("5...")
        time.sleep(1)
        print("4...")
        time.sleep(1)
        print("3...")
        time.sleep(1)
        print("2...")
        time.sleep(1)
        print("1...")
        print("\n🔴 RECORDING STARTED!")
        
        # Storage
        ear_timeline = []
        start_time = time.time()
        frame_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb_frame)
            
            elapsed = time.time() - start_time
            remaining = duration - elapsed
            
            if elapsed > duration:
                break
            
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                left_ear = self.eye_aspect_ratio(landmarks, self.LEFT_EYE, w, h)
                right_ear = self.eye_aspect_ratio(landmarks, self.RIGHT_EYE, w, h)
                ear = (left_ear + right_ear) / 2.0
                
                # Store EAR with timestamp
                ear_timeline.append({
                    'frame': frame_count,
                    'timestamp': elapsed,
                    'ear': ear
                })
                
                # Visual feedback
                cv2.rectangle(frame, (20, 20), (w-20, 180), (40, 40, 40), -1)
                cv2.rectangle(frame, (20, 20), (w-20, 180), (0, 255, 0), 3)
                
                cv2.putText(frame, "RECORDING IN PROGRESS", (40, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
                cv2.putText(frame, f"Time Remaining: {remaining:.1f}s", (40, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                cv2.putText(frame, f"Session Type: {session_type}", (40, 160),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                
                # EAR display
                ear_color = (0, 255, 0) if ear > 0.2 else (0, 0, 255)
                cv2.putText(frame, f"EAR: {ear:.3f}", (40, h - 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, ear_color, 3)
                
                # Progress bar
                progress = elapsed / duration
                bar_width = w - 80
                bar_x = 40
                bar_y = h - 100
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + 30), (100, 100, 100), 2)
                fill_width = int(bar_width * progress)
                cv2.rectangle(frame, (bar_x+2, bar_y+2), (bar_x + fill_width-2, bar_y + 28), (0, 255, 0), -1)
            
            cv2.imshow("Video Recording", frame)
            frame_count += 1
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n⚠️  Recording stopped manually")
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        print(f"\n✓ Recording complete! Captured {len(ear_timeline)} frames")
        print("⚙️  Processing blinks...")
        
        # Extract blinks from timeline
        blinks = self.extract_blinks_from_timeline(ear_timeline, session_type)
        
        # Validate quality
        is_valid, issues, recommendations = self.validate_session_quality(blinks, session_type)
        
        if not is_valid:
            print("\n⚠️  SESSION QUALITY ISSUES DETECTED:")
            for issue in issues:
                print(f"   - {issue}")
            print("\n💡 Recommendations:")
            for rec in recommendations:
                print(f"   - {rec}")
            
            retry = input("\n❓ Retry this session? (y/n): ").strip().lower()
            if retry == 'y':
                return self.record_video_session(user_id, session_type, duration)
        else:
            print("\n✅ Session quality is GOOD!")
        
        # Save data
        self.save_extracted_blinks(user_id, session_type, blinks)
        
        return blinks
    
    def extract_blinks_from_timeline(self, ear_timeline, session_type, ear_threshold=0.21):
        """
        Automatically detect and extract individual blinks from continuous EAR timeline
        """
        blinks = []
        in_blink = False
        blink_start_idx = 0
        
        for i, frame_data in enumerate(ear_timeline):
            ear = frame_data['ear']
            
            # Detect blink start (eyes closing)
            if not in_blink and ear < ear_threshold:
                in_blink = True
                blink_start_idx = i
            
            # Detect blink end (eyes reopening)
            elif in_blink and ear > ear_threshold:
                # Extract blink sequence
                blink_sequence = ear_timeline[blink_start_idx:i+1]
                
                if len(blink_sequence) >= 3:  # At least 3 frames (0.1 second)
                    ear_values = [b['ear'] for b in blink_sequence]
                    duration = blink_sequence[-1]['timestamp'] - blink_sequence[0]['timestamp']
                    
                    # Classify blink
                    label = self.classify_blink(duration, ear_values, session_type)
                    
                    blink_data = {
                        'ear_sequence': ear_values,
                        'duration': duration,
                        'min_ear': float(np.min(ear_values)),
                        'max_ear': float(np.max(ear_values)),
                        'mean_ear': float(np.mean(ear_values)),
                        'label': label,
                        'start_frame': blink_start_idx,
                        'end_frame': i,
                        'timestamp': blink_sequence[0]['timestamp']
                    }
                    
                    blinks.append(blink_data)
                
                in_blink = False
        
        return blinks
    
    def classify_blink(self, duration, ear_values, session_type):
        """
        Classify blink based on duration, pattern, and session type
        
        Classification Logic:
        - DOT: 0.15s - 0.35s, full closure
        - DASH: 0.35s - 1.5s, full closure
        - NOISE: Everything else (too fast, too slow, partial closure)
        """
        if session_type == 'MIXED':
            # For MIXED session, use sophisticated classification
            min_ear = np.min(ear_values)
            mean_ear = np.mean(ear_values)
            ear_std = np.std(ear_values)
            
            # NOISE characteristics:
            # 1. Too fast (< 0.15s) - flutter, rapid movement
            # 2. Too slow (> 1.5s) - squinting, looking around, drowsy
            # 3. Partial closure (min_ear > 0.15) - didn't fully close eyes
            # 4. Irregular pattern (high variance)
            
            # Check for partial closure (eyes not fully closed)
            if min_ear > 0.15:
                return 'NOISE'  # Squinting, partial blink, wink
            
            # Check duration-based classification
            if duration < 0.15:
                return 'NOISE'  # Too fast - flutter, rapid eye movement
            elif duration > 1.5:
                return 'NOISE'  # Too slow - squinting, drowsy, looking around
            elif 0.15 <= duration < 0.35:
                return 'DOT'  # Quick intentional blink
            elif 0.35 <= duration <= 1.5:
                return 'DASH'  # Long intentional blink
            else:
                return 'NOISE'  # Default for edge cases
        else:
            # For pure DOT/DASH sessions, use session type as label
            return session_type
    
    def save_extracted_blinks(self, user_id, session_type, blinks):
        """Save extracted blinks to JSON"""
        filename = f"app/data/raw/user_{user_id}_{session_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        with open(filename, 'w') as f:
            json.dump(blinks, f, indent=2)
        
        print(f"\n💾 Data saved: {filename}")
        print(f"✓ Total blinks extracted: {len(blinks)}")
        
        # Statistics
        if blinks:
            durations = [b['duration'] for b in blinks]
            labels = [b['label'] for b in blinks]
            
            print(f"\n📊 Statistics:")
            print(f"  Duration:")
            print(f"    - Average: {np.mean(durations):.3f}s")
            print(f"    - Min: {np.min(durations):.3f}s")
            print(f"    - Max: {np.max(durations):.3f}s")
            
            print(f"\n  Label Distribution:")
            if 'DOT' in labels:
                dot_count = labels.count('DOT')
                print(f"    📍 DOT: {dot_count} ({dot_count/len(labels)*100:.1f}%)")
            if 'DASH' in labels:
                dash_count = labels.count('DASH')
                print(f"    ➖ DASH: {dash_count} ({dash_count/len(labels)*100:.1f}%)")
            if 'NOISE' in labels:
                noise_count = labels.count('NOISE')
                print(f"    🌀 NOISE: {noise_count} ({noise_count/len(labels)*100:.1f}%)")
    
    def collect_complete_dataset(self, user_id):
        """
        Collect complete dataset with guided workflow
        """
        print("\n" + "="*60)
        print("🎯 COMPLETE DATASET COLLECTION")
        print("="*60)
        print("\nYou'll record 3 video sessions:")
        print("  1️⃣  DOT session (60s) - Quick blinks")
        print("  2️⃣  DASH session (60s) - Long blinks")
        print("  3️⃣  MIXED session (60s) - Natural movements for NOISE")
        print("\n⏱️  Total time: ~3-4 minutes")
        print("\n💡 Tip: Sit comfortably with good lighting!")
        
        input("\n▶️  Press ENTER to start DOT session...")
        blinks_dot = self.record_video_session(user_id, 'DOT', duration=60)
        
        print("\n" + "="*60)
        input("▶️  Press ENTER to start DASH session...")
        blinks_dash = self.record_video_session(user_id, 'DASH', duration=60)
        
        print("\n" + "="*60)
        input("▶️  Press ENTER to start MIXED session (for NOISE detection)...")
        blinks_mixed = self.record_video_session(user_id, 'MIXED', duration=60)
        
        # Calculate statistics
        total_samples = len(blinks_dot) + len(blinks_dash) + len(blinks_mixed)
        
        # Count labels from mixed session
        mixed_labels = [b['label'] for b in blinks_mixed]
        mixed_dot = mixed_labels.count('DOT')
        mixed_dash = mixed_labels.count('DASH')
        mixed_noise = mixed_labels.count('NOISE')
        
        print("\n" + "="*60)
        print("✅ COLLECTION COMPLETE!")
        print("="*60)
        print(f"\n📊 Summary:")
        print(f"  Total samples collected: {total_samples}")
        print(f"\n  By Session:")
        print(f"    DOT session: {len(blinks_dot)} samples")
        print(f"    DASH session: {len(blinks_dash)} samples")
        print(f"    MIXED session: {len(blinks_mixed)} samples")
        print(f"\n  By Label:")
        print(f"    📍 DOT: {len(blinks_dot) + mixed_dot}")
        print(f"    ➖ DASH: {len(blinks_dash) + mixed_dash}")
        print(f"    🌀 NOISE: {mixed_noise}")
        
        print(f"\n💾 Files saved in: app/data/raw/")
        
        if mixed_noise > 0:
            print("\n✅ Great! You have all 3 classes of data.")
            print("\n🚀 Next step: Train the model")
            print("   Run: python train_model.py")
        else:
            print("\n⚠️  Warning: No NOISE samples detected!")
            print("   Consider re-recording the MIXED session with more")
            print("   random movements (squinting, looking around, etc.)")
        
        # Offer visualization
        viz = input("\n📊 Generate session visualizations? (y/n): ").strip().lower()
        if viz == 'y':
            print("\nGenerating visualizations...")
            self.visualize_session_data(blinks_dot, 'DOT')
            self.visualize_session_data(blinks_dash, 'DASH')
            self.visualize_session_data(blinks_mixed, 'MIXED')

# Main execution
if __name__ == "__main__":
    collector = VideoBlinkCollector()
    
    print("\n" + "="*60)
    print("🎬 VIDEO-BASED BLINK DATA COLLECTION")
    print("="*60)
    
    user_id = input("\n👤 Enter user ID (e.g., 001, 002): ").strip()
    
    if not user_id:
        user_id = "001"
        print(f"   Using default: {user_id}")
    
    print("\n📋 Choose mode:")
    print("  1️⃣  Complete dataset (DOT + DASH + MIXED) - Recommended")
    print("  2️⃣  Single session")
    mode = input("\nEnter 1 or 2: ").strip()
    
    if mode == '1':
        collector.collect_complete_dataset(user_id)
    else:
        session_type = input("\n📝 Session type (DOT/DASH/MIXED): ").upper().strip()
        if session_type not in ['DOT', 'DASH', 'MIXED']:
            print("⚠️  Invalid session type. Using DOT.")
            session_type = 'DOT'
        
        duration_input = input("⏱️  Duration in seconds (default 60): ").strip()
        duration = int(duration_input) if duration_input else 60
        
        blinks = collector.record_video_session(user_id, session_type, duration)
        
        # Offer visualization for single session
        viz = input("\n📊 Generate visualization? (y/n): ").strip().lower()
        if viz == 'y':
            collector.visualize_session_data(blinks, session_type)
    
    print("\n" + "="*60)
    print("✅ All done!")
    print("="*60)