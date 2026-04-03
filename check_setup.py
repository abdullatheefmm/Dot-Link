#!/usr/bin/env python
"""
System Setup Checker for Blink-to-Morse Communication System
Adjusted for app/ directory structure
"""
import sys
import os

def check_python_version():
    """Check Python version"""
    print("\n" + "="*60)
    print("🐍 PYTHON VERSION")
    print("="*60)
    version = sys.version_info
    print(f"Current version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 8:
        print("✅ Python version is compatible")
        return True
    else:
        print("❌ Python 3.8+ required")
        return False

def check_package(package_name, import_name=None):
    """Check if a package is installed"""
    if import_name is None:
        import_name = package_name
    
    try:
        __import__(import_name)
        print(f"✅ {package_name}")
        return True
    except ImportError:
        print(f"❌ {package_name} - NOT INSTALLED")
        return False

def check_dependencies():
    """Check all required packages"""
    print("\n" + "="*60)
    print("📦 DEPENDENCIES")
    print("="*60)
    
    packages = [
        ("opencv-python", "cv2"),
        ("mediapipe", "mediapipe"),
        ("pyttsx3", "pyttsx3"),
        ("numpy", "numpy"),
        ("tensorflow", "tensorflow"),
        ("scikit-learn", "sklearn"),
        ("matplotlib", "matplotlib"),
        ("nltk", "nltk")
    ]
    
    all_installed = True
    missing = []
    
    for package, import_name in packages:
        if not check_package(package, import_name):
            all_installed = False
            missing.append(package)
    
    if not all_installed:
        print("\n" + "="*60)
        print("❌ MISSING PACKAGES")
        print("="*60)
        print("\nInstall missing packages with:")
        print(f"pip install {' '.join(missing)}")
    
    return all_installed

def check_directory_structure():
    """Check if required directories exist (adjusted for app/ structure)"""
    print("\n" + "="*60)
    print("📁 DIRECTORY STRUCTURE")
    print("="*60)
    
    required_dirs = [
        "app",
        "app/utils",
        "app/data",
        "app/data/raw",
        "app/data/processed",
        "app/data/models"
    ]
    
    all_exist = True
    
    for directory in required_dirs:
        if os.path.exists(directory):
            print(f"✅ {directory}/")
        else:
            print(f"❌ {directory}/ - MISSING")
            all_exist = False
            
            # Create missing directory
            try:
                os.makedirs(directory, exist_ok=True)
                print(f"   → Created {directory}/")
            except Exception as e:
                print(f"   → Failed to create: {e}")
    
    return all_exist

def check_required_files():
    """Check if required Python files exist (adjusted for app/ structure)"""
    print("\n" + "="*60)
    print("📄 REQUIRED FILES")
    print("="*60)
    
    required_files = [
        ("app/main.py", "Main application"),
        ("app/data_collection.py", "Data collection script"),
        ("app/train_model.py", "Model training script"),
        ("app/utils/__init__.py", "Utils package initializer"),
        ("app/utils/morse_utils.py", "Morse decoder"),
        ("app/utils/predictor.py", "Word predictor"),
        ("app/utils/blink_classifier.py", "Blink classifier")
    ]
    
    all_exist = True
    
    for filepath, description in required_files:
        if os.path.exists(filepath):
            print(f"✅ {filepath}")
        else:
            print(f"❌ {filepath} - MISSING ({description})")
            all_exist = False
    
    return all_exist

def check_model_status():
    """Check if trained model exists (adjusted for app/ structure)"""
    print("\n" + "="*60)
    print("🤖 MODEL STATUS")
    print("="*60)
    
    model_path = "app/data/models/blink_classifier.h5"
    metadata_path = "app/data/models/model_metadata.json"
    
    if os.path.exists(model_path):
        print(f"✅ Trained model found: {model_path}")
        size_mb = os.path.getsize(model_path) / (1024 * 1024)
        print(f"   Size: {size_mb:.2f} MB")
        
        if os.path.exists(metadata_path):
            print(f"✅ Model metadata found")
            return True
        else:
            print(f"⚠️  Model metadata missing (model may still work)")
            return True
    else:
        print(f"❌ No trained model found")
        print(f"\n   To train a model:")
        print(f"   1. cd app")
        print(f"   2. python data_collection.py")
        print(f"   3. python train_model.py")
        return False

def check_camera():
    """Check if camera is accessible"""
    print("\n" + "="*60)
    print("📷 CAMERA CHECK")
    print("="*60)
    
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                h, w, _ = frame.shape
                print(f"✅ Camera accessible")
                print(f"   Resolution: {w}x{h}")
                cap.release()
                return True
            else:
                print("❌ Camera opened but cannot read frames")
                cap.release()
                return False
        else:
            print("❌ Cannot open camera")
            print("   Make sure:")
            print("   - Camera is connected")
            print("   - No other application is using it")
            print("   - Camera drivers are installed")
            return False
    except Exception as e:
        print(f"❌ Camera check failed: {e}")
        return False

def check_nltk_data():
    """Check NLTK data"""
    print("\n" + "="*60)
    print("📚 NLTK DATA")
    print("="*60)
    
    try:
        import nltk
        
        try:
            nltk.data.find("corpora/words")
            print("✅ NLTK words corpus installed")
            return True
        except LookupError:
            print("⚠️  NLTK words corpus not found")
            print("   Downloading...")
            try:
                nltk.download("words", quiet=True)
                print("✅ Downloaded successfully")
                return True
            except Exception as e:
                print(f"❌ Download failed: {e}")
                return False
    except ImportError:
        print("❌ NLTK not installed")
        return False

def print_summary(checks):
    """Print summary of all checks"""
    print("\n" + "="*60)
    print("📊 SUMMARY")
    print("="*60)
    
    passed = sum(checks.values())
    total = len(checks)
    
    for check_name, status in checks.items():
        icon = "✅" if status else "❌"
        print(f"{icon} {check_name}")
    
    print("\n" + "="*60)
    
    if passed == total:
        print("✅ ALL CHECKS PASSED!")
        print("="*60)
        print("\n🚀 You're ready to use the system!")
        print("\n📋 Quick Start:")
        print("   1. cd app")
        print("   2. python main.py")
        print("   3. Choose option 3 (Calibration + Practice)")
        print("   4. Follow on-screen instructions")
        
        if not checks.get("Model", False):
            print("\n💡 Optional: Train your own model for better accuracy")
            print("   1. cd app")
            print("   2. python data_collection.py")
            print("   3. python train_model.py")
    else:
        print(f"⚠️  {total - passed} CHECK(S) FAILED")
        print("="*60)
        print("\n🔧 Please fix the issues above before running the system")

def main():
    """Run all checks"""
    print("\n" + "="*60)
    print("🔍 BLINK-TO-MORSE SYSTEM SETUP CHECKER")
    print("="*60)
    print("\nThis script will verify your installation is complete.")
    print("Please wait while we check everything...\n")
    
    checks = {}
    
    # Run all checks
    checks["Python Version"] = check_python_version()
    checks["Dependencies"] = check_dependencies()
    checks["Directory Structure"] = check_directory_structure()
    checks["Required Files"] = check_required_files()
    checks["NLTK Data"] = check_nltk_data()
    checks["Camera"] = check_camera()
    checks["Model"] = check_model_status()
    
    # Print summary
    print_summary(checks)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Check interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()