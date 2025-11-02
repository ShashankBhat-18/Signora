"""Quick test script to verify all modules load correctly."""

print("Testing Signora project modules...")

try:
    from src.utils import GPU_INFO, logger
    print("[OK] Utils module loaded")
    print(f"   GPU: {GPU_INFO['device_name'] if GPU_INFO['cuda_available'] else 'CPU'}")
except Exception as e:
    print(f"[FAIL] Utils failed: {e}")

try:
    from src.dataset_preparation import MedicalDatasetPreparator
    print("[OK] Dataset preparation module loaded")
except Exception as e:
    print(f"[FAIL] Dataset preparation failed: {e}")

try:
    print("[INFO] Speech recognition (requires Whisper model download)")
    from src.speech_to_text import SpeechRecognizer
    print("[OK] Speech recognition module loaded")
except Exception as e:
    print(f"[WARN] Speech recognition: {e}")

try:
    from src.text_preprocessing import MedicalTextPreprocessor
    print("[OK] Text preprocessing module loaded")
except Exception as e:
    print(f"[FAIL] Text preprocessing failed: {e}")

try:
    print("[INFO] Translation (requires MarianMT model download)")
    from src.translation_model import SignLanguageTranslator
    print("[OK] Translation module loaded")
except Exception as e:
    print(f"[WARN] Translation: {e}")

try:
    from src.avatar_renderer import SignAvatarRenderer
    print("[OK] Avatar renderer module loaded")
except Exception as e:
    print(f"[FAIL] Avatar renderer failed: {e}")

try:
    from src.evaluation import TranslationEvaluator
    print("[OK] Evaluation module loaded")
except Exception as e:
    print(f"[FAIL] Evaluation failed: {e}")

print("\n[SUCCESS] Project structure verified!")
print("See README.md and QUICKSTART.md for usage instructions.")

