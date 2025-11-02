"""Test audio recording and transcription."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

print("Testing audio functionality...")

# Test 1: Check sounddevice
try:
    import sounddevice as sd
    print("✓ sounddevice imported successfully")
    print(f"  Default sample rate: {sd.query_devices(0)['default_samplerate']}")
    print(f"  Input devices: {len(sd.query_devices(kind='input'))}")
except Exception as e:
    print(f"✗ sounddevice error: {e}")

# Test 2: Check whisper
try:
    import whisper
    print("✓ whisper imported successfully")
    print(f"  Available models: {whisper.available_models()}")
except Exception as e:
    print(f"✗ whisper error: {e}")
    print("  Install with: pip install openai-whisper")

# Test 3: Check audio recording
try:
    import numpy as np
    print("\nTesting audio recording...")
    print("Recording 2 seconds of audio (speak now!)...")
    
    import sounddevice as sd
    duration = 2.0
    sample_rate = 16000
    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
    sd.wait()
    audio = audio.flatten()
    
    print(f"✓ Recording complete")
    print(f"  Shape: {audio.shape}")
    print(f"  Dtype: {audio.dtype}")
    print(f"  Min: {audio.min():.4f}, Max: {audio.max():.4f}, Mean: {audio.mean():.4f}")
    print(f"  RMS: {np.sqrt(np.mean(audio**2)):.4f}")
    
    if audio.max() < 0.01:
        print("\n⚠ WARNING: Audio seems very quiet (max amplitude < 0.01)")
        print("  Check microphone volume and permissions")
    
except Exception as e:
    print(f"✗ Recording error: {e}")

# Test 4: Check Whisper transcription
try:
    print("\nTesting Whisper transcription...")
    print("Loading Whisper base model (this may take a moment)...")
    
    import whisper
    model = whisper.load_model("base")
    print("✓ Whisper model loaded")
    
    # Try transcribing the recording directly from array
    print("Transcribing recorded audio...")
    
    # Use Whisper transcribe with audio array directly (no temp file needed)
    result = model.transcribe(audio, verbose=False)
    text = result.get("text", "").strip()
    
    if text:
        print(f"✓ Transcription successful: '{text}'")
    else:
        print("✗ No transcription (empty result)")
        print(f"  Result keys: {result.keys()}")
        print(f"  Segments: {result.get('segments', [])}")
        if result.get('segments'):
            print(f"  First segment: {result['segments'][0]}")
    
except Exception as e:
    print(f"✗ Transcription error: {e}")
    import traceback
    traceback.print_exc()

print("\nTest complete!")

