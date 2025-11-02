# 🎤 Quick Fix for "No speech detected" Error

## TL;DR - Run This First:

```bash
python test_audio.py
```

This will show exactly what's wrong with your audio setup.

---

## Common Causes & Quick Fixes:

### 1. Microphone Permissions (Most Common!)

**Windows:** 
- Go to Settings → Privacy → Microphone
- Turn ON "Allow desktop apps to access your microphone"
- Restart the app

**Test:**
```bash
python test_audio.py
```

### 2. Microphone Too Quiet

If test shows "Audio seems very quiet":
- Check microphone volume in Windows Settings → Sound
- Speak louder and closer to microphone
- Try external microphone

### 3. Whisper Not Installed

```bash
pip install openai-whisper
```

### 4. Recording Too Short

- Use at least 3-5 seconds of speech
- Speak clearly and pause between words

---

## Step-by-Step Debug:

### Step 1: Test Audio Recording
```bash
python test_audio.py
```

### Step 2: Check the Logs
```bash
# Look at recent log entries
Get-Content signora.log -Tail 30
```

### Step 3: Test Individual Components

#### Test Recording:
```python
from src.speech_to_text import SpeechRecognizer
asr = SpeechRecognizer(model_size="base")
audio = asr.record_audio(duration=3.0)
print(f"Recorded {len(audio)} samples")
```

#### Test Transcription (with test file):
```python
from src.speech_to_text import SpeechRecognizer
from pathlib import Path
asr = SpeechRecognizer(model_size="base")
result = asr.transcribe_audio_file(Path("your_audio.wav"))
print(result)
```

---

## Expected Results:

### Good Audio:
```
Audio stats: min=-0.1234, max=0.4567, mean=0.0012
Max amplitude: 0.4567
Transcription successful: "take two tablets twice a day"
```

### Bad Audio (too quiet):
```
Audio stats: min=-0.0001, max=0.0002, mean=0.0000
Max amplitude: 0.0002
⚠ WARNING: Audio seems very quiet
✗ No transcription (empty result)
```

---

## Still Not Working?

1. **Run:** `python test_audio.py` and copy the FULL output
2. **Check:** `signora.log` for error messages
3. **Try:** Different microphone
4. **Test:** Microphone in other apps (Voice Recorder, etc.)

---

## Quick Test Commands:

```bash
# Full test
python test_audio.py

# Just check imports
python -c "import whisper, sounddevice; print('OK')"

# Just check recording
python -c "import sounddevice as sd; audio = sd.rec(16000, samplerate=16000); sd.wait(); print(f'Max: {audio.max()}')"
```

---

**Most likely issue:** Microphone permissions! 🔧

