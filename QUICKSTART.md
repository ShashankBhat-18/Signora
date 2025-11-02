# 🚀 Signora Quick Start Guide

## Installation (First Time Setup)

1. **Navigate to project directory:**
   ```bash
   cd Signora
   ```

2. **Create and activate virtual environment:**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # Linux/Mac:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   # Option A: Essential packages only (recommended for first install)
   pip install -r requirements-essential.txt
   
   # Option B: All packages (may require some manual fixes)
   pip install -r requirements.txt
   ```

4. **Download spaCy language model:**
   ```bash
   python -m spacy download en_core_web_sm
   ```

5. **Generate medical phrasebook:**
   ```bash
   python -m src.dataset_preparation
   ```

## Running the Application

### Method 1: Streamlit Web App (Recommended)

```bash
streamlit run app/streamlit_app.py
```

Open your browser to `http://localhost:8501`

**Features:**
- 🎤 Real-time voice recording
- 📤 Audio file upload
- 🌐 ASL/BSL/ISL language toggle
- 🧏 3D animation preview
- 📊 Performance metrics
- 📜 Conversation history

### Method 2: Individual Module Testing

**Test Speech Recognition:**
```bash
python -m src.speech_to_text --mode mic --duration 3.0 --model base
```

**Test Translation:**
```bash
python -m src.translation_model --language asl --text "How are you feeling today?"
python -m src.translation_model --language bsl --text "Take two tablets twice a day"
python -m src.translation_model --language isl --text "Where does it hurt?"
```

**Test Preprocessing:**
```bash
python -m src.text_preprocessing
```

**Test Avatar Renderer:**
```bash
python -m src.avatar_renderer
```

**Test Evaluation:**
```bash
python -m src.evaluation
```

## Sample Workflow

1. **Start the app:** `streamlit run app/streamlit_app.py`
2. **Select language:** Choose ASL, BSL, or ISL from sidebar
3. **Record voice:** Click "🎙️ Start Recording" and speak a medical phrase
4. **View results:** See transcription, translation, and animation
5. **Check metrics:** View latency, confidence, and evaluation scores

## Example Medical Phrases

- "How are you feeling today?"
- "Take two tablets twice a day"
- "Where does it hurt?"
- "Drink plenty of water"
- "Get enough rest"
- "Open your mouth please"
- "You have a fever"
- "Temperature is normal"

## Troubleshooting

### Installation Errors

**ERROR: Could not find a version that satisfies the requirement deepspeech>=0.10.1**
- **Solution:** Use `requirements-essential.txt` instead of `requirements.txt`
- Some packages in full requirements are optional or not on PyPI
- Essential requirements are sufficient for core functionality

### Module Not Found Error
```bash
# Make sure you're in the Signora directory
cd Signora

# Use -m flag for modules
python -m src.dataset_preparation
```

### spaCy Model Error
```bash
python -m spacy download en_core_web_sm
```

### Whisper Model Download
Models download automatically on first use. For offline use:
```bash
python -c "import whisper; whisper.load_model('base')"
```

### GPU Not Detected
Install CUDA-compatible PyTorch:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Audio Recording Issues (Windows)
```bash
pip install sounddevice
# If error: pip install pyaudio
```

## Performance Tips

- Use `tiny` or `base` Whisper model for faster inference
- Enable GPU for 10x speedup
- Cache common phrases for instant translation
- Reduce recording duration for quicker processing

## Next Steps

- Read `README.md` for detailed documentation
- Explore `src/` directory for customization
- Check `data/medical_phrasebook.csv` for available phrases
- Extend gloss dictionaries for more phrases

## Support

For issues or questions, check:
- GitHub Issues
- Project README
- Code documentation in source files

---

**Ready to break sound barriers in healthcare! 🧏‍♀️**

