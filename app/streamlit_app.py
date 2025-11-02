"""
Streamlit app for Signora - AI Doctor-Patient Communication Bridge.
Real-time voice input, translation, and 3D avatar animation.
"""

import streamlit as st
import sys
from pathlib import Path
import numpy as np
import time
import tempfile

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.speech_to_text import SpeechRecognizer
from src.text_preprocessing import MedicalTextPreprocessor
from src.translation_model import SignLanguageTranslator
from src.avatar_renderer import SignAvatarRenderer
from src.evaluation import TranslationEvaluator
from src.utils import logger, GPU_INFO, LatencyProfiler

# Page configuration
st.set_page_config(
    page_title="Signora - Breaking Sound Barriers in Healthcare",
    page_icon="🧏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .subheader {
        font-size: 1.5rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stButton>button {
        width: 100%;
        border-radius: 0.5rem;
        font-weight: bold;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def initialize_components():
    """Initialize and cache model components."""
    with st.spinner("Loading models... This may take a minute."):
        try:
            asr = SpeechRecognizer(model_size="base")
            preprocessor = MedicalTextPreprocessor()
            translator = SignLanguageTranslator(target_language="asl")
            avatar_renderer = SignAvatarRenderer()
            evaluator = TranslationEvaluator()
            
            logger.info("All components initialized successfully")
            return asr, preprocessor, translator, avatar_renderer, evaluator
        except Exception as e:
            logger.error(f"Error initializing components: {e}")
            return None, None, None, None, None


def main():
    """Main Streamlit app."""
    
    # Header
    st.markdown('<div class="main-header">🧏 Signora</div>', unsafe_allow_html=True)
    st.markdown('<div class="subheader">Breaking Sound Barriers in Healthcare</div>', 
               unsafe_allow_html=True)
    
    # Initialize session state
    if 'history' not in st.session_state:
        st.session_state.history = []
    if 'processing_time' not in st.session_state:
        st.session_state.processing_time = []
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Language selection
        language = st.selectbox(
            "Sign Language",
            ["ASL", "BSL", "ISL"],
            help="Select target sign language"
        )
        
        # Model size selection
        model_size = st.selectbox(
            "ASR Model Size",
            ["tiny", "base", "small", "medium"],
            index=1,
            help="Larger models = better accuracy, slower speed"
        )
        
        # Recording duration
        recording_duration = st.slider(
            "Recording Duration (seconds)",
            1.0, 10.0, 3.0, 0.5,
            help="How long to record audio"
        )
        
        # Show GPU info
        st.markdown("### 🖥️ System Info")
        if GPU_INFO['cuda_available']:
            st.success(f"GPU: {GPU_INFO['device_name']}")
        else:
            st.warning("CPU Mode")
        
        # Clear history
        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()
    
    # Initialize components
    asr, preprocessor, translator, avatar_renderer, evaluator = initialize_components()
    
    if not all([asr, preprocessor, translator, avatar_renderer, evaluator]):
        st.error("⚠️ Error initializing components. Please check logs.")
        return
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("🎤 Voice Input")
        
        # Voice input options
        input_method = st.radio(
            "Input Method",
            ["Record from Microphone", "Upload Audio File"],
            horizontal=True
        )
        
        if input_method == "Record from Microphone":
            if st.button("🎙️ Start Recording", type="primary"):
                with st.spinner("Recording..."):
                    try:
                        audio_result = asr.transcribe_microphone(
                            duration=recording_duration
                        )
                        
                        if audio_result['text']:
                            st.session_state.last_transcription = audio_result['text']
                            st.session_state.last_confidence = audio_result['confidence']
                            st.success("Recording completed!")
                        else:
                            st.error("No speech detected. Please try again.")
                    except Exception as e:
                        st.error(f"Recording error: {e}")
                        logger.error(f"Recording error: {e}")
        
        elif input_method == "Upload Audio File":
            uploaded_file = st.file_uploader(
                "Choose an audio file",
                type=['wav', 'mp3', 'flac', 'ogg']
            )
            
            if uploaded_file and st.button("📤 Process Audio"):
                with st.spinner("Processing audio file..."):
                    try:
                        # Save to temporary file
                        temp_path = Path(tempfile.mktemp(suffix='.wav'))
                        with open(temp_path, 'wb') as f:
                            f.write(uploaded_file.getbuffer())
                        
                        audio_result = asr.transcribe_audio_file(temp_path)
                        
                        if audio_result['text']:
                            st.session_state.last_transcription = audio_result['text']
                            st.session_state.last_confidence = audio_result['confidence']
                            st.success("Audio processed!")
                        else:
                            st.error("No speech detected in file.")
                        
                        # Clean up
                        temp_path.unlink()
                    except Exception as e:
                        st.error(f"Processing error: {e}")
                        logger.error(f"Processing error: {e}")
    
    with col2:
        st.header("🧾 Text Processing")
        
        # Show last transcription
        if 'last_transcription' in st.session_state:
            st.text_area(
                "Raw Transcription",
                value=st.session_state.last_transcription,
                height=100,
                disabled=True
            )
            
            st.metric("Confidence", f"{st.session_state.last_confidence:.2f}")
        
        # Process button
        if 'last_transcription' in st.session_state and st.button("🔄 Process & Translate"):
            with st.spinner("Processing..."):
                start_time = time.time()
                
                try:
                    # Step 1: Preprocess
                    preprocessed = preprocessor.preprocess(
                        st.session_state.last_transcription
                    )
                    
                    # Step 2: Switch language if needed
                    lang_map = {"ASL": "asl", "BSL": "bsl", "ISL": "isl"}
                    translator.switch_language(lang_map[language])
                    
                    # Step 3: Translate
                    translation = translator.translate(preprocessed.sign_grammar)
                    
                    # Step 4: Generate animation
                    gloss_seq = translation.gloss.split()
                    animation = avatar_renderer.map_gloss_to_animation(
                        gloss_seq,
                        emotion="neutral"
                    )
                    
                    # Calculate latency
                    elapsed = time.time() - start_time
                    st.session_state.processing_time.append(elapsed)
                    
                    # Store in history
                    history_item = {
                        'timestamp': time.time(),
                        'transcription': st.session_state.last_transcription,
                        'preprocessed': preprocessed.normalized,
                        'gloss': translation.gloss,
                        'language': language,
                        'confidence': translation.confidence,
                        'latency': elapsed,
                        'animation': animation
                    }
                    st.session_state.history.append(history_item)
                    
                    # Display results
                    st.success("✅ Processing complete!")
                    
                    with st.expander("📝 Text Processing Details", expanded=True):
                        st.write(f"**Normalized:** {preprocessed.normalized}")
                        st.write(f"**Entities:** {len(preprocessed.entities)} found")
                        for ent in preprocessed.entities[:5]:
                            st.write(f"- {ent['text']} ({ent['label']})")
                    
                    with st.expander("🌐 Translation Details", expanded=True):
                        st.write(f"**Gloss:** {translation.gloss}")
                        st.write(f"**Language:** {translation.language.upper()}")
                        st.write(f"**Confidence:** {translation.confidence:.2f}")
                    
                    with st.expander("⏱️ Performance", expanded=True):
                        st.metric("Processing Time", f"{elapsed:.3f}s")
                        if len(st.session_state.processing_time) > 1:
                            avg_time = np.mean(st.session_state.processing_time)
                            st.metric("Average Time", f"{avg_time:.3f}s")
                            if avg_time < 2.0:
                                st.success("✅ Meeting <2s target")
                            else:
                                st.warning("⚠️ Exceeding <2s target")
                
                except Exception as e:
                    st.error(f"Processing error: {e}")
                    logger.error(f"Processing error: {e}")
    
    # Display current animation
    if 'history' in st.session_state and st.session_state.history:
        st.header("🧏 Sign Language Animation")
        
        latest = st.session_state.history[-1]
        
        col_anim1, col_anim2, col_anim3 = st.columns([1, 2, 1])
        
        with col_anim2:
            st.write(f"**Gloss Sequence:** {' | '.join(latest['animation'].gloss_sequence)}")
            st.write(f"**Duration:** {latest['animation'].duration:.1f}s")
            st.write(f"**Frames:** {len(latest['animation'].frames)}")
            
            # Animation preview
            try:
                logger.info(f"Rendering animation preview with {len(latest['animation'].frames)} frames")
                preview_html = avatar_renderer.render_animation_preview(latest['animation'])
                st.components.v1.html(preview_html, height=900, scrolling=True)
            except Exception as e:
                logger.error(f"Animation preview error: {e}")
                import traceback
                logger.error(traceback.format_exc())
                st.warning(f"Animation preview unavailable: {e}")
                st.info("💡 Try downloading the BVH file to view in Blender or other 3D software")
            
            # Download BVH button
            if st.button("💾 Export Animation (BVH)"):
                bvh_path = Path(f"animation_{int(time.time())}.bvh")
                avatar_renderer.export_animation_bvh(latest['animation'], bvh_path)
                with open(bvh_path, 'rb') as f:
                    st.download_button(
                        label="Download BVH File",
                        data=f.read(),
                        file_name=bvh_path.name,
                        mime="application/octet-stream"
                    )
                bvh_path.unlink()
    
    # History section
    if 'history' in st.session_state and len(st.session_state.history) > 1:
        st.header("📜 History")
        
        # Show last 5 items
        for i, item in enumerate(reversed(st.session_state.history[-5:]), 1):
            with st.expander(f"#{len(st.session_state.history)-i+1}: {item['transcription'][:50]}..."):
                col_h1, col_h2 = st.columns(2)
                
                with col_h1:
                    st.write(f"**Gloss:** {item['gloss']}")
                    st.write(f"**Language:** {item['language']}")
                    st.write(f"**Confidence:** {item['confidence']:.2f}")
                
                with col_h2:
                    st.write(f"**Latency:** {item['latency']:.3f}s")
                    st.write(f"**Animation Duration:** {item['animation'].duration:.1f}s")
                    st.write(f"**Frames:** {len(item['animation'].frames)}")
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666; padding: 2rem;'>
            <p>Made with ❤️ for accessible healthcare communication</p>
            <p>Signora - Breaking Sound Barriers in Healthcare</p>
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()

