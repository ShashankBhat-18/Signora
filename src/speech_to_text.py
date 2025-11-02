"""
Automatic Speech Recognition (ASR) using Whisper.
Real-time speech transcription with noise reduction.
"""

import whisper
import sounddevice as sd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict
from src.utils import logger, GPU_INFO, measure_latency
import tempfile
import wave


class SpeechRecognizer:
    """ASR using OpenAI Whisper for medical speech transcription."""
    
    def __init__(self, model_size: str = "base", language: str = "en"):
        """
        Initialize Whisper ASR.
        
        Args:
            model_size: "tiny", "base", "small", "medium", "large"
            language: Language code (e.g., "en" for English)
        """
        self.model_size = model_size
        self.language = language
        self.model = None
        self.device = GPU_INFO['device']
        
        logger.info(f"Loading Whisper model: {model_size}")
        self._load_model()
    
    def _load_model(self):
        """Load Whisper model."""
        try:
            self.model = whisper.load_model(self.model_size, device=str(self.device))
            logger.info(f"Whisper model loaded successfully on {self.device}")
        except Exception as e:
            logger.error(f"Error loading Whisper model: {e}")
            raise
    
    @measure_latency
    def transcribe_audio_array(self, audio: np.ndarray, sample_rate: int = 16000) -> Dict:
        """
        Transcribe audio from numpy array directly.
        
        Args:
            audio: Audio samples as numpy array
            sample_rate: Sample rate in Hz
        
        Returns:
            Dict with 'text', 'segments', 'language', 'confidence'
        """
        if not self.model:
            self._load_model()
        
        logger.info(f"Transcribing audio array: shape={audio.shape}, sample_rate={sample_rate}")
        
        try:
            # Use Whisper's transcribe method with audio array
            result = self.model.transcribe(
                audio,
                language=self.language,
                task="transcribe",
                verbose=None,
                fp16=(self.device.type == 'cuda'),
                condition_on_previous_text=True,
                temperature=0.0
            )
            
            # Calculate confidence from logprobs
            text = result.get("text", "").strip()
            segments = result.get("segments", [])
            
            # Log debug info
            logger.info(f"Raw text result: '{text}'")
            logger.info(f"Number of segments: {len(segments)}")
            
            # Compute average confidence
            if segments:
                confidences = [seg.get('no_speech_prob', 0) for seg in segments]
                avg_confidence = 1.0 - np.mean(confidences) if confidences else 0.5
            else:
                avg_confidence = 0.5
            
            result_dict = {
                'text': text,
                'segments': segments,
                'language': result.get('language', self.language),
                'confidence': avg_confidence
            }
            
            logger.info(f"Transcription: {text[:100]}...")
            logger.info(f"Confidence: {avg_confidence:.2f}")
            
            return result_dict
            
        except Exception as e:
            logger.error(f"Error transcribing audio: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {
                'text': "",
                'segments': [],
                'language': self.language,
                'confidence': 0.0
            }
    
    @measure_latency
    def transcribe_audio_file(self, audio_path: Path) -> Dict:
        """
        Transcribe audio from file.
        
        Returns:
            Dict with 'text', 'segments', 'language', 'confidence'
        """
        if not self.model:
            self._load_model()
        
        logger.info(f"Transcribing audio file: {audio_path}")
        
        try:
            # Use Whisper's transcribe method with better options
            result = self.model.transcribe(
                str(audio_path),
                language=self.language,
                task="transcribe",
                verbose=None,  # None instead of False for better debugging
                fp16=(self.device.type == 'cuda'),
                condition_on_previous_text=True,
                temperature=0.0  # Deterministic output
            )
            
            # Calculate confidence from logprobs
            text = result.get("text", "").strip()
            segments = result.get("segments", [])
            
            # Log debug info
            logger.info(f"Raw text result: '{text}'")
            logger.info(f"Number of segments: {len(segments)}")
            logger.info(f"Full result keys: {result.keys()}")
            
            # Compute average confidence
            if segments:
                confidences = [seg.get('no_speech_prob', 0) for seg in segments]
                avg_confidence = 1.0 - np.mean(confidences) if confidences else 0.5
            else:
                avg_confidence = 0.5
            
            result_dict = {
                'text': text,
                'segments': segments,
                'language': result.get('language', self.language),
                'confidence': avg_confidence
            }
            
            logger.info(f"Transcription: {text[:100]}...")
            logger.info(f"Confidence: {avg_confidence:.2f}")
            
            return result_dict
            
        except Exception as e:
            logger.error(f"Error transcribing audio file: {e}")
            logger.info("Trying to load as audio array instead...")
            # Fallback: try loading as numpy array
            try:
                import soundfile as sf
                audio, sample_rate = sf.read(str(audio_path))
                logger.info("Loaded audio file successfully, transcribing...")
                return self.transcribe_audio_array(audio, sample_rate)
            except ImportError:
                logger.error("soundfile not installed. Install with: pip install soundfile")
            except Exception as e2:
                logger.error(f"Failed to load as audio array: {e2}")
            
            import traceback
            logger.error(traceback.format_exc())
            return {
                'text': "",
                'segments': [],
                'language': self.language,
                'confidence': 0.0
            }
    
    def record_audio(self, duration: float = 3.0, sample_rate: int = 16000) -> np.ndarray:
        """
        Record audio from microphone.
        
        Args:
            duration: Recording duration in seconds
            sample_rate: Audio sample rate (Hz)
        
        Returns:
            NumPy array of audio samples
        """
        logger.info(f"Recording audio for {duration}s...")
        
        try:
            audio = sd.rec(
                int(duration * sample_rate),
                samplerate=sample_rate,
                channels=1,
                dtype='float32'
            )
            sd.wait()  # Wait until recording is finished
            logger.info(f"Recording complete. Audio shape: {audio.shape}, dtype: {audio.dtype}")
            
            audio_flat = audio.flatten()
            logger.info(f"Audio stats: min={audio_flat.min():.4f}, max={audio_flat.max():.4f}, mean={audio_flat.mean():.4f}")
            return audio_flat
        except Exception as e:
            logger.error(f"Error recording audio: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return np.array([])
    
    def apply_noise_reduction(self, audio: np.ndarray) -> np.ndarray:
        """
        Basic noise reduction using spectral gating.
        
        Args:
            audio: Audio samples
        
        Returns:
            Denoised audio samples
        """
        try:
            import noisereduce as nr
            reduced_noise = nr.reduce_noise(y=audio, sr=16000, stationary=False)
            logger.debug("Noise reduction applied")
            return reduced_noise
        except ImportError:
            logger.warning("noisereduce not available, skipping noise reduction")
            return audio
    
    def save_audio_to_temp(self, audio: np.ndarray, sample_rate: int = 16000) -> Path:
        """
        Save audio array to temporary WAV file.
        
        Returns:
            Path to temporary audio file
        """
        # Create temporary file
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
        temp_path = Path(temp_file.name)
        temp_file.close()
        
        # Normalize audio to prevent clipping
        if audio.max() > 1.0 or audio.min() < -1.0:
            logger.warning(f"Audio values out of range [{audio.min():.4f}, {audio.max():.4f}], normalizing")
            audio = audio / max(abs(audio.max()), abs(audio.min()))
        
        # Write WAV file
        try:
            with wave.open(str(temp_path), 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                audio_16bit = (audio * 32767).astype(np.int16)
                wav_file.writeframes(audio_16bit.tobytes())
            
            logger.debug(f"Audio saved to {temp_path}, shape: {audio.shape}")
            return temp_path
        except Exception as e:
            logger.error(f"Error saving audio: {e}")
            import traceback
            logger.error(traceback.format_exc())
            raise
    
    @measure_latency
    def transcribe_microphone(self, duration: float = 3.0, 
                             apply_noise_reduction: bool = True) -> Dict:
        """
        Record from microphone and transcribe.
        
        Args:
            duration: Recording duration
            apply_noise_reduction: Whether to apply noise reduction
        
        Returns:
            Dict with transcription results
        """
        # Record audio
        audio = self.record_audio(duration=duration)
        
        if audio.size == 0:
            return {
                'text': "",
                'segments': [],
                'language': self.language,
                'confidence': 0.0
            }
        
        # Apply noise reduction
        if apply_noise_reduction:
            audio = self.apply_noise_reduction(audio)
        
        # Transcribe directly from audio array (no temp file needed)
        logger.info("Transcribing from audio array...")
        result = self.transcribe_audio_array(audio, sample_rate=16000)
        
        return result


def main():
    """Test the speech recognizer."""
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["file", "mic"], default="mic",
                       help="Transcription mode")
    parser.add_argument("--file", type=str, help="Path to audio file")
    parser.add_argument("--duration", type=float, default=3.0,
                       help="Recording duration for microphone")
    parser.add_argument("--model", type=str, default="base",
                       choices=["tiny", "base", "small", "medium", "large"])
    
    args = parser.parse_args()
    
    # Initialize recognizer
    recognizer = SpeechRecognizer(model_size=args.model)
    
    if args.mode == "file" and args.file:
        # Transcribe from file
        result = recognizer.transcribe_audio_file(Path(args.file))
        print(f"\nTranscription: {result['text']}")
        print(f"Confidence: {result['confidence']:.2f}")
    
    elif args.mode == "mic":
        # Transcribe from microphone
        print(f"Recording for {args.duration} seconds...")
        result = recognizer.transcribe_microphone(duration=args.duration)
        print(f"\nTranscription: {result['text']}")
        print(f"Confidence: {result['confidence']:.2f}")


if __name__ == "__main__":
    main()

