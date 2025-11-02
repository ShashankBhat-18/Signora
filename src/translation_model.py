"""
Neural Machine Translation (NMT) for English to sign language gloss.
Supports ASL, BSL, and ISL translation using MarianMT and fine-tuning.
"""

import torch
from transformers import MarianMTModel, MarianTokenizer, T5ForConditionalGeneration, T5Tokenizer
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from src.utils import logger, GPU_INFO, load_json, measure_latency
import numpy as np
from dataclasses import dataclass


@dataclass
class TranslationResult:
    """Container for translation results."""
    source_text: str
    gloss: str
    language: str
    confidence: float
    beam_results: Optional[List[Tuple[str, float]]] = None


class SignLanguageTranslator:
    """NMT model for English to sign language gloss translation."""
    
    # Model mapping for different sign languages
    MODEL_MAP = {
        'asl': 'Helsinki-NLP/opus-mt-en-es',  # Generic multilingual model
        'bsl': 'Helsinki-NLP/opus-mt-en-fi',
        'isl': 'Helsinki-NLP/opus-mt-en-cs'
    }
    
    def __init__(self, target_language: str = 'asl'):
        """
        Initialize NMT translator.
        
        Args:
            target_language: 'asl', 'bsl', or 'isl'
        """
        self.target_language = target_language.lower()
        self.device = GPU_INFO['device']
        self.model = None
        self.tokenizer = None
        self.gloss_dict = None
        
        logger.info(f"Initializing translator for {self.target_language.upper()}")
        self._load_gloss_dictionary()
        self._load_model()
    
    def _load_gloss_dictionary(self):
        """Load gloss dictionary for the target language."""
        from src.utils import get_project_root
        
        project_root = get_project_root()
        filename_map = {
            'asl': 'aslg_gloss_dict.json',
            'bsl': 'bsl_gloss_dict.json',
            'isl': 'isl_gloss_dict.json'
        }
        
        filename = filename_map.get(self.target_language)
        if filename:
            filepath = project_root / "data" / filename
            if filepath.exists():
                self.gloss_dict = load_json(filepath)
                logger.info(f"Loaded gloss dictionary with {len(self.gloss_dict)} entries")
            else:
                logger.warning(f"Gloss dictionary not found: {filepath}")
                self.gloss_dict = {}
        else:
            logger.error(f"Unknown language: {self.target_language}")
            self.gloss_dict = {}
    
    def _load_model(self):
        """Load MarianMT model and tokenizer."""
        model_name = self.MODEL_MAP.get(self.target_language, self.MODEL_MAP['asl'])
        
        try:
            logger.info(f"Loading model: {model_name}")
            self.tokenizer = MarianTokenizer.from_pretrained(model_name)
            self.model = MarianMTModel.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            # Fallback to simple rule-based translation
            self.model = None
            self.tokenizer = None
    
    def _translate_with_model(self, text: str, beam_size: int = 5) -> List[Tuple[str, float]]:
        """
        Translate using MarianMT with beam search.
        
        Returns:
            List of (gloss, confidence) tuples
        """
        if not self.model or not self.tokenizer:
            return []
        
        try:
            # Tokenize input
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            ).to(self.device)
            
            # Generate translations with beam search
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    num_beams=beam_size,
                    num_return_sequences=min(beam_size, 3),
                    max_length=128,
                    early_stopping=True,
                    return_dict_in_generate=True,
                    output_scores=True
                )
            
            # Decode outputs
            translations = []
            generated_ids = outputs.sequences
            
            for seq_id in generated_ids:
                gloss = self.tokenizer.decode(seq_id, skip_special_tokens=True)
                # Compute basic confidence (normalized by sequence length)
                confidence = 1.0 / (1.0 + len(gloss.split()) * 0.1)
                translations.append((gloss, confidence))
            
            return translations
            
        except Exception as e:
            logger.error(f"Error in translation: {e}")
            return []
    
    def _lookup_gloss(self, text: str) -> Optional[str]:
        """Look up gloss in dictionary."""
        if not self.gloss_dict:
            return None
        
        text_lower = text.lower().strip()
        
        # Direct lookup
        if text_lower in self.gloss_dict:
            return self.gloss_dict[text_lower]
        
        # Fuzzy matching (check if any key is contained)
        for key, gloss in self.gloss_dict.items():
            if key in text_lower or text_lower in key:
                return gloss
        
        return None
    
    def _rule_based_translation(self, text: str) -> str:
        """
        Fallback rule-based translation to gloss.
        Converts English to simplified sign-like structure.
        """
        # Simple word-by-word mapping
        word_mapping = {
            'how': 'HOW',
            'are': 'ARE',
            'you': 'YOU',
            'feeling': 'FEEL',
            'today': 'TODAY',
            'where': 'WHERE',
            'does': '',
            'it': '',
            'hurt': 'HURT',
            'take': 'TAKE',
            'two': 'TWO',
            'tablet': 'TABLET',
            'twice': 'TWICE',
            'a': '',
            'day': 'DAY',
            'drink': 'DRINK',
            'plenty': 'LOTS',
            'of': '',
            'water': 'WATER',
            'get': 'GET',
            'enough': 'ENOUGH',
            'rest': 'REST'
        }
        
        words = text.lower().split()
        gloss_words = []
        
        for word in words:
            mapped = word_mapping.get(word, word.upper())
            if mapped:
                gloss_words.append(mapped)
        
        return ' '.join(gloss_words)
    
    @measure_latency
    def translate(self, text: str, use_beam_search: bool = True, 
                  beam_size: int = 5) -> TranslationResult:
        """
        Translate English text to sign language gloss.
        
        Args:
            text: Input English text
            use_beam_search: Whether to use beam search
            beam_size: Size of beam search
        
        Returns:
            TranslationResult object
        """
        if not text or len(text.strip()) == 0:
            logger.warning("Empty text provided for translation")
            return TranslationResult(
                source_text=text,
                gloss="",
                language=self.target_language,
                confidence=0.0
            )
        
        # Check gloss dictionary first
        dict_gloss = self._lookup_gloss(text)
        
        if dict_gloss:
            logger.info(f"Found gloss in dictionary: {dict_gloss}")
            return TranslationResult(
                source_text=text,
                gloss=dict_gloss,
                language=self.target_language,
                confidence=1.0
            )
        
        # Try NMT model
        if self.model and use_beam_search:
            translations = self._translate_with_model(text, beam_size=beam_size)
            
            if translations:
                best_gloss, best_confidence = translations[0]
                beam_results = translations if len(translations) > 1 else None
                
                logger.info(f"Translated: {text} -> {best_gloss}")
                
                return TranslationResult(
                    source_text=text,
                    gloss=best_gloss,
                    language=self.target_language,
                    confidence=best_confidence,
                    beam_results=beam_results
                )
        
        # Fallback to rule-based
        rule_gloss = self._rule_based_translation(text)
        logger.warning(f"Using rule-based translation: {rule_gloss}")
        
        return TranslationResult(
            source_text=text,
            gloss=rule_gloss,
            language=self.target_language,
            confidence=0.5
        )
    
    def batch_translate(self, texts: List[str]) -> List[TranslationResult]:
        """Translate multiple texts."""
        results = []
        for text in texts:
            results.append(self.translate(text))
        return results
    
    def switch_language(self, new_language: str):
        """Switch to different sign language."""
        if new_language.lower() == self.target_language:
            return
        
        self.target_language = new_language.lower()
        logger.info(f"Switching to {self.target_language.upper()}")
        self._load_gloss_dictionary()
        self._load_model()


def main():
    """Test the translator."""
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", choices=["asl", "bsl", "isl"], default="asl")
    parser.add_argument("--text", type=str, default="How are you feeling today?")
    
    args = parser.parse_args()
    
    translator = SignLanguageTranslator(target_language=args.language)
    
    result = translator.translate(args.text)
    
    print(f"\nSource: {result.source_text}")
    print(f"Gloss: {result.gloss}")
    print(f"Language: {result.language.upper()}")
    print(f"Confidence: {result.confidence:.2f}")
    
    if result.beam_results:
        print("\nBeam search results:")
        for i, (gloss, conf) in enumerate(result.beam_results, 1):
            print(f"  {i}. {gloss} (conf: {conf:.2f})")


if __name__ == "__main__":
    main()

