"""
Text preprocessing for medical domain.
Cleans, normalizes text and performs Named Entity Recognition.
"""

import re
import spacy
from typing import List, Dict, Tuple, Optional
from src.utils import logger, GPU_INFO
from dataclasses import dataclass

# Try to load spacy model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    logger.warning("spaCy model 'en_core_web_sm' not found. Install with: python -m spacy download en_core_web_sm")
    nlp = None


@dataclass
class PreprocessedText:
    """Container for preprocessed text results."""
    original: str
    cleaned: str
    normalized: str
    tokens: List[str]
    entities: List[Dict]
    sign_grammar: str


class MedicalTextPreprocessor:
    """Preprocess medical consultation text for sign language."""
    
    # Medical filler words and false starts
    FILLER_WORDS = [
        'um', 'uh', 'er', 'ah', 'well', 'like', 'you know',
        'actually', 'basically', 'sort of', 'kind of'
    ]
    
    # Medical stop words (words that don't translate to sign)
    STOP_WORDS = [
        'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
        'could', 'should', 'may', 'might', 'can', 'must'
    ]
    
    # Common medical abbreviations expansion
    MEDICAL_ABBREVS = {
        'bp': 'blood pressure',
        'hr': 'heart rate',
        'temp': 'temperature',
        'vs': 'vital signs',
        'rx': 'prescription',
        'prn': 'as needed',
        'tid': 'three times a day',
        'bid': 'twice a day',
        'qid': 'four times a day'
    }
    
    def __init__(self):
        self.nlp = nlp if nlp else None
    
    def remove_punctuation(self, text: str) -> str:
        """Remove punctuation except sentence-ending punctuation."""
        # Keep . ! ? for sentence boundaries, remove others
        cleaned = re.sub(r'[^\w\s\.\!\?]', '', text)
        return cleaned
    
    def expand_abbreviations(self, text: str) -> str:
        """Expand common medical abbreviations."""
        words = text.lower().split()
        expanded = []
        
        for word in words:
            if word in self.MEDICAL_ABBREVS:
                expanded.append(self.MEDICAL_ABBREVS[word])
            else:
                expanded.append(word)
        
        return ' '.join(expanded)
    
    def remove_fillers(self, text: str) -> str:
        """Remove filler words and false starts."""
        words = text.split()
        cleaned = [w for w in words if w.lower() not in self.FILLER_WORDS]
        return ' '.join(cleaned)
    
    def normalize_numbers(self, text: str) -> str:
        """Normalize numbers to words for better sign language translation."""
        # Convert digits to words (basic conversion)
        number_words = {
            '0': 'zero', '1': 'one', '2': 'two', '3': 'three',
            '4': 'four', '5': 'five', '6': 'six', '7': 'seven',
            '8': 'eight', '9': 'nine', '10': 'ten'
        }
        
        normalized = text
        for digit, word in number_words.items():
            normalized = re.sub(r'\b' + digit + r'\b', word, normalized)
        
        return normalized
    
    def convert_to_sign_grammar(self, text: str) -> str:
        """
        Convert English to simplified sign-language-compatible grammar.
        Removes articles and simplifies sentence structure.
        """
        words = text.split()
        
        # Remove articles and some stop words
        filtered = [w for w in words if w.lower() not in self.STOP_WORDS]
        
        # Basic reordering: put important nouns first
        simplified = ' '.join(filtered)
        
        return simplified
    
    def extract_entities(self, text: str) -> List[Dict]:
        """Extract medical entities using spaCy NER."""
        entities = []
        
        if not self.nlp:
            # Fallback: basic regex patterns for medical terms
            patterns = {
                'MEDICATION': r'\b(tablet|medicine|pill|drug|medication)\b',
                'FREQUENCY': r'\b(daily|twice|three times|weekly|hourly)\b',
                'BODY_PART': r'\b(head|arm|leg|hand|eye|ear|throat|chest|back|stomach)\b',
                'SYMPTOM': r'\b(pain|hurt|ache|fever|cough|cold|sore)\b',
                'TIME': r'\b(day|week|month|morning|afternoon|evening)\b'
            }
            
            for label, pattern in patterns.items():
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    entities.append({
                        'text': match.group(),
                        'label': label,
                        'start': match.start(),
                        'end': match.end()
                    })
        else:
            # Use spaCy NER
            doc = self.nlp(text)
            for ent in doc.ents:
                entities.append({
                    'text': ent.text,
                    'label': ent.label_,
                    'start': ent.start_char,
                    'end': ent.end_char
                })
        
        return entities
    
    def preprocess(self, text: str) -> PreprocessedText:
        """
        Complete preprocessing pipeline.
        Returns PreprocessedText object with all results.
        """
        if not text or len(text.strip()) == 0:
            logger.warning("Empty text provided for preprocessing")
            return PreprocessedText(
                original=text,
                cleaned="",
                normalized="",
                tokens=[],
                entities=[],
                sign_grammar=""
            )
        
        original = text.strip()
        
        # Step 1: Basic cleaning
        cleaned = self.remove_punctuation(original).strip()
        logger.debug(f"After punctuation removal: {cleaned}")
        
        # Step 2: Expand abbreviations
        cleaned = self.expand_abbreviations(cleaned)
        logger.debug(f"After abbreviation expansion: {cleaned}")
        
        # Step 3: Remove fillers
        cleaned = self.remove_fillers(cleaned)
        logger.debug(f"After filler removal: {cleaned}")
        
        # Step 4: Normalize numbers
        normalized = self.normalize_numbers(cleaned)
        logger.debug(f"After number normalization: {normalized}")
        
        # Step 5: Tokenize
        tokens = normalized.split()
        
        # Step 6: Convert to sign grammar
        sign_grammar = self.convert_to_sign_grammar(normalized)
        logger.debug(f"Sign grammar format: {sign_grammar}")
        
        # Step 7: Extract entities
        entities = self.extract_entities(normalized)
        logger.debug(f"Extracted {len(entities)} entities")
        
        return PreprocessedText(
            original=original,
            cleaned=cleaned,
            normalized=normalized,
            tokens=tokens,
            entities=entities,
            sign_grammar=sign_grammar
        )
    
    def batch_preprocess(self, texts: List[str]) -> List[PreprocessedText]:
        """Preprocess multiple texts in batch."""
        results = []
        for text in texts:
            results.append(self.preprocess(text))
        return results


def main():
    """Test the preprocessor."""
    preprocessor = MedicalTextPreprocessor()
    
    test_cases = [
        "How are you feeling today?",
        "Take 2 tablets twice a day",
        "Where does it hurt?",
        "Your bp is normal",
        "Um, well, like, you know, drink plenty of water",
    ]
    
    for text in test_cases:
        print(f"\nOriginal: {text}")
        result = preprocessor.preprocess(text)
        print(f"Cleaned: {result.cleaned}")
        print(f"Normalized: {result.normalized}")
        print(f"Sign Grammar: {result.sign_grammar}")
        print(f"Entities: {result.entities}")


if __name__ == "__main__":
    main()

