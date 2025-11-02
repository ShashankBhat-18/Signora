"""
Dataset preparation for medical domain sign language phrases.
Creates medical phrasebook with ASL, BSL, and ISL gloss mappings.
"""

import json
import pandas as pd
import random
from pathlib import Path
from typing import Dict, List, Tuple
from src.utils import get_project_root, save_json, logger


class MedicalDatasetPreparator:
    """Prepare and augment medical consultation phrasebook."""
    
    def __init__(self):
        self.project_root = get_project_root()
        self.data_dir = self.project_root / "data"
        self.phrases = []
        
    def _get_base_medical_phrases(self) -> List[Dict]:
        """Generate base medical consultation phrases with gloss mappings."""
        return [
            {
                "english": "How are you feeling today?",
                "asl_gloss": "HOW YOU FEELING TODAY",
                "bsl_gloss": "HOW YOU FEEL TODAY",
                "isl_gloss": "HOW YOU FEEL TODAY"
            },
            {
                "english": "Where does it hurt?",
                "asl_gloss": "WHERE HURT",
                "bsl_gloss": "WHERE HURT",
                "isl_gloss": "WHERE PAIN"
            },
            {
                "english": "Take two tablets twice a day",
                "asl_gloss": "TAKE TWO TABLET TWICE DAY",
                "bsl_gloss": "TAKE TWO TABLET TWO-TIME DAY",
                "isl_gloss": "TAKE TWO MEDICINE TWO-TIME DAY"
            },
            {
                "english": "Drink plenty of water",
                "asl_gloss": "DRINK LOTS WATER",
                "bsl_gloss": "DRINK MANY WATER",
                "isl_gloss": "DRINK MORE WATER"
            },
            {
                "english": "Get enough rest",
                "asl_gloss": "GET ENOUGH REST",
                "bsl_gloss": "GET ENOUGH SLEEP",
                "isl_gloss": "TAKE REST"
            },
            {
                "english": "Take a deep breath",
                "asl_gloss": "TAKE DEEP BREATH",
                "bsl_gloss": "BREATHE DEEP",
                "isl_gloss": "DEEP BREATH"
            },
            {
                "english": "Open your mouth please",
                "asl_gloss": "OPEN MOUTH PLEASE",
                "bsl_gloss": "OPEN MOUTH PLEASE",
                "isl_gloss": "OPEN MOUTH"
            },
            {
                "english": "Show me your throat",
                "asl_gloss": "SHOW ME THROAT",
                "bsl_gloss": "SHOW THROAT",
                "isl_gloss": "OPEN THROAT SHOW"
            },
            {
                "english": "When did symptoms start?",
                "asl_gloss": "WHEN SYMPTOM START",
                "bsl_gloss": "WHEN ILLNESS BEGIN",
                "isl_gloss": "WHEN PROBLEM START"
            },
            {
                "english": "Any allergies to medication?",
                "asl_gloss": "ANY ALLERGY MEDICINE",
                "bsl_gloss": "ALLERGY MEDICINE QUESTION",
                "isl_gloss": "MEDICINE ALLERGY"
            },
            {
                "english": "Temperature is normal",
                "asl_gloss": "TEMPERATURE NORMAL",
                "bsl_gloss": "TEMPERATURE NORMAL",
                "isl_gloss": "BODY HEAT NORMAL"
            },
            {
                "english": "Blood pressure is high",
                "asl_gloss": "BLOOD PRESSURE HIGH",
                "bsl_gloss": "BLOOD PRESSURE HIGH",
                "isl_gloss": "BLOOD PRESSURE MORE"
            },
            {
                "english": "You have a fever",
                "asl_gloss": "YOU HAVE FEVER",
                "bsl_gloss": "FEVER HAVE",
                "isl_gloss": "BODY HOT"
            },
            {
                "english": "Sit down please",
                "asl_gloss": "SIT PLEASE",
                "bsl_gloss": "SIT DOWN PLEASE",
                "isl_gloss": "SIT"
            },
            {
                "english": "Stand up please",
                "asl_gloss": "STAND PLEASE",
                "bsl_gloss": "STAND UP PLEASE",
                "isl_gloss": "STAND"
            },
            {
                "english": "Follow me",
                "asl_gloss": "FOLLOW ME",
                "bsl_gloss": "FOLLOW ME",
                "isl_gloss": "COME WITH ME"
            },
            {
                "english": "Wash your hands",
                "asl_gloss": "WASH HANDS",
                "bsl_gloss": "WASH HANDS",
                "isl_gloss": "WASH HANDS"
            },
            {
                "english": "Take this medicine after food",
                "asl_gloss": "TAKE THIS MEDICINE AFTER FOOD",
                "bsl_gloss": "TAKE MEDICINE AFTER EAT",
                "isl_gloss": "AFTER EAT MEDICINE TAKE"
            },
            {
                "english": "Come back if symptoms persist",
                "asl_gloss": "COME BACK IF SYMPTOM CONTINUE",
                "bsl_gloss": "COME AGAIN IF ILLNESS STAY",
                "isl_gloss": "IF PROBLEM STAY COME AGAIN"
            },
            {
                "english": "Do you have insurance?",
                "asl_gloss": "YOU HAVE INSURANCE",
                "bsl_gloss": "INSURANCE HAVE QUESTION",
                "isl_gloss": "INSURANCE HAVE"
            },
            {
                "english": "You need to get an X-ray",
                "asl_gloss": "YOU NEED X-RAY",
                "bsl_gloss": "X-RAY NEED",
                "isl_gloss": "X-RAY TAKE"
            },
            {
                "english": "Schedule a follow-up appointment",
                "asl_gloss": "SCHEDULE FOLLOW-UP APPOINTMENT",
                "bsl_gloss": "AGAIN APPOINTMENT MAKE",
                "isl_gloss": "AGAIN MEET FIX"
            },
            {
                "english": "Avoid spicy food",
                "asl_gloss": "AVOID SPICY FOOD",
                "bsl_gloss": "NO EAT SPICY",
                "isl_gloss": "SPICY FOOD NO EAT"
            },
            {
                "english": "Apply this ointment twice daily",
                "asl_gloss": "APPLY OINTMENT TWICE DAY",
                "bsl_gloss": "PUT CREAM TWO-TIME DAY",
                "isl_gloss": "CREAM PUT TWO-TIME"
            },
            {
                "english": "Keep the wound clean and dry",
                "asl_gloss": "KEEP WOUND CLEAN DRY",
                "bsl_gloss": "WOUND CLEAN DRY KEEP",
                "isl_gloss": "WOUND CLEAN DRY"
            },
            {
                "english": "No heavy lifting for one week",
                "asl_gloss": "NO HEAVY LIFTING ONE WEEK",
                "bsl_gloss": "NO LIFT HEAVY ONE WEEK",
                "isl_gloss": "ONE WEEK HEAVY LIFT NO"
            },
            {
                "english": "Exercise regularly",
                "asl_gloss": "EXERCISE REGULAR",
                "bsl_gloss": "EXERCISE ALWAYS",
                "isl_gloss": "EXERCISE EVERY DAY"
            },
            {
                "english": "Limit alcohol consumption",
                "asl_gloss": "LIMIT ALCOHOL",
                "bsl_gloss": "ALCOHOL LESS",
                "isl_gloss": "ALCOHOL NO"
            },
            {
                "english": "Quit smoking",
                "asl_gloss": "STOP SMOKE",
                "bsl_gloss": "SMOKE STOP",
                "isl_gloss": "SMOKE NO"
            },
            {
                "english": "Family history of diabetes?",
                "asl_gloss": "FAMILY HISTORY DIABETES",
                "bsl_gloss": "FAMILY DIABETES HAVE QUESTION",
                "isl_gloss": "FAMILY DIABETES"
            },
            {
                "english": "Your weight is okay",
                "asl_gloss": "YOUR WEIGHT OKAY",
                "bsl_gloss": "WEIGHT GOOD",
                "isl_gloss": "WEIGHT NORMAL"
            },
            {
                "english": "Take vitamins daily",
                "asl_gloss": "TAKE VITAMIN EVERY DAY",
                "bsl_gloss": "VITAMIN EVERY DAY",
                "isl_gloss": "VITAMIN EAT EVERY DAY"
            },
            {
                "english": "Lower your arm please",
                "asl_gloss": "LOWER ARM PLEASE",
                "bsl_gloss": "ARM DOWN PLEASE",
                "isl_gloss": "HAND DOWN"
            },
            {
                "english": "Raise your arm",
                "asl_gloss": "RAISE ARM",
                "bsl_gloss": "ARM UP",
                "isl_gloss": "HAND UP"
            },
            {
                "english": "Turn your head to the left",
                "asl_gloss": "TURN HEAD LEFT",
                "bsl_gloss": "HEAD LEFT TURN",
                "isl_gloss": "HEAD LEFT"
            },
            {
                "english": "Turn your head to the right",
                "asl_gloss": "TURN HEAD RIGHT",
                "bsl_gloss": "HEAD RIGHT TURN",
                "isl_gloss": "HEAD RIGHT"
            },
            {
                "english": "Close your eyes",
                "asl_gloss": "CLOSE EYES",
                "bsl_gloss": "EYES CLOSE",
                "isl_gloss": "EYES CLOSE"
            },
            {
                "english": "Open your eyes",
                "asl_gloss": "OPEN EYES",
                "bsl_gloss": "EYES OPEN",
                "isl_gloss": "EYES OPEN"
            },
            {
                "english": "You have a common cold",
                "asl_gloss": "YOU HAVE COMMON COLD",
                "bsl_gloss": "COLD HAVE",
                "isl_gloss": "COLD HAVE"
            },
            {
                "english": "You have an infection",
                "asl_gloss": "YOU HAVE INFECTION",
                "bsl_gloss": "INFECTION HAVE",
                "isl_gloss": "INFECTION"
            }
        ]
    
    def _augment_phrases(self, phrases: List[Dict]) -> List[Dict]:
        """Apply data augmentation to phrases."""
        augmented = []
        
        for phrase in phrases:
            augmented.append(phrase)
            
            # Paraphrase variations
            english = phrase['english']
            
            # Question variations
            if '?' in english:
                if english.startswith('Do you'):
                    variation = english.replace('Do you', 'Any')
                    augmented.append({
                        **phrase,
                        'english': variation,
                        'variant': 'question'
                    })
            # Instruction variations
            elif 'please' in english.lower():
                variation = english.replace(' please', '')
                augmented.append({
                    **phrase,
                    'english': variation,
                    'variant': 'instruction'
                })
        
        return augmented
    
    def create_gloss_dictionaries(self):
        """Create separate gloss dictionaries for each sign language."""
        gloss_dicts = {
            'aslg_gloss_dict.json': {},
            'bsl_gloss_dict.json': {},
            'isl_gloss_dict.json': {}
        }
        
        for phrase in self.phrases:
            english = phrase['english'].lower().strip()
            gloss_dicts['aslg_gloss_dict.json'][english] = phrase['asl_gloss']
            gloss_dicts['bsl_gloss_dict.json'][english] = phrase['bsl_gloss']
            gloss_dicts['isl_gloss_dict.json'][english] = phrase['isl_gloss']
        
        # Save dictionaries
        for filename, dictionary in gloss_dicts.items():
            filepath = self.data_dir / filename
            save_json(dictionary, filepath)
            logger.info(f"Created {filename} with {len(dictionary)} entries")
    
    def create_phrasebook_csv(self):
        """Create CSV phrasebook for easy viewing."""
        df = pd.DataFrame(self.phrases)
        csv_path = self.data_dir / "medical_phrasebook.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"Created medical_phrasebook.csv with {len(df)} phrases")
    
    def prepare_dataset(self):
        """Main method to prepare complete dataset."""
        logger.info("Starting dataset preparation...")
        
        # Get base phrases
        base_phrases = self._get_base_medical_phrases()
        logger.info(f"Generated {len(base_phrases)} base medical phrases")
        
        # Augment phrases
        self.phrases = self._augment_phrases(base_phrases)
        logger.info(f"Total phrases after augmentation: {len(self.phrases)}")
        
        # Create outputs
        self.create_gloss_dictionaries()
        self.create_phrasebook_csv()
        
        logger.info("Dataset preparation complete!")


def main():
    """Entry point for dataset preparation."""
    preparator = MedicalDatasetPreparator()
    preparator.prepare_dataset()


if __name__ == "__main__":
    main()

