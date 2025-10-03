"""
Text-to-Phoneme converter using g2p_en and CMU pronunciation dictionary
"""

import re
import string
from typing import List, Tuple, Dict
from g2p_en import G2p
import nltk
from nltk.corpus import cmudict

class TextToPhonemeConverter:
    """Convert text to phonemes using CMU dictionary and g2p_en fallback"""

    def __init__(self):
        """Initialize the converter with CMU dict and g2p_en"""
        self.g2p = G2p()

        # Download CMU dict if not available
        try:
            nltk.data.find('corpora/cmudict')
        except LookupError:
            print("Downloading CMU Pronunciation Dictionary...")
            nltk.download('cmudict')

        self.cmu_dict = cmudict.dict()

        # Common punctuation and special characters to handle
        self.punctuation_map = {
            '.': 'PERIOD',
            ',': 'COMMA',
            '!': 'EXCLAMATION',
            '?': 'QUESTION',
            ';': 'SEMICOLON',
            ':': 'COLON',
            '-': 'DASH',
            "'": 'APOSTROPHE'
        }

    def clean_text(self, text: str) -> str:
        """Clean and normalize text for phoneme conversion"""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text.strip())

        # Convert to lowercase
        text = text.lower()

        #TODO: This is not complete, there should be careful text normalization here
        # For now, skipping the complex for this demo

        return text

    def tokenize_text(self, text: str) -> List[str]:
        """Tokenize text into words, handling punctuation"""
        # Simple tokenization that preserves some punctuation
        tokens = []
        current_word = ""

        for char in text:
            if char.isalnum() or char == "'":
                current_word += char
            else:
                if current_word:
                    tokens.append(current_word)
                    current_word = ""
                if char in self.punctuation_map:
                    # tokens.append(char)
                    pass
                elif char == ' ':
                    continue  # Skip spaces

        if current_word:
            tokens.append(current_word)

        return tokens

    def word_to_phonemes(self, word: str) -> List[str]:
        """Convert a single word to phonemes"""
        word_lower = word.lower()

        # Handle punctuation
        if word in self.punctuation_map:
            return [self.punctuation_map[word]]

        # Try CMU dictionary first (more accurate for common words)
        if word_lower in self.cmu_dict:
            # CMU dict returns multiple pronunciations, take the first one
            phonemes = self.cmu_dict[word_lower][0]
            # Remove stress markers (0, 1, 2) from vowels
            phonemes = [re.sub(r'[012]', '', p) for p in phonemes]
            return phonemes

        # Fallback to g2p_en for OOV words
        try:
            phonemes = self.g2p(word)
            # Filter out non-phoneme symbols
            phonemes = [p for p in phonemes if p.isalpha() and len(p) <= 3]
            return phonemes
        except:
            # Last resort: return the word itself
            return [word.upper()]

    def text_to_phonemes(self, text: str) -> Tuple[List[str], List[str]]:
        """
        Convert text to phonemes

        Returns:
            Tuple of (words, phonemes) where both are lists aligned by position
        """
        # Clean and tokenize text
        cleaned_text = self.clean_text(text)
        words = self.tokenize_text(cleaned_text)

        all_phonemes = []
        processed_words = []

        for word in words:
            if word.strip():  # Skip empty strings
                phonemes = self.word_to_phonemes(word)
                all_phonemes.extend(phonemes)
                processed_words.append(word)

        return processed_words, all_phonemes

    def get_word_phoneme_mapping(self, text: str) -> List[Dict]:
        """
        Get detailed word-to-phoneme mapping

        Returns:
            List of dictionaries with 'word' and 'phonemes' keys
        """
        cleaned_text = self.clean_text(text)
        words = self.tokenize_text(cleaned_text)

        mapping = []
        for word in words:
            if word.strip():
                phonemes = self.word_to_phonemes(word)
                mapping.append({
                    'word': word,
                    'phonemes': phonemes
                })

        return mapping

if __name__ == "__main__":
    # Test the converter
    converter = TextToPhonemeConverter()

    test_text = "Hello world! How are you doing today?"
    words, phonemes = converter.text_to_phonemes(test_text)

    print(f"Text: {test_text}")
    print(f"Words: {words}")
    print(f"Phonemes: {phonemes}")

    mapping = converter.get_word_phoneme_mapping(test_text)
    print("\nWord-to-Phoneme Mapping:")
    for item in mapping:
        print(f"  {item['word']} -> {item['phonemes']}")
