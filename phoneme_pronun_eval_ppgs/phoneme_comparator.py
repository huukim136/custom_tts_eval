"""
Phoneme comparator for pronunciation accuracy assessment
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from difflib import SequenceMatcher
import editdistance

class PhonemeComparator:
    """Compare expected and actual phoneme sequences for pronunciation assessment"""

    def __init__(self):
        """Initialize phoneme comparator with phoneme similarity mappings"""

        # Define phoneme similarity groups (phones that are often confused)
        self.similarity_groups = {
            'stops': {
                'voiced': ['B', 'D', 'G'],
                'voiceless': ['P', 'T', 'K']
            },
            'fricatives': {
                'voiced': ['V', 'DH', 'Z', 'ZH'],
                'voiceless': ['F', 'TH', 'S', 'SH']
            },
            'vowels': {
                'front_high': ['IY', 'IH'],
                'front_mid': ['EH', 'AE'],
                'back_high': ['UW', 'UH'],
                'back_mid': ['OW', 'AO'],
                'central': ['AH', 'ER']
            },
            'nasals': ['M', 'N', 'NG'],
            'liquids': ['L', 'R'],
            'semivowels': ['W', 'Y']
        }

        # Create phoneme similarity matrix
        self._create_similarity_matrix()

    def _create_similarity_matrix(self):
        """Create phoneme similarity scoring matrix"""
        # Get all unique phonemes
        all_phonemes = set()
        for group in self.similarity_groups.values():
            if isinstance(group, dict):
                for subgroup in group.values():
                    all_phonemes.update(subgroup)
            else:
                all_phonemes.update(group)

        # Create similarity matrix
        self.similarity_matrix = {}
        for p1 in all_phonemes:
            self.similarity_matrix[p1] = {}
            for p2 in all_phonemes:
                self.similarity_matrix[p1][p2] = self._calculate_phoneme_similarity(p1, p2)

    def _calculate_phoneme_similarity(self, phoneme1: str, phoneme2: str) -> float:
        """Calculate similarity score between two phonemes"""
        if phoneme1 == phoneme2:
            return 1.0

        # Check if phonemes are in the same similarity group
        for group_name, group in self.similarity_groups.items():
            if isinstance(group, dict):
                # Check subgroups
                for subgroup in group.values():
                    if phoneme1 in subgroup and phoneme2 in subgroup:
                        return 0.8  # High similarity within subgroup

                # Check if in different subgroups of same group
                in_group1 = any(phoneme1 in subgroup for subgroup in group.values())
                in_group2 = any(phoneme2 in subgroup for subgroup in group.values())
                if in_group1 and in_group2:
                    return 0.5  # Medium similarity within group
            else:
                # Simple group
                if phoneme1 in group and phoneme2 in group:
                    return 0.7

        # Default similarity for different phoneme types
        return 0.0

    def align_phoneme_sequences(self, expected: List[str], actual: List[str]) -> List[Tuple[Optional[str], Optional[str]]]:
        """
        Align two phoneme sequences using dynamic programming

        Args:
            expected: Expected phoneme sequence
            actual: Actual phoneme sequence from audio

        Returns:
            List of (expected_phoneme, actual_phoneme) tuples, with None for insertions/deletions
        """
        # Use SequenceMatcher for basic alignment
        matcher = SequenceMatcher(None, expected, actual)
        aligned_pairs = []

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == 'equal':
                # Perfect matches
                for k in range(i2 - i1):
                    aligned_pairs.append((expected[i1 + k], actual[j1 + k]))
            elif tag == 'replace':
                # Substitutions
                max_len = max(i2 - i1, j2 - j1)
                for k in range(max_len):
                    exp_phoneme = expected[i1 + k] if i1 + k < i2 else None
                    act_phoneme = actual[j1 + k] if j1 + k < j2 else None
                    aligned_pairs.append((exp_phoneme, act_phoneme))
            elif tag == 'delete':
                # Deletions (missing phonemes in actual)
                for k in range(i2 - i1):
                    aligned_pairs.append((expected[i1 + k], None))
            elif tag == 'insert':
                # Insertions (extra phonemes in actual)
                for k in range(j2 - j1):
                    aligned_pairs.append((None, actual[j1 + k]))

        return aligned_pairs

    def calculate_phoneme_accuracy(self, expected: List[str], actual: List[str]) -> Dict[str, float]:
        """
        Calculate various phoneme accuracy metrics

        Args:
            expected: Expected phoneme sequence
            actual: Actual phoneme sequence

        Returns:
            Dictionary with accuracy metrics
        """
        if not expected:
            return {'exact_match': 0.0, 'similarity_score': 0.0, 'phoneme_error_rate': 1.0}

        # Align sequences
        aligned_pairs = self.align_phoneme_sequences(expected, actual)

        # Calculate metrics
        exact_matches = 0
        similarity_sum = 0.0
        total_expected = len(expected)

        substitutions = 0
        deletions = 0
        insertions = 0

        for exp_phoneme, act_phoneme in aligned_pairs:
            if exp_phoneme is None:
                # Insertion
                insertions += 1
            elif act_phoneme is None:
                # Deletion
                deletions += 1
            else:
                # Substitution or match
                if exp_phoneme == act_phoneme:
                    exact_matches += 1
                    similarity_sum += 1.0
                else:
                    substitutions += 1
                    # Use similarity matrix if available
                    if exp_phoneme in self.similarity_matrix and act_phoneme in self.similarity_matrix[exp_phoneme]:
                        similarity_sum += self.similarity_matrix[exp_phoneme][act_phoneme]

        # Calculate final metrics
        exact_match_rate = exact_matches / total_expected if total_expected > 0 else 0.0
        similarity_score = similarity_sum / total_expected if total_expected > 0 else 0.0

        # Phoneme Error Rate (PER) - similar to WER but for phonemes
        per = (substitutions + deletions + insertions) / total_expected if total_expected > 0 else 1.0

        return {
            'exact_match_rate': exact_match_rate,
            'similarity_score': similarity_score,
            'phoneme_error_rate': per,
            'substitutions': substitutions,
            'deletions': deletions,
            'insertions': insertions,
            'total_expected': total_expected,
            'total_actual': len(actual)
        }

    def analyze_error_patterns(self, expected: List[str], actual: List[str]) -> Dict[str, List[Tuple[str, str]]]:
        """
        Analyze specific error patterns in pronunciation

        Returns:
            Dictionary categorizing different types of pronunciation errors
        """
        aligned_pairs = self.align_phoneme_sequences(expected, actual)

        error_patterns = {
            'substitutions': [],
            'deletions': [],
            'insertions': [],
            'voicing_errors': [],
            'manner_errors': [],
            'place_errors': []
        }

        for exp_phoneme, act_phoneme in aligned_pairs:
            if exp_phoneme is None:
                error_patterns['insertions'].append(('', act_phoneme))
            elif act_phoneme is None:
                error_patterns['deletions'].append((exp_phoneme, ''))
            elif exp_phoneme != act_phoneme:
                error_patterns['substitutions'].append((exp_phoneme, act_phoneme))

                # Classify substitution error types
                if self._is_voicing_error(exp_phoneme, act_phoneme):
                    error_patterns['voicing_errors'].append((exp_phoneme, act_phoneme))
                elif self._is_manner_error(exp_phoneme, act_phoneme):
                    error_patterns['manner_errors'].append((exp_phoneme, act_phoneme))
                elif self._is_place_error(exp_phoneme, act_phoneme):
                    error_patterns['place_errors'].append((exp_phoneme, act_phoneme))

        return error_patterns

    def _is_voicing_error(self, phoneme1: str, phoneme2: str) -> bool:
        """Check if substitution is a voicing error (voiced/voiceless confusion)"""
        # Check stops
        voiced_stops = self.similarity_groups['stops']['voiced']
        voiceless_stops = self.similarity_groups['stops']['voiceless']

        if ((phoneme1 in voiced_stops and phoneme2 in voiceless_stops) or
            (phoneme1 in voiceless_stops and phoneme2 in voiced_stops)):
            return True

        # Check fricatives
        voiced_fric = self.similarity_groups['fricatives']['voiced']
        voiceless_fric = self.similarity_groups['fricatives']['voiceless']

        if ((phoneme1 in voiced_fric and phoneme2 in voiceless_fric) or
            (phoneme1 in voiceless_fric and phoneme2 in voiced_fric)):
            return True

        return False

    def _is_manner_error(self, phoneme1: str, phoneme2: str) -> bool:
        """Check if substitution is a manner of articulation error"""
        # This is a simplified check - in practice, you'd want more detailed phonetic features
        consonant_groups = ['stops', 'fricatives', 'nasals', 'liquids', 'semivowels']

        p1_groups = []
        p2_groups = []

        for group_name in consonant_groups:
            group = self.similarity_groups[group_name]
            if isinstance(group, dict):
                for subgroup in group.values():
                    if phoneme1 in subgroup:
                        p1_groups.append(group_name)
                    if phoneme2 in subgroup:
                        p2_groups.append(group_name)
            else:
                if phoneme1 in group:
                    p1_groups.append(group_name)
                if phoneme2 in group:
                    p2_groups.append(group_name)

        # If they're in different manner groups, it's a manner error
        return len(set(p1_groups) & set(p2_groups)) == 0 and (p1_groups and p2_groups)

    def _is_place_error(self, phoneme1: str, phoneme2: str) -> bool:
        """Check if substitution is a place of articulation error"""
        # This is a simplified implementation
        # In practice, you'd want detailed phonetic feature matrices
        return False  # Placeholder for now

    def calculate_detailed_scores(self, expected_phonemes: List[str],
                                actual_phonemes: List[str],
                                expected_timing: Optional[List[Dict]] = None,
                                actual_timing: Optional[List[Dict]] = None) -> Dict:
        """
        Calculate comprehensive pronunciation assessment scores

        Args:
            expected_phonemes: Expected phoneme sequence
            actual_phonemes: Actual phoneme sequence from MFA
            expected_timing: Optional timing information for expected phonemes
            actual_timing: Optional timing information from MFA

        Returns:
            Comprehensive pronunciation assessment
        """
        # Basic accuracy metrics
        accuracy_metrics = self.calculate_phoneme_accuracy(expected_phonemes, actual_phonemes)

        # Error pattern analysis
        error_patterns = self.analyze_error_patterns(expected_phonemes, actual_phonemes)

        # Timing analysis (if available)
        timing_metrics = {}
        if expected_timing and actual_timing:
            timing_metrics = self._analyze_timing(expected_timing, actual_timing)

        return {
            'accuracy_metrics': accuracy_metrics,
            'error_patterns': error_patterns,
            'timing_metrics': timing_metrics,
            'expected_phonemes': expected_phonemes,
            'actual_phonemes': actual_phonemes
        }

    def _analyze_timing(self, expected_timing: List[Dict], actual_timing: List[Dict]) -> Dict:
        """Analyze timing patterns between expected and actual pronunciation"""
        # This is a placeholder for timing analysis
        # In practice, you'd analyze phoneme durations, speech rate, etc.
        return {
            'total_duration_expected': sum(t.get('duration', 0) for t in expected_timing),
            'total_duration_actual': sum(t.get('duration', 0) for t in actual_timing),
            'speech_rate_ratio': len(actual_timing) / sum(t.get('duration', 0.001) for t in actual_timing)
        }

if __name__ == "__main__":
    # Test the comparator
    comparator = PhonemeComparator()

    # Test with sample phoneme sequences
    expected = ['HH', 'EH', 'L', 'OW', 'W', 'ER', 'L', 'D']
    actual = ['HH', 'AH', 'L', 'OW', 'W', 'ER', 'L', 'D']

    print("Expected phonemes:", expected)
    print("Actual phonemes:", actual)

    # Calculate accuracy
    accuracy = comparator.calculate_phoneme_accuracy(expected, actual)
    print("\nAccuracy metrics:")
    for metric, value in accuracy.items():
        print(f"  {metric}: {value:.3f}")

    # Analyze errors
    errors = comparator.analyze_error_patterns(expected, actual)
    print("\nError patterns:")
    for error_type, error_list in errors.items():
        if error_list:
            print(f"  {error_type}: {error_list}")

    # Test alignment
    alignment = comparator.align_phoneme_sequences(expected, actual)
    print("\nPhoneme alignment:")
    for exp, act in alignment:
        print(f"  {exp} -> {act}")