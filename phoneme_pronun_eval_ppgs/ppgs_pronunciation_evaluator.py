"""
Main Pronunciation Evaluator class using PPGs for phoneme extraction
"""

import os
import sys
import time
from typing import Dict, List, Tuple, Optional
import json

# Add parent directory to path to import from MFA version
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'phoneme_pronun_eval_mfa'))

from utils.text_to_phoneme import TextToPhonemeConverter
from ppgs_phoneme_extractor import PPGSPhonemeExtractor

from phoneme_comparator import PhonemeComparator
from pronunciation_metrics import PronunciationMetrics

class PPGSPronunciationEvaluator:
    """
    Main class for phoneme-level pronunciation assessment using PPGs
    Coordinates text-to-phoneme conversion, PPGs extraction, comparison, and scoring
    """

    def __init__(self, gpu: Optional[int] = None):
        """
        Initialize the pronunciation evaluator

        Args:
            gpu: GPU index for PPGs inference (None for CPU)
        """
        print("Initializing PPGS Pronunciation Evaluator...")

        # Initialize components
        self.text_to_phoneme = TextToPhonemeConverter()
        self.phoneme_extractor = PPGSPhonemeExtractor(gpu=gpu)
        self.phoneme_comparator = PhonemeComparator()
        self.metrics_calculator = PronunciationMetrics()

        print("PPGS Pronunciation Evaluator initialized successfully!")

    def evaluate_single_file(self, audio_path: str, text: str, verbose: bool = True) -> Dict:
        """
        Evaluate pronunciation for a single audio file

        Args:
            audio_path: Path to audio file
            text: Corresponding text transcript
            verbose: Whether to print progress information

        Returns:
            Dictionary with comprehensive pronunciation assessment
        """
        if verbose:
            print(f"\nEvaluating: {os.path.basename(audio_path)}")
            print(f"Text: {text}")

        start_time = time.time()

        try:
            # Step 1: Convert text to expected phonemes
            if verbose:
                print("1. Converting text to phonemes...")

            words, expected_phonemes = self.text_to_phoneme.text_to_phonemes(text)

            if verbose:
                print(f"   Expected phonemes: {expected_phonemes}")

            # Step 2: Extract phonemes from audio using PPGs
            if verbose:
                print("2. Extracting phonemes from audio using PPGs...")

            actual_phonemes, success = self.phoneme_extractor.extract_phonemes(
                audio_path, 
                merge_consecutive=True,
                return_confidence=False
            )

            if not success:
                return {
                    'success': False,
                    'error': 'PPGs phoneme extraction failed',
                    'audio_path': audio_path,
                    'text': text
                }

            # Also get detailed phoneme data with confidence
            actual_phoneme_data, _ = self.phoneme_extractor.extract_phonemes(
                audio_path,
                merge_consecutive=True,
                return_confidence=True
            )

            if verbose:
                print(f"   Extracted phonemes: {actual_phonemes}")

            # Step 3: Compare phoneme sequences
            if verbose:
                print("3. Comparing phoneme sequences...")

            comparison_results = self.phoneme_comparator.calculate_detailed_scores(
                expected_phonemes, actual_phonemes
            )

            # Step 4: Calculate metrics and generate report
            if verbose:
                print("4. Calculating metrics...")

            report = self.metrics_calculator.generate_pronunciation_report(comparison_results)

            # Add timing information
            total_time = time.time() - start_time

            # Compile final results
            results = {
                'success': True,
                'audio_path': audio_path,
                'text': text,
                'processing_time': total_time,
                'expected_phonemes': expected_phonemes,
                'actual_phonemes': actual_phonemes,
                'actual_phoneme_data': actual_phoneme_data,
                'word_phoneme_mapping': self.text_to_phoneme.get_word_phoneme_mapping(text),
                'pronunciation_report': report,
                'raw_comparison': comparison_results
            }

            if verbose:
                print(f"5. Evaluation completed in {total_time:.2f}s")
                print(f"   Overall Score: {report['overall_score']:.1f}/100")
                print(f"   Performance Level: {report['performance_level']}")

            return results

        except Exception as e:
            error_msg = f"Error during evaluation: {str(e)}"
            if verbose:
                print(f"ERROR: {error_msg}")
                import traceback
                traceback.print_exc()

            return {
                'success': False,
                'error': error_msg,
                'audio_path': audio_path,
                'text': text,
                'processing_time': time.time() - start_time
            }

    def evaluate_batch(self, audio_text_pairs: List[Tuple[str, str]],
                      output_dir: Optional[str] = None,
                      verbose: bool = True) -> Dict:
        """
        Evaluate pronunciation for multiple audio files

        Args:
            audio_text_pairs: List of (audio_path, text) tuples
            output_dir: Optional directory to save detailed results
            verbose: Whether to print progress information

        Returns:
            Dictionary with batch evaluation results and statistics
        """
        if verbose:
            print(f"\nStarting batch evaluation of {len(audio_text_pairs)} files...")

        batch_start_time = time.time()
        individual_results = []
        successful_evaluations = []

        for i, (audio_path, text) in enumerate(audio_text_pairs):
            if verbose:
                print(f"\n--- File {i+1}/{len(audio_text_pairs)} ---")

            result = self.evaluate_single_file(audio_path, text, verbose=verbose)
            individual_results.append(result)

            if result['success']:
                successful_evaluations.append(result)

        # Calculate batch metrics
        if verbose:
            print("\nCalculating batch statistics...")

        batch_metrics = self.metrics_calculator.calculate_batch_metrics(successful_evaluations)

        # Compile batch results
        batch_results = {
            'batch_summary': {
                'total_files': len(audio_text_pairs),
                'successful_evaluations': len(successful_evaluations),
                'failed_evaluations': len(audio_text_pairs) - len(successful_evaluations),
                'success_rate': len(successful_evaluations) / len(audio_text_pairs) * 100 if audio_text_pairs else 0,
                'total_processing_time': time.time() - batch_start_time
            },
            'batch_metrics': batch_metrics,
            'individual_results': individual_results
        }

        # Save results if output directory specified
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

            # Save detailed results
            results_path = os.path.join(output_dir, 'ppgs_pronunciation_evaluation_results.json')
            self.metrics_calculator.export_results_to_json(batch_results, results_path)

            # Save summary report
            summary_report = self.metrics_calculator.create_summary_report(batch_metrics)
            summary_path = os.path.join(output_dir, 'ppgs_pronunciation_summary_report.txt')
            with open(summary_path, 'w', encoding='utf-8') as f:
                f.write(summary_report)

            if verbose:
                print(f"\nResults saved to: {output_dir}")

        if verbose:
            print(f"\nBatch evaluation completed!")
            print(f"Success rate: {batch_results['batch_summary']['success_rate']:.1f}%")
            if successful_evaluations:
                mean_score = batch_metrics['overall_statistics']['mean_score']
                print(f"Mean pronunciation score: {mean_score:.1f}/100")

        return batch_results

    def evaluate_directory(self, wav_dir: str, text_dir: str,
                          output_dir: Optional[str] = None,
                          file_extension: str = '.wav',
                          verbose: bool = True) -> Dict:
        """
        Evaluate all matching audio and text files in directories

        Args:
            wav_dir: Directory containing audio files
            text_dir: Directory containing text files
            output_dir: Optional output directory for results
            file_extension: Audio file extension to look for
            verbose: Whether to print progress

        Returns:
            Batch evaluation results
        """
        if verbose:
            print(f"Scanning directories for files...")
            print(f"Audio directory: {wav_dir}")
            print(f"Text directory: {text_dir}")

        # Find matching audio and text files
        audio_text_pairs = []

        for audio_file in os.listdir(wav_dir):
            if audio_file.endswith(file_extension):
                base_name = os.path.splitext(audio_file)[0]
                audio_path = os.path.join(wav_dir, audio_file)
                text_path = os.path.join(text_dir, f"{base_name}.txt")

                if os.path.exists(text_path):
                    # Read text content
                    try:
                        with open(text_path, 'r', encoding='utf-8') as f:
                            text = f.read().strip()
                        audio_text_pairs.append((audio_path, text))
                    except Exception as e:
                        if verbose:
                            print(f"Warning: Could not read {text_path}: {e}")

        if verbose:
            print(f"Found {len(audio_text_pairs)} matching audio-text pairs")

        if not audio_text_pairs:
            return {
                'batch_summary': {
                    'total_files': 0,
                    'successful_evaluations': 0,
                    'failed_evaluations': 0,
                    'success_rate': 0.0,
                    'total_processing_time': 0.0
                },
                'error': 'No matching audio-text pairs found'
            }

        # Run batch evaluation
        return self.evaluate_batch(audio_text_pairs, output_dir, verbose)

    def quick_test(self, audio_path: str, text: str) -> str:
        """
        Quick test function that returns a simple summary

        Args:
            audio_path: Path to audio file
            text: Text transcript

        Returns:
            Simple summary string
        """
        result = self.evaluate_single_file(audio_path, text, verbose=False)

        if not result['success']:
            return f"Evaluation failed: {result.get('error', 'Unknown error')}"

        report = result['pronunciation_report']
        score = report['overall_score']
        level = report['performance_level']

        return f"Score: {score:.1f}/100 ({level})"


if __name__ == "__main__":
    # Test the evaluator
    evaluator = PPGSPronunciationEvaluator(gpu=0)  # Use GPU 0, or None for CPU

    # Test with sample data (update paths as needed)
    test_audio = "/path/to/test.wav"
    test_text = "Hello world, how are you?"

    if os.path.exists(test_audio):
        result = evaluator.evaluate_single_file(test_audio, test_text)
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        print(json.dumps(result, indent=2))
    else:
        print("Please update test_audio path to run the test")
        print("\nExample usage:")
        print("  evaluator = PPGSPronunciationEvaluator(gpu=0)")
        print("  result = evaluator.evaluate_single_file('audio.wav', 'Hello world')")
