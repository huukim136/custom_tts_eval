"""
Test script for PPGs pronunciation evaluation system
"""

import os
import sys
import argparse
import json
from typing import Optional

from ppgs_pronunciation_evaluator import PPGSPronunciationEvaluator


def test_basic_functionality(evaluator: PPGSPronunciationEvaluator):
    """Test basic functionality of the system"""
    print("\n" + "="*60)
    print("Testing Basic Functionality")
    print("="*60)
    
    # Test phoneme list
    phoneme_list = evaluator.phoneme_extractor.get_phoneme_list()
    print(f"\n1. Phoneme Set: {len(phoneme_list)} phonemes")
    print(f"   Phonemes: {phoneme_list}")
    
    # Test text to phoneme conversion
    test_text = "Hello world"
    print(f"\n2. Text to Phoneme Conversion")
    print(f"   Text: '{test_text}'")
    words, phonemes = evaluator.text_to_phoneme.text_to_phonemes(test_text)
    print(f"   Words: {words}")
    print(f"   Phonemes: {phonemes}")
    
    print("\n✓ Basic functionality test completed")


def test_single_file(evaluator: PPGSPronunciationEvaluator, 
                    audio_path: str, 
                    text: str):
    """Test evaluation of a single file"""
    print("\n" + "="*60)
    print("Testing Single File Evaluation")
    print("="*60)
    
    if not os.path.exists(audio_path):
        print(f"✗ Audio file not found: {audio_path}")
        return False
    
    print(f"\nAudio: {audio_path}")
    print(f"Text: '{text}'")
    print("\nRunning evaluation...")
    
    result = evaluator.evaluate_single_file(audio_path, text, verbose=True)
    
    if result['success']:
        print("\n✓ Evaluation successful!")
        print(f"\nResults Summary:")
        print(f"  Overall Score: {result['pronunciation_report']['overall_score']:.1f}/100")
        print(f"  Performance Level: {result['pronunciation_report']['performance_level']}")
        print(f"  Expected Phonemes: {result['expected_phonemes']}")
        print(f"  Actual Phonemes: {result['actual_phonemes']}")
        
        # Show error analysis
        error_breakdown = result['pronunciation_report']['error_analysis']['error_breakdown']
        print(f"\n  Error Breakdown:")
        for error_type, count in error_breakdown.items():
            if count > 0:
                print(f"    {error_type}: {count}")
        
        return True
    else:
        print(f"\n✗ Evaluation failed: {result.get('error', 'Unknown error')}")
        return False


def test_batch_evaluation(evaluator: PPGSPronunciationEvaluator,
                         audio_dir: str,
                         text_dir: str,
                         output_dir: Optional[str] = None):
    """Test batch evaluation"""
    print("\n" + "="*60)
    print("Testing Batch Evaluation")
    print("="*60)
    
    if not os.path.exists(audio_dir):
        print(f"✗ Audio directory not found: {audio_dir}")
        return False
    
    if not os.path.exists(text_dir):
        print(f"✗ Text directory not found: {text_dir}")
        return False
    
    result = evaluator.evaluate_directory(
        audio_dir, 
        text_dir, 
        output_dir=output_dir,
        verbose=True
    )
    
    if result['batch_summary']['total_files'] > 0:
        print("\n✓ Batch evaluation completed!")
        print(f"\nBatch Summary:")
        print(f"  Total Files: {result['batch_summary']['total_files']}")
        print(f"  Successful: {result['batch_summary']['successful_evaluations']}")
        print(f"  Failed: {result['batch_summary']['failed_evaluations']}")
        print(f"  Success Rate: {result['batch_summary']['success_rate']:.1f}%")
        
        if result['batch_summary']['successful_evaluations'] > 0:
            stats = result['batch_metrics']['overall_statistics']
            print(f"\n  Score Statistics:")
            print(f"    Mean: {stats['mean_score']:.1f}/100")
            print(f"    Std: {stats['std_score']:.1f}")
            print(f"    Min: {stats['min_score']:.1f}")
            print(f"    Max: {stats['max_score']:.1f}")
        
        if output_dir:
            print(f"\n  Results saved to: {output_dir}")
        
        return True
    else:
        print(f"\n✗ No files found for batch evaluation")
        return False


def main():
    parser = argparse.ArgumentParser(description='Test PPGs Pronunciation Evaluation System')
    parser.add_argument('--gpu', type=int, default=None,
                       help='GPU index to use (None for CPU)')
    parser.add_argument('--audio', type=str,
                       help='Path to test audio file')
    parser.add_argument('--text', type=str,
                       help='Text transcript for test audio')
    parser.add_argument('--audio-dir', type=str,
                       help='Directory containing audio files for batch test')
    parser.add_argument('--text-dir', type=str,
                       help='Directory containing text files for batch test')
    parser.add_argument('--output-dir', type=str,
                       help='Output directory for batch evaluation results')
    parser.add_argument('--basic-only', action='store_true',
                       help='Run only basic functionality tests')
    
    args = parser.parse_args()
    
    print("="*60)
    print("PPGs Pronunciation Evaluation System - Test Suite")
    print("="*60)
    
    # Initialize evaluator
    try:
        print(f"\nInitializing evaluator (GPU: {args.gpu if args.gpu is not None else 'CPU'})...")
        evaluator = PPGSPronunciationEvaluator(gpu=args.gpu)
        print("✓ Evaluator initialized successfully")
    except Exception as e:
        print(f"✗ Failed to initialize evaluator: {e}")
        print("\nPlease run install_ppgs.py first to set up dependencies")
        return 1
    
    # Run basic tests
    try:
        test_basic_functionality(evaluator)
    except Exception as e:
        print(f"\n✗ Basic functionality test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    if args.basic_only:
        print("\n" + "="*60)
        print("Basic tests completed successfully!")
        print("="*60)
        return 0
    
    # Run single file test if provided
    if args.audio and args.text:
        try:
            success = test_single_file(evaluator, args.audio, args.text)
            if not success:
                return 1
        except Exception as e:
            print(f"\n✗ Single file test failed: {e}")
            import traceback
            traceback.print_exc()
            return 1
    
    # Run batch test if provided
    if args.audio_dir and args.text_dir:
        try:
            success = test_batch_evaluation(
                evaluator, 
                args.audio_dir, 
                args.text_dir,
                args.output_dir
            )
            if not success:
                return 1
        except Exception as e:
            print(f"\n✗ Batch evaluation test failed: {e}")
            import traceback
            traceback.print_exc()
            return 1
    
    # Summary
    print("\n" + "="*60)
    print("All tests completed successfully!")
    print("="*60)
    
    # Usage examples if no tests were run
    if not args.audio and not args.audio_dir:
        print("\nUsage Examples:")
        print("\n1. Test with single file:")
        print("   python test_ppgs_system.py --audio audio.wav --text 'Hello world'")
        print("\n2. Test with batch files:")
        print("   python test_ppgs_system.py --audio-dir ./wavs --text-dir ./texts --output-dir ./results")
        print("\n3. Run basic tests only:")
        print("   python test_ppgs_system.py --basic-only")
        print("\n4. Use GPU:")
        print("   python test_ppgs_system.py --gpu 0 --audio audio.wav --text 'Hello world'")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
