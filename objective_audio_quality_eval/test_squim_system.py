#!/usr/bin/env python3

import os
import sys
from pathlib import Path

from squim_evaluator import SquimEvaluator
from quality_reporter import QualityReporter


def test_single_file():
    """Test evaluation of a single audio file."""
    print("Testing single file evaluation...")
    
    # Path to test audio
    test_audio = "/Users/nguyenkim/Documents/projects/custom_tts_eval/data/synth/wavs/test1.wav"
    
    if not os.path.exists(test_audio):
        print(f"Test audio file not found: {test_audio}")
        return False
    
    try:
        # Initialize evaluator
        evaluator = SquimEvaluator(use_subjective=False)
        
        # Evaluate audio
        metrics = evaluator.evaluate_audio(test_audio)
        
        # Print results
        QualityReporter.print_metrics(metrics, "test1.wav")
        
        return True
    
    except Exception as e:
        print(f"Error in single file test: {e}")
        return False


def test_directory_evaluation():
    """Test evaluation of all files in a directory."""
    print("Testing directory evaluation...")
    
    # Path to test directory
    test_dir = "/Users/nguyenkim/Documents/projects/custom_tts_eval/data/synth/wavs"
    
    if not os.path.exists(test_dir):
        print(f"Test directory not found: {test_dir}")
        return False
    
    try:
        # Initialize evaluator
        evaluator = SquimEvaluator(use_subjective=True)
        
        # Evaluate directory
        results = evaluator.evaluate_directory(test_dir)
        
        # Print individual results
        for filename, metrics in results.items():
            QualityReporter.print_metrics(metrics, filename)
        
        # Print summary
        QualityReporter.print_summary(results)
        
        return True
    
    except Exception as e:
        print(f"Error in directory test: {e}")
        return False


def test_report_generation():
    """Test report generation functionality."""
    print("Testing report generation...")
    
    test_dir = "/Users/nguyenkim/Documents/projects/custom_tts_eval/data/synth/wavs"
    output_dir = "/Users/nguyenkim/Documents/projects/custom_tts_eval/objective_audio_quality_eval/reports"
    
    if not os.path.exists(test_dir):
        print(f"Test directory not found: {test_dir}")
        return False
    
    try:
        # Initialize evaluator
        evaluator = SquimEvaluator(use_subjective=True)
        
        # Evaluate directory
        results = evaluator.evaluate_directory(test_dir)
        
        # Generate reports
        QualityReporter.generate_report(results, output_dir, "test_evaluation")
        
        return True
    
    except Exception as e:
        print(f"Error in report generation test: {e}")
        return False


def test_objective_only():
    """Test evaluation with objective metrics only."""
    print("Testing objective-only evaluation...")
    
    test_audio = "/Users/nguyenkim/Documents/projects/custom_tts_eval/data/synth/wavs/test1.wav"
    
    if not os.path.exists(test_audio):
        print(f"Test audio file not found: {test_audio}")
        return False
    
    try:
        # Initialize evaluator without subjective model
        evaluator = SquimEvaluator(use_subjective=False)
        
        # Evaluate audio
        metrics = evaluator.evaluate_audio(test_audio)
        
        # Print results
        QualityReporter.print_metrics(metrics, "test1.wav (objective only)")
        
        return True
    
    except Exception as e:
        print(f"Error in objective-only test: {e}")
        return False


def main():
    """Run all tests."""
    print("SQUIM Audio Quality Evaluation System Test")
    print("=" * 50)
    
    tests = [
        ("Single File Evaluation", test_single_file),
        # ("Directory Evaluation", test_directory_evaluation),
        # ("Report Generation", test_report_generation),
        # ("Objective-Only Evaluation", test_objective_only)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        print(f"\n{test_name}")
        print("-" * len(test_name))
        
        try:
            success = test_func()
            results[test_name] = success
            
            if success:
                print(f"✓ {test_name} passed")
            else:
                print(f"✗ {test_name} failed")
        
        except Exception as e:
            print(f"✗ {test_name} failed with exception: {e}")
            results[test_name] = False
        
        print()
    
    # Summary
    print("Test Summary")
    print("=" * 20)
    passed = sum(results.values())
    total = len(results)
    
    for test_name, success in results.items():
        status = "PASS" if success else "FAIL"
        print(f"{test_name}: {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed!")
        return 0
    else:
        print("❌ Some tests failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())