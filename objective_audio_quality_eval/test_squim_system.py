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

def main():
    """Run all tests."""
    print("SQUIM Audio Quality Evaluation System Test")
    print("=" * 50)
    
    tests = [
        ("Single File Evaluation", test_single_file),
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