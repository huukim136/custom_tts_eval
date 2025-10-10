#!/usr/bin/env python3
"""
Demo script to visualize pitch analysis with all components.
"""

import os
import sys
import numpy as np
import librosa

from pitch_extractor import PitchExtractor
from question_detector import QuestionType, QuestionInfo
from pitch_analyzer import PitchAnalyzer
from visualization import ProsodyVisualizer


def visualize_pitch_analysis(audio_path: str, text: str, question_info: QuestionInfo, output_path: str = None):
    """
    Complete pitch analysis visualization pipeline.

    Args:
        audio_path: Path to audio file
        text: Text content (with question)
        question_info: QuestionInfo object
        output_path: Path to save visualization (optional)
    """
    print(f"Analyzing: {audio_path}")
    print(f"Text: {text}\n")

    # Step 1: Load audio
    audio, sr = librosa.load(audio_path, sr=16000)
    audio = audio / (np.max(np.abs(audio)) + 1e-8)  # Normalize

    print(f"Question Type: {question_info.question_type.value}")
    print(f"Question Text: {question_info.text}\n")

    # Step 2: Extract pitch
    pitch_extractor = PitchExtractor(sample_rate=16000, method="librosa")
    times, f0 = pitch_extractor.extract(audio)

    # Smooth pitch for better analysis
    f0_smooth = pitch_extractor.smooth_pitch(f0, method="median", window_size=5)

    print(f"Pitch extracted: {len(f0)} frames")
    print(f"Voiced frames: {np.sum(~np.isnan(f0))} ({100*np.sum(~np.isnan(f0))/len(f0):.1f}%)\n")

    # Step 3: Analyze pitch contour
    pitch_analyzer = PitchAnalyzer(sample_rate=16000, analysis_window_ratio=0.4)
    pitch_analysis = pitch_analyzer.analyze_pitch_contour(
        times, f0_smooth, question_info.question_type
    )

    print("Pitch Analysis Results:")
    print(f"  Mean F0: {pitch_analysis.mean_f0:.1f} Hz")
    print(f"  F0 Range: {pitch_analysis.range_f0:.1f} Hz")
    print(f"  Overall Trend: {pitch_analysis.overall_trend.value}")
    print(f"  Final Contour: {pitch_analysis.final_contour.value}")
    print(f"  Overall Slope: {pitch_analysis.slope_overall:.1f} Hz/s")
    print(f"  Final Slope: {pitch_analysis.slope_final_third:.1f} Hz/s")
    print(f"  Peaks: {len(pitch_analysis.peak_positions)}")
    print(f"  Valleys: {len(pitch_analysis.valley_positions)}\n")

    # Step 4: Create visualization
    visualizer = ProsodyVisualizer()

    if output_path is None:
        output_path = f"pitch_analysis_{os.path.splitext(os.path.basename(audio_path))[0]}.png"

    visualizer.plot_detailed_pitch_analysis(
        times=times,
        f0=f0_smooth,
        pitch_analysis=pitch_analysis,
        question_info=question_info,
        audio_path=audio_path,
        save_path=output_path
    )

    print(f"✓ Visualization saved to: {output_path}")


def main():
    """Run demo visualizations."""
    print("Pitch Analysis Visualization Demo")
    print("=" * 60)

    # Example 1: Using sample data
    # test_audio = "../data/synth/wavs/yes_no.wav"
    # test_text_file = "../data/synth/text/yes_no.txt"
    # test_audio = "../data/synth/wavs/wh.wav"
    # test_text_file = "../data/synth/text/wh.txt"
    test_audio = "../data/synth/wavs/tag.wav"
    test_text_file = "../data/synth/text/tag.txt"

    if os.path.exists(test_audio) and os.path.exists(test_text_file):
        print("\n--- Example 1: Sample Data ---\n")

        with open(test_text_file, 'r') as f:
            text = f.read().strip()

        question_info = QuestionInfo(
            text=text,
            question_type=QuestionType.TAG_QUESTION,
            start_char=0,
            end_char=len(text),
        )

        visualize_pitch_analysis(
            test_audio,
            text,
            question_info,
            # "wh_demo_pitch_analysis_sample.png"
            "tag_demo_pitch_analysis_sample.png"
        )

    print("\n" + "=" * 60)
    print("Demo complete! Check the generated PNG files.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
