# Objective Audio Quality Evaluation

This module provides objective audio quality assessment using SQUIM (Speech Quality and Intelligibility Measures) from torchaudio.

## Features

- **Objective Metrics**: STOI, PESQ, SI-SDR
- **Batch Processing**: Evaluate multiple files or entire directories
- **Comprehensive Reporting**: JSON, CSV, and text reports
- **Audio Preprocessing**: Automatic resampling and normalization

## Installation

Make sure you have the required dependencies:

```bash
pip install torch torchaudio
```

## Quick Start

### Single File Evaluation

```python
from objective_audio_quality_eval.squim_evaluator import SquimEvaluator
from objective_audio_quality_eval.quality_reporter import QualityReporter

# Initialize evaluator
evaluator = SquimEvaluator(use_subjective=True)

# Evaluate single file
metrics = evaluator.evaluate_audio("path/to/audio.wav")

# Print results
QualityReporter.print_metrics(metrics, "audio.wav")
```

### Directory Evaluation

```python
# Evaluate all WAV files in a directory
results = evaluator.evaluate_directory("path/to/audio/directory")

# Print summary
QualityReporter.print_summary(results)

# Generate comprehensive reports
QualityReporter.generate_report(results, "output/directory", "evaluation_report")
```

## Metrics Explained

- **STOI (Short-Time Objective Intelligibility)**: Measures speech intelligibility (0-1, higher is better)
- **PESQ (Wideband Perceptual Evaluation)**: Measures perceptual speech quality (-0.5 to 4.5, higher is better)
- **SI-SDR (Scale-Invariant Signal-to-Distortion Ratio)**: Measures signal distortion (higher is better)
- **MOS (Mean Opinion Score)**: Subjective quality score (1-5, higher is better)

## Usage Examples

### Test the System

```bash
cd objective_audio_quality_eval
python test_squim_system.py
```

### Custom Evaluation Script

```python
import os
from squim_evaluator import SquimEvaluator
from quality_reporter import QualityReporter

def evaluate_tts_output(audio_dir, output_dir):
    \"\"\"Evaluate TTS-generated audio files.\"\"\"
    evaluator = SquimEvaluator(use_subjective=True)
    
    # Evaluate all audio files
    results = evaluator.evaluate_directory(audio_dir)
    
    # Generate reports
    QualityReporter.generate_report(results, output_dir, "tts_quality_evaluation")
    
    # Print summary to console
    QualityReporter.print_summary(results)

# Example usage
evaluate_tts_output("data/synth/wavs", "reports")
```

## Configuration Options

### Device Selection

```python
# Use GPU if available
evaluator = SquimEvaluator(device="cuda")

# Force CPU usage
evaluator = SquimEvaluator(device="cpu")
```

### Objective Metrics Only

```python
# Skip subjective MOS model for faster evaluation
evaluator = SquimEvaluator(use_subjective=False)
```

### Audio Preprocessing

```python
# Evaluate with custom normalization
metrics = evaluator.evaluate_audio("audio.wav", normalize=True)

# Skip normalization
metrics = evaluator.evaluate_audio("audio.wav", normalize=False)
```

## Output Formats

The system generates multiple report formats:

1. **JSON**: Machine-readable results with metadata
2. **CSV**: Tabular data for analysis
3. **TXT**: Human-readable summary

## Requirements

- PyTorch
- torchaudio
- Python 3.7+

## Notes

- Audio files are automatically resampled to 16kHz (SQUIM requirement)
- Stereo audio is converted to mono
- Very short audio files (< 0.1s) may produce unreliable results