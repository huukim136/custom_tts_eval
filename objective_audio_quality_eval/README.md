# Objective Audio Quality Evaluation

This module provides objective audio quality assessment using SQUIM (Speech Quality and Intelligibility Measures) from torchaudio.

## Features

- **Objective Metrics**: STOI, PESQ, SI-SDR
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
evaluator = SquimEvaluator(use_subjective=False)

# Evaluate single file
metrics = evaluator.evaluate_audio("path/to/audio.wav")

# Print results
QualityReporter.print_metrics(metrics, "audio.wav")
```


## Metrics Explained

- **STOI (Short-Time Objective Intelligibility)**: Measures speech intelligibility (0-1, higher is better)
- **PESQ (Wideband Perceptual Evaluation)**: Measures perceptual speech quality (-0.5 to 4.5, higher is better)
- **SI-SDR (Scale-Invariant Signal-to-Distortion Ratio)**: Measures signal distortion (higher is better)

## Usage Examples

### Test the System

```bash
cd objective_audio_quality_eval
python test_squim_system.py
```

## Notes

- Audio files are automatically resampled to 16kHz (SQUIM requirement)
- Stereo audio is converted to mono
- Very short audio files (< 0.1s) may produce unreliable results