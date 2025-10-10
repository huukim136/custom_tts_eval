# Objective Audio Quality Evaluation

This module provides objective audio quality assessment using SQUIM (Speech Quality and Intelligibility Measures) from torchaudio.

## Features

- **Objective Metrics**: STOI, PESQ, SI-SDR
- **Audio Preprocessing**: Automatic resampling and normalization

## Installation

Make sure you have the required dependencies:

```bash
pip install torch torchaudio soundfile
```


## Metrics Explained

- **STOI (Short-Time Objective Intelligibility)**: Measures speech intelligibility 
- **PESQ (Wideband Perceptual Evaluation)**: Measures perceptual speech quality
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
