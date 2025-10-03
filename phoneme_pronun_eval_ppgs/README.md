# Phoneme Pronunciation Evaluation using PPGs

A phoneme-level pronunciation assessment system using **PPGs (Phonetic Posteriorgrams)** for extracting phonemes from synthesized speech audio.

## Overview

This system evaluates the pronunciation quality of synthesized speech by:
1. Converting ground truth text to expected phoneme sequences
2. Extracting actual phoneme sequences from audio using PPGs
3. Comparing expected vs. actual phonemes
4. Calculating pronunciation accuracy metrics and detailed error analysis

## Installation

### 1. Install Dependencies

Run:

```bash
# Install PPGs library
pip install ppgs

# Install other dependencies
pip install torch numpy librosa soundfile g2p-en nltk

# Install ffmpeg (required for PPGs)
sudo apt-get install ffmpeg

# Or via conda:
conda install -c conda-forge ffmpeg
```

### 2. Verify Installation

```bash
python test_ppgs_system.py --basic-only
```

## Usage

### Single File Evaluation

```python
from ppgs_pronunciation_evaluator import PPGSPronunciationEvaluator

# Initialize evaluator (use GPU 0, or None for CPU)
evaluator = PPGSPronunciationEvaluator(gpu=0)

# Evaluate a single audio file
result = evaluator.evaluate_single_file(
    audio_path="path/to/audio.wav",
    text="Hello world, how are you?",
    verbose=True
)

# Print results
print(f"Overall Score: {result['pronunciation_report']['overall_score']:.1f}/100")
print(f"Performance Level: {result['pronunciation_report']['performance_level']}")
print(f"Expected Phonemes: {result['expected_phonemes']}")
print(f"Actual Phonemes: {result['actual_phonemes']}")
```

### Batch Evaluation

```python
# Evaluate directory of audio files
result = evaluator.evaluate_directory(
    wav_dir="path/to/wavs",
    text_dir="path/to/texts",
    output_dir="path/to/results",
    verbose=True
)

# Results are saved to output_dir/ppgs_pronunciation_evaluation_results.json
# Summary report saved to output_dir/ppgs_pronunciation_summary_report.txt
```

### Command Line Interface

```bash
# Test with single file
python test_ppgs_system.py --audio audio.wav --text "Hello world"

# Test with batch files
python test_ppgs_system.py \
    --audio-dir ./wavs \
    --text-dir ./texts \
    --output-dir ./results

# Use GPU
python test_ppgs_system.py --gpu 0 --audio audio.wav --text "Hello world"
```

## System Architecture

```
┌─────────────────────────────────────────────────────────┐
│  PPGSPronunciationEvaluator (Main Orchestrator)        │
└───────────┬─────────────────────────────────────────────┘
            │
            ├─► TextToPhonemeConverter
            │   └─► Converts text → ground truth phonemes
            │       (using CMU dictionary + g2p_en)
            │
            ├─► PPGSPhonemeExtractor
            │   └─► Extracts phonemes from audio using PPGs
            │       • Loads audio
            │       • Extracts PPG posteriorgrams
            │       • Converts to discrete phoneme sequence
            │
            ├─► PhonemeComparator
            │   └─► Aligns and compares phoneme sequences
            │       • Sequence alignment
            │       • Similarity scoring
            │       • Error pattern detection
            │
            └─► PronunciationMetrics
                └─► Calculates scores and generates reports
                    • Overall pronunciation score (0-100)
                    • Error analysis
```

## Output Format

### Single File Result

```json
{
  "success": true,
  "audio_path": "audio.wav",
  "text": "Hello world",
  "processing_time": 1.23,
  "expected_phonemes": ["HH", "EH", "L", "OW", "W", "ER", "L", "D"],
  "actual_phonemes": ["HH", "AH", "L", "OW", "W", "ER", "L", "D"],
  "pronunciation_report": {
    "overall_score": 87.5,
    "performance_level": "Good",
    "accuracy_breakdown": {
      "exact_match_rate": 87.5,
      "similarity_score": 92.3,
      "phoneme_error_rate": 12.5
    },
    "error_analysis": {
      "total_errors": 1,
      "error_breakdown": {
        "substitutions": 1,
        "deletions": 0,
        "insertions": 0
      }
    },
  }
}
```

### Metrics Explained

- **Overall Score (0-100)**: Weighted combination of exact match rate, similarity score, and phoneme error rate
- **Exact Match Rate**: Percentage of phonemes that exactly match the expected pronunciation
- **Similarity Score**: Accounts for phonetically similar phonemes (e.g., voiced/voiceless pairs)
- **Phoneme Error Rate (PER)**: Similar to Word Error Rate but for phonemes
- **Performance Levels**: Excellent (90+), Good (80-89), Fair (70-79), Poor (60-69), Very Poor (<60)

## File Structure

```
phoneme_pronun_eval_ppgs/
├── README.md                          # This file
├── test_ppgs_system.py               # Test suite
├── ppgs_phoneme_extractor.py         # PPG-based phoneme extraction
├── ppgs_pronunciation_evaluator.py   # Main evaluator
└── utils/
    ├── __init__.py
    └── text_to_phoneme.py            # Text to phoneme conversion
```

## Technical Details

### PPG to Phoneme Conversion

PPGs output probabilistic representations (posteriorgrams) of phonemes over time frames. We convert this to discrete phonemes by:

1. **Frame-level Prediction**: Apply argmax to get most likely phoneme per frame
2. **Temporal Merging**: Merge consecutive identical phonemes into single phoneme
3. **Confidence Scoring**: Use max probability as confidence for each phoneme

### Phoneme Set

The system uses the phoneme set from the PPGs library (typically CMU-based ARPAbet), which includes:
- Vowels: AA, AE, AH, AO, AW, AY, EH, ER, EY, IH, IY, OW, OY, UH, UW
- Stops: B, D, G, P, T, K
- Fricatives: DH, F, S, SH, TH, V, Z, ZH, HH
- Nasals: M, N, NG
- Liquids: L, R
- Semivowels: W, Y



## GPU Support

The system supports GPU acceleration for PPGs inference:

```python
# Use GPU 0
evaluator = PPGSPronunciationEvaluator(gpu=0)

# Use CPU
evaluator = PPGSPronunciationEvaluator(gpu=None)
```

Check GPU availability:
```bash
python -c "import torch; print(f'GPU: {torch.cuda.is_available()}')"
```

## Troubleshooting

### PPGs Import Error
```
ImportError: No module named 'ppgs'
```
**Solution**: Install PPGs: `pip install ppgs`

### FFmpeg Not Found
```
ffmpeg not found
```
**Solution**: Install ffmpeg (see Installation section)

### NLTK Data Missing
```
LookupError: Resource cmudict not found
```
**Solution**: Run `python -c "import nltk; nltk.download('cmudict')"`

### GPU Out of Memory
**Solution**: Use CPU instead: `evaluator = PPGSPronunciationEvaluator(gpu=None)`

## References

- PPGs Library: https://github.com/interactiveaudiolab/ppgs
- Paper: "High-Fidelity Neural Phonetic Posteriorgrams" (ICASSP 2024)
