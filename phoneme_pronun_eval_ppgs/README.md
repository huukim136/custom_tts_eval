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
pip install torch numpy librosa soundfile g2p-en nltk editdistance
```

### 2. Verify Installation

```bash
python test_ppgs_system.py --basic-only
```

## Usage

### Command Line Interface

```bash
# Test with single file
python test_ppgs_system.py --audio audio.wav --text "Hello world"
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
