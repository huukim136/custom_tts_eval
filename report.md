# EmergentTTS Eval Analysis and Suggestions

This report highlights key challenges observed in EmergentTTS Eval and proposes several complementary methods to improve the reliability and diversity of its evaluation framework.

## Challenging issues of EmergentTTS Eval 

### Model-as-a-judge reliability issue
- Heavy reliance on Gemini 2.5 Pro or GPT-4o as evaluation judges
- These models may lack the necessary capability or consistency for accurate judgment
- Subjective scoring concerns:
  - Evaluations are inherently subjective
  - The 1–3 scoring scale lacks granularity for subtle quality differences

### Limitted ground-truth validation
- Win rate requires baseline audio comparison
  - Require pre-existing baseline 
  - No absolute quality metrics, only relative comparisons

### WER calculation issue
- Too strong WER model can fix pronunciation errors -> unreliable WER scores
- Heavy text normalization may mask pronunciation errors

### MOS score limitation
- MOSNet may not be always correct 
- Single wav2vec may not capture all quality dimensions
- MOSNet may not generalize to all TTS samples

### Eval scope constraints
- Only 6 pre-defined categories
- Missing important aspects
  - Naturalness/prosody
  - Speaking rate 
  - Accent consistency

### No perceptual evaluation
- There's MOSNet but its a neural network, not always faithful 
- No AB testing or human preference-based comparison is conducted

### No prosody test

### No Speaker sililarity test

## Proposed Complimentary Approaches

The following methods are designed to augment, not replace, EmergentTTS Eval, aiming to add more depth and robustness to its evaluation results.

### Phoneme error rate evaluation
- Use Phoneme Error Rate alongside WER for finer pronunciation assessment
- Use this Neural Phonetic Posteriorgrams (PPGS) [github repository](https://github.com/interactiveaudiolab/ppgs) to extract phonemes from synthetic audio
- Compare synthetic phonemes with expected phonemes 
- **Important Note**: To ensure fairness, compute PER on real text–audio pairs first as a baseline, then compare synthetic PER scores to this reference

### Objective prosody test
- For questioning sentences (yes-no, wh, tag, etc):
  - Analyze the pitch contour of the synthesized audio 
  - Apply heuristics to judge if the intonation is correct 
- Pacing: test of it adds pauses at commas correctly
  - Use PPGS to extract phonemes duration -> get duration at commas (usually <silent> tokens)
  - Check if durations at commas are long enough
- Speaking rate test

### Ojective audio quality test
- Use well-established audio quality metrics such as torchaudio.SQUIM, UTMOS v2, and NISQA for more robust assessment

### Text normalization test
- Stress test with emails, URLs, phone numbers, adresses, etc 

### Subjective tests
- Crowdsource human judgments to complement model-based evaluations
- **Highly recommend [Podonos](https://www.podonos.com/)** for managing subjective audio tests. 
  - Supports flexible test designs (MOS, AB, ABX, etc.)
  - Includes mechanisms to detect inattentive participants (“cheaters”), ensuring more trustworthy results
- Human evaluation not only provides scores but also helps pinpoint failure cases through extreme scores 


## Implementation
Proof-of-concept implementations of a few evaulation tests are done in this repository. 
- ***objective_audio_quality_eval/***: Objective evaluation using torchaudio squim
- ***phoneme_pronun_eval_ppgs/***: Phoneme Error Rate Evaluation
- ***question_prosody_eval_questions/***: Pitch analysis for questioning sentences (yes-no, wh, tag)

Detailed information can be found in the README file of each subfolder.

### objective_audio_quality_eval/
This module provides objective audio quality assessment using SQUIM (Speech Quality and Intelligibility Measures) from torchaudio.

Test the system

```bash
cd objective_audio_quality_eval
python test_squim_system.py
```
Read the README file inside of the folder for more details.

### phoneme_pronun_eval_ppgs/
A phoneme-level pronunciation assessment system using PPGs (Phonetic Posteriorgrams) for extracting phonemes from synthesized speech audio.

Test with single file
```
python test_ppgs_system.py --audio audio.wav --text "Hello world"
```

Read the README file inside of the folder for more details.

### question_prosody_eval_questions/
This guide shows how to create comprehensive visualizations of pitch analysis for question prosody evaluation. 

Use this script to visualize the pitch contour of the audio

```bash
cd prosody_eval_questions
python demo_visualization.py
```

Here is one example of the visualization

![visualization example](question_prosody_eval_questions/tag_demo_pitch_analysis_sample.png)

Read the README file inside of the folder for more details.