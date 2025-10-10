# Pitch Analysis Visualization Guide

This guide shows how to create comprehensive visualizations of pitch analysis for question prosody evaluation.

## Quick Start

### Option 1: Use the Demo Script

```bash
cd prosody_eval_questions
python demo_visualization.py
```

This will generate example visualizations showing all pitch analysis components.

## Visualization Components

The detailed pitch analysis visualization consists of **3 panels**:

### Panel 1: Main Pitch Contour
- **Blue line**: F0 (pitch) contour over time
- **Red triangles (▲)**: Detected peaks with prominence ≥10 Hz
- **Blue triangles (▼)**: Detected valleys with prominence ≥10 Hz
- **Yellow shaded area**: Analysis window (final 40% of utterance)
- **Green dashed line**: Mean F0 across the utterance
- **Legend**: Shows number of peaks/valleys and analysis window

**What to look for:**
- Clear pitch movements (peaks/valleys) indicate dynamic intonation
- The yellow area highlights where question prosody matters most
- Peaks at the end suggest rising intonation (good for yes/no questions)

### Panel 2: Trend Analysis
- **Light blue line**: Raw pitch data
- **Colored dashed line**: Overall pitch trend (linear regression)
  - Green = RISING (slope > 15 Hz/s)
  - Red = FALLING (slope < -15 Hz/s)
  - Gray = FLAT (slope near 0)
- **Thick solid line**: Final window trend
  - Darker colors show the trend in the critical final portion
- **Yellow shaded area**: Same analysis window as Panel 1

**What to look for:**
- Overall trend shows the general pitch direction
- Final trend (thick line) is most important for question evaluation
- Mismatch between overall and final trends indicates complex prosody

### Panel 3: Pattern Classification
Text summary showing:

**Question Type & Expected Pattern:**
- Question classification (yes/no, wh-, tag, etc.)
- What prosody pattern is expected for this question type

**Detected Patterns:**
- Overall Trend: RISING/FALLING/FLAT/COMPLEX/PEAK/VALLEY
- Final Contour: RISING/FALLING/FLAT
- Overall Slope: X Hz/s (positive = rising, negative = falling)
- Final Slope: X Hz/s (more important than overall)

**Pitch Statistics:**
- Mean/Std/Range of F0 values
- Voiced ratio (% of frames with detectable pitch)
- Number of peaks and valleys detected


## Tips for Analysis

1. **Focus on the Final Window (yellow area)**
   - This is where question prosody is most distinctive
   - The final slope matters more than overall slope

2. **Check Peak/Valley Positions**
   - Early peaks common in wh-questions
   - Final peaks suggest rising intonation
   - Multiple peaks/valleys indicate complex prosody

3. **Compare Trends**
   - Overall vs. final trends can differ (that's OK!)
   - Final trend should match question type expectations



