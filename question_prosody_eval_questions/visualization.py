import numpy as np
from typing import List, Dict, Optional, Tuple
import json
import csv
import os
from datetime import datetime

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

class ProsodyVisualizer:
    """
    Visualize prosody evaluation results.
    """
    
    def __init__(self, figure_size: Tuple[int, int] = (12, 8)):
        """
        Initialize visualizer.
        
        Args:
            figure_size: Default figure size for plots
        """
        self.figure_size = figure_size
        
        if not MATPLOTLIB_AVAILABLE:
            print("Warning: matplotlib not available. Visualization features disabled.")
    

    def plot_detailed_pitch_analysis(
        self,
        times: np.ndarray,
        f0: np.ndarray,
        pitch_analysis,
        question_info,
        # prosody_score,
        audio_path: str,
        save_path: Optional[str] = None
    ):
        """
        Create comprehensive visualization of pitch analysis showing all components:
        - Pitch contour with peaks and valleys
        - Analysis window and trend line
        - Pattern classification and scores

        Args:
            times: Time points
            f0: F0 values (may contain NaN)
            pitch_analysis: PitchAnalysis object
            question_info: QuestionInfo object
            prosody_score: ProsodyScore object
            audio_path: Path to audio file (for title)
            save_path: Path to save figure
        """
        if not MATPLOTLIB_AVAILABLE:
            print("Matplotlib not available for plotting")
            return

        # Create figure with 3 subplots
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 1, hspace=0.3, height_ratios=[2, 1.5, 1])

        # Get valid (non-NaN) data
        valid_mask = ~np.isnan(f0)
        valid_times = times[valid_mask]
        valid_f0 = f0[valid_mask]

        # --- PANEL 1: Main Pitch Contour ---
        ax1 = fig.add_subplot(gs[0])

        # Plot main contour
        ax1.plot(times, f0, 'b-', linewidth=2.5, label='F0 Contour', alpha=0.7)
        ax1.plot(valid_times, valid_f0, 'b-', linewidth=2.5)

        # Highlight analysis window
        window_start, window_end = pitch_analysis.analysis_window
        if window_start < window_end:
            ax1.axvspan(window_start, window_end, alpha=0.2, color='yellow',
                       label=f'Analysis Window (final {int(40)}%)')

        # Mark peaks with red upward triangles
        if pitch_analysis.peak_positions:
            peak_indices = pitch_analysis.peak_positions
            peak_times = valid_times[peak_indices]
            peak_f0s = valid_f0[peak_indices]
            ax1.scatter(peak_times, peak_f0s, color='red', marker='^', s=200,
                       zorder=5, label=f'Peaks ({len(peak_indices)})', edgecolors='darkred', linewidths=2)

        # Mark valleys with blue downward triangles
        if pitch_analysis.valley_positions:
            valley_indices = pitch_analysis.valley_positions
            valley_times = valid_times[valley_indices]
            valley_f0s = valid_f0[valley_indices]
            ax1.scatter(valley_times, valley_f0s, color='blue', marker='v', s=200,
                       zorder=5, label=f'Valleys ({len(valley_indices)})', edgecolors='darkblue', linewidths=2)

        # Add mean line
        if not np.isnan(pitch_analysis.mean_f0):
            ax1.axhline(pitch_analysis.mean_f0, color='green', linestyle='--',
                       linewidth=1.5, alpha=0.6, label=f'Mean F0: {pitch_analysis.mean_f0:.1f} Hz')

        ax1.set_xlabel('Time (s)', fontsize=12)
        ax1.set_ylabel('F0 (Hz)', fontsize=12)
        ax1.set_title(f'Pitch Analysis: {os.path.basename(audio_path)}\nQuestion: "{question_info.text}"',
                     fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='upper right', fontsize=10)

        # --- PANEL 2: Trend Analysis ---
        ax2 = fig.add_subplot(gs[1])

        # Plot pitch data
        ax2.plot(valid_times, valid_f0, 'b-', linewidth=2, alpha=0.5, label='F0 Data')

        # Plot overall trend line
        if len(valid_times) >= 2 and not np.isnan(pitch_analysis.slope_overall):
            # Calculate trend line
            slope = pitch_analysis.slope_overall
            intercept = pitch_analysis.mean_f0 - slope * np.mean(valid_times)
            trend_line = slope * valid_times + intercept

            # Color based on slope direction
            if slope > 15:
                color, label_dir = 'green', 'RISING'
            elif slope < -15:
                color, label_dir = 'red', 'FALLING'
            else:
                color, label_dir = 'gray', 'FLAT'

            ax2.plot(valid_times, trend_line, color=color, linestyle='--', linewidth=3,
                    label=f'Overall Trend: {label_dir} ({slope:.1f} Hz/s)')

        # Plot final window trend line
        if window_start < window_end and not np.isnan(pitch_analysis.slope_final_third):
            window_mask = valid_times >= window_start
            window_times_valid = valid_times[window_mask]
            window_f0_valid = valid_f0[window_mask]

            if len(window_times_valid) >= 2:
                slope_final = pitch_analysis.slope_final_third
                mean_window = np.mean(window_f0_valid)
                intercept_final = mean_window - slope_final * np.mean(window_times_valid)
                trend_line_final = slope_final * window_times_valid + intercept_final

                # Color for final trend
                if slope_final > 15:
                    color_final = 'darkgreen'
                elif slope_final < -15:
                    color_final = 'darkred'
                else:
                    color_final = 'darkgray'

                ax2.plot(window_times_valid, trend_line_final, color=color_final,
                        linestyle='-', linewidth=3, alpha=0.8,
                        label=f'Final Trend: {slope_final:.1f} Hz/s')

        # Highlight analysis window
        if window_start < window_end:
            ax2.axvspan(window_start, window_end, alpha=0.15, color='yellow')

        ax2.set_xlabel('Time (s)', fontsize=12)
        ax2.set_ylabel('F0 (Hz)', fontsize=12)
        ax2.set_title('Pitch Trend Analysis', fontsize=13, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc='upper right', fontsize=10)

        # --- PANEL 3: Pattern Classification & Scores ---
        ax3 = fig.add_subplot(gs[2])
        ax3.axis('off')

        # Create text summary
        info_text = f"""
QUESTION TYPE: {question_info.question_type.value.upper()}

DETECTED PATTERNS:
  • Overall Trend: {pitch_analysis.overall_trend.value.upper()}
  • Final Contour: {pitch_analysis.final_contour.value.upper()}
  • Overall Slope: {pitch_analysis.slope_overall:.1f} Hz/s
  • Final Slope: {pitch_analysis.slope_final_third:.1f} Hz/s

PITCH STATISTICS:
  • Mean F0: {pitch_analysis.mean_f0:.1f} Hz  |  Std: {pitch_analysis.std_f0:.1f} Hz
  • Range: {pitch_analysis.range_f0:.1f} Hz  ({pitch_analysis.min_f0:.1f} - {pitch_analysis.max_f0:.1f} Hz)
  • Voiced Ratio: {pitch_analysis.voiced_ratio:.1%}
  • Peaks: {len(pitch_analysis.peak_positions)}  |  Valleys: {len(pitch_analysis.valley_positions)}
"""

        # Add text to panel
        ax3.text(0.05, 0.95, info_text, transform=ax3.transAxes,
                fontsize=11, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Detailed pitch analysis plot saved to: {save_path}")
        else:
            plt.show()

        plt.close()

