import json
import csv
from typing import Dict, List, Optional
from dataclasses import asdict
import os
from datetime import datetime

from squim_evaluator import AudioQualityMetrics


class QualityReporter:
    """
    Generate reports for audio quality evaluation results.
    """
    
    @staticmethod
    def print_metrics(metrics: AudioQualityMetrics, filename: str = ""):
        """
        Print metrics in a formatted way.
        
        Args:
            metrics: AudioQualityMetrics object
            filename: Optional filename to display
        """
        header = f"Audio Quality Metrics{' for ' + filename if filename else ''}"
        print("=" * len(header))
        print(header)
        print("=" * len(header))
        print(f"STOI (Short-Time Objective Intelligibility): {metrics.stoi:.4f}")
        print(f"PESQ (Wideband Perceptual Evaluation):       {metrics.pesq:.4f}")
        print(f"SI-SDR (Scale-Invariant SDR):                {metrics.si_sdr:.4f}")
        if metrics.mos is not None:
            print(f"MOS (Mean Opinion Score):                    {metrics.mos:.4f}")
        print()

