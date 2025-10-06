import numpy as np
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass
from enum import Enum

from question_detector import QuestionType


class ContourPattern(Enum):
    """Types of pitch contour patterns."""
    RISING = "rising"
    FALLING = "falling"
    FLAT = "flat"
    PEAK = "peak"
    VALLEY = "valley"
    COMPLEX = "complex"
    UNDEFINED = "undefined"


@dataclass
class PitchAnalysis:
    """Results of pitch contour analysis."""
    # Basic statistics
    mean_f0: float
    std_f0: float
    min_f0: float
    max_f0: float
    range_f0: float
    
    # Contour characteristics
    overall_trend: ContourPattern
    final_contour: ContourPattern
    slope_final_third: float
    slope_overall: float
    
    # Detailed features
    peak_positions: List[int]
    valley_positions: List[int]
    voiced_ratio: float
    
    # Analysis confidence
    analysis_window: Tuple[float, float]  # Start and end times


class PitchAnalyzer:
    """
    Analyze pitch contours for prosodic patterns.
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        analysis_window_ratio: float = 0.4,  # Analyze final 40% by default
        smoothing_window: int = 5
    ):
        """
        Initialize pitch analyzer.
        
        Args:
            sample_rate: Audio sample rate
            analysis_window_ratio: Ratio of utterance end to analyze (0-1)
            smoothing_window: Window size for pitch smoothing
        """
        self.sample_rate = sample_rate
        self.analysis_window_ratio = analysis_window_ratio
        self.smoothing_window = smoothing_window
    
    def analyze_pitch_contour(
        self,
        times: np.ndarray,
        f0: np.ndarray,
        question_type: Optional[QuestionType] = None
    ) -> PitchAnalysis:
        """
        Analyze pitch contour for prosodic patterns.
        
        Args:
            times: Time points
            f0: F0 values (Hz)
            question_type: Type of question for targeted analysis
        
        Returns:
            PitchAnalysis object
        """
        if len(times) != len(f0):
            raise ValueError("Times and F0 arrays must have same length")
        
        # Remove NaN values and get valid data
        valid_mask = ~np.isnan(f0)
        valid_times = times[valid_mask]
        valid_f0 = f0[valid_mask]
        
        if len(valid_f0) < 3:
            # Not enough data for analysis
            return self._empty_analysis(times)
        
        # Calculate analysis window (focus on final portion)
        window_start_time = valid_times[-1] - (valid_times[-1] - valid_times[0]) * self.analysis_window_ratio
        window_mask = valid_times >= window_start_time
        window_times = valid_times[window_mask]
        window_f0 = valid_f0[window_mask]
        
        if len(window_f0) < 2:
            window_times = valid_times
            window_f0 = valid_f0
        
        # Basic statistics
        mean_f0 = np.mean(valid_f0)
        std_f0 = np.std(valid_f0)
        min_f0 = np.min(valid_f0)
        max_f0 = np.max(valid_f0)
        range_f0 = max_f0 - min_f0
        
        # Contour analysis
        overall_trend = self._analyze_overall_trend(valid_times, valid_f0)
        final_contour = self._analyze_final_contour(window_times, window_f0)
        
        # Slope calculations
        slope_overall = self._calculate_slope(valid_times, valid_f0)
        slope_final_third = self._calculate_slope(window_times, window_f0)
        
        # Peak and valley detection
        peaks = self._find_peaks(valid_f0)
        valleys = self._find_valleys(valid_f0)
        
        # Voiced ratio
        voiced_ratio = len(valid_f0) / len(f0)
        
        return PitchAnalysis(
            mean_f0=mean_f0,
            std_f0=std_f0,
            min_f0=min_f0,
            max_f0=max_f0,
            range_f0=range_f0,
            overall_trend=overall_trend,
            final_contour=final_contour,
            slope_final_third=slope_final_third,
            slope_overall=slope_overall,
            peak_positions=peaks,
            valley_positions=valleys,
            voiced_ratio=voiced_ratio,
            analysis_window=(window_times[0] if len(window_times) > 0 else 0,
                           window_times[-1] if len(window_times) > 0 else 0)
        )
    
    def _analyze_overall_trend(self, times: np.ndarray, f0: np.ndarray) -> ContourPattern:
        """
        Analyze overall pitch trend.
        
        Args:
            times: Time points
            f0: F0 values
        
        Returns:
            Overall contour pattern
        """
        if len(f0) < 3:
            return ContourPattern.UNDEFINED
        
        # Calculate linear trend
        slope = self._calculate_slope(times, f0)
        
        # Threshold for trend detection (in Hz/s)
        slope_threshold = 20.0
        
        if slope > slope_threshold:
            return ContourPattern.RISING
        elif slope < -slope_threshold:
            return ContourPattern.FALLING
        else:
            # Check for more complex patterns
            return self._analyze_complex_pattern(f0)
    
    def _analyze_final_contour(self, times: np.ndarray, f0: np.ndarray) -> ContourPattern:
        """
        Analyze final portion of pitch contour.
        
        Args:
            times: Time points for analysis window
            f0: F0 values for analysis window
        
        Returns:
            Final contour pattern
        """
        if len(f0) < 2:
            return ContourPattern.UNDEFINED
        
        # For final contour, use steeper threshold
        slope = self._calculate_slope(times, f0)
        slope_threshold = 15.0
        
        if slope > slope_threshold:
            return ContourPattern.RISING
        elif slope < -slope_threshold:
            return ContourPattern.FALLING
        else:
            return ContourPattern.FLAT
    
    def _analyze_complex_pattern(self, f0: np.ndarray) -> ContourPattern:
        """
        Analyze complex pitch patterns (peaks, valleys).
        
        Args:
            f0: F0 values
        
        Returns:
            Complex pattern type
        """
        if len(f0) < 5:
            return ContourPattern.FLAT
        
        # Find peaks and valleys
        peaks = self._find_peaks(f0)
        valleys = self._find_valleys(f0)
        
        # Classify based on prominent features
        if len(peaks) > 0 and len(valleys) > 0:
            return ContourPattern.COMPLEX
        elif len(peaks) == 1 and len(valleys) == 0:
            return ContourPattern.PEAK
        elif len(valleys) == 1 and len(peaks) == 0:
            return ContourPattern.VALLEY
        else:
            return ContourPattern.FLAT
    
    def _calculate_slope(self, times: np.ndarray, f0: np.ndarray) -> float:
        """
        Calculate linear slope of pitch contour.
        
        Args:
            times: Time points
            f0: F0 values
        
        Returns:
            Slope in Hz/second
        """
        if len(times) < 2:
            return 0.0
        
        # Simple linear regression
        try:
            coeffs = np.polyfit(times, f0, 1)
            return coeffs[0]  # Slope
        except (np.linalg.LinAlgError, ValueError):
            # Fallback to simple difference
            return (f0[-1] - f0[0]) / (times[-1] - times[0])
    
    def _find_peaks(self, f0: np.ndarray, prominence_threshold: float = 10.0) -> List[int]:
        """
        Find peaks in F0 contour.
        
        Args:
            f0: F0 values
            prominence_threshold: Minimum prominence for peak detection (Hz)
        
        Returns:
            List of peak indices
        """
        peaks = []
        
        if len(f0) < 3:
            return peaks
        
        for i in range(1, len(f0) - 1):
            # Check if point is higher than neighbors
            if f0[i] > f0[i-1] and f0[i] > f0[i+1]:
                # Check prominence
                left_min = min(f0[max(0, i-5):i])
                right_min = min(f0[i+1:min(len(f0), i+6)])
                prominence = f0[i] - max(left_min, right_min)
                
                if prominence >= prominence_threshold:
                    peaks.append(i)
        
        return peaks
    
    def _find_valleys(self, f0: np.ndarray, prominence_threshold: float = 10.0) -> List[int]:
        """
        Find valleys in F0 contour.
        
        Args:
            f0: F0 values
            prominence_threshold: Minimum prominence for valley detection (Hz)
        
        Returns:
            List of valley indices
        """
        valleys = []
        
        if len(f0) < 3:
            return valleys
        
        for i in range(1, len(f0) - 1):
            # Check if point is lower than neighbors
            if f0[i] < f0[i-1] and f0[i] < f0[i+1]:
                # Check prominence
                left_max = max(f0[max(0, i-5):i])
                right_max = max(f0[i+1:min(len(f0), i+6)])
                prominence = min(left_max, right_max) - f0[i]
                
                if prominence >= prominence_threshold:
                    valleys.append(i)
        
        return valleys
    

    def _empty_analysis(self, times: np.ndarray) -> PitchAnalysis:
        """
        Return empty analysis for insufficient data.
        
        Args:
            times: Time points
        
        Returns:
            PitchAnalysis with default/NaN values
        """
        return PitchAnalysis(
            mean_f0=np.nan,
            std_f0=np.nan,
            min_f0=np.nan,
            max_f0=np.nan,
            range_f0=np.nan,
            overall_trend=ContourPattern.UNDEFINED,
            final_contour=ContourPattern.UNDEFINED,
            slope_final_third=np.nan,
            slope_overall=np.nan,
            peak_positions=[],
            valley_positions=[],
            voiced_ratio=0.0,
            confidence=0.0,
            analysis_window=(times[0] if len(times) > 0 else 0,
                           times[-1] if len(times) > 0 else 0)
        )
    
    