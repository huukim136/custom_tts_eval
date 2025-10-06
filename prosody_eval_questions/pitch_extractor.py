import numpy as np
import librosa
from typing import Tuple, Optional, Union, Dict
import warnings

try:
    import parselmouth
    PARSELMOUTH_AVAILABLE = True
except ImportError:
    PARSELMOUTH_AVAILABLE = False
    warnings.warn("Parselmouth not available. Only librosa-based pitch extraction will be supported.")


class PitchExtractor:
    """
    Extract pitch (F0) from audio using multiple methods.
    """
    
    def __init__(
        self, 
        sample_rate: int = 16000,
        method: str = "librosa",
        f0_min: float = 75.0,
        f0_max: float = 400.0
    ):
        """
        Initialize pitch extractor.
        
        Args:
            sample_rate: Audio sample rate
            method: Extraction method ("librosa", "parselmouth", "both")
            f0_min: Minimum F0 frequency (Hz)
            f0_max: Maximum F0 frequency (Hz)
        """
        self.sample_rate = sample_rate
        self.method = method
        self.f0_min = f0_min
        self.f0_max = f0_max
        
        if method == "parselmouth" and not PARSELMOUTH_AVAILABLE:
            warnings.warn("Parselmouth not available, falling back to librosa")
            self.method = "librosa"
    
    def extract_librosa(
        self, 
        audio: np.ndarray, 
        hop_length: int = 256,
        frame_length: int = 1024
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract pitch using librosa's piptrack.
        
        Args:
            audio: Audio signal
            hop_length: Hop length for STFT
            frame_length: Frame length for STFT
        
        Returns:
            Tuple of (times, frequencies)
        """
        # Use piptrack for pitch detection
        pitches, magnitudes = librosa.piptrack(
            y=audio,
            sr=self.sample_rate,
            hop_length=hop_length,
            fmin=self.f0_min,
            fmax=self.f0_max,
            threshold=0.1
        )
        
        # Extract the pitch with maximum magnitude at each time step
        f0 = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            f0.append(pitch if pitch > 0 else np.nan)
        
        f0 = np.array(f0)
        times = librosa.frames_to_time(
            np.arange(len(f0)), 
            sr=self.sample_rate, 
            hop_length=hop_length
        )
        
        return times, f0
    
    def extract_parselmouth(
        self, 
        audio: np.ndarray,
        time_step: float = 0.01
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract pitch using Parselmouth (Praat).
        
        Args:
            audio: Audio signal
            time_step: Time step for analysis (seconds)
        
        Returns:
            Tuple of (times, frequencies)
        """
        if not PARSELMOUTH_AVAILABLE:
            raise RuntimeError("Parselmouth is not available")
        
        # Create Parselmouth Sound object
        sound = parselmouth.Sound(audio, sampling_frequency=self.sample_rate)
        
        # Extract pitch
        pitch = sound.to_pitch(
            time_step=time_step,
            pitch_floor=self.f0_min,
            pitch_ceiling=self.f0_max
        )
        
        # Get values
        times = pitch.xs()
        f0_values = pitch.selected_array['frequency']
        
        # Convert 0 values to NaN
        f0_values[f0_values == 0] = np.nan
        
        return np.array(times), np.array(f0_values)
    
    def extract(
        self, 
        audio: np.ndarray,
        return_both: bool = False
    ) -> Union[Tuple[np.ndarray, np.ndarray], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
        """
        Extract pitch using specified method(s).
        
        Args:
            audio: Audio signal
            return_both: If True and method="both", return both results
        
        Returns:
            Times and F0 values, or dict with both methods if return_both=True
        """
        if self.method == "librosa":
            return self.extract_librosa(audio)
        
        elif self.method == "parselmouth":
            return self.extract_parselmouth(audio)
        
        elif self.method == "both":
            librosa_result = self.extract_librosa(audio)
            
            if PARSELMOUTH_AVAILABLE:
                parselmouth_result = self.extract_parselmouth(audio)
                
                if return_both:
                    return {
                        "librosa": librosa_result,
                        "parselmouth": parselmouth_result
                    }
                else:
                    # Return parselmouth as primary (generally more accurate)
                    return parselmouth_result
            else:
                return librosa_result
        
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def smooth_pitch(
        self, 
        f0: np.ndarray, 
        method: str = "median",
        window_size: int = 5
    ) -> np.ndarray:
        """
        Smooth pitch contour to reduce noise.
        
        Args:
            f0: F0 values
            method: Smoothing method ("median", "gaussian")
            window_size: Window size for smoothing
        
        Returns:
            Smoothed F0 values
        """
        if method == "median":
            # Use scipy's median filter if available, otherwise implement simple version
            try:
                from scipy.signal import medfilt
                return medfilt(f0, kernel_size=window_size)
            except ImportError:
                # Simple median filter implementation
                smoothed = np.copy(f0)
                half_window = window_size // 2
                
                for i in range(half_window, len(f0) - half_window):
                    window = f0[i - half_window:i + half_window + 1]
                    valid_values = window[~np.isnan(window)]
                    if len(valid_values) > 0:
                        smoothed[i] = np.median(valid_values)
                
                return smoothed
        
        elif method == "gaussian":
            try:
                from scipy.ndimage import gaussian_filter1d
                # Handle NaN values
                mask = ~np.isnan(f0)
                smoothed = np.copy(f0)
                if np.any(mask):
                    smoothed[mask] = gaussian_filter1d(f0[mask], sigma=window_size/3)
                return smoothed
            except ImportError:
                warnings.warn("Scipy not available, falling back to median smoothing")
                return self.smooth_pitch(f0, method="median", window_size=window_size)
        
        else:
            raise ValueError(f"Unknown smoothing method: {method}")
    
    def interpolate_unvoiced(self, f0: np.ndarray, method: str = "linear") -> np.ndarray:
        """
        Interpolate through unvoiced regions (NaN values).
        
        Args:
            f0: F0 values with NaN for unvoiced regions
            method: Interpolation method ("linear", "cubic")
        
        Returns:
            Interpolated F0 values
        """
        if method not in ["linear", "cubic"]:
            raise ValueError(f"Unknown interpolation method: {method}")
        
        # Find valid (non-NaN) indices
        valid_mask = ~np.isnan(f0)
        valid_indices = np.where(valid_mask)[0]
        
        if len(valid_indices) < 2:
            return f0  # Cannot interpolate with less than 2 points
        
        # Interpolate
        interpolated = np.copy(f0)
        
        try:
            from scipy.interpolate import interp1d
            
            # Create interpolation function
            interp_func = interp1d(
                valid_indices, 
                f0[valid_indices], 
                kind=method,
                bounds_error=False,
                fill_value="extrapolate"
            )
            
            # Fill NaN values within the valid range
            start_idx = valid_indices[0]
            end_idx = valid_indices[-1]
            
            for i in range(start_idx, end_idx + 1):
                if np.isnan(interpolated[i]):
                    interpolated[i] = interp_func(i)
        
        except ImportError:
            # Simple linear interpolation fallback
            for i in range(len(f0)):
                if np.isnan(f0[i]):
                    # Find surrounding valid points
                    left_idx = None
                    right_idx = None
                    
                    for j in range(i - 1, -1, -1):
                        if not np.isnan(f0[j]):
                            left_idx = j
                            break
                    
                    for j in range(i + 1, len(f0)):
                        if not np.isnan(f0[j]):
                            right_idx = j
                            break
                    
                    # Interpolate if both boundaries found
                    if left_idx is not None and right_idx is not None:
                        # Linear interpolation
                        left_val = f0[left_idx]
                        right_val = f0[right_idx]
                        weight = (i - left_idx) / (right_idx - left_idx)
                        interpolated[i] = left_val + weight * (right_val - left_val)
        
        return interpolated