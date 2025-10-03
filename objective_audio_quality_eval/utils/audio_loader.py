import torch
import torchaudio
from typing import Tuple, Optional
import warnings


def load_audio(file_path: str, target_sample_rate: int = 16000) -> Tuple[torch.Tensor, int]:
    """
    Load audio file and resample to target sample rate.
    
    Args:
        file_path: Path to audio file
        target_sample_rate: Target sample rate (default: 16000 for SQUIM)
    
    Returns:
        Tuple of (waveform, sample_rate)
    """
    try:
        waveform, sample_rate = torchaudio.load(file_path)
        
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # Resample if necessary
        if sample_rate != target_sample_rate:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sample_rate, 
                new_freq=target_sample_rate
            )
            waveform = resampler(waveform)
        
        return waveform, target_sample_rate
    
    except Exception as e:
        raise RuntimeError(f"Failed to load audio file {file_path}: {e}")


def validate_audio_for_squim(waveform: torch.Tensor, sample_rate: int) -> bool:
    """
    Validate audio meets SQUIM requirements.
    
    Args:
        waveform: Audio waveform tensor
        sample_rate: Sample rate
    
    Returns:
        True if valid, raises error if not
    """
    if sample_rate != 16000:
        raise ValueError(f"SQUIM requires 16kHz audio, got {sample_rate}Hz")
    
    if waveform.dim() != 2 or waveform.shape[0] != 1:
        raise ValueError(f"Expected mono audio with shape (1, T), got {waveform.shape}")
    
    if waveform.shape[1] < 1600:  # At least 0.1 seconds
        warnings.warn("Audio is very short (< 0.1s), results may be unreliable")
    
    return True


def normalize_audio(waveform: torch.Tensor, method: str = "peak") -> torch.Tensor:
    """
    Normalize audio waveform.
    
    Args:
        waveform: Input waveform
        method: Normalization method ("peak" or "rms")
    
    Returns:
        Normalized waveform
    """
    if method == "peak":
        return waveform / torch.max(torch.abs(waveform))
    elif method == "rms":
        rms = torch.sqrt(torch.mean(waveform ** 2))
        return waveform / (rms + 1e-8)
    else:
        raise ValueError(f"Unknown normalization method: {method}")