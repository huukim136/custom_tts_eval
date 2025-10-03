import torch
import torchaudio
from typing import Dict, List, Optional, Union
import os
from dataclasses import dataclass

from utils.audio_loader import load_audio, validate_audio_for_squim, normalize_audio


@dataclass
class AudioQualityMetrics:
    """Container for audio quality metrics."""
    stoi: float
    pesq: float
    si_sdr: float
    mos: Optional[float] = None
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        result = {
            'stoi': self.stoi,
            'pesq': self.pesq,
            'si_sdr': self.si_sdr
        }
        if self.mos is not None:
            result['mos'] = self.mos
        return result


class SquimEvaluator:
    """
    SQUIM-based objective audio quality evaluator.
    """
    
    def __init__(self, device: Optional[str] = None, use_subjective: bool = True):
        """
        Initialize SQUIM evaluator.
        
        Args:
            device: Device to run models on ('cpu', 'cuda', etc.)
            use_subjective: Whether to load subjective MOS model
        """
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_subjective = use_subjective
        
        # Load SQUIM models
        self._load_models()
    
    def _load_models(self):
        """Load SQUIM models."""
        try:
            # Load objective model (PESQ, STOI, SI-SDR)
            self.objective_model = torchaudio.pipelines.SQUIM_OBJECTIVE.get_model()
            self.objective_model.to(self.device)
            self.objective_model.eval()
            
            # Load subjective model (MOS) if requested
            if self.use_subjective:
                self.subjective_model = torchaudio.pipelines.SQUIM_SUBJECTIVE.get_model()
                self.subjective_model.to(self.device)
                self.subjective_model.eval()
            else:
                self.subjective_model = None
                
        except Exception as e:
            raise RuntimeError(f"Failed to load SQUIM models: {e}")
    
    def evaluate_audio(
        self, 
        audio_path: str, 
        normalize: bool = True,
        reference_path: Optional[str] = None
    ) -> AudioQualityMetrics:
        """
        Evaluate audio quality using SQUIM.
        
        Args:
            audio_path: Path to audio file to evaluate
            normalize: Whether to normalize audio
            reference_path: Path to reference audio (for subjective model)
        
        Returns:
            AudioQualityMetrics object with evaluation results
        """
        # Load and preprocess audio
        waveform, sample_rate = load_audio(audio_path, target_sample_rate=16000)
        validate_audio_for_squim(waveform, sample_rate)
        
        if normalize:
            waveform = normalize_audio(waveform, method="peak")
        
        waveform = waveform.to(self.device)
        
        # Evaluate with objective model
        with torch.no_grad():
            stoi, pesq, si_sdr = self.objective_model(waveform)
        
        # Evaluate with subjective model if available
        mos = None
        if self.subjective_model is not None:
            # For subjective model, we can use the same audio or a reference
            reference_waveform = waveform
            if reference_path:
                reference_waveform, _ = load_audio(reference_path, target_sample_rate=16000)
                if normalize:
                    reference_waveform = normalize_audio(reference_waveform, method="peak")
                reference_waveform = reference_waveform.to(self.device)
            
            with torch.no_grad():
                mos = self.subjective_model(waveform, reference_waveform)
        
        return AudioQualityMetrics(
            stoi=stoi.item(),
            pesq=pesq.item(),
            si_sdr=si_sdr.item(),
            mos=mos.item() if mos is not None else None
        )
    