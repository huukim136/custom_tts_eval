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
    
    def evaluate_batch(
        self, 
        audio_paths: List[str], 
        normalize: bool = True,
        reference_paths: Optional[List[str]] = None
    ) -> List[AudioQualityMetrics]:
        """
        Evaluate multiple audio files.
        
        Args:
            audio_paths: List of audio file paths
            normalize: Whether to normalize audio
            reference_paths: List of reference audio paths (optional)
        
        Returns:
            List of AudioQualityMetrics
        """
        results = []
        
        for i, audio_path in enumerate(audio_paths):
            reference_path = None
            if reference_paths and i < len(reference_paths):
                reference_path = reference_paths[i]
            
            try:
                metrics = self.evaluate_audio(
                    audio_path, 
                    normalize=normalize,
                    reference_path=reference_path
                )
                results.append(metrics)
            except Exception as e:
                print(f"Error evaluating {audio_path}: {e}")
                # Add placeholder with NaN values
                results.append(AudioQualityMetrics(
                    stoi=float('nan'),
                    pesq=float('nan'),
                    si_sdr=float('nan'),
                    mos=float('nan') if self.use_subjective else None
                ))
        
        return results
    
    def evaluate_directory(
        self, 
        directory_path: str, 
        file_extension: str = ".wav",
        normalize: bool = True
    ) -> Dict[str, AudioQualityMetrics]:
        """
        Evaluate all audio files in a directory.
        
        Args:
            directory_path: Path to directory containing audio files
            file_extension: File extension to filter by
            normalize: Whether to normalize audio
        
        Returns:
            Dictionary mapping filenames to AudioQualityMetrics
        """
        if not os.path.exists(directory_path):
            raise ValueError(f"Directory not found: {directory_path}")
        
        audio_files = [
            f for f in os.listdir(directory_path) 
            if f.lower().endswith(file_extension.lower())
        ]
        
        if not audio_files:
            raise ValueError(f"No {file_extension} files found in {directory_path}")
        
        results = {}
        for filename in audio_files:
            file_path = os.path.join(directory_path, filename)
            try:
                metrics = self.evaluate_audio(file_path, normalize=normalize)
                results[filename] = metrics
            except Exception as e:
                print(f"Error evaluating {filename}: {e}")
                results[filename] = AudioQualityMetrics(
                    stoi=float('nan'),
                    pesq=float('nan'),
                    si_sdr=float('nan'),
                    mos=float('nan') if self.use_subjective else None
                )
        
        return results