"""
Phoneme extractor using PPGs (Phonetic Posteriorgrams)
"""

import os
import numpy as np
import torch
import librosa
from typing import List, Dict, Tuple, Optional

class PPGSPhonemeExtractor:
    """Extract phonemes from audio using PPGs (Phonetic Posteriorgrams)"""

    def __init__(self, gpu: Optional[int] = None):
        """
        Initialize PPGS Phoneme Extractor

        Args:
            gpu: GPU index to use for inference (None for CPU)
        """
        self.gpu = gpu
        self.ppgs = None
        self.phoneme_list = None
        
        # Lazy import and initialization
        self._initialize_ppgs()

    def _initialize_ppgs(self):
        """Initialize the PPGs library"""
        try:
            import ppgs
            self.ppgs = ppgs
            
            # Get the phoneme list from PPGs
            if hasattr(ppgs, 'PHONEMES'):
                self.phoneme_list = ppgs.PHONEMES
            else:
                # Fallback to common phoneme set if not available
                print("Warning: ppgs.PHONEMES not found, using default phoneme set")
                self.phoneme_list = self._get_default_phoneme_set()
            
            print(f"PPGs initialized successfully with {len(self.phoneme_list)} phonemes")
            print(f"Using {'GPU ' + str(self.gpu) if self.gpu is not None else 'CPU'} for inference")
            
        except ImportError:
            raise ImportError(
                "PPGs library not found."
            )

    def _get_default_phoneme_set(self) -> List[str]:
        """Get default phoneme set (CMU-based)"""
        # Common phoneme set used in speech recognition
        return [
            'AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'B', 'CH', 'D', 'DH',
            'EH', 'ER', 'EY', 'F', 'G', 'HH', 'IH', 'IY', 'JH', 'K',
            'L', 'M', 'N', 'NG', 'OW', 'OY', 'P', 'R', 'S', 'SH',
            'T', 'TH', 'UH', 'UW', 'V', 'W', 'Y', 'Z', 'ZH', 'SIL'
        ]

    def extract_ppgs_from_file(self, audio_path: str) -> np.ndarray:
        """
        Extract PPGs from audio file

        Args:
            audio_path: Path to audio file

        Returns:
            PPG array of shape (num_phonemes, num_frames)
        """
        try:
            # Use PPGs to extract from file
            ppg = self.ppgs.from_file(audio_path, gpu=self.gpu)
            
            # Convert to numpy if it's a tensor
            if torch.is_tensor(ppg):
                # Handle BFloat16 by converting to float32 first
                if ppg.dtype == torch.bfloat16:
                    ppg = ppg.float()
                ppg = ppg.cpu().numpy()
            
            # Handle batch dimension if present
            if ppg.ndim == 3:
                ppg = ppg.squeeze(0)  # Remove batch dimension
            
            return ppg
            
        except Exception as e:
            print(f"Error extracting PPGs from file: {e}")
            raise

    def extract_ppgs_from_audio(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Extract PPGs from audio array

        Args:
            audio: Audio array
            sample_rate: Sample rate of audio

        Returns:
            PPG array of shape (num_phonemes, num_frames)
        """
        try:
            # Resample if necessary
            if hasattr(self.ppgs, 'SAMPLE_RATE') and sample_rate != self.ppgs.SAMPLE_RATE:
                audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=self.ppgs.SAMPLE_RATE)
                sample_rate = self.ppgs.SAMPLE_RATE
            
            # Convert to tensor and add batch dimension
            if not torch.is_tensor(audio):
                audio = torch.from_numpy(audio).float()
            
            # Ensure proper shape: (batch, 1, samples)
            if audio.ndim == 1:
                audio = audio.unsqueeze(0).unsqueeze(0)
            elif audio.ndim == 2 and audio.shape[0] == 1:
                audio = audio.unsqueeze(0)
            
            # Extract PPGs
            ppg = self.ppgs.from_audio(audio, sample_rate, gpu=self.gpu)
            
            # Convert to numpy
            if torch.is_tensor(ppg):
                # Handle BFloat16 by converting to float32 first
                if ppg.dtype == torch.bfloat16:
                    ppg = ppg.float()
                ppg = ppg.cpu().numpy()
            
            # Remove batch dimension if present
            if ppg.ndim == 3:
                ppg = ppg.squeeze(0)
            
            return ppg
            
        except Exception as e:
            print(f"Error extracting PPGs from audio: {e}")
            raise

    def ppgs_to_phoneme_sequence(self, ppg: np.ndarray, 
                                 merge_consecutive: bool = True) -> List[str]:
        """
        Convert PPG posteriorgrams to discrete phoneme sequence

        Args:
            ppg: PPG array of shape (num_phonemes, num_frames)
            merge_consecutive: Whether to merge consecutive identical phonemes

        Returns:
            List of phoneme strings
        """
        # Get most likely phoneme for each frame using argmax
        phoneme_indices = np.argmax(ppg, axis=0)
        
        # Convert indices to phoneme strings and normalize case
        phoneme_sequence = []
        for idx in phoneme_indices:
            phoneme = self.phoneme_list[idx]
            # Convert to uppercase except for special tokens like <silent>
            if not (phoneme.startswith('<') and phoneme.endswith('>')):
                phoneme = phoneme.upper()
            phoneme_sequence.append(phoneme)
        
        # Merge consecutive identical phonemes if requested
        if merge_consecutive:
            phoneme_sequence = self._merge_consecutive_phonemes(phoneme_sequence)
        
        return phoneme_sequence

    def _merge_consecutive_phonemes(self, phoneme_sequence: List[str]) -> List[str]:
        """Merge consecutive identical phonemes into single phoneme"""
        if not phoneme_sequence:
            return []
        
        merged = [phoneme_sequence[0]]
        for phoneme in phoneme_sequence[1:]:
            if phoneme != merged[-1]:
                merged.append(phoneme)
        
        return merged

    def extract_phonemes_with_confidence(self, ppg: np.ndarray,
                                        merge_consecutive: bool = True) -> List[Dict]:
        """
        Extract phonemes with confidence scores

        Args:
            ppg: PPG array of shape (num_phonemes, num_frames)
            merge_consecutive: Whether to merge consecutive identical phonemes

        Returns:
            List of dicts with 'phoneme', 'confidence', 'start_frame', 'end_frame'
        """
        # Get most likely phoneme and confidence for each frame
        phoneme_indices = np.argmax(ppg, axis=0)
        confidences = np.max(ppg, axis=0)
        
        # Convert to phoneme sequence with metadata
        phoneme_data = []
        current_phoneme = None
        current_start = 0
        current_confidences = []
        
        for frame_idx, (phoneme_idx, confidence) in enumerate(zip(phoneme_indices, confidences)):
            phoneme = self.phoneme_list[phoneme_idx]
            # Convert to uppercase except for special tokens like <silent>
            if not (phoneme.startswith('<') and phoneme.endswith('>')):
                phoneme = phoneme.upper()
            
            if merge_consecutive:
                if phoneme != current_phoneme:
                    # Save previous phoneme if exists
                    if current_phoneme is not None:
                        phoneme_data.append({
                            'phoneme': current_phoneme,
                            'confidence': float(np.mean(current_confidences)),
                            'start_frame': current_start,
                            'end_frame': frame_idx,
                            'num_frames': frame_idx - current_start
                        })
                    
                    # Start new phoneme
                    current_phoneme = phoneme
                    current_start = frame_idx
                    current_confidences = [confidence]
                else:
                    current_confidences.append(confidence)
            else:
                phoneme_data.append({
                    'phoneme': phoneme,
                    'confidence': float(confidence),
                    'frame': frame_idx
                })
        
        # Add last phoneme if merging
        if merge_consecutive and current_phoneme is not None:
            phoneme_data.append({
                'phoneme': current_phoneme,
                'confidence': float(np.mean(current_confidences)),
                'start_frame': current_start,
                'end_frame': len(phoneme_indices),
                'num_frames': len(phoneme_indices) - current_start
            })
        
        return phoneme_data

    def extract_phonemes(self, audio_path: str, 
                        merge_consecutive: bool = True,
                        return_confidence: bool = False) -> Tuple[List, bool]:
        """
        Extract phonemes from audio file

        Args:
            audio_path: Path to audio file
            merge_consecutive: Whether to merge consecutive identical phonemes
            return_confidence: Whether to return confidence scores

        Returns:
            Tuple of (phoneme_data, success_flag)
            - If return_confidence=False: phoneme_data is List[str]
            - If return_confidence=True: phoneme_data is List[Dict] with confidence info
        """
        try:
            # Extract PPGs
            ppg = self.extract_ppgs_from_file(audio_path)
            
            # Convert to phoneme sequence
            # if return_confidence:
            #     phoneme_data = self.extract_phonemes_with_confidence(ppg, merge_consecutive)
            # else:
            phoneme_data = self.ppgs_to_phoneme_sequence(ppg, merge_consecutive)

            # remove <silent> tokens from phoneme_data if present
            
            phoneme_data = [p for p in phoneme_data if p != '<silent>']
            
            return phoneme_data, True
            
        except Exception as e:
            print(f"Error extracting phonemes: {e}")
            return [], False

    def get_phoneme_list(self) -> List[str]:
        """Get list of phonemes used by the PPGs model"""
        return self.phoneme_list.copy()


if __name__ == "__main__":
    # Test the extractor
    extractor = PPGSPhonemeExtractor(gpu=0)  # Use GPU 0, or None for CPU
    
    print(f"Available phonemes: {extractor.get_phoneme_list()}")
    
    # Test with a sample audio file (update path as needed)
    test_audio = "/path/to/test.wav"
    
    if os.path.exists(test_audio):
        # Extract phonemes without confidence
        phonemes, success = extractor.extract_phonemes(test_audio, merge_consecutive=True)
        
        if success:
            print(f"\nExtracted {len(phonemes)} phonemes:")
            print(phonemes)
            
            # Extract with confidence
            phoneme_data, success = extractor.extract_phonemes(
                test_audio, 
                merge_consecutive=True, 
                return_confidence=True
            )
            
            if success:
                print("\nPhonemes with confidence:")
                for p in phoneme_data[:10]:  # Show first 10
                    print(f"  {p['phoneme']}: confidence={p['confidence']:.3f}, "
                          f"frames={p['start_frame']}-{p['end_frame']}")
        else:
            print("Phoneme extraction failed")
    else:
        print("Please update test_audio path to run the test")
