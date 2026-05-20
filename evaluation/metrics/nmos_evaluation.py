"""
NMOS Evaluation Module
Use DNSMOS model to calculate NMOS score for audio quality
"""

import os
import numpy as np
from typing import List, Dict, Any, Optional

# Audio processing related imports
import librosa
import soundfile as sf
import onnxruntime as ort


# DNSMOS related configuration
SAMPLING_RATE = 16000
INPUT_LENGTH = 9.01


class ComputeScore:
    """DNSMOS score calculator"""
    
    def __init__(self, nmodel_path: str):
        """
        Initialize DNSMOS model
        
        Args:
            nmodel_path: DNSMOS model path
        """
        self.nonnx_sess = ort.InferenceSession(nmodel_path)
        
    def audio_melspec(self, audio, n_mels=120, frame_size=320, hop_length=160, sr=16000, to_db=True):
        """Calculate audio Mel spectrogram"""
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=sr, n_fft=frame_size+1, hop_length=hop_length, n_mels=n_mels
        )
        if to_db:
            mel_spec = (librosa.power_to_db(mel_spec, ref=np.max)+40)/40
        return mel_spec.T

    def __call__(self, fpath: str, sampling_rate: int) -> Dict[str, Any]:
        """
        Calculate NMOS score for audio file
        
        Args:
            fpath: Audio file path
            sampling_rate: Sampling rate
            
        Returns:
            Dictionary containing NMOS score
        """
        # Read audio file
        aud, input_fs = sf.read(fpath)
        fs = sampling_rate
        
        # Resample
        if input_fs != fs:
            audio = librosa.resample(aud, orig_sr=input_fs, target_sr=fs)
        else:
            audio = aud
            
        actual_audio_len = len(audio)
        len_samples = int(INPUT_LENGTH * fs)
        
        # Repeat audio if too short
        while len(audio) < len_samples:
            audio = np.append(audio, audio)
        
        num_hops = int(np.floor(len(audio)/fs) - INPUT_LENGTH) + 1
        hop_len_samples = fs
        predicted_nmos = []

        # Calculate NMOS in segments
        for idx in range(num_hops):
            audio_seg = audio[int(idx*hop_len_samples) : int((idx+INPUT_LENGTH)*hop_len_samples)]
            if len(audio_seg) < len_samples:
                continue

            # Calculate features
            ninput_features = np.array(
                self.audio_melspec(audio=audio_seg[:-160])
            ).astype('float32')[np.newaxis, :, :]
            
            # Model inference
            noi = {'input_1': ninput_features}
            nmos = self.nonnx_sess.run(None, noi)[0][0][0]
            predicted_nmos.append(nmos)

        # Return result
        clip_dict = {
            'filename': fpath, 
            'len_in_sec': actual_audio_len/fs, 
            'sr': fs,
            'num_hops': num_hops,
            'nMOS': np.mean(predicted_nmos) if predicted_nmos else 0.0
        }
        return clip_dict


def calculate_nmos_score(audio_path: str, compute_score: ComputeScore) -> float:
    """
    Calculate NMOS score for single audio file
    
    Args:
        audio_path: Audio file path
        compute_score: DNSMOS calculator instance
        
    Returns:
        NMOS score (0.0-5.0)
    """
    try:
        if not audio_path or not os.path.exists(audio_path):
            return 0.0
        
        result = compute_score(audio_path, SAMPLING_RATE)
        return float(result['nMOS'])
        
    except Exception as e:
        return 0.0


def calculate_nmos_batch(data: List[Dict[str, Any]], 
                        audio_key: str = 'formula_audio',
                        nmodel_path: str = None) -> Dict[str, Any]:
    """
    Calculate NMOS scores in batch
    
    Args:
        data: List of data
        audio_key: Key name for audio file path
        nmodel_path: DNSMOS model path
        
    Returns:
        Statistics result dictionary
    """
    if nmodel_path is None:
        # Try to get default model path
        try:
            import sys
            sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
            from configs.paths import path_config
            nmodel_path = path_config.get_model_path("dnsmos")
        except:
            raise ValueError("nmodel_path is required")
    
    compute_score = ComputeScore(nmodel_path)
    scores = []
    
    for item in data:
        audio_path = item.get(audio_key) or item.get('audio_path', '')
        nmos_score = calculate_nmos_score(audio_path, compute_score)
        scores.append(nmos_score)
    
    return {
        'count': len(scores),
        'mean': np.mean(scores) if scores else 0.0,
        'std': np.std(scores) if scores else 0.0,
        'min': np.min(scores) if scores else 0.0,
        'max': np.max(scores) if scores else 0.0
    }

