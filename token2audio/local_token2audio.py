"""
Local Token2Audio Implementation
Convert audio tokens to audio files using local models
"""

import torch
import torchaudio
import os
import sys
import re
from typing import List, Optional
from hyperpyyaml import load_hyperpyyaml

# Add current directory to path for importing cosyvoice and flow_inference
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from flow_inference import AudioDecoder


class LocalToken2Audio:
    """Local implementation for converting audio tokens to audio files"""
    
    def __init__(self, 
                 model_path: Optional[str] = None,
                 device: str = "cuda"):
        """
        Initialize LocalToken2Audio
        
        Args:
            model_path: Path to model files directory, defaults to ./token2audio/models
            device: Device to run on (cuda/cpu)
        """
        if model_path is None:
            model_path = os.path.join(current_dir, "models")
        
        self.model_path = model_path
        self.device = device
        
        # Check CUDA availability
        if device == "cuda" and not torch.cuda.is_available():
            print("CUDA is not available, falling back to CPU")
            self.device = "cpu"
        
        # Model file paths
        self.config_path = os.path.join(model_path, "config.yaml")
        self.flow_checkpoint = os.path.join(model_path, "flow.pt")
        self.hift_checkpoint = os.path.join(model_path, "hift.pt")
        
        # Verify model files exist
        self._verify_model_files()
        
        # Initialize audio decoder
        print("Loading audio decoder...")
        self.audio_decoder = AudioDecoder(
            config_path=self.config_path,
            flow_ckpt_path=self.flow_checkpoint,
            hift_ckpt_path=self.hift_checkpoint,
            device=self.device,
        )
        print("Audio decoder loaded successfully")
    
    def _verify_model_files(self):
        """Verify that all required model files exist"""
        required_files = [self.config_path, self.flow_checkpoint, self.hift_checkpoint]
        missing_files = [f for f in required_files if not os.path.exists(f)]
        
        if missing_files:
            raise FileNotFoundError(
                f"Missing model files: {missing_files}. "
                f"Please ensure model files are present in {self.model_path}"
            )
    
    def parse_audio_tokens(self, token_string: str) -> List[int]:
        """
        Parse audio tokens from string format like <|audio_7558|><|audio_5240|>...
        
        Args:
            token_string: String containing audio tokens
            
        Returns:
            List of audio token integers
        """
        pattern = re.compile(r"<\|audio_(\d+)\|>")
        tokens = pattern.findall(token_string)
        return [int(token) for token in tokens]
    
    def convert_tokens_to_audio(self, audio_tokens: List[str], output_path: str) -> Optional[str]:
        """
        Convert audio tokens to audio file
        
        Args:
            audio_tokens: List of audio tokens in format ["<|audio_123|>", ...]
            output_path: Output audio file path
            
        Returns:
            Output file path if successful, None if failed
        """
        if not audio_tokens:
            print("No audio tokens provided")
            return None
        
        try:
            # Combine audio tokens into string
            tokens_text = ''.join(audio_tokens)
            
            # Parse tokens
            tokens = self.parse_audio_tokens(tokens_text)
            if not tokens:
                print("No valid audio tokens found in input string")
                return None
            
            # Convert to tensor
            token_tensor = torch.tensor(tokens, device=self.device).unsqueeze(0)
            
            # Generate audio
            with torch.no_grad():
                speech, _ = self.audio_decoder.token2wav(
                    token_tensor,
                    uuid="token2audio",
                    prompt_token=torch.zeros(1, 0, dtype=torch.int64).to(self.device),
                    prompt_feat=torch.zeros(1, 0, 80).to(self.device),
                    finalize=True
                )
            
            # Ensure speech is in the correct format (mono, float32)
            speech = speech.squeeze().cpu()
            if speech.dim() == 1:
                speech = speech.unsqueeze(0)  # Add channel dimension if mono
            
            # Ensure output directory exists
            output_dir = os.path.dirname(output_path)
            if output_dir:  # Only create directory if path has a directory component
                os.makedirs(output_dir, exist_ok=True)
            
            # Save to wav file
            torchaudio.save(
                output_path,
                speech,
                sample_rate=16000,
                format="wav",
                channels_first=True
            )
            
            print(f"Audio saved to {output_path}")
            return output_path
            
        except Exception as e:
            print(f"Error converting tokens to audio: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
    
    def token2wav(self, token_string: str, output_path: str) -> Optional[str]:
        """
        Convert audio token string to wav file (compatible interface)
        
        Args:
            token_string: String containing audio tokens
            output_path: Output audio file path
            
        Returns:
            Output file path if successful, None if failed
        """
        # Parse tokens from string
        pattern = re.compile(r"<\|audio_\d+\|>")
        audio_tokens = pattern.findall(token_string)
        
        return self.convert_tokens_to_audio(audio_tokens, output_path)