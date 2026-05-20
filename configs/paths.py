"""
Path Configuration Management Module
Centrally manages various path configurations used in the project
"""
import os
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

class PathConfig:
    """Path Configuration Class"""
    
    def __init__(self):
        # Model related paths - these paths need to be adjusted according to actual deployment environment
        self.model_base_dir = "models"
        self.glm4_voice_model = "GLM-4-Voice/glm-4-voice-9b"
        self.paraformer_zh_model = "paraformer-zh"
        self.dnsmos_model = "model_v8.onnx"
        
        # Data related paths
        self.data_base_dir = "data"
        self.output_base_dir = "output"
        self.sample_data_dir = "sample_data"
        
        # LoRA related paths
        self.lora_base_dir = "checkpoints"
        
    def get_model_path(self, model_name: str) -> str:
        """Get model path"""
        model_paths = {
            "glm-4-voice-9b": os.path.join(self.model_base_dir, self.glm4_voice_model),
            "paraformer-zh": os.path.join(self.model_base_dir, self.paraformer_zh_model),
            "dnsmos": os.path.join(self.model_base_dir, self.dnsmos_model),
        }
        return model_paths.get(model_name, model_name)
    
    def get_data_path(self, data_name: str) -> str:
        """Get data path"""
        return os.path.join(self.data_base_dir, data_name)
    
    def get_output_path(self, output_name: str) -> str:
        """Get output path"""
        return os.path.join(self.output_base_dir, output_name)
    
    def get_lora_path(self, lora_name: str) -> str:
        """Get LoRA path"""
        return os.path.join(self.lora_base_dir, lora_name)

# Global path configuration instance
path_config = PathConfig()