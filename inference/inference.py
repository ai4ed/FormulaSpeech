"""
Formula-Speech Inference Module
Support for loading original model and LoRA weights for inference
"""

import re
import os
import sys
import json
from typing import List, Dict, Tuple, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from peft import PeftModelForCausalLM
import torch

# Add project root to Python path for token2audio import
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

from token2audio import LocalToken2Audio
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from configs.paths import path_config


class FormulaSpeechInference:
    """Formula-Speech Inference Engine"""
    
    def __init__(self, 
                 model_path: str = None,
                 lora_path: Optional[str] = None,
                 token2audio_model_path: Optional[str] = None,
                 device: str = "cuda"):
        """
        Initialize Formula-Speech inference engine
        
        Args:
            model_path: Base model path (relative path), GLM-4-Voice/glm-4-voice-9b
            lora_path: LoRA weights path, optional (relative path)
            token2audio_model_path: token2audio model path, optional (relative path)
            device: Device for token2audio model
        """
        # Use configuration-managed paths, supporting relative paths
        self.model_path = model_path or path_config.get_model_path("glm-4-voice-9b")
        self.lora_path = lora_path
        self.token2audio_model_path = token2audio_model_path
        self.device = device
        
        print("Loading model...")
        self._load_model()
        print("Model loaded successfully")
        
        print("Loading token2audio module...")
        self._load_token2audio()
        print("Token2audio module loaded successfully")
        
    def _load_model(self):
        """Load model and tokenizer"""
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, 
            trust_remote_code=True,
            padding_side="left"
        )
        
        # Initialize base model
        self.base_model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            use_cache=False
        )
        
        # Load LoRA adapter if provided
        if self.lora_path and os.path.exists(self.lora_path):
            print(f"Loading LoRA weights: {self.lora_path}")
            try:
                self.model = PeftModelForCausalLM.from_pretrained(
                    self.base_model,
                    self.lora_path,
                    trust_remote_code=True
                )
            except TypeError as e:
                if "corda_config" in str(e):
                    print("Warning: Detected incompatible LoRA config parameter. Attempting to fix...")
                    self._fix_lora_config_and_load()
                else:
                    raise e
        else:
            self.model = self.base_model
            if self.lora_path:
                print(f"Warning: LoRA path does not exist: {self.lora_path}")
        
        # Set to evaluation mode
        self.model.eval()
        
        # Define role tokens
        self.roles = {
            "user": "<|user|>\n",
            "assistant": "<|assistant|>streaming_transcription\n",
            "system": "<|system|>\n",
        }
    
    def _fix_lora_config_and_load(self):
        """Fix incompatible LoRA config parameters and load the model"""
        import json
        import tempfile
        import shutil
        
        # Read the adapter config
        config_path = os.path.join(self.lora_path, "adapter_config.json")
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Define supported LoRA config parameters for current PEFT version
        supported_params = {
            'auto_mapping', 'base_model_name_or_path', 'bias', 'fan_in_fan_out',
            'inference_mode', 'init_lora_weights', 'layers_pattern', 'layers_to_transform',
            'lora_alpha', 'lora_dropout', 'modules_to_save', 'peft_type', 'r',
            'rank_pattern', 'revision', 'target_modules', 'task_type', 'alpha_pattern',
            'use_dora', 'use_rslora', 'loftq_config'
        }
        
        # Create new config with only supported parameters
        fixed_config = {}
        for key, value in config.items():
            if key in supported_params:
                fixed_config[key] = value
            else:
                print(f"Removing incompatible parameter: {key}")
        
        # Ensure required parameters are present
        if 'peft_type' not in fixed_config:
            fixed_config['peft_type'] = 'LORA'
        if 'task_type' not in fixed_config:
            fixed_config['task_type'] = 'CAUSAL_LM'
        
        # Create a temporary directory with fixed config
        with tempfile.TemporaryDirectory() as temp_dir:
            # Copy all files to temp directory
            for item in os.listdir(self.lora_path):
                src = os.path.join(self.lora_path, item)
                dst = os.path.join(temp_dir, item)
                if os.path.isfile(src):
                    shutil.copy2(src, dst)
                else:
                    shutil.copytree(src, dst)
            
            # Write fixed config
            fixed_config_path = os.path.join(temp_dir, "adapter_config.json")
            with open(fixed_config_path, 'w') as f:
                json.dump(fixed_config, f, indent=2)
            
            # Load model with fixed config
            self.model = PeftModelForCausalLM.from_pretrained(
                self.base_model,
                temp_dir,
                trust_remote_code=True
            )
            print("LoRA model loaded successfully with fixed config")
    
    def _load_token2audio(self):
        """Load token2audio module"""
        self.token2audio = LocalToken2Audio(
            model_path=self.token2audio_model_path,
            device=self.device
        )
        
    def build_input_ids(self, messages: List[Dict[str, str]]) -> torch.Tensor:
        """
        Build input ID sequence
        
        Args:
            messages: Message list in format [{"role": "user/system", "content": "message content"}]
            
        Returns:
            Input ID tensor
        """
        input_id = []
        system_message = ""
        nl_tokens = self.tokenizer("\n", add_special_tokens=False).input_ids
        
        # Get system message
        for msg in messages:
            if msg["role"] == "system":
                system_message = msg["content"]
                break
        
        # Add system part
        if system_message:
            system = (
                self.tokenizer("<|system|>\n", add_special_tokens=False).input_ids + 
                self.tokenizer(system_message, add_special_tokens=False).input_ids + 
                nl_tokens
            )
            input_id += system
        
        # Add user messages
        for msg in messages:
            if msg["role"] == "user":
                role = self.roles[msg["role"]]
                _input_id = (
                    self.tokenizer(role, add_special_tokens=False).input_ids +
                    self.tokenizer(msg["content"], add_special_tokens=False).input_ids + 
                    nl_tokens
                )
                input_id += _input_id
        
        # Add assistant start token
        input_id += self.tokenizer(self.roles["assistant"], add_special_tokens=False).input_ids
        input_ids = torch.tensor([input_id])
        
        return input_ids
    
    def extract_audio_tokens(self, text: str) -> Tuple[str, List[str]]:
        """
        Extract audio tokens and clean text from text
        
        Args:
            text: Text containing audio tokens
            
        Returns:
            (clean_text, audio_tokens_list)
        """
        # Match <|audio_XXX|> format audio tokens
        audio_pattern = r'<\|audio_\d+\|>'
        audio_tokens = re.findall(audio_pattern, text)
        
        # Remove audio tokens, keep clean text
        clean_text = re.sub(audio_pattern, '', text)
        clean_text = clean_text.replace(" ", "")
        
        return clean_text, audio_tokens
    
    def convert_tokens_to_audio(self, audio_tokens: List[str], output_path: Optional[str] = None) -> Optional[str]:
        """
        Convert audio tokens to audio file using local token2audio implementation
        
        Args:
            audio_tokens: Audio tokens list
            output_path: Output file path, optional (will generate if not provided)
            
        Returns:
            Audio file path, None if failed
        """
        if not audio_tokens:
            return None
        
        # Generate output path if not provided
        if output_path is None:
            import time
            timestamp = int(time.time())
            output_dir = "output/audio"
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, f"audio_{timestamp}.wav")
        
        try:
            return self.token2audio.convert_tokens_to_audio(audio_tokens, output_path)
        except Exception as e:
            print(f"Audio conversion failed: {e}")
            return None
    
    def inference(self, 
                  messages: List[Dict[str, str]], 
                  max_tokens: int = 512, 
                  temperature: float = 0.2,
                  top_p: float = 0.95,
                  do_sample: bool = True) -> Dict[str, any]:
        """
        Execute inference
        
        Args:
            messages: Input message list
            max_tokens: Maximum generation tokens
            temperature: Temperature parameter
            top_p: top-p parameter
            do_sample: Whether to sample
            
        Returns:
            Dictionary containing inference results
        """
        # Build input
        input_ids = self.build_input_ids(messages)
        
        print("=== Input Prompt ===")
        print(self.tokenizer.decode(input_ids[0].tolist()))
        print(f"Input length: {len(input_ids[0])} tokens")
        
        # Set generation config
        generation_config = GenerationConfig(
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=151336,
            stop=["<|user|>", "\n"]
        )
        
        # Execute inference
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=input_ids,
                generation_config=generation_config,
                return_dict_in_generate=True,
                output_scores=False,
                pad_token_id=self.tokenizer.pad_token_id
            )
        
        # Get generated text
        generated_ids = outputs.sequences[0]
        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
        
        # Remove input part, keep only generated part
        input_length = len(input_ids[0])
        generated_text = self.tokenizer.decode(generated_ids[input_length:], skip_special_tokens=False)
        
        print("=== Generation Result ===")
        print(generated_text.replace("\n", ""))
        
        # Extract audio tokens and clean text
        clean_text, audio_tokens = self.extract_audio_tokens(generated_text)
        
        print("=== Processing Result ===")
        print(f"Clean text: {clean_text}")
        print(f"Audio tokens count: {len(audio_tokens)}")
        
        # Convert audio tokens to audio file
        audio_file_path = None
        if audio_tokens:
            audio_file_path = self.convert_tokens_to_audio(audio_tokens)
            if audio_file_path:
                print(f"Audio file path: {audio_file_path}")
            else:
                print("Audio conversion failed")
        
        return {
            "full_text": generated_text,
            "clean_text": clean_text,
            "audio_tokens": audio_tokens,
            "audio_file_path": audio_file_path,
            "generation_config": {
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "do_sample": do_sample
            }
        }
    
    def batch_inference(self, 
                       batch_messages: List[List[Dict[str, str]]], 
                       **generation_kwargs) -> List[Dict[str, any]]:
        """
        Batch inference
        
        Args:
            batch_messages: Batch message list
            **generation_kwargs: Generation parameters
            
        Returns:
            Batch inference results list
        """
        results = []
        for i, messages in enumerate(batch_messages):
            print(f"Processing sample {i+1}/{len(batch_messages)}...")
            result = self.inference(messages, **generation_kwargs)
            results.append(result)
        return results


def create_inference_engine(model_path: str, 
                          lora_path: Optional[str] = None,
                          token2audio_model_path: Optional[str] = None,
                          device: str = "cuda") -> FormulaSpeechInference:
    """
    Convenience function to create inference engine
    
    Args:
        model_path: Model path
        lora_path: LoRA weights path
        token2audio_model_path: token2audio model path
        device: Device for token2audio model
        
    Returns:
        Inference engine instance
    """
    return FormulaSpeechInference(
        model_path=model_path,
        lora_path=lora_path,
        token2audio_model_path=token2audio_model_path,
        device=device
    )


def main():
    """Example usage"""
    # Use default configuration paths, support customization via environment variables or config files
    # Initialize inference engine
    inference_engine = FormulaSpeechInference(
        model_path=None,  # Use default configuration path
        lora_path=path_config.get_lora_path("formula-speech-lora"),  # Example LoRA path
        token2audio_model_path=None,  # Will use default path ./token2audio/models
        device="cuda"
    )
    
    # Example messages
    messages = [
        {
            "role": "system",
            "content": "User will provide you with a text instruction. Do it step by step. First, think about the instruction and respond in a interleaved manner, with 13 text token followed by 26 audio tokens."
        },
        {
            "role": "user", 
            "content": r"Please read the following math formula symbols: $\left(\frac{4}{7}+\frac{2}{9}\right)\times7\times9=\frac{4}{7}\times7\times9+\frac{2}{7}\times7\times9=36+14=50$"
        }
    ]
    
    # Execute inference
    result = inference_engine.inference(
        messages=messages,
        max_tokens=512,
        temperature=0.5,
        top_p=0.95
    )
    
    print("\n=== Final Result ===")
    print(f"Full text: {result['full_text']}")
    print(f"Clean text: {result['clean_text']}")
    print(f"Audio tokens count: {len(result['audio_tokens'])}")
    print(f"Audio file: {result['audio_file_path']}")


if __name__ == "__main__":
    main()