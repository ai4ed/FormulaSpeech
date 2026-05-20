"""
Formula Speech Reinforcement Learning (RL) Training Module
GRPO algorithm-based reinforcement learning training
"""

from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
import torch
from peft import PeftModel, LoraConfig, get_peft_model
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer
import re
import json
import requests
from openai import OpenAI
import contextlib
import os
import time
import numpy as np
from collections import Counter
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from configs.paths import path_config
from utils.api_interfaces import get_token2audio_service, get_asr_service, get_llm_evaluation_service


# Global configuration
max_seq_length = 1024

# Chat template
chat_template = (
    "{% set nl = '\\n' %}"
    "{% set system_tag = '<|system|>' + nl %}"
    "{% set user_tag = '<|user|>' + nl %}"
    "{% set assistant_tag = '<|assistant|>streaming_transcription' + nl %}"
    "{% if messages[0]['role'] == 'system' %}"
        "{{ system_tag + messages[0]['content'] + nl }}"
        "{% set loop_messages = messages[1:] %}"
    "{% else %}"
        "{{ system_tag + '{system_prompt}' + nl }}"
        "{% set loop_messages = messages %}"
    "{% endif %}"
    "{% for message in loop_messages %}"
        "{% if message['role'] == 'user' %}"
            "{{ user_tag + message['content'] + nl }}"
        "{% elif message['role'] == 'assistant' %}"
            "{{ assistant_tag + message['content'] + nl }}"
        "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '{reasoning_start}' }}{% endif %}"
)

# System prompt and reasoning start
system_prompt = "User will provide you with a text instruction. Do it step by step. First, think about the instruction and respond in a interleaved manner, with 13 text token followed by 26 audio tokens."
reasoning_start = "<|assistant|>streaming_transcription\n"

# Training mode configuration
training_mode = "new_lora"  # "load_lora", "new_lora", "full_finetune"
full_finetune_scope = "transformer_output"  # "all_layers", "transformer_output", "output_only"
lora_dir = None

# API service interfaces - use abstract interfaces instead of direct URL configuration
# Can switch between remote API or local implementation via environment variables


class RLTrainer:
    """Formula Speech Reinforcement Learning Trainer"""
    
    def __init__(self, 
                 model_dir: str = None,
                 data_file: str = None,
                 output_dir: str = None):
        """
        Initialize RL trainer
        
        Args:
            model_dir: Model directory path (relative path)
            data_file: Training data file path (relative path)
            output_dir: Output directory (relative path)
        """
        # Use configuration-managed paths, supporting relative paths
        self.model_dir = model_dir or path_config.get_model_path("glm-4-voice-9b")
        self.data_file = data_file or path_config.get_data_path("train.parquet")
        self.output_dir = output_dir or path_config.get_output_path("rl_training")
        
        # Initialize API service interfaces
        self.token2audio_service = get_token2audio_service()
        self.asr_service = get_asr_service()
        self.llm_evaluation_service = get_llm_evaluation_service()
        
        self._setup_tokenizer_and_model()
        self._load_dataset()
        self._setup_asr()
        
    def _setup_tokenizer_and_model(self):
        """Setup tokenizer and model"""
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir, padding_side="left", trust_remote_code=True
        )
        
        # Replace template variables
        template = chat_template.replace("'{system_prompt}'", f"'{system_prompt}'")
        template = template.replace("'{reasoning_start}'", f"'{reasoning_start}'")
        self.tokenizer.chat_template = template
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_dir,
            trust_remote_code=True,
            use_cache=False,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        
        # Ensure vocab_size consistency
        if self.tokenizer.vocab_size != self.model.config.vocab_size:
            if hasattr(self.tokenizer, 'n_words'):
                self.tokenizer.n_words = self.model.config.vocab_size
            if self.tokenizer.pad_token_id >= self.model.config.vocab_size:
                self.tokenizer.pad_token_id = self.model.config.vocab_size - 1
            if self.tokenizer.eos_token_id >= self.model.config.vocab_size:
                self.tokenizer.eos_token_id = self.model.config.vocab_size - 1
        
        self.tokenizer.eos_token_id = 151336
        
        # Configure training mode
        self._configure_training_mode()
        
    def _configure_training_mode(self):
        """Configure training mode"""
        print(f"Training mode: {training_mode}")
        
        if training_mode == "load_lora":
            if not lora_dir or not os.path.exists(lora_dir):
                raise ValueError(f"training_mode='load_lora' requires valid lora_dir. Got: {lora_dir}")
            print(f"Loading existing LoRA from: {lora_dir}")
            self.model = PeftModel.from_pretrained(self.model, lora_dir, trust_remote_code=True)
            
        elif training_mode == "new_lora":
            print("Creating new LoRA adapter")
            lora_config = LoraConfig(
                r=64,
                lora_alpha=128,
                target_modules=["query_key_value"],
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM"
            )
            self.model = get_peft_model(self.model, lora_config)
            
        elif training_mode == "full_finetune":
            print(f"Using full parameter fine-tuning mode with scope: {full_finetune_scope}")
            # First freeze all parameters
            for param in self.model.parameters():
                param.requires_grad = False
            
            # Set trainable layers based on scope
            if full_finetune_scope == "all_layers":
                for param in self.model.parameters():
                    param.requires_grad = True
            elif full_finetune_scope == "transformer_output":
                for name, param in self.model.named_parameters():
                    if 'embed' not in name.lower():
                        param.requires_grad = True
            elif full_finetune_scope == "output_only":
                for name, param in self.model.named_parameters():
                    if 'output' in name.lower() or 'lm_head' in name.lower():
                        param.requires_grad = True
        
        # Set trainable parameters
        if training_mode in ["load_lora", "new_lora"]:
            for n, p in self.model.named_parameters():
                if "lora" in n:
                    p.requires_grad = True
        
        # Print parameter information
        if hasattr(self.model, 'print_trainable_parameters'):
            self.model.print_trainable_parameters()
        else:
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in self.model.parameters())
            print(f"Trainable params: {trainable_params:,} || Total params: {total_params:,} || Trainable%: {100 * trainable_params / total_params:.2f}")
        
        # Convert to bfloat16
        self.model = self.model.to(torch.bfloat16)
        
    def _load_dataset(self):
        """Load and preprocess dataset"""
        dataset = load_dataset("parquet", data_files=self.data_file, split="train")
        
        # Process data format
        dataset = dataset.map(lambda x: {
            "prompt": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": x["input_prompt"]},
            ],
            "answer": x["input_label"],
        })
        
        # Calculate token length
        tokenized = dataset.map(
            lambda x: {"tokens": self.tokenizer.apply_chat_template(
                x["prompt"], add_generation_prompt=True, tokenize=True
            )},
            batched=True,
        )
        tokenized = tokenized.map(lambda x: {"L": len(x["tokens"])})
        
        # Filter length
        maximum_length = int(np.quantile(tokenized["L"], 0.9))
        print("Max Length =", maximum_length)
        
        dataset = dataset.select(np.where(np.array(tokenized["L"]) <= maximum_length)[0])
        del tokenized
        
        self.dataset = dataset
        self.max_prompt_length = maximum_length + 1
        self.max_completion_length = max_seq_length - self.max_prompt_length
        
    def _setup_asr(self):
        """Setup ASR model"""
        try:
            from funasr import AutoModel
            self.asr_zh_model = AutoModel(
                model=ASR_ZH_MODEL_PATH, 
                model_revision="v2.0.4",
                disable_update=True
            )
        except Exception as e:
            print(f"Failed to initialize Chinese ASR model: {e}")
            self.asr_zh_model = None
    
    def get_generation_params(self):
        """Get generation parameters"""
        return {
            "top_p": 0.95,
            "temperature": 0.6,
            "max_new_tokens": 512,
            "do_sample": True,
            "max_length": 1024,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": [self.tokenizer.eos_token_id],
            "stop": ["<|user|>", "\n"],
        }
    
    def get_training_config(self):
        """Get training configuration"""
        return GRPOConfig(
            generation_kwargs=self.get_generation_params(),
            learning_rate=1e-6,
            weight_decay=0.01,
            warmup_ratio=0.01,
            max_grad_norm=1.0,
            epsilon=0.20,
            epsilon_high=0.28,
            delta=1.5,
            loss_type='bnpo',
            mask_truncated_completions=True,
            lr_scheduler_type="cosine",
            optim="adamw_torch",
            logging_steps=1,
            per_device_train_batch_size=8,
            gradient_accumulation_steps=8,
            num_generations=8,
            max_prompt_length=256,
            max_completion_length=512,
            num_train_epochs=10,
            save_strategy="steps",
            save_steps=200,
            log_level="info",
            logging_strategy="steps",
            report_to="wandb",
            output_dir=self.output_dir,
        )
    
    def get_reward_functions(self):
        """Get reward function list"""
        return [
            self.reward_res_dup_ngram,
            self.reward_formula_reading
        ]
    
    # Reward function definitions
    def parse_audio_tokens(self, token_string):
        """Parse audio tokens"""
        pattern = re.compile(r"<\|audio_(\d+)\|>")
        tokens = pattern.findall(token_string)
        return [int(token) for token in tokens]
    
    def reward_res_dup_ngram(self, completions, input_label, n=2, **kwargs):
        """Audio token repetition detection reward function"""
        scores = []
        for query, label in zip(completions, input_label):
            query = query[0]["content"]
            token_list = self.parse_audio_tokens(query)

            if len(token_list) < n + 1:
                scores.append(1.0)
                continue

            # Construct n-grams
            ngrams = [tuple(token_list[i:i+n]) for i in range(len(token_list) - n + 1)]
            total = len(ngrams)

            # Calculate repetition rate
            counter = Counter(ngrams)
            dup_count = sum(c - 1 for c in counter.values() if c > 1)
            dup_rate = dup_count / (total + 1e-8)

            # Segmented reward
            if dup_rate <= 0.05:
                score = 1.0
            else:
                score = 1.0 - np.exp(6 * (dup_rate - 0.05))
                score = max(score, -1.0)

            # Add perturbation to avoid reward_std=0
            score += np.random.randn() * 1e-3
            scores.append(score)
        return scores
    
    @contextlib.contextmanager
    def unset_proxy(self):
        """Temporarily disable proxy settings"""
        proxy_vars = ['https_proxy', 'http_proxy', 'HTTPS_PROXY', 'HTTP_PROXY', 
                     'all_proxy', 'ALL_PROXY', 'no_proxy', 'NO_PROXY']
        old_values = {}
        
        for var in proxy_vars:
            if var in os.environ:
                old_values[var] = os.environ[var]
                del os.environ[var]
        try:
            yield
        finally:
            for var, value in old_values.items():
                os.environ[var] = value
    
    def extract_audio_tokens(self, text):
        """Extract audio tokens"""
        audio_pattern = r'<\|audio_\d+\|>'
        audio_tokens = re.findall(audio_pattern, text)
        return ''.join(audio_tokens)
    
    def tokens_to_audio(self, tokens):
        """Convert audio tokens to audio file"""
        try:
            # Use abstract interface for token to audio conversion
            audio_data = self.token2audio_service.convert_tokens_to_audio(tokens)
            if audio_data:
                # Save audio file to temporary directory
                import tempfile
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
                    f.write(audio_data)
                    return f.name
            return None
            
        except Exception as e:
            print(f"Error in token to audio conversion: {e}")
            return None
    
    def transcribe_audio_en(self, audio_path, max_retries=3):
        """English ASR transcription"""
        for retry in range(max_retries):
            try:
                # Use abstract interface for ASR transcription
                text = self.asr_service.transcribe_audio(audio_path, language="en")
                if text and self.is_valid_transcription(text):
                    return text.strip()
                else:
                    raise Exception("Invalid transcription response")
                            
            except Exception as e:
                err_msg = str(e)
                if 'Maximum clip duration (30s) exceeded' in err_msg:
                    print(f"ASR service returned audio too long error: {err_msg}")
                    return None
                
                if retry < max_retries - 1:
                    print(f"ASR attempt {retry + 1} failed: {err_msg[:100]}..., retrying...")
                    time.sleep(2)
                else:
                    print(f"All ASR attempts failed: {err_msg[:100]}...")
        
        return None
    
    def transcribe_audio_zh(self, audio_path):
        """Chinese ASR transcription"""
        try:
            if self.asr_zh_model is None:
                return None
            with self.unset_proxy():
                res = self.asr_zh_model.generate(
                    input=audio_path,
                    batch_size_s=300,
                    hotword='formula'
                )
            
            if res and len(res) > 0 and 'text' in res[0]:
                return res[0]['text']
            return None
            
        except Exception as e:
            print(f"Error in Chinese ASR: {e}")
            return None
    
    def is_valid_transcription(self, text):
        """Check if transcription text is valid"""
        if not text or len(text.strip()) == 0:
            return False
        
        error_indicators = [
            '<html>', '<body>', '<!doctype', '<title>',
            'error', 'squid', 'proxy', 'gateway',
            'the requested url could not be retrieved',
            'service unavailable', 'bad gateway'
        ]
        text_lower = text.lower()
        return not any(indicator in text_lower for indicator in error_indicators)
    
    def evaluate_formula_reading(self, original_formula, transcript_formula, asr_text, max_retries=3):
        """Evaluate formula reading quality using LLM"""
        try:
            # Use abstract interface for LLM evaluation
            score = self.llm_evaluation_service.evaluate_formula_reading(
                original_formula, transcript_formula, asr_text
            )
            return float(score)
            
        except Exception as e:
            print(f"Error in formula evaluation: {e}")
            return 0.0
    
    def reward_formula_reading(self, completions, input_label, **kwargs):
        """Formula reading quality reward function"""
        scores = []
        for query, label in zip(completions, input_label):
            query = query[0]["content"]
            input_dict = json.loads(label)
            original_formula = input_dict["gpt_formula"]
            language = input_dict["language"]
            transcript_formula = input_dict["zh_transcript"] if language == "zh" else input_dict["en_transcript"]
            
            try:
                audio_tokens = self.extract_audio_tokens(query)
                if not audio_tokens:
                    scores.append(-1.0)
                    continue
                
                audio_path = self.tokens_to_audio(audio_tokens)
                if not audio_path or not os.path.exists(audio_path):
                    scores.append(-1.0)
                    continue
                
                asr_text = self.transcribe_audio_zh(audio_path) if language == 'zh' else self.transcribe_audio_en(audio_path)
                if not asr_text:
                    scores.append(-1.0)
                    continue
                
                # LLM scoring
                raw_score = self.evaluate_formula_reading(original_formula, transcript_formula, asr_text)
                score = (raw_score / 3.0) * 2.0 - 1.0  # Map to [-1, 1]

                # Add perturbation
                score += np.random.randn() * 1e-3
                scores.append(score)

            except Exception as e:
                scores.append(-1.0)
                continue
        return scores
    
    def train(self):
        """Start training"""
        training_args = self.get_training_config()
        reward_funcs = self.get_reward_functions()
        
        trainer = GRPOTrainer(
            model=self.model,
            processing_class=self.tokenizer,
            reward_funcs=reward_funcs,
            args=training_args,
            train_dataset=self.dataset,
        )
        
        trainer.train()


def main():
    """Main function"""
    # Use default configuration paths, support customization via environment variables or config files
    trainer = RLTrainer()
    trainer.train()


if __name__ == "__main__":
    main()