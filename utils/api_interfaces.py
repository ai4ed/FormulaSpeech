"""
API Abstract Interface Module
Provides unified API call interfaces, easy to switch between remote API or local implementation
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
import json
import os

# API Configuration
class APIConfig:
    """API Configuration Class - can be configured via environment variables or config files"""
    
    def __init__(self):
        # Default to local mode, can switch to API mode via environment variables
        self.use_remote_api = os.getenv("USE_REMOTE_API", "false").lower() == "true"
        
        # Remote API configuration
        self.token2audio_url = os.getenv("TOKEN2AUDIO_SERVICE_URL", "")
        self.asr_en_url = os.getenv("ASR_EN_SERVICE_URL", "")
        self.asr_zh_model_path = os.getenv("ASR_ZH_MODEL_PATH", "models/paraformer-zh")
        self.eval_llm_url = os.getenv("EVAL_LLM_SERVICE_URL", "")
        self.claude_api_url = os.getenv("CLAUDE_API_URL", "")
        self.claude_api_key = os.getenv("CLAUDE_API_KEY", "")

api_config = APIConfig()


class Token2AudioInterface(ABC):
    """Token to Audio Conversion Interface"""
    
    @abstractmethod
    def convert_tokens_to_audio(self, tokens: List[int], **kwargs) -> bytes:
        """Convert token sequence to audio"""
        pass


class ASRInterface(ABC):
    """Automatic Speech Recognition Interface"""
    
    @abstractmethod
    def transcribe_audio(self, audio_path: str, language: str = "auto") -> str:
        """Audio to text transcription"""
        pass


class LLMEvaluationInterface(ABC):
    """LLM Evaluation Interface"""
    
    @abstractmethod
    def evaluate_formula_reading(self, formula: str, gt_transcript: str, asr_transcript: str) -> int:
        """Evaluate formula reading quality"""
        pass


# Local Implementation Classes
class LocalToken2Audio(Token2AudioInterface):
    """Local Token2Audio Implementation"""
    
    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or "models/token2audio"
        # Should initialize local model here
        print(f"Initializing local Token2Audio model: {self.model_path}")
    
    def convert_tokens_to_audio(self, tokens: List[int], **kwargs) -> bytes:
        """Local implementation: Convert token sequence to audio"""
        # TODO: Implement local token2audio conversion logic
        print(f"Local processing token to audio, token count: {len(tokens)}")
        return b""  # Placeholder return


class LocalASR(ASRInterface):
    """Local ASR Implementation"""
    
    def __init__(self, zh_model_path: Optional[str] = None, en_model_path: Optional[str] = None):
        self.zh_model_path = zh_model_path or api_config.asr_zh_model_path
        self.en_model_path = en_model_path or "models/whisper-large-v3"
        # Should initialize local ASR models here
        print(f"Initializing local ASR models - Chinese: {self.zh_model_path}, English: {self.en_model_path}")
    
    def transcribe_audio(self, audio_path: str, language: str = "auto") -> str:
        """Local implementation: Audio to text transcription"""
        # TODO: Implement local ASR conversion logic
        print(f"Local processing audio to text: {audio_path}, language: {language}")
        return ""  # Placeholder return


class LocalLLMEvaluation(LLMEvaluationInterface):
    """Local LLM Evaluation Implementation"""
    
    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or "models/evaluation-llm"
        # Should initialize local evaluation model here
        print(f"Initializing local LLM evaluation model: {self.model_path}")
    
    def evaluate_formula_reading(self, formula: str, gt_transcript: str, asr_transcript: str) -> int:
        """Local implementation: Evaluate formula reading quality"""
        # TODO: Implement local LLM evaluation logic
        print(f"Local evaluation of formula reading quality")
        return 0  # Placeholder return


# Remote API Implementation Classes
class RemoteToken2Audio(Token2AudioInterface):
    """Remote Token2Audio API Implementation"""
    
    def __init__(self):
        self.service_url = api_config.token2audio_url
    
    def convert_tokens_to_audio(self, tokens: List[int], **kwargs) -> bytes:
        """Remote API implementation: Convert token sequence to audio"""
        import requests
        
        try:
            response = requests.post(
                f"{self.service_url}/convert",
                json={"tokens": tokens, **kwargs},
                timeout=30
            )
            if response.status_code == 200:
                return response.content
            else:
                print(f"Token2Audio API call failed, status code: {response.status_code}")
                return b""
        except Exception as e:
            print(f"Token2Audio API call exception: {e}")
            return b""


class RemoteASR(ASRInterface):
    """Remote ASR API Implementation"""
    
    def __init__(self):
        self.asr_en_url = api_config.asr_en_url
    
    def transcribe_audio(self, audio_path: str, language: str = "auto") -> str:
        """Remote API implementation: Audio to text transcription"""
        from openai import OpenAI
        
        try:
            if language == "en" or language == "auto":
                client = OpenAI(api_key="EMPTY", base_url=self.asr_en_url)
                with open(audio_path, "rb") as f:
                    transcription = client.audio.transcriptions.create(
                        file=f,
                        model="whisper-large-v3"
                    )
                return transcription.text
            else:
                # Chinese ASR needs to use other services or local models
                print(f"Chinese ASR temporarily using local model processing: {audio_path}")
                return ""
        except Exception as e:
            print(f"ASR API call exception: {e}")
            return ""


class RemoteLLMEvaluation(LLMEvaluationInterface):
    """Remote LLM Evaluation API Implementation"""
    
    def __init__(self):
        self.eval_llm_url = api_config.eval_llm_url
        self.claude_api_url = api_config.claude_api_url
        self.claude_api_key = api_config.claude_api_key
    
    def evaluate_formula_reading(self, formula: str, gt_transcript: str, asr_transcript: str) -> int:
        """Remote API implementation: Evaluate formula reading quality"""
        import requests
        
        try:
            # Use configured evaluation API
            if self.claude_api_url and self.claude_api_key:
                return self._evaluate_with_claude(formula, gt_transcript, asr_transcript)
            elif self.eval_llm_url:
                return self._evaluate_with_custom_llm(formula, gt_transcript, asr_transcript)
            else:
                print("LLM evaluation API not configured")
                return 0
        except Exception as e:
            print(f"LLM evaluation API call exception: {e}")
            return 0
    
    def _evaluate_with_claude(self, formula: str, gt_transcript: str, asr_transcript: str) -> int:
        """Evaluate using Claude API"""
        # TODO: Implement Claude API call logic
        return 0
    
    def _evaluate_with_custom_llm(self, formula: str, gt_transcript: str, asr_transcript: str) -> int:
        """Evaluate using custom LLM API"""
        # TODO: Implement custom LLM API call logic
        return 0


# Factory Functions
def get_token2audio_service() -> Token2AudioInterface:
    """Get Token2Audio service instance"""
    if api_config.use_remote_api and api_config.token2audio_url:
        return RemoteToken2Audio()
    else:
        return LocalToken2Audio()


def get_asr_service() -> ASRInterface:
    """Get ASR service instance"""
    if api_config.use_remote_api and (api_config.asr_en_url or api_config.asr_zh_model_path):
        return RemoteASR()
    else:
        return LocalASR()


def get_llm_evaluation_service() -> LLMEvaluationInterface:
    """Get LLM evaluation service instance"""
    if api_config.use_remote_api and (api_config.eval_llm_url or api_config.claude_api_url):
        return RemoteLLMEvaluation()
    else:
        return LocalLLMEvaluation()