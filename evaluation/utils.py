"""
Evaluation Utilities Module
Provides data loading, text normalization, ASR and other common functions
"""

import json
import os
import re
import librosa
import soundfile as sf
from typing import List, Dict, Any, Optional
from pathlib import Path
import numpy as np
from configs.paths import path_config

def load_test_data(file_path: str) -> List[Dict[str, Any]]:
    """
    Load test data
    
    Args:
        file_path: JSONL file path
        
    Returns:
        Data list
    """
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    item = json.loads(line)
                    data.append(item)
                except json.JSONDecodeError as e:
                    print(f"JSON parsing failed: {e}")
                    continue
    return data


def save_results(results: List[Dict[str, Any]], output_file: str) -> None:
    """
    Save results to JSONL file
    
    Args:
        results: Results list
        output_file: Output file path
    """
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')


def validate_audio_file(audio_path: str) -> bool:
    """
    Validate if audio file is valid
    
    Args:
        audio_path: Audio file path
        
    Returns:
        Whether valid
    """
    if not os.path.exists(audio_path):
        return False
    
    try:
        # Try to read audio file
        audio, sr = sf.read(audio_path)
        return len(audio) > 0 and sr > 0
    except Exception:
        return False


def normalize_text(text: str, language: str = 'zh') -> str:
    """
    Normalize text for WER calculation
    
    Args:
        text: Input text
        language: Language type ('zh' or 'en')
        
    Returns:
        Normalized text
    """
    if not text:
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    if language == 'zh':
        # Chinese processing: remove punctuation and spaces
        text = re.sub(r'[^\u4e00-\u9fff\w]', '', text)
    else:
        # English processing: remove punctuation, keep letters, numbers and spaces
        text = re.sub(r'[^\w\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def compute_wer(reference: str, hypothesis: str, language: str = 'zh') -> float:
    """
    Calculate Word Error Rate (WER)
    
    Args:
        reference: Reference text
        hypothesis: Hypothesis text (ASR result)
        language: Language type
        
    Returns:
        WER value
    """
    # Normalize text
    ref_normalized = normalize_text(reference, language)
    hyp_normalized = normalize_text(hypothesis, language)
    
    if language == 'zh':
        # Chinese: split by character
        ref_tokens = list(ref_normalized)
        hyp_tokens = list(hyp_normalized)
    else:
        # English: split by word
        ref_tokens = ref_normalized.split()
        hyp_tokens = hyp_normalized.split()
    
    # Calculate edit distance
    edit_distance = _levenshtein_distance(ref_tokens, hyp_tokens)
    
    # Calculate WER
    if len(ref_tokens) == 0:
        return 0.0 if len(hyp_tokens) == 0 else 1.0
    
    wer = edit_distance / len(ref_tokens)
    return min(wer, 1.0)  # WER should not exceed 1.0


def _levenshtein_distance(seq1: List[str], seq2: List[str]) -> int:
    """
    Calculate edit distance between two sequences
    
    Args:
        seq1: Sequence 1
        seq2: Sequence 2
        
    Returns:
        Edit distance
    """
    m, n = len(seq1), len(seq2)
    
    # Create dynamic programming table
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    # Initialize boundary conditions
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    
    # Fill dynamic programming table
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq1[i-1] == seq2[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(
                    dp[i-1][j],    # deletion
                    dp[i][j-1],    # insertion
                    dp[i-1][j-1]   # substitution
                )
    
    return dp[m][n]


def transcribe_audio(audio_path: str, language: str) -> Optional[str]:
    """
    Audio transcription function, calls corresponding ASR service
    
    Args:
        audio_path: Audio file path
        language: Language type ('zh' or 'en')
        
    Returns:
        Transcription text, None if failed
    """
    if language == 'zh':
        return _transcribe_chinese(audio_path)
    elif language == 'en':
        return _transcribe_english(audio_path)
    else:
        raise ValueError(f"Unsupported language type: {language}")


def _transcribe_chinese(audio_path: str) -> Optional[str]:
    """
    Chinese ASR transcription
    
    Args:
        audio_path: Audio file path
        
    Returns:
        Transcription text
    """
    try:
        from funasr import AutoModel
        
        # Initialize Chinese ASR model
        asr_model = AutoModel(
            model=path_config.get_model_path("paraformer-zh"),
            model_revision="v2.0.4",
            disable_update=True
        )
        
        # Execute transcription
        result = asr_model.generate(
            input=audio_path,
            batch_size_s=300,
            hotword='formula'
        )
        
        if result and len(result) > 0 and 'text' in result[0]:
            return result[0]['text']
        
        return None
        
    except Exception as e:
        print(f"Chinese ASR transcription failed: {e}")
        return None


def _transcribe_english(audio_path: str) -> Optional[str]:
    """
    English ASR transcription
    
    Args:
        audio_path: Audio file path
        
    Returns:
        Transcription text
    """
    try:
        from openai import OpenAI
        import contextlib
        
        # Temporarily disable proxy settings
        @contextlib.contextmanager
        def unset_proxy():
            proxy_vars = ['https_proxy', 'http_proxy', 'HTTPS_PROXY', 'HTTP_PROXY']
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
        
        # Use abstract API interface for ASR transcription
        import sys
        import os
        sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
        from utils.api_interfaces import get_asr_service
        
        asr_service = get_asr_service()
        with unset_proxy():
            # Use abstract interface instead of direct API calls
            transcription_text = asr_service.transcribe_audio(audio_path, language="auto")
            
            return transcription_text if transcription_text else None
        
        return None
        
    except Exception as e:
        print(f"English ASR transcription failed: {e}")
        return None


def extract_formula_from_text(text: str) -> Optional[str]:
    """
    Extract formula from text
    
    Args:
        text: Input text
        
    Returns:
        Extracted formula, None if not found
    """
    # LaTeX formula patterns
    formula_patterns = [
        r'\$([^$]+)\$',          # $formula$
        r'\\\[([^\]]+)\\\]',     # \[formula\]
        r'\\\(([^\)]+)\\\)'      # \(formula\)
    ]
    
    for pattern in formula_patterns:
        matches = re.findall(pattern, text)
        if matches:
            return matches[0].strip()
    
    return None


def calculate_statistics(scores: List[float]) -> Dict[str, float]:
    """
    Calculate score statistics
    
    Args:
        scores: Score list
        
    Returns:
        Statistics dictionary
    """
    if not scores:
        return {
            'count': 0,
            'mean': 0.0,
            'std': 0.0,
            'min': 0.0,
            'max': 0.0,
            'median': 0.0
        }
    
    scores_array = np.array(scores)
    
    return {
        'count': len(scores),
        'mean': float(np.mean(scores_array)),
        'std': float(np.std(scores_array)),
        'min': float(np.min(scores_array)),
        'max': float(np.max(scores_array)),
        'median': float(np.median(scores_array))
    }


def create_summary_report(results: List[Dict[str, Any]], 
                         metrics: List[str] = ['wer', 'bleu', 'llm_score', 'nmos']) -> Dict[str, Any]:
    """
    Create evaluation summary report
    
    Args:
        results: Evaluation results list
        metrics: Metrics list to summarize
        
    Returns:
        Summary report
    """
    report = {
        'total_samples': len(results),
        'metrics': {}
    }
    
    for metric in metrics:
        scores = []
        success_count = 0
        
        for result in results:
            if metric in result and result[metric] is not None:
                scores.append(result[metric])
                success_count += 1
        
        report['metrics'][metric] = {
            'success_rate': success_count / len(results) if results else 0.0,
            'statistics': calculate_statistics(scores)
        }
    
    return report