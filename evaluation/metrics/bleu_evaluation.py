import re
import numpy as np
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from typing import List, Dict, Any

def tokenize_chinese(text: str) -> List[str]:
    """Chinese tokenization function, based on character segmentation"""
    if not text:
        return []
    # Remove spaces and punctuation, keep only Chinese characters, English letters and numbers
    text = re.sub(r'[^\u4e00-\u9fff\w]', '', text)
    return list(text)

def tokenize_english(text: str) -> List[str]:
    """English tokenization function"""
    if not text:
        return []
    # Remove punctuation, keep letters and numbers
    text = re.sub(r'[^\w\s]', '', text.lower())
    return text.split()

def calculate_bleu(reference: str, hypothesis: str, language: str = 'zh') -> float:
    """
    Calculate BLEU score
    
    Args:
        reference: Reference text (ground truth)
        hypothesis: Hypothesis text (predicted text)  
        language: Language type, 'zh' for Chinese, 'en' for English
        
    Returns:
        BLEU score (0.0-1.0)
    """
    try:
        if not reference or not hypothesis:
            return 0.0
        
        # Choose tokenization method based on language
        if language == 'zh':
            reference_tokens = tokenize_chinese(reference)
            hypothesis_tokens = tokenize_chinese(hypothesis)
        else:
            reference_tokens = tokenize_english(reference)
            hypothesis_tokens = tokenize_english(hypothesis)
        
        if not reference_tokens or not hypothesis_tokens:
            return 0.0
        
        # Use smoothing function to avoid zero scores
        smoothing = SmoothingFunction()
        
        # Calculate BLEU score
        bleu_score = sentence_bleu(
            [reference_tokens], 
            hypothesis_tokens,
            smoothing_function=smoothing.method1
        )
        
        return float(bleu_score)
        
    except Exception as e:
        return 0.0

def calculate_bleu_batch(data: List[Dict[str, Any]], 
                        reference_key: str = 'gt_transcript',
                        hypothesis_key: str = 'asr_results',
                        language_key: str = 'language') -> Dict[str, Any]:
    """
    Calculate BLEU scores in batch
    
    Args:
        data: List of data
        reference_key: Key name for reference text
        hypothesis_key: Key name for hypothesis text
        language_key: Key name for language type
        
    Returns:
        Statistics result dictionary
    """
    scores = []
    
    for item in data:
        reference = item.get(reference_key, '')
        hypothesis = item.get(hypothesis_key, '')
        language = item.get(language_key, 'zh')
        
        bleu_score = calculate_bleu(reference, hypothesis, language)
        scores.append(bleu_score)
    
    return {
        'count': len(scores),
        'mean': np.mean(scores) if scores else 0.0,
        'std': np.std(scores) if scores else 0.0,
        'min': np.min(scores) if scores else 0.0,
        'max': np.max(scores) if scores else 0.0
    }