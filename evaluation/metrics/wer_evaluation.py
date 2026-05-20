"""
WER (Word Error Rate) Evaluation Module
Calculate word error rate and BLEU score for ASR models
"""

import numpy as np
from typing import Dict, List, Any
import re

# Import utility functions
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from utils import compute_wer, normalize_text

# Import BLEU calculation functions
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction


def tokenize_chinese(text):
    """Chinese tokenization function using same normalization method as WER"""
    if not text:
        return []
    
    # Use same normalization method as compute_wer
    normalized_text = normalize_text(text, 'zh')
    return list(normalized_text)


def tokenize_english(text):
    """English tokenization function using same normalization method as WER"""
    if not text:
        return []
    
    # Use same normalization method as compute_wer
    normalized_text = normalize_text(text, 'en')
    return normalized_text.split()


def calculate_bleu_score(reference: str, hypothesis: str, language: str) -> float:
    """Calculate BLEU score"""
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


def calculate_wer_score(reference: str, hypothesis: str, language: str = 'zh') -> float:
    """
    Calculate WER score for single item
    
    Args:
        reference: Reference text (ground truth)
        hypothesis: Hypothesis text (predicted text)
        language: Language type, 'zh' for Chinese, 'en' for English
        
    Returns:
        WER score (0.0-1.0, lower is better)
    """
    try:
        if not reference or not hypothesis:
            return 1.0
        
        wer_score = compute_wer(reference, hypothesis, language)
        return float(wer_score)
        
    except Exception as e:
        return 1.0


def calculate_wer_batch(data: List[Dict[str, Any]], 
                       reference_key: str = 'gt_transcript',
                       hypothesis_key: str = 'asr_results',
                       language_key: str = 'language') -> Dict[str, Any]:
    """
    Calculate WER scores in batch
    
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
        
        wer_score = calculate_wer_score(reference, hypothesis, language)
        scores.append(wer_score)
    
    return {
        'count': len(scores),
        'mean': np.mean(scores) if scores else 1.0,
        'std': np.std(scores) if scores else 0.0,
        'min': np.min(scores) if scores else 1.0,
        'max': np.max(scores) if scores else 1.0
    }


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
        
        bleu_score = calculate_bleu_score(reference, hypothesis, language)
        scores.append(bleu_score)
    
    return {
        'count': len(scores),
        'mean': np.mean(scores) if scores else 0.0,
        'std': np.std(scores) if scores else 0.0,
        'min': np.min(scores) if scores else 0.0,
        'max': np.max(scores) if scores else 0.0
    }

