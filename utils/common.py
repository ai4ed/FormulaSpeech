"""
Common Utilities Module
Provides common functions that can be used across different modules
"""

import os
import json
import yaml
import pickle
import logging
from typing import Any, Dict, List, Optional, Union
from pathlib import Path
import time
from datetime import datetime


def setup_logging(log_file: Optional[str] = None, 
                  level: str = "INFO",
                  format_str: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s") -> logging.Logger:
    """
    Setup logging configuration
    
    Args:
        log_file: Log file path, if None, log to console only
        level: Log level
        format_str: Log format string
        
    Returns:
        Logger instance
    """
    logger = logging.getLogger()
    logger.setLevel(getattr(logging, level.upper()))
    
    # Clear existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    formatter = logging.Formatter(format_str)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration file
    
    Args:
        config_path: Configuration file path (supports .yaml, .yml, .json)
        
    Returns:
        Configuration dictionary
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        if config_path.suffix.lower() in ['.yaml', '.yml']:
            config = yaml.safe_load(f)
        elif config_path.suffix.lower() == '.json':
            config = json.load(f)
        else:
            raise ValueError(f"Unsupported configuration file format: {config_path.suffix}")
    
    return config


def save_config(config: Dict[str, Any], config_path: str) -> None:
    """
    Save configuration to file
    
    Args:
        config: Configuration dictionary
        config_path: Configuration file path
    """
    config_path = Path(config_path)
    os.makedirs(config_path.parent, exist_ok=True)
    
    with open(config_path, 'w', encoding='utf-8') as f:
        if config_path.suffix.lower() in ['.yaml', '.yml']:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        elif config_path.suffix.lower() == '.json':
            json.dump(config, f, indent=2, ensure_ascii=False)
        else:
            raise ValueError(f"Unsupported configuration file format: {config_path.suffix}")


def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Ensure directory exists, create if not exists
    
    Args:
        path: Directory path
        
    Returns:
        Path object
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_file_size(file_path: str) -> int:
    """
    Get file size in bytes
    
    Args:
        file_path: File path
        
    Returns:
        File size in bytes
    """
    return os.path.getsize(file_path)


def format_size(size_bytes: int) -> str:
    """
    Format file size to human readable format
    
    Args:
        size_bytes: Size in bytes
        
    Returns:
        Formatted size string
    """
    if size_bytes == 0:
        return "0 B"
    
    size_names = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    while size_bytes >= 1024 and i < len(size_names) - 1:
        size_bytes /= 1024
        i += 1
    
    return f"{size_bytes:.2f} {size_names[i]}"


def get_timestamp(format_str: str = "%Y%m%d_%H%M%S") -> str:
    """
    Get current timestamp string
    
    Args:
        format_str: Time format string
        
    Returns:
        Timestamp string
    """
    return datetime.now().strftime(format_str)


def retry_on_exception(max_retries: int = 3, 
                      delay: float = 1.0,
                      backoff: float = 2.0,
                      exceptions: tuple = (Exception,)):
    """
    Retry decorator for functions that might fail
    
    Args:
        max_retries: Maximum retry count
        delay: Initial delay between retries (seconds)
        backoff: Backoff multiplier for delay
        exceptions: Tuple of exceptions to catch and retry on
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            current_delay = delay
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    if attempt == max_retries:
                        raise e
                    print(f"Attempt {attempt + 1} failed: {e}. Retrying in {current_delay:.1f}s...")
                    time.sleep(current_delay)
                    current_delay *= backoff
            return None
        return wrapper
    return decorator


def save_pickle(obj: Any, file_path: str) -> None:
    """
    Save object to pickle file
    
    Args:
        obj: Object to save
        file_path: File path
    """
    ensure_dir(Path(file_path).parent)
    with open(file_path, 'wb') as f:
        pickle.dump(obj, f)


def load_pickle(file_path: str) -> Any:
    """
    Load object from pickle file
    
    Args:
        file_path: File path
        
    Returns:
        Loaded object
    """
    with open(file_path, 'rb') as f:
        return pickle.load(f)


def merge_dicts(dict1: Dict[str, Any], dict2: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deep merge two dictionaries
    
    Args:
        dict1: First dictionary
        dict2: Second dictionary
        
    Returns:
        Merged dictionary
    """
    result = dict1.copy()
    
    for key, value in dict2.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_dicts(result[key], value)
        else:
            result[key] = value
    
    return result


def filter_dict_by_keys(data: Dict[str, Any], 
                       include_keys: Optional[List[str]] = None,
                       exclude_keys: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Filter dictionary by keys
    
    Args:
        data: Input dictionary
        include_keys: Keys to include, if None include all
        exclude_keys: Keys to exclude
        
    Returns:
        Filtered dictionary
    """
    result = {}
    
    for key, value in data.items():
        # Check include condition
        if include_keys is not None and key not in include_keys:
            continue
        
        # Check exclude condition  
        if exclude_keys is not None and key in exclude_keys:
            continue
        
        result[key] = value
    
    return result


def batch_process(items: List[Any], 
                 process_func: callable,
                 batch_size: int = 100,
                 show_progress: bool = True) -> List[Any]:
    """
    Batch process item list
    
    Args:
        items: Item list to process
        process_func: Processing function
        batch_size: Batch size
        show_progress: Whether to show progress
        
    Returns:
        Processing results list
    """
    results = []
    
    if show_progress:
        try:
            from tqdm import tqdm
            iterator = tqdm(range(0, len(items), batch_size), desc="Processing batches")
        except ImportError:
            iterator = range(0, len(items), batch_size)
    else:
        iterator = range(0, len(items), batch_size)
    
    for i in iterator:
        batch = items[i:i + batch_size]
        batch_results = [process_func(item) for item in batch]
        results.extend(batch_results)
    
    return results


def validate_file_exists(file_paths: Union[str, List[str]]) -> bool:
    """
    Validate if files exist
    
    Args:
        file_paths: Single file path or file path list
        
    Returns:
        Whether all files exist
    """
    if isinstance(file_paths, str):
        file_paths = [file_paths]
    
    for file_path in file_paths:
        if not os.path.exists(file_path):
            print(f"File does not exist: {file_path}")
            return False
    
    return True


def get_gpu_memory_info() -> Dict[str, float]:
    """
    Get GPU memory information
    
    Returns:
        GPU memory information dictionary
    """
    try:
        import torch
        if torch.cuda.is_available():
            device = torch.cuda.current_device()
            total_memory = torch.cuda.get_device_properties(device).total_memory / 1e9
            allocated_memory = torch.cuda.memory_allocated(device) / 1e9
            cached_memory = torch.cuda.memory_reserved(device) / 1e9
            
            return {
                'total_gb': total_memory,
                'allocated_gb': allocated_memory,
                'cached_gb': cached_memory,
                'free_gb': total_memory - allocated_memory
            }
        else:
            return {'error': 'CUDA not available'}
    except ImportError:
        return {'error': 'PyTorch not installed'}


def cleanup_gpu_memory():
    """Clean up GPU memory cache"""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print("GPU memory cache cleared")
    except ImportError:
        pass


def get_model_parameter_count(model) -> Dict[str, int]:
    """
    Get model parameter count
    
    Args:
        model: PyTorch model
        
    Returns:
        Parameter count dictionary
    """
    try:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'non_trainable_parameters': total_params - trainable_params
        }
    except Exception as e:
        return {'error': str(e)}


def set_random_seed(seed: int = 42):
    """
    Set random seed for reproducibility
    
    Args:
        seed: Random seed value
    """
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


class Timer:
    """Simple timer class"""
    
    def __init__(self):
        self.start_time = None
        self.end_time = None
    
    def start(self):
        """Start timer"""
        self.start_time = time.time()
    
    def stop(self):
        """Stop timer"""
        self.end_time = time.time()
    
    def elapsed(self) -> float:
        """Get elapsed time in seconds"""
        if self.start_time is None:
            return 0.0
        
        end_time = self.end_time or time.time()
        return end_time - self.start_time
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


def parse_model_name_from_path(model_path: str) -> str:
    """
    Extract model name from path
    
    Args:
        model_path: Model path
        
    Returns:
        Model name
    """
    return Path(model_path).name


def create_experiment_dir(base_dir: str, 
                         experiment_name: str,
                         timestamp: bool = True) -> Path:
    """
    Create experiment directory
    
    Args:
        base_dir: Base directory
        experiment_name: Experiment name
        timestamp: Whether to add timestamp
        
    Returns:
        Experiment directory path
    """
    if timestamp:
        timestamp_str = get_timestamp()
        exp_dir = Path(base_dir) / f"{experiment_name}_{timestamp_str}"
    else:
        exp_dir = Path(base_dir) / experiment_name
    
    ensure_dir(exp_dir)
    return exp_dir