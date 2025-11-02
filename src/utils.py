"""
Utility functions for Signora project.
Provides logging, model loading, GPU checks, and latency profiling.
"""

import os
import sys
import logging
import time
from functools import wraps
from pathlib import Path
from typing import Optional, Dict, Any
import torch

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('signora.log'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """Configure and return logger instance."""
    logger.setLevel(getattr(logging, log_level.upper()))
    return logger


def check_gpu_availability() -> Dict[str, Any]:
    """Check CUDA/GPU availability and return device info."""
    device_info = {
        'cuda_available': torch.cuda.is_available(),
        'device': None,
        'device_name': None,
        'device_count': 0
    }
    
    if device_info['cuda_available']:
        device_info['device'] = torch.device('cuda')
        device_info['device_name'] = torch.cuda.get_device_name(0)
        device_info['device_count'] = torch.cuda.device_count()
        logger.info(f"GPU available: {device_info['device_name']}")
    else:
        device_info['device'] = torch.device('cpu')
        logger.warning("No GPU available, using CPU")
    
    return device_info


def get_project_root() -> Path:
    """Return the project root directory."""
    return Path(__file__).parent.parent.absolute()


def get_model_path(model_type: str) -> Path:
    """Get path to model directory."""
    project_root = get_project_root()
    return project_root / "models" / model_type


def ensure_dir(path: Path) -> Path:
    """Create directory if it doesn't exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_json(filepath: Path) -> Dict:
    """Load JSON file."""
    import json
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(data: Dict, filepath: Path) -> None:
    """Save data to JSON file."""
    import json
    ensure_dir(filepath.parent)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def measure_latency(func):
    """Decorator to measure function execution latency."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        latency = end_time - start_time
        logger.info(f"{func.__name__} latency: {latency:.3f}s")
        return result
    return wrapper


def profile_memory(func):
    """Decorator to profile memory usage if torch is available."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        
        result = func(*args, **kwargs)
        
        if torch.cuda.is_available():
            peak_memory = torch.cuda.max_memory_allocated() / 1024**2  # MB
            logger.info(f"{func.__name__} peak memory: {peak_memory:.2f} MB")
        
        return result
    return wrapper


def validate_text(text: str, min_length: int = 1, max_length: int = 1000) -> bool:
    """Validate text input."""
    if not isinstance(text, str):
        logger.error("Text must be a string")
        return False
    
    if len(text.strip()) < min_length:
        logger.error(f"Text too short: {len(text)} chars")
        return False
    
    if len(text) > max_length:
        logger.error(f"Text too long: {len(text)} chars")
        return False
    
    return True


def sanitize_filename(filename: str) -> str:
    """Sanitize filename for safe file operations."""
    import re
    sanitized = re.sub(r'[<>:"/\\|?*]', '_', filename)
    return sanitized[:255]


class LatencyProfiler:
    """Context manager for profiling code blocks."""
    
    def __init__(self, operation_name: str):
        self.operation_name = operation_name
        self.start_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.time() - self.start_time
        logger.info(f"{self.operation_name} completed in {elapsed:.3f}s")


def format_time(seconds: float) -> str:
    """Format seconds to human-readable time."""
    if seconds < 1:
        return f"{seconds*1000:.0f}ms"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    else:
        mins = int(seconds // 60)
        secs = seconds % 60
        return f"{mins}m {secs:.2f}s"


# Module-level GPU check
GPU_INFO = check_gpu_availability()

