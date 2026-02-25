# utils.py
import torch
import warnings

def setup_pytorch_compatibility():
    """Configure PyTorch for RVC model loading"""
    try:
        # Try to import fairseq and add its classes to safe globals
        import fairseq.data.dictionary
        torch.serialization.add_safe_globals([
            fairseq.data.dictionary.Dictionary,
            fairseq.data.dictionary.Dictionary.__bases__[0]  # Parent class if needed
        ])
        print("✅ PyTorch compatibility configured")
    except ImportError:
        warnings.warn("fairseq not installed, some models may not load with weights_only=True")

    # You can also set a default for your project
    # This won't change the default globally, just makes it accessible
    return True