"""MLX runtime for DSpark speculative decoding on Apple Silicon."""

from .adapters import LoadedTargetModel, adapter_for_model_type, load_target_model
from .api import DSparkGenerator, DSparkResult, DSparkStreamEvent
from .draft import DSparkDraftModel, load_draft_model
from .heads import ConfidenceHead, MarkovHead
from .runtime import dspark_generate, dspark_generate_stream, longest_prefix_match, sample_tokens

__all__ = [
    "DSparkGenerator",
    "DSparkResult",
    "DSparkStreamEvent",
    "DSparkDraftModel",
    "ConfidenceHead",
    "MarkovHead",
    "LoadedTargetModel",
    "adapter_for_model_type",
    "dspark_generate",
    "dspark_generate_stream",
    "load_draft_model",
    "load_target_model",
    "longest_prefix_match",
    "sample_tokens",
]
