"""Forward-only Moore Threads MUSA (MTT S5000 / MP31) inference kernels for PhyStory."""

from .backend_policy import is_musa_available, tilelang_available
from .flowdelta_musa import flowdelta_core_musa, p4_transform_mp31_forward
from .sparse_musa import fast_step0_fine_attention_musa, fast_target_sparse_attention_musa, fine_attention_musa

__all__ = [
    "fast_step0_fine_attention_musa",
    "fast_target_sparse_attention_musa",
    "fine_attention_musa",
    "flowdelta_core_musa",
    "is_musa_available",
    "p4_transform_mp31_forward",
    "tilelang_available",
]
