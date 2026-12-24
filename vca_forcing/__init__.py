"""VCA-Forcing v1.0: Program-Induced KV Manifold Operators for Visual Coding Agents.

Unifies:
1. Quotient KV Folding (F_{Delta C}): RoPE-canonicalized log-mass conserving KV folding
   with exact zero first-order error and closed-form second-order bound.
2. Program-Equivariant Diffusion Transport (T_{C_0 -> C_t}, PEDT): Analytic 3D surface
   pushforward transport of diffusion latents and self-attention KV caches using
   canonical UVW coordinates, analytic occlusion masks, and physical irradiance ratios.
"""

__version__ = "1.0.0"

from .kv_folding import (
    RoPECanonicalizer,
    VisualASTClusterBuilder,
    compute_second_order_bound,
    folded_sdpa_attention,
    log_mass_kv_fold,
)
from .pedt import (
    CanonicalSurfaceBuffer,
    ProgramEquivariantTransport,
    analytic_pushforward_map,
    transport_latent_and_kv,
)

__all__ = [
    "__version__",
    "RoPECanonicalizer",
    "VisualASTClusterBuilder",
    "compute_second_order_bound",
    "folded_sdpa_attention",
    "log_mass_kv_fold",
    "CanonicalSurfaceBuffer",
    "ProgramEquivariantTransport",
    "analytic_pushforward_map",
    "transport_latent_and_kv",
]
