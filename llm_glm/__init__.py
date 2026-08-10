# LLM-GLM Hybrid System
# Combines probabilistic LLM fluency with deterministic GLM geometry
#
# v1 (original): gemma_glm.py
# v2 (upgraded): llm_glm/ modules below
__version__ = "2.0.0"


# ════════════════════════════════════════════════════════════════════════════════
# v1 exports (backward compatibility)
# ════════════════════════════════════════════════════════════════════════════════

# v1 modules are imported from gemma_glm.py directly, not from here.
# This keeps the v1 surface unchanged.


# ════════════════════════════════════════════════════════════════════════════════
# v2 exports (new upgraded system)
# ════════════════════════════════════════════════════════════════════════════════

# Gray code encoding (replaces SHA-256)
from .gray_encoder import (
    encode_token,
    encode_token_gray,
    encode_token_gray_full,
    encode_data_object,
    gray_encode,
    gray_decode,
    gray_to_bit_list,
    to_gray_24,
    differential_vector,
    transitions_consistent,
    apply_transition,
)

# Refined 5-shell NRCI (replaces HW-only NRCI)
from .refined_nrci import (
    RefinedNRCI,
    get_refined_nrci,
    verify_tax_conservation,
    tax_conservation_residual,
    Y_FLOAT,
)

# Differential transition engine (2Δv + TAX + HexColour)
from .differential import (
    compute_2dv,
    apply_2dv,
    analyze_transitions,
    fingerprint_transition,
    TransitionFingerprint,
    TransitionAnalysis,
    verify_tax_conservation as diff_verify_tax_conservation,
    hexcolour_address_v2,
    hexcolour_distance_v2,
)

# Expanded typed CRG (80+ edge labels)
from .expanded_crg import (
    ExpandedCRG,
    CRGEdge,
    EDGE_LABELS,
    TRANSITIVE_LABELS,
    SYMMETRIC_LABELS,
    INHERITANCE_LABELS,
    EXCLUSIVE_LABELS,
    build_expanded_crg,
)

# Reasoning engine (syllogistic inference + candidate scoring)
from .reasoning import (
    syllogistic_inference,
    check_inheritance,
    check_contradiction,
    find_analogues,
    score_candidates,
    CandidateScore,
    InferenceResult,
    AnalogicalMatch,
)

# v2 pipeline (CRG-distance selection, refined NRCI, Gray encoding)
from .pipeline_v2 import (
    GrayVocabulary,
    LLMPipelineV2,
    PipelineV2Result,
    create_v2_pipeline,
)

# v2 LogitsProcessor (for HuggingFace integration)
from .hf_logits_processor_v2 import (
    GLMLogitsProcessorV2,
    create_glm_processor_v2,
)

# v2 Agent (interactive REPL)
from .agent_v2 import GLMAgentV2


__all__ = [
    # Gray encoder
    "encode_token", "encode_token_gray", "encode_token_gray_full",
    "encode_data_object", "gray_encode", "gray_decode", "gray_to_bit_list",
    "to_gray_24", "differential_vector", "transitions_consistent", "apply_transition",
    # Refined NRCI
    "RefinedNRCI", "get_refined_nrci", "verify_tax_conservation",
    "tax_conservation_residual", "Y_FLOAT",
    # Differential
    "compute_2dv", "apply_2dv", "analyze_transitions", "fingerprint_transition",
    "TransitionFingerprint", "TransitionAnalysis",
    "hexcolour_address_v2", "hexcolour_distance_v2",
    # Expanded CRG
    "ExpandedCRG", "CRGEdge", "EDGE_LABELS", "TRANSITIVE_LABELS",
    "SYMMETRIC_LABELS", "INHERITANCE_LABELS", "EXCLUSIVE_LABELS",
    "build_expanded_crg",
    # Reasoning
    "syllogistic_inference", "check_inheritance", "check_contradiction",
    "find_analogues", "score_candidates",
    "CandidateScore", "InferenceResult", "AnalogicalMatch",
    # Pipeline v2
    "GrayVocabulary", "LLMPipelineV2", "PipelineV2Result", "create_v2_pipeline",
    # LogitsProcessor v2
    "GLMLogitsProcessorV2", "create_glm_processor_v2",
    # Agent v2
    "GLMAgentV2",
]
