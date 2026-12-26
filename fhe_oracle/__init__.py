# Copyright (C) 2026 Bader Alissaei / VaultBytes Innovations Ltd
# SPDX-License-Identifier: AGPL-3.0-or-later
"""FHE Oracle: adversarial precision testing for FHE programs.

Public API
----------
    from fhe_oracle import FHEOracle

    oracle = FHEOracle(
        plaintext_fn=my_model.predict,
        fhe_fn=my_fhe_model.predict,
        input_dim=10,
        input_bounds=[(-3.0, 3.0)] * 10,
    )
    result = oracle.run(n_trials=500, threshold=0.01)
    print(result.verdict)      # "PASS", "FAIL" or "INCONCLUSIVE"
    print(result.max_error)    # largest divergence found
    print(result.worst_input)  # input that triggered it
"""

from .adaptive import AdaptiveBudget, AdaptiveConfig
from .autoconfig import AutoOracle, ProbeResult, Regime, classify_landscape
from .cascade import CascadeResult, CascadeSearch, evaluate_correlation
from .check import CheckResult, check
from .core import FHEOracle, OracleResult, ShrinkResult
from .diagnostics import (
    ComponentLog,
    InstrumentedFitness,
    OperationStep,
    OperationTrace,
    StructureReport,
    TracingCircuit,
    TracingTenSEALFn,
    characterize_structure,
    localize_fault,
    per_op_trace,
)
from .differential import CrossAdapterFitness, differential_test
from .diversity import DiversityInjector, InjectionStrategy
from .empirical import EmpiricalResult, EmpiricalSearch
from .evallog import JsonlEvaluationLog, read_log, replay
from .fitness import DivergenceFitness, EvaluationError
from .guarantees import CoverageCertificate, confidence_adjusted_pass
from .hybrid import HybridResult, run_hybrid
from .multi_output import MultiOutputFitness, MultiOutputMode
from .preactivation import PreactivationOracle, PreactivationResult
from .properties import AdditivityFitness, ScalarLinearityFitness
from .subspace import SubspaceOracle

__all__ = [
    "AdaptiveBudget",
    "AdaptiveConfig",
    "AdditivityFitness",
    "AutoOracle",
    "CascadeResult",
    "CascadeSearch",
    "CheckResult",
    "ComponentLog",
    "CoverageCertificate",
    "CrossAdapterFitness",
    "DivergenceFitness",
    "DiversityInjector",
    "EmpiricalResult",
    "EmpiricalSearch",
    "EvaluationError",
    "FHEOracle",
    "HybridResult",
    "InjectionStrategy",
    "JsonlEvaluationLog",
    "InstrumentedFitness",
    "MultiOutputFitness",
    "MultiOutputMode",
    "OperationStep",
    "OperationTrace",
    "OracleResult",
    "PreactivationOracle",
    "PreactivationResult",
    "ProbeResult",
    "Regime",
    "ScalarLinearityFitness",
    "ShrinkResult",
    "StructureReport",
    "SubspaceOracle",
    "TracingCircuit",
    "TracingTenSEALFn",
    "characterize_structure",
    "check",
    "classify_landscape",
    "confidence_adjusted_pass",
    "differential_test",
    "evaluate_correlation",
    "localize_fault",
    "per_op_trace",
    "read_log",
    "replay",
    "run_hybrid",
]
try:
    from importlib.metadata import PackageNotFoundError, version
    __version__ = version("fhe-oracle")
except (ImportError, PackageNotFoundError):
    __version__ = "0.0.0+unknown"
