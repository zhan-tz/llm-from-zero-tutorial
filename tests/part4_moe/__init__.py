"""
MoE (Mixture of Experts) Tests
==============================

Unit tests for MoE model implementation.

Test Classes:
- TestRouter: Tests top-k routing with load balancing
- TestExpert: Tests 2-layer MLP with SwiGLU activation
- TestMoEBlock: Tests router + experts integration
- TestMoE: Tests full model forward/generate
- TestMoEConfig: Tests configuration validation
- TestParameterEstimation: Tests parameter counting
- TestRoutingVisualization: Tests expert utilization tracking
- TestDifferentConfigurations: Tests various MoE setups
- TestMoETraining: Tests training functionality
"""

from .test_moe import (
    TestRouter,
    TestExpert,
    TestMoEBlock,
    TestMoE,
    TestMoEConfig,
    TestParameterEstimation,
    TestRoutingVisualization,
    TestDifferentConfigurations,
    TestMoETraining,
    main,
)

__all__ = [
    "TestRouter",
    "TestExpert",
    "TestMoEBlock",
    "TestMoE",
    "TestMoEConfig",
    "TestParameterEstimation",
    "TestRoutingVisualization",
    "TestDifferentConfigurations",
    "TestMoETraining",
    "main",
]
