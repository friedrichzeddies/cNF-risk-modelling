"""Model implementations for nfriskmodelling.

Contains unconditional and conditional normalizing flows, classical
baselines, protocol adapters, and shared interfaces.
"""

from nfriskmodelling.models.baselines import (
    GaussianBaseline,
    GMMBaseline,
    HistoricalSimulationBaseline,
    RollingGaussianBaseline,
    RollingHistoricalBaseline,
)
from nfriskmodelling.models.conditional_flow import (
    ConditionalFlowArtifacts,
    fit_conditional_flow,
)
from nfriskmodelling.models.protocols import ConditionalDensity, UnconditionalDensity
from nfriskmodelling.models.unconditional_flow import (
    UnconditionalFlowArtifacts,
    fit_unconditional_flow,
)
from nfriskmodelling.models.wrappers import ConditionalFlowDensity, FlowDensity

__all__ = [
    "ConditionalDensity",
    "ConditionalFlowArtifacts",
    "ConditionalFlowDensity",
    "FlowDensity",
    "GaussianBaseline",
    "GMMBaseline",
    "HistoricalSimulationBaseline",
    "RollingGaussianBaseline",
    "RollingHistoricalBaseline",
    "UnconditionalDensity",
    "UnconditionalFlowArtifacts",
    "fit_conditional_flow",
    "fit_unconditional_flow",
]
