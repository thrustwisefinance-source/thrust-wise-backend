"""
Router-level schemas for the additive Set 3 quantitative endpoint
(GET /api/etfs/{symbol}/strategies/quantitative_set3, app/routers/strategies_set3.py).

The AVP / Fed Model result models live next to their implementations
(app/strategies/set_3_strategies/schemas/quantitative.py); the registry-based
strategies (randomized simulation, Bayesian return & risk model, statistical
control chart) have theirs in app/schemas/strategy_set3.py. This module only
composes them into the category response, which is a SUPERSET of the registry
router's QuantitativeSet3Response (same top-level fields, same
``randomizedInvestmentSimulation`` entry, plus the additional strategies).
"""

from __future__ import annotations

from app.schemas.common import CamelModel
from app.schemas.strategy_set3 import (
    BayesianReturnRiskResult,
    ControlChartResult,
    RandomizedInvestmentSimulation,
    Set3CategoryBase,
)
from app.strategies.set_3_strategies.schemas.quantitative import (
    AVP_STRATEGY_ID,
    COMPOUND_GROWTH_ID,
    FED_STRATEGY_ID,
    MONEY_FLOW_DIVERGENCE_ID,
    SHORT_IRON_CONDOR_ID,
    AsymmetricVolatilityParams,
    AsymmetricVolatilityResult,
    CompoundGrowthParams,
    CompoundGrowthResult,
    FedModelParams,
    FedModelResult,
    MoneyFlowDivergenceParams,
    MoneyFlowDivergenceResult,
    ShortIronCondorParams,
    ShortIronCondorResult,
)

RANDOMIZED_STRATEGY_ID = "randomized_investment_simulation"
BAYESIAN_STRATEGY_ID = "bayesian_return_risk_model"
CONTROL_CHART_STRATEGY_ID = "statistical_control_chart_strategy"
QUANTITATIVE_SET3_STRATEGY_KEYS: tuple[str, ...] = (
    RANDOMIZED_STRATEGY_ID,
    AVP_STRATEGY_ID,
    FED_STRATEGY_ID,
    BAYESIAN_STRATEGY_ID,
    CONTROL_CHART_STRATEGY_ID,
    SHORT_IRON_CONDOR_ID,
    COMPOUND_GROWTH_ID,
    MONEY_FLOW_DIVERGENCE_ID,
)
# Network-bound / parameter-heavy strategies that run only when selected explicitly with
# ?strategies=... so the default call stays fast and unchanged for existing clients.
OPT_IN_STRATEGY_KEYS: tuple[str, ...] = (SHORT_IRON_CONDOR_ID, COMPOUND_GROWTH_ID, MONEY_FLOW_DIVERGENCE_ID)

__all__ = [
    "COMPOUND_GROWTH_ID",
    "MONEY_FLOW_DIVERGENCE_ID",
    "MoneyFlowDivergenceParams",
    "MoneyFlowDivergenceResult",
    "OPT_IN_STRATEGY_KEYS",
    "SHORT_IRON_CONDOR_ID",
    "ShortIronCondorParams",
    "ShortIronCondorResult",
    "AsymmetricVolatilityParams",
    "CompoundGrowthParams",
    "CompoundGrowthResult",
    "FedModelParams",
    "QuantitativeSet3ExtendedResponse",
    "QuantitativeSet3ExtendedStrategies",
    "QUANTITATIVE_SET3_STRATEGY_KEYS",
]


class QuantitativeSet3ExtendedStrategies(CamelModel):
    randomized_investment_simulation: RandomizedInvestmentSimulation | None = None
    asymmetric_volatility_persistence: AsymmetricVolatilityResult | None = None
    fed_model_relative_valuation: FedModelResult | None = None
    bayesian_return_risk_model: BayesianReturnRiskResult | None = None
    statistical_control_chart_strategy: ControlChartResult | None = None
    short_iron_condor: ShortIronCondorResult | None = None
    compound_growth_calculator: CompoundGrowthResult | None = None
    money_flow_divergence: MoneyFlowDivergenceResult | None = None


class QuantitativeSet3ExtendedResponse(Set3CategoryBase):
    category: str = "quantitative"
    strategies: QuantitativeSet3ExtendedStrategies = QuantitativeSet3ExtendedStrategies()
