"""CECL (US GAAP ASC 326) & IFRS 9 macroeconomic stress testing engine."""

from cecl_macro_stress_engine.acl_engine import (
    ACLEngine,
    ACLEngineResult,
    ScenarioECLOutput,
    compute_scenario_ecl,
)
from cecl_macro_stress_engine.credit_models import (
    RATING_MACRO_BETA,
    CreditModelConfig,
    PDTermStructure,
    compute_stage_transition_matrices,
    evaluate_sicr_staging,
    project_ead_term_structure,
    project_lgd_term_structure,
    project_pd_term_structure,
    project_stage_distribution,
    seasoning_multiplier,
)
from cecl_macro_stress_engine.data_generator import (
    LOAN_TAPE_COLUMNS,
    RATING_GRADES,
    VALID_SEGMENTS,
    PortfolioConfig,
    PortfolioStore,
    generate_loan_portfolio,
    load_portfolio_parquet,
    save_portfolio_parquet,
)
from cecl_macro_stress_engine.macro_scenarios import (
    VALID_SCENARIOS,
    MacroSatelliteSuite,
    MacroShockSpec,
    MacroStartingPoint,
    SatelliteModelResult,
    ScenarioWeights,
    generate_all_scenarios,
    generate_historical_macro_panel,
    generate_macro_scenario,
)
from cecl_macro_stress_engine.pnl_rollforward import (
    PnLConfig,
    PnLRollForwardEngine,
    PnLRollForwardResult,
)

__version__ = "0.1.0"

__all__ = [
    "LOAN_TAPE_COLUMNS",
    "RATING_GRADES",
    "RATING_MACRO_BETA",
    "VALID_SCENARIOS",
    "VALID_SEGMENTS",
    "ACLEngine",
    "ACLEngineResult",
    "CreditModelConfig",
    "MacroSatelliteSuite",
    "MacroShockSpec",
    "MacroStartingPoint",
    "PDTermStructure",
    "PnLConfig",
    "PnLRollForwardEngine",
    "PnLRollForwardResult",
    "PortfolioConfig",
    "PortfolioStore",
    "SatelliteModelResult",
    "ScenarioECLOutput",
    "ScenarioWeights",
    "__version__",
    "compute_scenario_ecl",
    "compute_stage_transition_matrices",
    "evaluate_sicr_staging",
    "generate_all_scenarios",
    "generate_historical_macro_panel",
    "generate_loan_portfolio",
    "generate_macro_scenario",
    "load_portfolio_parquet",
    "project_ead_term_structure",
    "project_lgd_term_structure",
    "project_pd_term_structure",
    "project_stage_distribution",
    "save_portfolio_parquet",
    "seasoning_multiplier",
]
