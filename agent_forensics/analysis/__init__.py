from .config import AnomalyConfig
from .config_diff import diff_config_fingerprints
from .config_diff_config import ConfigDiffConfig
from .findings import Evidence, Finding, FindingBundle, FindingStatus
from .llm_response import detect_llm_response_anomalies
from .tool_drift import detect_tool_output_drift
from .tool_drift_config import ToolDriftConfig
from .tool_profiles import ToolProfile, learn_tool_profiles
from .context_checks import detect_context_issues
from .context_config import ContextChecksConfig, PromptDiffConfig
from .prompt_diff import diff_assembled_prompts
from .tool_selection import detect_wrong_tool_selection
from .tool_selection_config import ToolSelectionConfig
from .behavioral import detect_final_answer_issues
from .behavioral_config import BehavioralConfig
from .claims import detect_unsupported_claims
from .claims_config import ClaimsConfig
from .missing_steps import detect_missing_steps
from .missing_steps_config import MissingStepsConfig
from .protocol import Detector, run_detector

DETECTORS = {
    "llm_response": detect_llm_response_anomalies,
    "config_diff": diff_config_fingerprints,
    "tool_drift": detect_tool_output_drift,
    "prompt_diff": diff_assembled_prompts,
    "context_checks": detect_context_issues,
    "tool_selection": detect_wrong_tool_selection,
    "behavioral": detect_final_answer_issues,
    "claims": detect_unsupported_claims,
    "missing_steps": detect_missing_steps,
}

__all__ = [
    "AnomalyConfig",
    "ConfigDiffConfig",
    "ToolDriftConfig",
    "ToolProfile",
    "ToolSelectionConfig",
    "BehavioralConfig",
    "ClaimsConfig",
    "MissingStepsConfig",
    "Evidence",
    "Finding",
    "FindingBundle",
    "FindingStatus",
    "DETECTORS",
    "Detector",
    "run_detector",
    "detect_llm_response_anomalies",
    "diff_config_fingerprints",
    "detect_tool_output_drift",
    "learn_tool_profiles",
    "detect_context_issues",
    "diff_assembled_prompts",
    "detect_wrong_tool_selection",
    "detect_final_answer_issues",
    "detect_unsupported_claims",
    "detect_missing_steps",
]
