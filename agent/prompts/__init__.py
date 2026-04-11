"""
Prompt templates for the AI Data Synthesis Agent.
"""

from .system_prompts import SYSTEM_PROMPTS
from .discovery_prompts import DISCOVERY_PROMPTS
from .configuration_prompts import CONFIGURATION_PROMPTS
from .monitoring_prompts import MONITORING_PROMPTS
from .results_prompts import RESULTS_PROMPTS

__all__ = [
    'SYSTEM_PROMPTS',
    'DISCOVERY_PROMPTS',
    'CONFIGURATION_PROMPTS', 
    'MONITORING_PROMPTS',
    'RESULTS_PROMPTS'
]