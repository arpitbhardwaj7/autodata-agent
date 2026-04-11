"""
Configuration models for the AI Data Synthesis Agent.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from enum import Enum


class TaskType(str, Enum):
    """Task type enumeration."""
    CLASSIFICATION = "classification"
    REGRESSION = "regression"


class TextMode(int, Enum):
    """Text processing mode."""
    DROP = 0
    TFIDF = 1
    SEQUENCE = 2


class ValidationStatus(str, Enum):
    """Validation status enumeration."""
    VALID = "valid"
    INVALID = "invalid"
    MISSING = "missing"
    WARNING = "warning"


class ValidationCheck(BaseModel):
    """Individual validation check result."""
    category: str  # 'required', 'recommended', 'optional'
    parameter: str
    status: ValidationStatus
    message: str
    block_submission: bool = False
    suggestion: Optional[str] = None


class ValidationResult(BaseModel):
    """Complete validation result."""
    is_ready: bool
    checks: List[ValidationCheck] = Field(default_factory=list)
    blocking_issues: List[ValidationCheck] = Field(default_factory=list)
    warnings: List[ValidationCheck] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)
    
    def add_check(self, check: ValidationCheck):
        """Add a validation check."""
        self.checks.append(check)
        if check.block_submission:
            self.blocking_issues.append(check)
        elif check.status == ValidationStatus.WARNING:
            self.warnings.append(check)
    
    def update_readiness(self):
        """Update the overall readiness status."""
        self.is_ready = len(self.blocking_issues) == 0


class ProcessingConfiguration(BaseModel):
    """Complete processing configuration."""
    # Required parameters
    target_columns: List[str]
    task_types: List[TaskType]
    
    # File information
    dataset_path: str
    media_files: Dict[str, List[str]] = Field(default_factory=dict)
    
    # Processing parameters
    excluded_columns: List[str] = Field(default_factory=list)
    output_size: Optional[int] = 10000
    text_mode: TextMode = TextMode.DROP
    text_cleaning: bool = True
    
    # Tool selection
    enable_anomaly_detection: bool = False
    enable_dtc: bool = True
    enable_mdh: bool = True
    enable_dor: bool = False
    enable_cds: bool = True
    enable_dsm: bool = True
    enable_dsg: bool = True
    
    # Advanced parameters
    audio_processing_mode: int = 3
    image_processing_mode: int = 2
    audio_columns: List[str] = Field(default_factory=list)
    image_columns: List[str] = Field(default_factory=list)
    mdh_mode: int = 1
    data_similarity_threshold: float = 0.0
    zscore_limit: str = "3"
    dsg_mode: str = "copula"
    
    # Session metadata
    session_name: Optional[str] = None
    project_description: Optional[str] = None
    retraining: bool = False
    
    # Output preferences
    output_preferences: Dict[str, bool] = Field(default_factory=dict)
    
    def to_backend_payload(self) -> Dict[str, Any]:
        """Convert to backend API payload format."""
        return {
            'yColumns': self.target_columns,
            'taskTypes': [t.value[0] for t in self.task_types],  # 'c' or 'r'
            'excludedColumns': self.excluded_columns,
            'outputNumber': str(self.output_size) if self.output_size else '',
            'textMode': str(self.text_mode.value),
            'textCleaning': str(self.text_cleaning).lower(),
            'sessionName': self.session_name or '',
            'projectDescription': self.project_description or '',
            'retraining': str(self.retraining).lower(),
            'enableAnomalyDetection': str(self.enable_anomaly_detection).lower(),
            'enableDTC': str(self.enable_dtc).lower(),
            'enableMDH': str(self.enable_mdh).lower(),
            'enableDOR': str(self.enable_dor).lower(),
            'enableCDS': str(self.enable_cds).lower(),
            'enableDSM': str(self.enable_dsm).lower(),
            'enableDSG': str(self.enable_dsg).lower(),
            'audioMode': str(self.audio_processing_mode),
            'imageMode': str(self.image_processing_mode),
            'audioColumns': str(self.audio_columns),
            'imageColumns': str(self.image_columns),
            'mdhMode': str(self.mdh_mode),
            'dataSimilarityThreshold': str(self.data_similarity_threshold),
            'zscoreLimit': self.zscore_limit,
            'dsgMode': self.dsg_mode,
            'outputPreferences': str(self.output_preferences) if self.output_preferences else '{}'
        }