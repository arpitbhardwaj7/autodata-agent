"""
Dataset models for the AI Data Synthesis Agent.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from enum import Enum


class DataType(str, Enum):
    """Data type enumeration."""
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    TEXT = "text"
    DATETIME = "datetime"
    BOOLEAN = "boolean"
    MEDIA = "media"


class ColumnInfo(BaseModel):
    """Information about a dataset column."""
    name: str
    data_type: DataType
    null_count: int = 0
    unique_count: Optional[int] = None
    sample_values: List[Any] = Field(default_factory=list)
    is_target_candidate: bool = False
    recommended_task_type: Optional[str] = None  # 'classification' or 'regression'


class DatasetInfo(BaseModel):
    """Comprehensive dataset information."""
    filename: str
    file_size_bytes: int
    file_size_mb: float
    total_rows: int
    total_columns: int
    columns: List[ColumnInfo]
    has_media_columns: bool = False
    media_columns: List[str] = Field(default_factory=list)
    validation_level: str = "full"  # full, sampled, header_only
    null_ratio: float = 0.0
    warnings: List[str] = Field(default_factory=list)


class Dataset(BaseModel):
    """Dataset model with processing context."""
    info: DatasetInfo
    file_path: Optional[str] = None
    media_files: Dict[str, List[str]] = Field(default_factory=dict)  # media_type -> file_paths
    upload_session_id: Optional[str] = None
    created_at: Optional[str] = None
    
    def get_column_names(self) -> List[str]:
        """Get list of column names."""
        return [col.name for col in self.info.columns]
    
    def get_numeric_columns(self) -> List[str]:
        """Get list of numeric column names."""
        return [col.name for col in self.info.columns if col.data_type == DataType.NUMERIC]
    
    def get_categorical_columns(self) -> List[str]:
        """Get list of categorical column names."""
        return [col.name for col in self.info.columns if col.data_type == DataType.CATEGORICAL]
    
    def get_text_columns(self) -> List[str]:
        """Get list of text column names."""
        return [col.name for col in self.info.columns if col.data_type == DataType.TEXT]
    
    def get_target_candidates(self) -> List[ColumnInfo]:
        """Get columns that are good candidates for target variables."""
        return [col for col in self.info.columns if col.is_target_candidate]