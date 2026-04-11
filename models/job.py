"""
Job models for the AI Data Synthesis Agent.
"""

from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field
from enum import Enum
from datetime import datetime


class JobStatus(str, Enum):
    """Job status enumeration."""
    PENDING = "pending"
    PROCESSING = "processing"
    QUEUED = "queued"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobProgress(BaseModel):
    """Job progress information."""
    step: int
    message: str
    current_step: Optional[int] = None
    total_steps: Optional[int] = None
    status: JobStatus
    duration_seconds: Optional[float] = None
    timestamp: Optional[str] = None
    queue_position: Optional[int] = None
    queue_info: Dict[str, Any] = Field(default_factory=dict)


class JobResult(BaseModel):
    """Job result information."""
    status: JobStatus
    message: Optional[str] = None
    session_id: str
    output_files: List[str] = Field(default_factory=list)
    download_urls: Dict[str, str] = Field(default_factory=dict)
    processing_time: Optional[float] = None
    error_details: Optional[str] = None


class Job(BaseModel):
    """Job model for tracking processing jobs."""
    session_id: str
    status: JobStatus = JobStatus.PENDING
    created_at: datetime = Field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    
    # Configuration
    configuration: Optional[Dict[str, Any]] = None
    dataset_info: Optional[Dict[str, Any]] = None
    
    # Progress tracking
    current_progress: Optional[JobProgress] = None
    progress_history: List[JobProgress] = Field(default_factory=list)
    
    # Results
    result: Optional[JobResult] = None
    
    # Metadata
    user_id: Optional[str] = None
    idempotency_key: Optional[str] = None
    heartbeat_interval: int = 20
    
    def update_progress(self, progress: JobProgress):
        """Update job progress."""
        self.current_progress = progress
        self.progress_history.append(progress)
        self.status = progress.status
        
        if progress.status == JobStatus.PROCESSING and not self.started_at:
            self.started_at = datetime.now()
        elif progress.status in [JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED]:
            self.completed_at = datetime.now()
    
    def get_duration(self) -> Optional[float]:
        """Get job duration in seconds."""
        if self.started_at:
            end_time = self.completed_at or datetime.now()
            return (end_time - self.started_at).total_seconds()
        return None
    
    def is_active(self) -> bool:
        """Check if job is still active."""
        return self.status in [JobStatus.PENDING, JobStatus.PROCESSING, JobStatus.QUEUED]
    
    def is_complete(self) -> bool:
        """Check if job is complete."""
        return self.status in [JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED]