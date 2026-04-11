"""
User models for the AI Data Synthesis Agent.
"""

from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field
from enum import Enum


class ExperienceLevel(str, Enum):
    """User experience level."""
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"


class UserPreferences(BaseModel):
    """User preferences for the agent."""
    experience_level: ExperienceLevel = ExperienceLevel.BEGINNER
    preferred_explanations: bool = True
    auto_apply_recommendations: bool = False
    verbose_progress: bool = True
    default_output_size: int = 10000
    preferred_text_mode: int = 0
    enable_advanced_features: bool = False


class UserContext(BaseModel):
    """User context for personalized interactions."""
    user_id: Optional[str] = None
    session_history: List[str] = Field(default_factory=list)
    preferences: UserPreferences = Field(default_factory=UserPreferences)
    current_dataset: Optional[str] = None
    conversation_state: Dict[str, Any] = Field(default_factory=dict)
    
    def add_to_history(self, session_id: str):
        """Add session to user history."""
        if session_id not in self.session_history:
            self.session_history.append(session_id)
            # Keep only last 10 sessions
            if len(self.session_history) > 10:
                self.session_history = self.session_history[-10:]
    
    def get_experience_context(self) -> str:
        """Get experience level context for prompts."""
        if self.preferences.experience_level == ExperienceLevel.BEGINNER:
            return "The user is new to data science. Provide detailed explanations and avoid technical jargon."
        elif self.preferences.experience_level == ExperienceLevel.INTERMEDIATE:
            return "The user has some data science experience. Provide moderate detail and some technical terms."
        else:
            return "The user is experienced in data science. Use technical language and focus on efficiency."


class User(BaseModel):
    """User model."""
    user_id: str
    name: Optional[str] = None
    email: Optional[str] = None
    context: UserContext = Field(default_factory=UserContext)
    
    # Authentication info (if needed)
    is_authenticated: bool = False
    role: Optional[str] = None
    trial_uploads_remaining: Optional[int] = None
    
    def __post_init__(self):
        """Set user_id in context after initialization."""
        self.context.user_id = self.user_id