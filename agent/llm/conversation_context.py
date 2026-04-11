"""
Conversation context management for the AI Data Synthesis Agent.
"""

from typing import List, Dict, Any, Optional
from datetime import datetime
import json
import logging

logger = logging.getLogger(__name__)


class ConversationContext:
    """Manages conversation context and history."""
    
    def __init__(self, max_history: int = 10):
        """
        Initialize conversation context.
        
        Args:
            max_history: Maximum number of conversation turns to keep
        """
        self.max_history = max_history
        self.messages: List[Dict[str, str]] = []
        self.metadata: Dict[str, Any] = {}
        self.current_phase: Optional[str] = None
        self.dataset_context: Optional[Dict[str, Any]] = None
        self.user_context: Optional[Dict[str, Any]] = None
        self.session_id: Optional[str] = None
        self.created_at = datetime.now()
    
    def add_message(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None):
        """
        Add a message to the conversation history.
        
        Args:
            role: Message role ('user', 'assistant', 'system')
            content: Message content
            metadata: Optional metadata for the message
        """
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        }
        
        if metadata:
            message["metadata"] = metadata
        
        self.messages.append(message)
        
        # Trim history if needed (keep system messages)
        if len(self.messages) > self.max_history:
            # Keep system messages and trim user/assistant messages
            system_messages = [msg for msg in self.messages if msg["role"] == "system"]
            other_messages = [msg for msg in self.messages if msg["role"] != "system"]
            
            # Keep most recent messages
            keep_count = self.max_history - len(system_messages)
            if keep_count > 0:
                other_messages = other_messages[-keep_count:]
            
            self.messages = system_messages + other_messages
    
    def add_user_message(self, content: str, metadata: Optional[Dict[str, Any]] = None):
        """Add a user message."""
        self.add_message("user", content, metadata)
    
    def add_assistant_message(self, content: str, metadata: Optional[Dict[str, Any]] = None):
        """Add an assistant message."""
        self.add_message("assistant", content, metadata)
    
    def add_system_message(self, content: str, metadata: Optional[Dict[str, Any]] = None):
        """Add a system message."""
        self.add_message("system", content, metadata)
    
    def get_messages_for_api(self) -> List[Dict[str, str]]:
        """
        Get messages formatted for Claude API.
        
        Returns:
            List of messages with role and content only
        """
        return [
            {"role": msg["role"], "content": msg["content"]}
            for msg in self.messages
            if msg["role"] in ["user", "assistant"]  # Exclude system messages
        ]
    
    def get_system_prompt(self) -> Optional[str]:
        """
        Get the current system prompt.
        
        Returns:
            System prompt content or None
        """
        system_messages = [msg for msg in self.messages if msg["role"] == "system"]
        if system_messages:
            return system_messages[-1]["content"]  # Return most recent system message
        return None
    
    def set_phase(self, phase: str):
        """Set the current processing phase."""
        self.current_phase = phase
        self.metadata["current_phase"] = phase
        self.metadata["phase_changed_at"] = datetime.now().isoformat()
    
    def set_dataset_context(self, dataset_info: Dict[str, Any]):
        """Set dataset context information."""
        self.dataset_context = dataset_info
        self.metadata["dataset_updated_at"] = datetime.now().isoformat()
    
    def set_user_context(self, user_info: Dict[str, Any]):
        """Set user context information."""
        self.user_context = user_info
        self.metadata["user_updated_at"] = datetime.now().isoformat()
    
    def get_context_summary(self) -> str:
        """
        Get a summary of the current context for prompts.
        
        Returns:
            Context summary string
        """
        summary_parts = []
        
        # Phase information
        if self.current_phase:
            summary_parts.append(f"Current Phase: {self.current_phase}")
        
        # Dataset information
        if self.dataset_context:
            dataset = self.dataset_context
            summary_parts.append(
                f"Dataset: {dataset.get('filename', 'Unknown')} "
                f"({dataset.get('total_rows', '?')} rows, "
                f"{dataset.get('total_columns', '?')} columns)"
            )
        
        # User information
        if self.user_context:
            user = self.user_context
            if user.get('experience_level'):
                summary_parts.append(f"User Level: {user['experience_level']}")
        
        # Conversation length
        user_messages = len([msg for msg in self.messages if msg["role"] == "user"])
        if user_messages > 0:
            summary_parts.append(f"Conversation turns: {user_messages}")
        
        return " | ".join(summary_parts) if summary_parts else "No context available"
    
    def clear_history(self):
        """Clear conversation history but keep context."""
        self.messages = []
    
    def export_conversation(self) -> Dict[str, Any]:
        """Export conversation for persistence."""
        return {
            "messages": self.messages,
            "metadata": self.metadata,
            "current_phase": self.current_phase,
            "dataset_context": self.dataset_context,
            "user_context": self.user_context,
            "session_id": self.session_id,
            "created_at": self.created_at.isoformat()
        }
    
    def import_conversation(self, data: Dict[str, Any]):
        """Import conversation from persistence."""
        self.messages = data.get("messages", [])
        self.metadata = data.get("metadata", {})
        self.current_phase = data.get("current_phase")
        self.dataset_context = data.get("dataset_context")
        self.user_context = data.get("user_context")
        self.session_id = data.get("session_id")
        if data.get("created_at"):
            self.created_at = datetime.fromisoformat(data["created_at"])