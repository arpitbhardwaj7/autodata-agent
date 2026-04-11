"""
Claude AI client for the Data Synthesis Agent.
"""

import os
import asyncio
import logging
from typing import List, Dict, Any, Optional, Union
from anthropic import AsyncAnthropic
from anthropic.types import Message
import tiktoken

logger = logging.getLogger(__name__)


class ClaudeClient:
    """Client for interacting with Claude AI."""
    
    def __init__(self):
        """Initialize Claude client."""
        self.api_key = os.getenv('ANTHROPIC_API_KEY')
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable is required")
        
        self.client = AsyncAnthropic(api_key=self.api_key)
        self.model = os.getenv('CLAUDE_MODEL', 'claude-sonnet-4-20250514')
        self.max_tokens = int(os.getenv('CLAUDE_MAX_TOKENS', '4096'))
        self.temperature = float(os.getenv('CLAUDE_TEMPERATURE', '0.7'))
        
        # Initialize tokenizer for token counting
        try:
            self.tokenizer = tiktoken.encoding_for_model("gpt-4")  # Close approximation
        except:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
    
    async def generate_response(
        self,
        messages: Union[str, List[Dict[str, str]]],
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None
    ) -> str:
        """
        Generate a response from Claude.
        
        Args:
            messages: Either a string prompt or list of message dicts
            system_prompt: Optional system prompt
            max_tokens: Override default max tokens
            temperature: Override default temperature
            
        Returns:
            Generated response text
        """
        try:
            # Convert string to messages format
            if isinstance(messages, str):
                messages = [{"role": "user", "content": messages}]
            
            # Prepare request parameters
            request_params = {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens or self.max_tokens,
                "temperature": temperature or self.temperature
            }
            
            # Add system prompt if provided
            if system_prompt:
                request_params["system"] = system_prompt
            
            # Make API call
            response = await self.client.messages.create(**request_params)
            
            # Extract text content
            if response.content and len(response.content) > 0:
                return response.content[0].text
            else:
                logger.warning("Empty response from Claude")
                return ""
                
        except Exception as e:
            logger.error(f"Error generating Claude response: {e}")
            raise
    
    async def chat(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Chat interface for multi-turn conversations.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            system_prompt: Optional system prompt
            **kwargs: Additional parameters
            
        Returns:
            Generated response text
        """
        return await self.generate_response(
            messages=messages,
            system_prompt=system_prompt,
            **kwargs
        )
    
    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text.
        
        Args:
            text: Text to count tokens for
            
        Returns:
            Number of tokens
        """
        try:
            return len(self.tokenizer.encode(text))
        except Exception as e:
            logger.warning(f"Error counting tokens: {e}")
            # Rough approximation: 1 token ≈ 4 characters
            return len(text) // 4
    
    def truncate_to_token_limit(self, text: str, max_tokens: int) -> str:
        """
        Truncate text to fit within token limit.
        
        Args:
            text: Text to truncate
            max_tokens: Maximum number of tokens
            
        Returns:
            Truncated text
        """
        try:
            tokens = self.tokenizer.encode(text)
            if len(tokens) <= max_tokens:
                return text
            
            # Truncate and decode
            truncated_tokens = tokens[:max_tokens]
            return self.tokenizer.decode(truncated_tokens)
        except Exception as e:
            logger.warning(f"Error truncating text: {e}")
            # Rough approximation
            max_chars = max_tokens * 4
            return text[:max_chars] + "..." if len(text) > max_chars else text
    
    async def analyze_data_structure(self, data_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze dataset structure and provide insights.
        
        Args:
            data_info: Dataset information dictionary
            
        Returns:
            Analysis results
        """
        prompt = f"""
        Analyze this dataset structure and provide insights:
        
        Dataset Information:
        - Filename: {data_info.get('filename', 'Unknown')}
        - Rows: {data_info.get('total_rows', 'Unknown'):,}
        - Columns: {data_info.get('total_columns', 'Unknown')}
        - File Size: {data_info.get('file_size_mb', 'Unknown')} MB
        
        Columns:
        {self._format_columns_for_analysis(data_info.get('columns', []))}
        
        Please provide:
        1. Dataset summary in user-friendly language
        2. Potential target columns for prediction
        3. Data quality observations
        4. Recommended processing approach
        5. Any concerns or warnings
        
        Format your response as JSON with keys: summary, target_candidates, quality_notes, recommendations, warnings
        """
        
        response = await self.generate_response(prompt)
        
        try:
            import json
            return json.loads(response)
        except:
            # Fallback to structured text parsing
            return {"analysis": response}
    
    def _format_columns_for_analysis(self, columns: List[Dict[str, Any]]) -> str:
        """Format columns for analysis prompt."""
        if not columns:
            return "No column information available"
        
        formatted = []
        for col in columns[:20]:  # Limit to first 20 columns
            col_info = f"- {col.get('name', 'Unknown')}"
            if 'data_type' in col:
                col_info += f" ({col['data_type']})"
            if 'null_count' in col:
                col_info += f" - {col['null_count']} nulls"
            if 'sample_values' in col and col['sample_values']:
                sample = str(col['sample_values'][:3])
                col_info += f" - samples: {sample}"
            formatted.append(col_info)
        
        if len(columns) > 20:
            formatted.append(f"... and {len(columns) - 20} more columns")
        
        return "\n".join(formatted)