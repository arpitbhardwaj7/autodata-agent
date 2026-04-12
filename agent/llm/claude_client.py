"""
Claude AI client for the Data Synthesis Agent.
"""

import os
import logging
from typing import List, Dict, Any, Optional, Union, Callable

from anthropic import AsyncAnthropic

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

        # Optional per-request stream callback set by ConversationManager
        self._stream_callback: Optional[Callable[[str], None]] = None
    
    async def generate_response(
        self,
        messages: Union[str, List[Dict[str, str]]],
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
    ) -> str:
        """
        Generate a response from Claude, optionally streaming chunks via callback.

        When a stream_callback is provided (or self._stream_callback is set), each
        text chunk is passed to the callback as it arrives and the assembled full
        text is returned at the end.  The caller is responsible for emitting any
        'done' signal after this coroutine returns.
        """
        try:
            if isinstance(messages, str):
                messages = [{"role": "user", "content": messages}]

            callback = stream_callback or self._stream_callback

            request_params = {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
                "temperature": temperature if temperature is not None else self.temperature,
            }
            if system_prompt:
                request_params["system"] = system_prompt

            if callback:
                # Streaming path
                chunks: List[str] = []
                async with self.client.messages.stream(**request_params) as stream:
                    async for text in stream.text_stream:
                        callback(text)
                        chunks.append(text)
                return "".join(chunks)

            # Non-streaming path
            response = await self.client.messages.create(**request_params)
            if response.content:
                return response.content[0].text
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
        """Chat interface for multi-turn conversations."""
        return await self.generate_response(
            messages=messages,
            system_prompt=system_prompt,
            **kwargs
        )

    async def call_with_tool(
        self,
        messages: Union[str, List[Dict[str, str]]],
        tool_name: str,
        tool_description: str,
        tool_schema: Dict[str, Any],
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Call Claude and force use of a named tool, returning the tool's input dict.

        Uses tool_choice={"type": "any"} so Claude MUST invoke the tool, eliminating
        the need for any regex / JSON parsing of free-text responses.
        """
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]

        tools = [{
            "name": tool_name,
            "description": tool_description,
            "input_schema": tool_schema,
        }]

        request_params: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens if max_tokens is not None else 1024,
            "tools": tools,
            "tool_choice": {"type": "any"},
        }
        if system_prompt:
            request_params["system"] = system_prompt

        response = await self.client.messages.create(**request_params)

        for block in response.content:
            if block.type == "tool_use" and block.name == tool_name:
                return block.input  # type: ignore[return-value]

        raise ValueError(f"Tool '{tool_name}' was not called in Claude's response")

    async def count_tokens(self, text: str) -> int:
        """
        Count tokens using Claude's native token counter (exact for this model).
        """
        try:
            result = await self.client.messages.count_tokens(
                model=self.model,
                messages=[{"role": "user", "content": text}],
            )
            return result.input_tokens
        except Exception as e:
            logger.warning(f"Native token counting failed ({e}), using char approximation")
            return len(text) // 4

    def truncate_to_token_limit(self, text: str, max_tokens: int) -> str:
        """
        Truncate text to approximately fit within a token limit.
        Uses a 4-chars-per-token approximation (sufficient for truncation purposes).
        """
        max_chars = max_tokens * 4
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + "..."
    
    async def analyze_data_structure(self, data_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze dataset structure using tool use for guaranteed structured output.
        """
        prompt = (
            f"Analyze this dataset:\n"
            f"- Filename: {data_info.get('filename', 'Unknown')}\n"
            f"- Rows: {data_info.get('total_rows', 'Unknown'):,}\n"
            f"- Columns: {data_info.get('total_columns', 'Unknown')}\n"
            f"- File size: {data_info.get('file_size_mb', 'Unknown')} MB\n\n"
            f"Columns:\n{self._format_columns_for_analysis(data_info.get('columns', []))}"
        )

        try:
            return await self.call_with_tool(
                prompt,
                tool_name="analyze_dataset",
                tool_description="Analyze a dataset and return structured insights",
                tool_schema={
                    "type": "object",
                    "properties": {
                        "summary": {
                            "type": "string",
                            "description": "User-friendly summary of the dataset",
                        },
                        "target_candidates": {
                            "type": "array",
                            "description": "Columns that would make good prediction targets",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "column": {"type": "string"},
                                    "task_type": {"type": "string", "enum": ["classification", "regression"]},
                                    "reason": {"type": "string"},
                                },
                                "required": ["column", "task_type", "reason"],
                            },
                        },
                        "quality_notes": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Data quality observations",
                        },
                        "recommendations": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Recommended processing steps",
                        },
                        "warnings": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Potential issues or concerns",
                        },
                    },
                    "required": ["summary", "target_candidates", "quality_notes", "recommendations", "warnings"],
                },
                max_tokens=1024,
            )
        except Exception as e:
            logger.warning(f"Tool-based dataset analysis failed ({e}), returning minimal result")
            return {
                "summary": "Dataset loaded successfully.",
                "target_candidates": [],
                "quality_notes": [],
                "recommendations": [],
                "warnings": [],
            }
    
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