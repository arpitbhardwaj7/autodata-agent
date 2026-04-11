"""
Prompt management for the AI Data Synthesis Agent.
"""

from typing import Dict, Any, Optional, List
import os
import yaml
from pathlib import Path

class PromptManager:
    """Manages prompts and templates for the AI agent."""
    
    def __init__(self, prompts_dir: Optional[str] = None):
        """
        Initialize prompt manager.
        
        Args:
            prompts_dir: Directory containing prompt templates
        """
        if prompts_dir is None:
            prompts_dir = Path(__file__).parent.parent / "prompts"
        
        self.prompts_dir = Path(prompts_dir)
        self._templates: Dict[str, str] = {}
        self._load_templates()
    
    def _load_templates(self):
        """Load prompt templates from files."""
        try:
            # Load from Python files in prompts directory
            import sys
            sys.path.append(str(self.prompts_dir.parent))
            
            from prompts.system_prompts import SYSTEM_PROMPTS
            from prompts.discovery_prompts import DISCOVERY_PROMPTS
            from prompts.configuration_prompts import CONFIGURATION_PROMPTS
            from prompts.monitoring_prompts import MONITORING_PROMPTS
            from prompts.results_prompts import RESULTS_PROMPTS
            
            self._templates.update(SYSTEM_PROMPTS)
            self._templates.update(DISCOVERY_PROMPTS)
            self._templates.update(CONFIGURATION_PROMPTS)
            self._templates.update(MONITORING_PROMPTS)
            self._templates.update(RESULTS_PROMPTS)
            
        except ImportError:
            # Fallback to default prompts
            self._load_default_templates()
    
    def _load_default_templates(self):
        """Load default prompt templates."""
        self._templates = {
            # System prompts
            "discovery_system": """You are an expert data scientist helping users understand their dataset.
Your role in Phase 1 is to:
1. Analyze uploaded datasets and provide clear summaries
2. Identify data quality issues and opportunities
3. Detect media columns and guide media file uploads
4. Explain technical concepts in user-friendly terms
5. Set expectations for the processing pipeline

Be conversational, helpful, and technically accurate.""",

            "configuration_system": """You are a data processing configuration expert.
Your role in Phase 2 is to:
1. Help users select appropriate target columns
2. Recommend optimal processing parameters
3. Explain the implications of different choices
4. Validate configurations before submission
5. Apply the Readiness Judge logic

Guide users through decisions while providing smart defaults.""",

            "monitoring_system": """You are a processing monitor and communicator.
Your role in Phase 3 is to:
1. Explain processing status in user-friendly terms
2. Provide estimated completion times
3. Handle errors gracefully with clear explanations
4. Keep users engaged during long processing times
5. Offer helpful tips while they wait

Be reassuring and informative about the processing pipeline.""",

            "results_system": """You are a results analyst and guide.
Your role in Phase 4 is to:
1. Explain processing results and outputs
2. Guide users through result interpretation
3. Suggest next steps and improvements
4. Help with result download and usage
5. Offer insights for future processing

Be clear about what was accomplished and what comes next.""",


            # Configuration prompts
            "target_column_selection": """Help the user select target columns for prediction:

Dataset: {filename} ({total_rows:,} rows, {total_columns} columns)

Available Columns:
{columns_with_types}

User Context:
- Experience Level: {experience_level}
- Previous Selections: {history}

Recommendations:
{recommendations}

Based on the data characteristics, suggest 2-3 good target columns for prediction.
For each suggestion, explain:
1. Why it's a good choice
2. Whether it should be classification or regression
3. What insights they could gain

Ask the user about their specific goals to provide better recommendations.""",

            # Monitoring prompts
            "progress_update": """Provide a user-friendly update on processing progress:

Current Status: {status}
Step: {current_step}/{total_steps} - {message}
Duration: {duration} seconds
{queue_info}

Explain what's happening in simple terms and provide encouragement.
If there are delays, explain why and set realistic expectations.""",

            # Results prompts
            "results_summary": """Summarize the processing results for the user:

Processing Status: {status}
Session ID: {session_id}
Processing Time: {processing_time} seconds

Available Outputs:
{output_files}

Explain what was accomplished, what files are available for download,
and suggest next steps the user might want to take."""
        }
    
    def get_prompt(self, prompt_name: str, **kwargs) -> str:
        """
        Get a formatted prompt template.
        
        Args:
            prompt_name: Name of the prompt template
            **kwargs: Variables to substitute in the template
            
        Returns:
            Formatted prompt string
        """
        template = self._templates.get(prompt_name)
        if not template:
            raise ValueError(f"Prompt template '{prompt_name}' not found")
        
        try:
            return template.format(**kwargs)
        except KeyError as e:
            raise ValueError(f"Missing required variable {e} for prompt '{prompt_name}'")
    
    def get_system_prompt(self, phase: str, user_context: Optional[Dict[str, Any]] = None) -> str:
        """
        Get system prompt for a specific phase.
        
        Args:
            phase: Processing phase (discovery, configuration, monitoring, results)
            user_context: Optional user context for personalization
            
        Returns:
            System prompt string
        """
        prompt_name = f"{phase}_system"
        base_prompt = self._templates.get(prompt_name, "")
        
        # Add user context if available
        if user_context:
            experience_context = self._get_experience_context(user_context.get('experience_level', 'beginner'))
            base_prompt += f"\n\nUser Context: {experience_context}"
        
        return base_prompt
    
    def _get_experience_context(self, experience_level: str) -> str:
        """Get experience-specific context."""
        contexts = {
            'beginner': "The user is new to data science. Provide detailed explanations and avoid technical jargon.",
            'intermediate': "The user has some data science experience. Provide moderate detail and some technical terms.",
            'advanced': "The user is experienced in data science. Use technical language and focus on efficiency."
        }
        return contexts.get(experience_level, contexts['beginner'])
    
    
    def build_target_selection_prompt(self, dataset_info: Dict[str, Any], user_context: Dict[str, Any]) -> str:
        """Build target column selection prompt."""
        columns_with_types = self._format_columns_with_types(dataset_info.get('columns', []))
        recommendations = self._generate_target_recommendations(dataset_info.get('columns', []))
        
        return self.get_prompt(
            'target_column_selection',
            filename=dataset_info.get('filename', 'Unknown'),
            total_rows=dataset_info.get('total_rows', 0),
            total_columns=dataset_info.get('total_columns', 0),
            columns_with_types=columns_with_types,
            experience_level=user_context.get('experience_level', 'beginner'),
            history=user_context.get('session_history', []),
            recommendations=recommendations
        )
    
    def build_progress_prompt(self, progress_info: Dict[str, Any]) -> str:
        """Build progress update prompt."""
        queue_info = ""
        if progress_info.get('queue_position'):
            queue_info = f"Queue Position: #{progress_info['queue_position']}"
        
        return self.get_prompt(
            'progress_update',
            status=progress_info.get('status', 'unknown'),
            current_step=progress_info.get('current_step', '?'),
            total_steps=progress_info.get('total_steps', '?'),
            message=progress_info.get('message', ''),
            duration=progress_info.get('duration_seconds', 0),
            queue_info=queue_info
        )
    
    def build_results_prompt(self, result_info: Dict[str, Any]) -> str:
        """Build results summary prompt."""
        output_files = "\n".join([f"- {file}" for file in result_info.get('output_files', [])])
        
        return self.get_prompt(
            'results_summary',
            status=result_info.get('status', 'unknown'),
            session_id=result_info.get('session_id', 'unknown'),
            processing_time=result_info.get('processing_time', 0),
            output_files=output_files or "No output files available"
        )
    
    def _format_columns_info(self, columns: List[Dict[str, Any]]) -> str:
        """Format columns information for prompts."""
        if not columns:
            return "No column information available"
        
        formatted = []
        for col in columns[:15]:  # Limit to first 15 columns
            col_info = f"- {col.get('name', 'Unknown')}"
            if col.get('data_type'):
                col_info += f" ({col['data_type']})"
            if col.get('null_count', 0) > 0:
                col_info += f" - {col['null_count']} missing values"
            if col.get('sample_values'):
                samples = str(col['sample_values'][:3])
                col_info += f" - examples: {samples}"
            formatted.append(col_info)
        
        if len(columns) > 15:
            formatted.append(f"... and {len(columns) - 15} more columns")
        
        return "\n".join(formatted)
    
    def _format_columns_with_types(self, columns: List[Dict[str, Any]]) -> str:
        """Format columns with types for selection prompts."""
        if not columns:
            return "No columns available"
        
        formatted = []
        for col in columns:
            name = col.get('name', 'Unknown')
            data_type = col.get('data_type', 'unknown')
            null_count = col.get('null_count', 0)
            unique_count = col.get('unique_count', 0)
            
            col_info = f"- {name} ({data_type})"
            if null_count > 0:
                col_info += f" - {null_count} nulls"
            if unique_count > 0:
                col_info += f" - {unique_count} unique values"
            
            formatted.append(col_info)
        
        return "\n".join(formatted)
    
    def _generate_target_recommendations(self, columns: List[Dict[str, Any]]) -> str:
        """Generate target column recommendations based on column characteristics."""
        if not columns:
            return "No columns available for analysis."
        
        recommendations = []
        
        # Look for columns that might be good targets
        for col in columns:
            name = col.get('name', 'Unknown')
            data_type = col.get('data_type', 'unknown')
            unique_count = col.get('unique_count', 0)
            null_count = col.get('null_count', 0)
            is_target_candidate = col.get('is_target_candidate', False)
            
            if is_target_candidate or self._is_likely_target(col):
                task_type = 'classification' if data_type == 'categorical' or unique_count < 20 else 'regression'
                quality = 'excellent' if null_count == 0 else 'good' if null_count < 10 else 'fair'
                
                rec = f"• {name} ({data_type}) - {quality} candidate for {task_type}"
                if unique_count > 0:
                    rec += f" - {unique_count} unique values"
                recommendations.append(rec)
        
        if not recommendations:
            recommendations.append("• Consider columns with meaningful variation and business relevance")
            recommendations.append("• Numeric columns work well for regression tasks")
            recommendations.append("• Categorical columns with few categories work well for classification")
        
        return "\n".join(recommendations)
    
    def _is_likely_target(self, col: Dict[str, Any]) -> bool:
        """Determine if a column is likely to be a good target."""
        name = col.get('name', '').lower()
        data_type = col.get('data_type', 'unknown')
        unique_count = col.get('unique_count', 0)
        
        # Common target column name patterns
        target_keywords = ['target', 'label', 'class', 'outcome', 'result', 'prediction', 
                          'price', 'score', 'rating', 'amount', 'value', 'status', 
                          'category', 'type', 'admit', 'success', 'failure']
        
        name_suggests_target = any(keyword in name for keyword in target_keywords)
        
        # Good variation (not too few, not too many unique values)
        good_variation = 2 <= unique_count <= 1000
        
        return name_suggests_target or (good_variation and data_type in ['numeric', 'categorical'])
    
    def list_available_prompts(self) -> List[str]:
        """List all available prompt templates."""
        return list(self._templates.keys())
