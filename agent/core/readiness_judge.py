"""
Readiness Judge for the AI Data Synthesis Agent.
Validates configurations and ensures all requirements are met before processing.
"""

import logging
from typing import Dict, Any, List, Optional
from models.configuration import ValidationResult, ValidationCheck, ValidationStatus, TaskType
from models.dataset import Dataset
from agent.llm.claude_client import ClaudeClient
from agent.llm.prompt_manager import PromptManager

logger = logging.getLogger(__name__)


class ReadinessJudge:
    """
    Validates processing configurations and determines readiness for submission.
    Combines rule-based validation with LLM-powered semantic analysis.
    """
    
    def __init__(self, claude_client: Optional[ClaudeClient] = None):
        """
        Initialize Readiness Judge.
        
        Args:
            claude_client: Optional Claude client for LLM-powered validation
        """
        self.claude_client = claude_client
        self.prompt_manager = PromptManager()
    
    async def validate_configuration(
        self,
        config: Dict[str, Any],
        dataset: Dataset,
        user_context: Optional[Dict[str, Any]] = None
    ) -> ValidationResult:
        """
        Perform comprehensive configuration validation.
        
        Args:
            config: Processing configuration
            dataset: Dataset information
            user_context: Optional user context
            
        Returns:
            Validation result with all checks
        """
        result = ValidationResult(is_ready=False)
        
        # Phase 1: Required parameter validation
        self._validate_required_parameters(config, dataset, result)
        
        # Phase 2: Data consistency validation
        self._validate_data_consistency(config, dataset, result)
        
        # Phase 3: Recommended parameter validation
        self._validate_recommended_parameters(config, dataset, result)
        
        # Phase 4: LLM-powered semantic validation (if available)
        if self.claude_client:
            await self._validate_with_llm(config, dataset, result, user_context)
        
        # Update overall readiness
        result.update_readiness()
        
        return result
    
    def _validate_required_parameters(
        self,
        config: Dict[str, Any],
        dataset: Dataset,
        result: ValidationResult
    ):
        """Validate required parameters that block submission."""
        
        # Target columns validation - FIX: Use 'y_column' instead of 'target_columns'
        target_columns = config.get('y_column', [])
        if not target_columns:
            result.add_check(ValidationCheck(
                category='required',
                parameter='y_column',
                status=ValidationStatus.MISSING,
                message='Target columns must be specified',
                block_submission=True,
                suggestion='Select at least one column to predict'
            ))
        else:
            # Ensure target_columns is a list
            if not isinstance(target_columns, list):
                target_columns = [target_columns]
            
            # Check if target columns exist in dataset
            available_columns = dataset.get_column_names()
            missing_columns = [col for col in target_columns if col not in available_columns]
            
            if missing_columns:
                result.add_check(ValidationCheck(
                    category='required',
                    parameter='y_column',
                    status=ValidationStatus.INVALID,
                    message=f'Target columns not found in dataset: {", ".join(missing_columns)}',
                    block_submission=True,
                    suggestion='Select columns that exist in your dataset'
                ))
            else:
                result.add_check(ValidationCheck(
                    category='required',
                    parameter='y_column',
                    status=ValidationStatus.VALID,
                    message=f'Target columns validated: {", ".join(target_columns)}',
                    block_submission=False
                ))
        
        # Task types validation
        task_types = config.get('task_types', [])
        if not task_types:
            result.add_check(ValidationCheck(
                category='required',
                parameter='task_types',
                status=ValidationStatus.MISSING,
                message='Task types must be specified for each target column',
                block_submission=True,
                suggestion='Specify whether each target column is for classification or regression'
            ))
        elif len(task_types) != len(target_columns):
            result.add_check(ValidationCheck(
                category='required',
                parameter='task_types',
                status=ValidationStatus.INVALID,
                message=f'Task types count ({len(task_types)}) must match target columns count ({len(target_columns)})',
                block_submission=True,
                suggestion='Provide one task type for each target column'
            ))
        else:
            # Validate task type values
            valid_task_types = ['classification', 'regression', 'c', 'r']
            invalid_types = [t for t in task_types if t not in valid_task_types]
            
            if invalid_types:
                result.add_check(ValidationCheck(
                    category='required',
                    parameter='task_types',
                    status=ValidationStatus.INVALID,
                    message=f'Invalid task types: {", ".join(invalid_types)}',
                    block_submission=True,
                    suggestion='Use "classification"/"c" or "regression"/"r" for each target column'
                ))
            else:
                result.add_check(ValidationCheck(
                    category='required',
                    parameter='task_types',
                    status=ValidationStatus.VALID,
                    message='Task types validated',
                    block_submission=False
                ))
    
    def _validate_data_consistency(
        self,
        config: Dict[str, Any],
        dataset: Dataset,
        result: ValidationResult
    ):
        """Validate data consistency and logical constraints."""
        
        # Check excluded columns don't include target columns
        excluded_columns = config.get('excluded_columns', [])
        target_columns = config.get('y_column', [])
        if not isinstance(target_columns, list):
            target_columns = [target_columns]
        
        overlapping_columns = set(excluded_columns) & set(target_columns)
        if overlapping_columns:
            result.add_check(ValidationCheck(
                category='required',
                parameter='excluded_columns',
                status=ValidationStatus.INVALID,
                message=f'Cannot exclude target columns: {", ".join(overlapping_columns)}',
                block_submission=True,
                suggestion='Remove target columns from the excluded list'
            ))
        
        # Validate excluded columns exist in dataset
        available_columns = dataset.get_column_names()
        missing_excluded = [col for col in excluded_columns if col not in available_columns]
        if missing_excluded:
            result.add_check(ValidationCheck(
                category='recommended',
                parameter='excluded_columns',
                status=ValidationStatus.WARNING,
                message=f'Excluded columns not found in dataset: {", ".join(missing_excluded)}',
                block_submission=False,
                suggestion='Remove non-existent columns from excluded list'
            ))
        
        # Check for sufficient data after exclusions
        remaining_columns = len(available_columns) - len(excluded_columns) - len(target_columns)
        if remaining_columns < 1:
            result.add_check(ValidationCheck(
                category='required',
                parameter='excluded_columns',
                status=ValidationStatus.INVALID,
                message='Too many columns excluded - no features left for training',
                block_submission=True,
                suggestion='Reduce the number of excluded columns'
            ))
        elif remaining_columns < 3:
            result.add_check(ValidationCheck(
                category='recommended',
                parameter='excluded_columns',
                status=ValidationStatus.WARNING,
                message=f'Only {remaining_columns} feature columns remaining after exclusions',
                block_submission=False,
                suggestion='Consider including more features for better results'
            ))
        
        # Media mode validation — warn if columns detected but mode left at 0
        image_cols = config.get('image_columns', [])
        audio_cols = config.get('audio_columns', [])
        if image_cols and config.get('image_mode', 0) == 0:
            result.add_check(ValidationCheck(
                category='recommended',
                parameter='image_mode',
                status=ValidationStatus.WARNING,
                message=f'Image columns detected ({", ".join(image_cols)}) but image processing is disabled',
                block_submission=False,
                suggestion='Enable image processing to include image data in synthesis'
            ))
        if audio_cols and config.get('audio_mode', 0) == 0:
            result.add_check(ValidationCheck(
                category='recommended',
                parameter='audio_mode',
                status=ValidationStatus.WARNING,
                message=f'Audio columns detected ({", ".join(audio_cols)}) but audio processing is disabled',
                block_submission=False,
                suggestion='Enable audio processing to include audio data in synthesis'
            ))
        # Legacy media_files check
        if dataset.info.has_media_columns and not image_cols and not audio_cols:
            result.add_check(ValidationCheck(
                category='recommended',
                parameter='media_files',
                status=ValidationStatus.WARNING,
                message='Media columns detected but no media files configured',
                block_submission=False,
                suggestion='Upload corresponding media files for better results'
            ))
    
    def _validate_recommended_parameters(
        self,
        config: Dict[str, Any],
        dataset: Dataset,
        result: ValidationResult
    ):
        """Validate recommended parameters that improve results."""
        
        # Output size validation — check both 'output_number' (new) and 'output_size' (legacy)
        output_size = config.get('output_number') or config.get('output_size')
        if output_size is not None:
            try:
                output_size = int(output_size)
                if output_size <= 0:
                    result.add_check(ValidationCheck(
                        category='recommended',
                        parameter='output_number',
                        status=ValidationStatus.WARNING,
                        message='Output size must be positive',
                        block_submission=False,
                        suggestion='Use a positive number for output size'
                    ))
                elif output_size > dataset.info.total_rows * 10:
                    result.add_check(ValidationCheck(
                        category='recommended',
                        parameter='output_number',
                        status=ValidationStatus.WARNING,
                        message=f'Output size ({output_size:,}) is much larger than input ({dataset.info.total_rows:,})',
                        block_submission=False,
                        suggestion='Consider a smaller output size for better quality'
                    ))
            except (ValueError, TypeError):
                result.add_check(ValidationCheck(
                    category='recommended',
                    parameter='output_number',
                    status=ValidationStatus.WARNING,
                    message='Output size must be a valid number',
                    block_submission=False,
                    suggestion='Enter a numeric value for output size'
                ))
        
        # Text processing validation
        text_columns = dataset.get_text_columns()
        if text_columns:
            text_mode = config.get('text_mode', 0)
            if text_mode == 0:  # Drop text
                result.add_check(ValidationCheck(
                    category='recommended',
                    parameter='text_mode',
                    status=ValidationStatus.WARNING,
                    message=f'Text columns detected ({len(text_columns)}) but set to drop',
                    block_submission=False,
                    suggestion='Consider using TF-IDF or sequence processing for text data'
                ))
        
        # Small dataset warning
        if dataset.info.total_rows < 100:
            result.add_check(ValidationCheck(
                category='recommended',
                parameter='dataset_size',
                status=ValidationStatus.WARNING,
                message=f'Small dataset ({dataset.info.total_rows} rows) may produce limited results',
                block_submission=False,
                suggestion='Consider collecting more data for better synthetic generation'
            ))
        
        # High null ratio warning
        if dataset.info.null_ratio > 0.3:
            result.add_check(ValidationCheck(
                category='recommended',
                parameter='data_quality',
                status=ValidationStatus.WARNING,
                message=f'High missing data ratio ({dataset.info.null_ratio:.1%})',
                block_submission=False,
                suggestion='Consider data cleaning or enabling advanced missing data handling'
            ))
    
    async def _validate_with_llm(
        self,
        config: Dict[str, Any],
        dataset: Dataset,
        result: ValidationResult,
        user_context: Optional[Dict[str, Any]] = None
    ):
        """Use LLM for semantic validation and recommendations."""
        try:
            # Build validation prompt
            validation_prompt = self._build_validation_prompt(config, dataset, user_context)
            
            # Get LLM analysis
            system_prompt = self.prompt_manager.get_system_prompt('validation', user_context)
            response = await self.claude_client.generate_response(
                validation_prompt,
                system_prompt=system_prompt
            )
            
            # Parse LLM recommendations
            llm_insights = self._parse_llm_validation(response)
            
            # Add LLM insights as recommendations
            for insight in llm_insights:
                result.recommendations.append(insight)
                
        except Exception as e:
            logger.warning(f"LLM validation failed: {e}")
            # Don't fail validation if LLM is unavailable
    
    def _build_validation_prompt(
        self,
        config: Dict[str, Any],
        dataset: Dataset,
        user_context: Optional[Dict[str, Any]] = None
    ) -> str:
        """Build prompt for LLM validation."""
        output_size = config.get('output_number') or config.get('output_size', 'Not specified')
        return f"""
        Please analyze this data processing configuration for potential issues and improvements:

        Dataset Information:
        - Filename: {dataset.info.filename}
        - Rows: {dataset.info.total_rows:,}
        - Columns: {dataset.info.total_columns}
        - Null ratio: {dataset.info.null_ratio:.1%}
        - Has media: {dataset.info.has_media_columns}

        Configuration:
        - Target columns: {config.get('y_column', config.get('target_columns', []))}
        - Task types: {config.get('task_types', [])}
        - Excluded columns: {config.get('excluded_columns', [])}
        - Output size: {output_size}
        - Text mode: {config.get('text_mode', 0)}
        - Tools enabled: {self._get_enabled_tools(config)}
        - Image processing: mode {config.get('image_mode', 0)}, columns {config.get('image_columns', [])}
        - Audio processing: mode {config.get('audio_mode', 0)}, columns {config.get('audio_columns', [])}
        - Anomaly detection: {config.get('enable_anomaly_detection', False)}, ops: {sum(1 for v in config.get('anomaly_params', {}).values() if v)} enabled
        - Completion: {config.get('enable_completion', False)}, Validation: {config.get('enable_validation', False)}
        - Advanced: mdh_mode={config.get('mdh_mode', 1)}, zscore={config.get('zscore_limit', '3')}, dsg_mode={config.get('dsg_mode', 'copula')}
        - Instructions: {config.get('project_description', '') or 'None'}

        Please identify:
        1. Any logical inconsistencies
        2. Suboptimal parameter combinations
        3. Missing recommended settings
        4. Potential data quality issues
        5. Suggestions for improvement

        Focus on practical recommendations that will improve results.
        """
    
    def _get_enabled_tools(self, config: Dict[str, Any]) -> List[str]:
        """Get list of enabled processing tools."""
        tools = []
        tool_mapping = {
            'enable_anomaly_detection': 'Anomaly Detection',
            'enable_dtc': 'Data Type Conversion',
            'enable_mdh': 'Missing Data Handling',
            'enable_dor': 'Data Outlier Removal',
            'enable_cds': 'Correlation Detection',
            'enable_dsm': 'Data Similarity Matching',
            'enable_dsg': 'Data Synthesis Generation'
        }
        
        for key, name in tool_mapping.items():
            if config.get(key, True):  # Default to True for most tools
                tools.append(name)
        
        return tools
    
    def _parse_llm_validation(self, response: str) -> List[str]:
        """Parse LLM validation response into actionable insights."""
        insights = []
        
        # Simple parsing - look for numbered points or bullet points
        lines = response.split('\n')
        for line in lines:
            line = line.strip()
            if line and (line.startswith(('1.', '2.', '3.', '4.', '5.', '-', '•'))):
                # Clean up the line
                cleaned = line.lstrip('12345.-• ').strip()
                if cleaned:
                    insights.append(cleaned)
        
        # If no structured points found, add the whole response as one insight
        if not insights and response.strip():
            insights.append(response.strip())
        
        return insights[:5]  # Limit to 5 insights
    
    def get_validation_summary(self, result: ValidationResult) -> str:
        """Get a human-readable validation summary."""
        if result.is_ready:
            return "✅ Configuration is ready for processing!"
        
        summary_parts = []
        
        if result.blocking_issues:
            summary_parts.append(f"❌ {len(result.blocking_issues)} blocking issue(s) found")
        
        if result.warnings:
            summary_parts.append(f"⚠️ {len(result.warnings)} warning(s)")
        
        if result.recommendations:
            summary_parts.append(f"💡 {len(result.recommendations)} recommendation(s)")
        
        return " | ".join(summary_parts) if summary_parts else "No issues found"
    
    def get_next_steps(self, result: ValidationResult) -> List[str]:
        """Get actionable next steps based on validation result."""
        if result.is_ready:
            return ["Your configuration is ready! You can proceed with processing."]
        
        steps = []
        
        # Address blocking issues first
        for issue in result.blocking_issues:
            if issue.suggestion:
                steps.append(f"Fix: {issue.suggestion}")
        
        # Add warnings as optional improvements
        for warning in result.warnings[:3]:  # Limit to top 3 warnings
            if warning.suggestion:
                steps.append(f"Consider: {warning.suggestion}")
        
        return steps