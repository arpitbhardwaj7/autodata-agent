"""
Parameter Collector for the AI Data Synthesis Agent.
Handles conversational parameter collection based on manager's priority system.
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
from enum import Enum

from models.dataset import Dataset
from models.configuration import ProcessingConfiguration, TaskType, TextMode
from models.user import User
from agent.llm.claude_client import ClaudeClient
from agent.llm.prompt_manager import PromptManager
from agent.llm.response_parser import ResponseParser

logger = logging.getLogger(__name__)


class ParameterPriority(int, Enum):
    """Parameter priority levels from manager's instructions."""
    ALWAYS_ASK = 1          # Ask in almost all cases, at least check if clarified
    MAY_ASK = 2             # May ask depending on circumstances
    CONSIDER_IF_MENTIONED = 3  # Don't ask, consider if user mentions
    IRRELEVANT_TO_USER = 4  # Irrelevant to user, handle automatically
    UNAVAILABLE = 5         # Not available/implemented


class ParameterCollector:
    """
    Collects processing parameters conversationally based on priority system.
    Implements manager's [1-5] priority classification for parameter collection.
    """
    
    def __init__(self, claude_client: ClaudeClient):
        """
        Initialize parameter collector.
        
        Args:
            claude_client: Claude AI client for conversational collection
        """
        self.claude_client = claude_client
        self.prompt_manager = PromptManager()
        self.response_parser = ResponseParser()
        
        # Parameter classification based on manager's instructions
        self.parameter_priorities = self._initialize_parameter_priorities()
        
        # Collection state
        self.collected_params: Dict[str, Any] = {}
        self.required_missing: List[str] = []
        self.context_dependent_asked: List[str] = []
    
    def _initialize_parameter_priorities(self) -> Dict[str, ParameterPriority]:
        """Initialize parameter priority classification."""
        return {
            # PRIORITY [1] - ALWAYS ASK (Blocking)
            'y_column': ParameterPriority.ALWAYS_ASK,
            'excluded_columns': ParameterPriority.ALWAYS_ASK,
            'project_description': ParameterPriority.ALWAYS_ASK,
            'dtc_audio_mode': ParameterPriority.ALWAYS_ASK,  # If audio columns
            'dtc_image_mode': ParameterPriority.ALWAYS_ASK,  # If image columns
            'mdh_mode': ParameterPriority.ALWAYS_ASK,
            
            # PRIORITY [2] - MAY ASK (Context-dependent)
            'output_number': ParameterPriority.MAY_ASK,
            'task_types': ParameterPriority.MAY_ASK,
            'text_mode': ParameterPriority.MAY_ASK,
            'text_cleaning': ParameterPriority.MAY_ASK,
            'enable_anomaly_detection': ParameterPriority.MAY_ASK,
            'enable_dtc': ParameterPriority.MAY_ASK,
            'enable_mdh': ParameterPriority.MAY_ASK,
            'enable_dor': ParameterPriority.MAY_ASK,
            'enable_cds': ParameterPriority.MAY_ASK,
            'enable_dsm': ParameterPriority.MAY_ASK,
            'enable_dsg': ParameterPriority.MAY_ASK,
            'enable_pdf_report': ParameterPriority.MAY_ASK,
            'dtc_audio_columns': ParameterPriority.MAY_ASK,
            'dtc_image_columns': ParameterPriority.MAY_ASK,
            'dsm_similariyP': ParameterPriority.MAY_ASK,
            'dsg_zscore_limit': ParameterPriority.MAY_ASK,
            'completionParams': ParameterPriority.MAY_ASK,
            
            # Advanced Anomaly Detection Group 2 (MAY_ASK for advanced users)
            'anomaly_textual_numeric_conversion': ParameterPriority.MAY_ASK,
            'anomaly_ordinal_detection': ParameterPriority.MAY_ASK,
            'anomaly_spelling_error_detection': ParameterPriority.MAY_ASK,
            'anomaly_unit_standardization': ParameterPriority.MAY_ASK,
            'anomaly_temporal_feature_extraction': ParameterPriority.MAY_ASK,
            'anomaly_special_character_analysis': ParameterPriority.MAY_ASK,
            'anomaly_data_type_consistency': ParameterPriority.MAY_ASK,
            'anomaly_text_length_analysis': ParameterPriority.MAY_ASK,
            
            # PRIORITY [3] - CONSIDER IF MENTIONED
            'anomaly_currency_conversion': ParameterPriority.CONSIDER_IF_MENTIONED,
            'anomaly_date_standardization': ParameterPriority.CONSIDER_IF_MENTIONED,
            'anomaly_time_conversion': ParameterPriority.CONSIDER_IF_MENTIONED,
            'anomaly_numeric_range_conversion': ParameterPriority.CONSIDER_IF_MENTIONED,
            'anomaly_phone_area_code_extraction': ParameterPriority.CONSIDER_IF_MENTIONED,
            'anomaly_email_domain_extraction': ParameterPriority.CONSIDER_IF_MENTIONED,
            'anomaly_whitespace_cleaning': ParameterPriority.CONSIDER_IF_MENTIONED,
            'anomaly_boolean_normalization': ParameterPriority.CONSIDER_IF_MENTIONED,
            'dsg_mode': ParameterPriority.CONSIDER_IF_MENTIONED,
            'audio_dsg_mode': ParameterPriority.CONSIDER_IF_MENTIONED,
            
            # DTC technical parameters
            'dtc_OHElimit': ParameterPriority.CONSIDER_IF_MENTIONED,
            'dtc_withdatetime': ParameterPriority.CONSIDER_IF_MENTIONED,
            'dtc_seq_max_len': ParameterPriority.CONSIDER_IF_MENTIONED,
            'dtc_seq_min_freq': ParameterPriority.CONSIDER_IF_MENTIONED,
            'dtc_seq_max_features': ParameterPriority.CONSIDER_IF_MENTIONED,
            'dtc_tfidf_max_features': ParameterPriority.CONSIDER_IF_MENTIONED,
            'dtc_tfidf_ngram_range': ParameterPriority.CONSIDER_IF_MENTIONED,
            'dtc_text_mode': ParameterPriority.CONSIDER_IF_MENTIONED,
            'dtc_audio_base_path': ParameterPriority.CONSIDER_IF_MENTIONED,
            'dtc_image_base_path': ParameterPriority.CONSIDER_IF_MENTIONED,
            
            # MDH technical parameters
            'mdh_testdata': ParameterPriority.CONSIDER_IF_MENTIONED,
            'mdh_nooftrials': ParameterPriority.CONSIDER_IF_MENTIONED,
            'mdh_noratios': ParameterPriority.CONSIDER_IF_MENTIONED,
            'mdh_nrmaxi': ParameterPriority.CONSIDER_IF_MENTIONED,
            'mdh_nrmaxc': ParameterPriority.CONSIDER_IF_MENTIONED,
            'mdh_nrmini': ParameterPriority.CONSIDER_IF_MENTIONED,
            'mdh_nrminc': ParameterPriority.CONSIDER_IF_MENTIONED,
            'mdh_index_minM': ParameterPriority.CONSIDER_IF_MENTIONED,
            'mdh_column_minM': ParameterPriority.CONSIDER_IF_MENTIONED,
            'mdh_index_maxM': ParameterPriority.CONSIDER_IF_MENTIONED,
            'mdh_column_maxM': ParameterPriority.CONSIDER_IF_MENTIONED,
            
            # PRIORITY [4] - IRRELEVANT TO USER (Handle automatically)
            'session_id': ParameterPriority.IRRELEVANT_TO_USER,
            'file_path': ParameterPriority.IRRELEVANT_TO_USER,
            'schema_obj': ParameterPriority.IRRELEVANT_TO_USER,
            'ranges_obj': ParameterPriority.IRRELEVANT_TO_USER,
            'idem_key': ParameterPriority.IRRELEVANT_TO_USER,
            'user_output_config': ParameterPriority.IRRELEVANT_TO_USER,
            
            # PRIORITY [5] - UNAVAILABLE
            'retraining': ParameterPriority.UNAVAILABLE,
            'dsm_no_target_columns': ParameterPriority.UNAVAILABLE,
        }
    
    async def collect_parameters(
        self,
        dataset: Dataset,
        user: User,
        initial_context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Collect parameters conversationally based on priority system.
        
        Args:
            dataset: Dataset information
            user: User context
            initial_context: Any initial parameter context
            
        Returns:
            Collected parameters dictionary
        """
        # === PARAMETER COLLECTOR DEBUG ===
        logger.info("=== PARAMETER COLLECTOR DEBUG ===")
        logger.info(f"Initial context: {initial_context}")
        logger.info(f"Dataset: {dataset.info.filename if dataset else 'None'}")
        logger.info(f"User: {user.user_id if user else 'None'}")
        logger.info("==================================")
        
        self.collected_params = initial_context or {}
        
        # Phase 1: Always ask (Priority 1) - Blocking parameters
        logger.info("Starting Priority 1 parameter collection...")
        await self._collect_priority_1_parameters(dataset, user)
        logger.info(f"After Priority 1: {self.collected_params}")
        
        # Phase 2: Context-dependent (Priority 2) - May ask based on circumstances
        logger.info("Starting Priority 2 parameter collection...")
        await self._collect_priority_2_parameters(dataset, user)
        logger.info(f"After Priority 2: {self.collected_params}")
        
        # Phase 3: Set defaults for Priority 3 parameters (consider if mentioned)
        logger.info("Starting Priority 3 parameter defaults...")
        self._set_priority_3_defaults(dataset, user)
        logger.info(f"After Priority 3: {self.collected_params}")
        
        # Phase 4: Handle Priority 4 parameters automatically
        logger.info("Starting Priority 4 parameter handling...")
        self._handle_priority_4_parameters(dataset, user)
        logger.info(f"Final collected_params: {self.collected_params}")
        logger.info("==================================")
        
        return self.collected_params
    
    async def _collect_priority_1_parameters(self, dataset: Dataset, user: User):
        """Collect Priority 1 (ALWAYS ASK) parameters - these are blocking."""
        
        # Target columns - Non-negotiable
        if 'y_column' not in self.collected_params:
            target_response = await self._ask_for_target_columns(dataset, user)
            self.collected_params['y_column'] = target_response
        
        # Project description - Helps optimize processing
        if 'project_description' not in self.collected_params:
            description_response = await self._ask_for_project_description(user)
            self.collected_params['project_description'] = description_response
        
        # Excluded columns - Important for data quality
        if 'excluded_columns' not in self.collected_params:
            excluded_response = await self._ask_for_excluded_columns(dataset, user)
            self.collected_params['excluded_columns'] = excluded_response
        
        # MDH mode - Critical for missing data handling
        if 'mdh_mode' not in self.collected_params:
            mdh_response = await self._ask_for_mdh_mode(dataset, user)
            self.collected_params['mdh_mode'] = mdh_response
        
        # Media processing modes (if applicable)
        if dataset.info.has_media_columns:
            if 'audio' in str(dataset.info.media_columns).lower() and 'dtc_audio_mode' not in self.collected_params:
                audio_mode = await self._ask_for_audio_mode(dataset, user)
                self.collected_params['dtc_audio_mode'] = audio_mode
            
            if 'image' in str(dataset.info.media_columns).lower() and 'dtc_image_mode' not in self.collected_params:
                image_mode = await self._ask_for_image_mode(dataset, user)
                self.collected_params['dtc_image_mode'] = image_mode
    
    async def _collect_priority_2_parameters(self, dataset: Dataset, user: User):
        """Collect Priority 2 (MAY ASK) parameters based on context and user experience."""
        
        # Task types - Ask for confirmation after inference
        if 'task_types' not in self.collected_params:
            task_types = await self._infer_and_confirm_task_types(dataset, user)
            self.collected_params['task_types'] = task_types
        
        # Output size - Ask based on dataset size and user experience
        if self._should_ask_output_size(dataset, user):
            output_size = await self._ask_for_output_size(dataset, user)
            self.collected_params['output_number'] = output_size
        
        # Text processing - Ask if significant text columns
        if self._should_ask_text_processing(dataset, user):
            text_mode, text_cleaning = await self._ask_for_text_processing(dataset, user)
            self.collected_params['text_mode'] = text_mode
            self.collected_params['text_cleaning'] = text_cleaning
        
        # Tool selection - Ask experienced users
        if self._should_ask_tool_selection(user):
            tools = await self._ask_for_tool_selection(dataset, user)
            self.collected_params.update(tools)
        
        # Advanced parameters for experienced users
        if user.context.preferences.experience_level == 'advanced':
            await self._collect_advanced_parameters(dataset, user)
    
    def _set_priority_3_defaults(self, dataset: Dataset, user: User):
        """Set sensible defaults for Priority 3 parameters."""
        
        # Basic anomaly detection defaults (always enabled)
        anomaly_defaults = {
            'anomaly_id_column_detection': True,
            'anomaly_distribution_analysis': True,
            'anomaly_percentage_cleaning': True,
            'anomaly_whitespace_cleaning': True,
            'anomaly_boolean_normalization': True,
        }
        
        for param, default_value in anomaly_defaults.items():
            if param not in self.collected_params:
                self.collected_params[param] = default_value
        
        # DTC defaults
        dtc_defaults = {
            'dtc_text_mode': self.collected_params.get('text_mode', 0),
            'audio_dsg_mode': 'match',
            'dsg_mode': 'copula',
        }
        
        for param, default_value in dtc_defaults.items():
            if param not in self.collected_params:
                self.collected_params[param] = default_value
    
    def _handle_priority_4_parameters(self, dataset: Dataset, user: User):
        """Handle Priority 4 parameters automatically."""
        import uuid
        import os
        
        # Generate automatic parameters
        auto_params = {
            'session_id': str(uuid.uuid4()),
            'file_path': dataset.file_path or '/tmp/uploaded_file.csv',
            'idem_key': str(uuid.uuid4()),
            'schema_obj': None,
            'ranges_obj': None,
            'user_output_config': {
                'pipeline_report_output': {'disk': True}
            }
        }
        
        for param, value in auto_params.items():
            if param not in self.collected_params:
                self.collected_params[param] = value
    
    async def _ask_for_target_columns(self, dataset: Dataset, user: User) -> List[str]:
        """Ask user for target columns with specific options."""
        
        # Get target candidates
        candidates = dataset.get_target_candidates()
        all_columns = dataset.info.columns
        
        # Build specific column options
        column_options = []
        for i, col in enumerate(all_columns[:10]):  # Limit to first 10
            option = f"{i+1}. **{col.name}** ({col.data_type})"
            if col.unique_count:
                option += f" - {col.unique_count} unique values"
            if col.is_target_candidate:
                option += f" ← **Recommended for {col.recommended_task_type}**"
            if col.sample_values:
                option += f" - Examples: {col.sample_values[:3]}"
            column_options.append(option)
        
        prompt = f""" **Target Column Selection - Step 1**

Dataset: **{dataset.info.filename}** ({dataset.info.total_rows:,} rows × {dataset.info.total_columns} columns)

**Available columns for prediction:**

{chr(10).join(column_options)}

**Please specify the exact column name you want to predict.** For example:
- "I want to predict Chance of Admit"
- "Use CGPA as the target"
- "Predict Research"

**Which specific column would you like to predict?**"""
        
        response = await self.claude_client.generate_response(prompt)
        
        # Parse response to extract exact column names
        mentioned_columns = []
        for col in dataset.get_column_names():
            if col.lower() in response.lower():
                mentioned_columns.append(col)
        
        # If no specific columns mentioned, ask for clarification
        if not mentioned_columns and candidates:
            return [candidates[0].name]  # Default to first candidate
        
        return mentioned_columns if mentioned_columns else []
    
    async def _ask_for_project_description(self, user: User) -> str:
        """Ask user for project description."""
        prompt = """
        To optimize the processing for your specific use case, could you briefly describe what this project is for?
        
        For example:
        - "Marketing campaign optimization"
        - "Customer churn prediction"
        - "Financial risk assessment"
        - "Product recommendation system"
        
        This helps me configure the best processing approach for your needs.
        """
        
        response = await self.claude_client.generate_response(prompt)
        return response.strip()
    
    async def _ask_for_excluded_columns(self, dataset: Dataset, user: User) -> List[str]:
        """Ask user about columns to exclude."""
        # Suggest obvious exclusions (ID columns, etc.)
        suggested_exclusions = []
        for col in dataset.info.columns:
            if any(keyword in col.name.lower() for keyword in ['id', 'index', 'key']):
                if col.unique_count == dataset.info.total_rows:  # Unique identifier
                    suggested_exclusions.append(col.name)
        
        if suggested_exclusions:
            prompt = f"""
            I noticed some columns that might not be useful for prediction:
            {', '.join(suggested_exclusions)}
            
            These appear to be identifier columns. Should I exclude them from processing?
            Are there any other columns you'd like to exclude?
            """
        else:
            prompt = """
            Are there any columns you'd like to exclude from the processing?
            For example, columns that are:
            - Unique identifiers (ID, key columns)
            - Not relevant to your prediction goal
            - Contain sensitive information you don't want processed
            
            If none, just say "no" or "none".
            """
        
        response = await self.claude_client.generate_response(prompt)
        
        # Parse exclusions from response
        excluded = []
        if 'yes' in response.lower() or any(col in response.lower() for col in suggested_exclusions):
            excluded.extend(suggested_exclusions)
        
        # Look for additional mentioned columns
        for col in dataset.get_column_names():
            if col.lower() in response.lower() and col not in excluded:
                excluded.append(col)
        
        return excluded
    
    async def _ask_for_mdh_mode(self, dataset: Dataset, user: User) -> int:
        """Ask user about missing data handling mode."""
        null_ratio = dataset.info.null_ratio
        
        if null_ratio < 0.05:
            # Low missing data - default to imputation
            prompt = f"""
            Your dataset has very little missing data ({null_ratio:.1%}). 
            I recommend using imputation to fill in the few missing values.
            
            Would you like to:
            0 = Fill in missing values (Imputation) - Recommended
            1 = Remove rows/columns with missing data (2D-Removal)
            """
            default_mode = 0
        else:
            # Higher missing data - ask for preference
            prompt = f"""
            Your dataset has {null_ratio:.1%} missing data. How would you like to handle this?
            
            0 = Fill in missing values (Imputation) - Keeps all your data
            1 = Remove rows/columns with missing data (2D-Removal) - Cleaner but less data
            
            Which approach do you prefer?
            """
            default_mode = 0 if null_ratio < 0.3 else 1
        
        response = await self.claude_client.generate_response(prompt)
        
        # Parse mode from response
        if '1' in response or 'remove' in response.lower() or '2d' in response.lower():
            return 1
        else:
            return 0
    
    async def _ask_for_audio_mode(self, dataset: Dataset, user: User) -> int:
        """Ask user about audio processing mode."""
        prompt = """
        I detected audio file references in your dataset. How would you like to process the audio?
        
        1 = Basic audio features (fast, good for most cases)
        2 = Advanced audio analysis (slower, more detailed)
        3 = Full audio processing (comprehensive, takes longer)
        
        What level of audio processing do you need?
        """
        
        response = await self.claude_client.generate_response(prompt)
        
        # Parse mode from response
        if '3' in response or 'full' in response.lower() or 'comprehensive' in response.lower():
            return 3
        elif '2' in response or 'advanced' in response.lower() or 'detailed' in response.lower():
            return 2
        else:
            return 1
    
    async def _ask_for_image_mode(self, dataset: Dataset, user: User) -> int:
        """Ask user about image processing mode."""
        prompt = """
        I detected image file references in your dataset. How would you like to process the images?
        
        1 = Basic image features (fast, good for most cases)
        2 = Advanced image analysis (slower, more detailed)
        3 = Full image processing (comprehensive, takes longer)
        
        What level of image processing do you need?
        """
        
        response = await self.claude_client.generate_response(prompt)
        
        # Parse mode from response
        if '3' in response or 'full' in response.lower() or 'comprehensive' in response.lower():
            return 3
        elif '2' in response or 'advanced' in response.lower() or 'detailed' in response.lower():
            return 2
        else:
            return 2  # Default to 2 for images
    
    async def _infer_and_confirm_task_types(self, dataset: Dataset, user: User) -> List[str]:
        """Infer task types and confirm with user."""
        target_columns = self.collected_params.get('y_column', [])
        inferred_types = []
        
        for col_name in target_columns:
            col_info = next((col for col in dataset.info.columns if col.name == col_name), None)
            if col_info:
                if col_info.data_type in ['numeric'] and col_info.unique_count > 10:
                    inferred_types.append('regression')
                else:
                    inferred_types.append('classification')
            else:
                inferred_types.append('classification')  # Default
        
        # Confirm with user
        confirmations = []
        for i, (col, task_type) in enumerate(zip(target_columns, inferred_types)):
            prompt = f"""
            For column '{col}', I think this should be {task_type}.
            
            - Classification: Predicting categories (like "High/Medium/Low" or "Yes/No")
            - Regression: Predicting numbers (like prices, scores, quantities)
            
            Is {task_type} correct for '{col}'?
            """
            
            response = await self.claude_client.generate_response(prompt)
            
            if 'no' in response.lower() or 'incorrect' in response.lower():
                # Switch the task type
                task_type = 'classification' if task_type == 'regression' else 'regression'
            
            confirmations.append(task_type)
        
        return confirmations
    
    def _should_ask_output_size(self, dataset: Dataset, user: User) -> bool:
        """Determine if we should ask about output size."""
        # Ask if dataset is very large or very small, or user is experienced
        return (
            dataset.info.total_rows > 10000 or 
            dataset.info.total_rows < 100 or
            user.context.preferences.experience_level in ['intermediate', 'advanced']
        )
    
    async def _ask_for_output_size(self, dataset: Dataset, user: User) -> int:
        """Ask user for output size."""
        input_size = dataset.info.total_rows
        
        if input_size > 10000:
            suggested_size = 10000
            reason = "large dataset - 10K samples provide good diversity"
        elif input_size < 100:
            suggested_size = input_size * 5
            reason = "small dataset - 5x multiplication gives more training data"
        else:
            suggested_size = input_size * 2
            reason = "2x your original size is often optimal"
        
        prompt = f"""
        How many synthetic samples would you like to generate?
        
        Your dataset has {input_size:,} rows.
        I recommend {suggested_size:,} samples because your {reason}.
        
        You can specify any number, or just say "default" to use my recommendation.
        """
        
        response = await self.claude_client.generate_response(prompt)
        
        # Parse number from response
        import re
        numbers = re.findall(r'\d+', response.replace(',', ''))
        if numbers:
            return int(numbers[0])
        else:
            return suggested_size
    
    def _should_ask_text_processing(self, dataset: Dataset, user: User) -> bool:
        """Determine if we should ask about text processing."""
        text_columns = dataset.get_text_columns()
        return len(text_columns) > 0
    
    async def _ask_for_text_processing(self, dataset: Dataset, user: User) -> Tuple[int, bool]:
        """Ask user about text processing."""
        text_columns = dataset.get_text_columns()
        
        prompt = f"""
        I found {len(text_columns)} text column(s): {', '.join(text_columns)}
        
        How should I handle text data?
        
        0 = Drop text (ignore text columns) - Fastest
        1 = TF-IDF (convert text to features) - Good for most text
        2 = Sequence processing (advanced text analysis) - Best for complex text
        
        What approach would you prefer?
        """
        
        response = await self.claude_client.generate_response(prompt)
        
        # Parse text mode
        if '2' in response or 'sequence' in response.lower() or 'advanced' in response.lower():
            text_mode = 2
        elif '1' in response or 'tfidf' in response.lower() or 'tf-idf' in response.lower():
            text_mode = 1
        else:
            text_mode = 0
        
        # Text cleaning (default to True if processing text)
        text_cleaning = text_mode > 0
        
        return text_mode, text_cleaning
    
    def _should_ask_tool_selection(self, user: User) -> bool:
        """Determine if we should ask about tool selection."""
        return user.context.preferences.experience_level in ['intermediate', 'advanced']
    
    async def _ask_for_tool_selection(self, dataset: Dataset, user: User) -> Dict[str, bool]:
        """Ask experienced users about tool selection."""
        prompt = """
        Since you're experienced, would you like to customize the processing tools?
        
        I can enable/disable:
        - Anomaly Detection: Cleans data quality issues
        - Advanced Missing Data Handling: Sophisticated imputation
        - Correlation Detection: Removes redundant features
        - Data Similarity Matching: Improves synthetic quality
        
        Would you like to customize these, or use the recommended defaults?
        """
        
        response = await self.claude_client.generate_response(prompt)
        
        # Default tool configuration
        tools = {
            'enable_anomaly_detection': True,
            'enable_dtc': True,
            'enable_mdh': True,
            'enable_dor': False,  # Default off
            'enable_cds': True,
            'enable_dsm': True,
            'enable_dsg': True,
            'enable_pdf_report': True,
        }
        
        # Parse customizations from response
        if 'customize' in response.lower() or 'yes' in response.lower():
            # In a full implementation, you'd ask about each tool individually
            # For now, return defaults with anomaly detection enabled
            tools['enable_anomaly_detection'] = True
        
        return tools
    
    async def _collect_advanced_parameters(self, dataset: Dataset, user: User):
        """Collect advanced parameters for experienced users."""
        # This would include similarity thresholds, z-score limits, etc.
        # For now, set sensible defaults
        
        advanced_defaults = {
            'dsm_similariyP': 0.0,  # Default similarity threshold
            'dsg_zscore_limit': '3',  # Default z-score limit
        }
        
        for param, default_value in advanced_defaults.items():
            if param not in self.collected_params:
                self.collected_params[param] = default_value
    
    def _format_columns_for_selection(self, dataset: Dataset) -> str:
        """Format columns for user selection."""
        formatted = []
        for col in dataset.info.columns:
            col_info = f"- {col.name} ({col.data_type})"
            if col.is_target_candidate:
                col_info += " ⭐ Good for prediction"
            if col.null_count > 0:
                col_info += f" - {col.null_count} missing"
            formatted.append(col_info)
        
        return "\n".join(formatted)
    
    async def handle_user_mention(self, user_input: str, dataset: Dataset, user: User) -> Dict[str, Any]:
        """Handle when user mentions Priority 3 parameters."""
        mentions = {}
        
        # Check for mentions of Priority 3 parameters
        input_lower = user_input.lower()
        
        # Currency mentions
        if any(word in input_lower for word in ['currency', 'dollar', 'euro', 'money']):
            mentions['anomaly_currency_conversion'] = True
        
        # Date/time mentions
        if any(word in input_lower for word in ['date', 'time', 'timestamp']):
            mentions['anomaly_date_standardization'] = True
            mentions['anomaly_time_conversion'] = True
        
        # Phone number mentions
        if any(word in input_lower for word in ['phone', 'telephone', 'mobile']):
            mentions['anomaly_phone_area_code_extraction'] = True
        
        # Email mentions
        if any(word in input_lower for word in ['email', 'mail', '@']):
            mentions['anomaly_email_domain_extraction'] = True
        
        # Advanced mode mentions
        if any(word in input_lower for word in ['gan', 'copula', 'advanced']):
            if 'gan' in input_lower:
                mentions['dsg_mode'] = 'gan'
            else:
                mentions['dsg_mode'] = 'copula'
        
        return mentions