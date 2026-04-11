"""
Configuration Flow Manager for Sequential Parameter Collection.
Implements a state machine approach for user-friendly one-by-one parameter collection.
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
from enum import Enum

from models.dataset import Dataset
from models.user import User
from agent.llm.claude_client import ClaudeClient

logger = logging.getLogger(__name__)


class ConfigurationState(Enum):
    """Configuration collection states for sequential flow."""
    TARGET_COLUMN = "target_column"
    TASK_TYPE = "task_type"
    OUTPUT_SIZE = "output_size"
    EXCLUDED_COLUMNS = "excluded_columns"
    COMPLETION_VALIDATION = "completion_validation"
    ANOMALY_DETECTION = "anomaly_detection"
    VALIDATION = "validation"
    COMPLETE = "complete"


class ConfigurationFlow:
    """
    Manages sequential configuration collection with state machine approach.
    Provides user-friendly one-question-at-a-time flow.
    """
    
    # Anomaly detection parameter groups
    ANOMALY_PARAM_GROUPS = {
        "basic": [
            ("currency_conversion", "Currency Conversion"),
            ("numeric_range_conversion", "Numeric Range Conversion"),
            ("datetime_conversion", "Date Time Conversion"),
            ("whitespace_cleaning", "Whitespace Cleaning"),
            ("boolean_normalization", "Boolean Normalization"),
        ],
        "additional": [
            ("textual_numeric_conversion", "Textual Numeric Conversion"),
            ("ordinal_detection", "Ordinal Detection"),
            ("spelling_error_detection", "Spelling Error Detection"),
            ("unit_standardization", "Unit Standardization"),
            ("data_type_consistency", "Data Type Consistency"),
        ],
        "advanced": [
            ("phone_area_code_extraction", "Phone Area Code Extraction"),
            ("email_domain_extraction", "Email Domain Extraction"),
            ("special_character_analysis", "Special Character Analysis"),
            ("temporal_feature_extraction", "Temporal Feature Extraction"),
        ]
    }

    ANOMALY_RECOMMENDED = {
        "currency_conversion", "numeric_range_conversion", "datetime_conversion",
        "whitespace_cleaning", "boolean_normalization",
        "textual_numeric_conversion", "ordinal_detection", "spelling_error_detection"
    }
    
    def __init__(self, claude_client: ClaudeClient):
        """
        Initialize configuration flow manager.
        
        Args:
            claude_client: Claude AI client for generating responses
        """
        self.claude_client = claude_client
        
        # State management
        self.current_state: Optional[ConfigurationState] = None
        self.collected_params: Dict[str, Any] = {}
        self.progress_data: Dict[str, Any] = {}
        
        # State flow definition
        self.state_flow = {
            ConfigurationState.TARGET_COLUMN: ConfigurationState.TASK_TYPE,
            ConfigurationState.TASK_TYPE: ConfigurationState.OUTPUT_SIZE,
            ConfigurationState.OUTPUT_SIZE: ConfigurationState.EXCLUDED_COLUMNS,
            ConfigurationState.EXCLUDED_COLUMNS: ConfigurationState.COMPLETION_VALIDATION,
            ConfigurationState.COMPLETION_VALIDATION: ConfigurationState.ANOMALY_DETECTION,
            ConfigurationState.ANOMALY_DETECTION: ConfigurationState.VALIDATION,
            ConfigurationState.VALIDATION: ConfigurationState.COMPLETE,
            ConfigurationState.COMPLETE: None
        }
    
    def _get_step_header(self) -> str:
        step_map = {
            ConfigurationState.TARGET_COLUMN: (1, 6),
            ConfigurationState.TASK_TYPE: (2, 6),
            ConfigurationState.OUTPUT_SIZE: (3, 6),
            ConfigurationState.EXCLUDED_COLUMNS: (4, 6),
            ConfigurationState.COMPLETION_VALIDATION: (5, 6),
            ConfigurationState.ANOMALY_DETECTION: (6, 6),
        }
        current, total = step_map.get(self.current_state, (0, 6))
        return f"**Step {current} of {total}**"
    
    def _build_anomaly_params(self, enabled_set: set) -> dict:
        """Build anomaly parameters dictionary from enabled set."""
        result = {}
        for group_params in self.ANOMALY_PARAM_GROUPS.values():
            for key, label in group_params:
                result[key] = key in enabled_set
        return result
    
    def start_configuration(self, dataset: Dataset, user: User) -> dict:
        """
        Start the sequential configuration process.
        
        Args:
            dataset: Dataset information
            user: User context
            
        Returns:
            Initial configuration dict
        """
        self.current_state = ConfigurationState.TARGET_COLUMN
        self.progress_data = {
            'dataset': dataset,
            'user': user,
            'total_steps': 6,  # Main steps user sees
            'current_step': 1
        }
        
        return self._get_target_column_prompt(dataset)
    
    def get_response_message(self, response) -> str:
        """
        Extract message text from response dict or return string directly for backward compatibility.
        
        Args:
            response: Either a dict with 'message' key or a plain string
            
        Returns:
            Message text as string
        """
        if isinstance(response, dict):
            return response.get('message', '')
        return str(response)

    async def handle_user_input(self, user_input: str, dataset: Dataset, user: User) -> Tuple[dict, bool]:
        """
        Handle user input for current configuration state.
        
        Args:
            user_input: User's response
            dataset: Dataset information
            user: User context
            
        Returns:
            Tuple of (response_dict, is_complete)
        """
        if not self.current_state:
            return "❌ Configuration not started. Please restart configuration.", False
        
        # === CONFIGURATION DEBUG LOGGING ===
        logger.info("=== CONFIGURATION DEBUG ===")
        logger.info(f"User Input: '{user_input}'")
        logger.info(f"Current State: {self.current_state.value}")
        logger.info(f"Before Processing: {self.collected_params}")
        logger.info("===========================")
        
        try:
            if self.current_state == ConfigurationState.TARGET_COLUMN:
                response = await self._handle_target_column_input(user_input, dataset)
            elif self.current_state == ConfigurationState.TASK_TYPE:
                response = await self._handle_task_type_input(user_input, dataset)
            elif self.current_state == ConfigurationState.OUTPUT_SIZE:
                response = await self._handle_output_size_input(user_input, dataset)
            elif self.current_state == ConfigurationState.EXCLUDED_COLUMNS:
                response = await self._handle_excluded_columns_input(user_input, dataset)
            elif self.current_state == ConfigurationState.COMPLETION_VALIDATION:
                response = await self._handle_completion_validation_input(user_input, dataset, user)
            elif self.current_state == ConfigurationState.ANOMALY_DETECTION:
                response = await self._handle_anomaly_detection_input(user_input, dataset, user)
            elif self.current_state == ConfigurationState.VALIDATION:
                response = await self._handle_validation_input(user_input)
            else:
                response = "✅ Configuration complete!"
            
            # Check if configuration is complete
            is_complete = self.current_state == ConfigurationState.COMPLETE
            
            # === CONFIGURATION DEBUG LOGGING ===
            logger.info("=== CONFIGURATION DEBUG ===")
            logger.info(f"After Processing: {self.collected_params}")
            logger.info(f"New State: {self.current_state.value}")
            logger.info(f"Is Complete: {is_complete}")
            logger.info(f"Response Length: {len(response)} chars")
            logger.info("===========================")
            
            return response, is_complete
            
        except Exception as e:
            logger.error(f"Error handling configuration input: {e}")
            logger.error(f"Final collected_params on error: {self.collected_params}")
            return f"❌ Error processing your input: {e}. Please try again.", False
    
    def _get_target_column_prompt(self, dataset: Dataset) -> dict:
        """Generate target column selection prompt."""
        # Get target candidates with recommendations
        candidates = dataset.get_target_candidates()
        all_columns = dataset.info.columns
        
        # Build buttons for column selection
        buttons = []
        
        for i, col in enumerate(all_columns[:8]):  # Show top 8 columns
            # Add recommendation
            is_recommended = col.is_target_candidate
            
            # Create button for this column
            buttons.append({
                "id": f"column_{i}",
                "text": f"{col.name} ({col.data_type}) — {col.unique_count} unique values",
                "value": col.name,
                "recommended": is_recommended
            })
        
        message = f""" {self._get_step_header()}: Target Column Selection**
💚 Green buttons are recommended options based on your data.

**Dataset:** {dataset.info.filename} ({dataset.info.total_rows:,} rows × {dataset.info.total_columns} columns)

**Which column would you like to predict?**

**Instructions:**
- Say the **number** (1, 2, 3...) or **exact column name**
- Example: "1" or "Chance of Admit"

**Which column should I predict?** """

        return {
            "message": message,
            "buttons": buttons,
            "button_type": "single_select",
            "allow_text_input": True
        }
    
    async def _handle_target_column_input(self, user_input: str, dataset: Dataset) -> str:
        """Handle target column selection input."""
        user_input = user_input.strip()
        selected_column = None
        
        logger.info(f"=== TARGET COLUMN SELECTION DEBUG ===")
        logger.info(f"Raw input: '{user_input}'")
        logger.info(f"Available columns: {[col.name for col in dataset.info.columns]}")
        
        # Try to parse number selection
        try:
            if user_input.isdigit():
                col_index = int(user_input) - 1
                if 0 <= col_index < len(dataset.info.columns):
                    selected_column = dataset.info.columns[col_index].name
                    logger.info(f"Selected by number {user_input}: {selected_column}")
        except (ValueError, IndexError):
            logger.info(f"Number parsing failed for: {user_input}")
            pass
        
        # Try to match column name
        if not selected_column:
            for col in dataset.info.columns:
                if col.name.lower() in user_input.lower() or user_input.lower() in col.name.lower():
                    selected_column = col.name
                    logger.info(f"Selected by name match: {selected_column}")
                    break
        
        if not selected_column:
            return f"""❌ **Column not found**

I couldn't find that column in your dataset. Let me help you:

**Available columns:** {', '.join([f"{i+1}. {col.name}" for i, col in enumerate(dataset.info.columns[:5])])}{'...' if len(dataset.info.columns) > 5 else ''}

**How to respond:**
- Say a **number** (1-{len(dataset.info.columns)}) 
- Say the **exact column name**
- Example: "1" or "{dataset.info.columns[0].name}"

**Which column would you like to predict?** """
        
        # Store selection and move to next state
        self.collected_params['y_column'] = [selected_column]
        self.progress_data['current_step'] = 2
        self.current_state = self.state_flow[self.current_state]
        
        logger.info(f"STORED y_column: {self.collected_params['y_column']}")
        logger.info(f"Updated collected_params: {self.collected_params}")
        logger.info("=====================================")
        
        # Get column info for task type inference
        col_info = next((col for col in dataset.info.columns if col.name == selected_column), None)
        
        return self._get_task_type_prompt(selected_column, col_info)
    
    def _get_task_type_prompt(self, column_name: str, col_info) -> dict:
        """Generate task type confirmation prompt."""
        # Infer task type
        if col_info:
            if col_info.data_type == 'numeric' and col_info.unique_count and col_info.unique_count > 20:
                inferred_type = 'regression'
                explanation = f"predicting numeric values (like {col_info.sample_values[:2] if col_info.sample_values else 'numbers'})"
            else:
                inferred_type = 'classification'
                explanation = f"predicting categories (like {col_info.sample_values[:2] if col_info.sample_values else 'classes'})"
        else:
            inferred_type = 'classification'
            explanation = "predicting categories"
        
        # Store inferred type
        self.progress_data['inferred_task_type'] = inferred_type
        
        message = f"""✅ **Target:** {column_name}

 {self._get_step_header()}: Task Type Confirmation**

Based on your data, I think this should be **{inferred_type}** - {explanation}.

**Task Types:**
- **Classification:** Predicting categories (High/Low, Yes/No, Product Type)
- **Regression:** Predicting numbers (prices, scores, percentages)

**Is {inferred_type} correct?** 🤔
- Say "**yes**" to confirm
- Say "**classification**" or "**regression**" to specify different type"""

        buttons = [
            {
                "id": "classification",
                "text": "Classification",
                "value": "classification",
                "recommended": inferred_type == 'classification'
            },
            {
                "id": "regression", 
                "text": "Regression",
                "value": "regression",
                "recommended": inferred_type == 'regression'
            }
        ]

        return {
            "message": message,
            "buttons": buttons,
            "button_type": "single_select",
            "allow_text_input": True
        }
    
    async def _handle_task_type_input(self, user_input: str, dataset: Dataset) -> str:
        """Handle task type confirmation input."""
        user_input_lower = user_input.lower().strip()
        inferred_type = self.progress_data.get('inferred_task_type', 'classification')
        
        logger.info(f"=== TASK TYPE SELECTION DEBUG ===")
        logger.info(f"Raw input: '{user_input}'")
        logger.info(f"Inferred type: {inferred_type}")
        logger.info(f"Current collected_params: {self.collected_params}")
        
        # Parse user response
        if any(word in user_input_lower for word in ['yes', 'correct', 'right', 'ok', 'confirm']):
            final_task_type = inferred_type
            logger.info(f"User confirmed inferred type: {final_task_type}")
        elif 'regression' in user_input_lower:
            final_task_type = 'regression'
            logger.info(f"User specified regression")
        elif 'classification' in user_input_lower:
            final_task_type = 'classification'
            logger.info(f"User specified classification")
        else:
            return f"""❌ **Please clarify the task type**

For column "**{self.collected_params['y_column'][0]}**":

**Task Type Options:**
- **Classification:** Predicting categories (High/Low, Yes/No, Product Type)
- **Regression:** Predicting numbers (prices, scores, percentages)

**How to respond:**
- "**yes**" - to confirm my recommendation ({inferred_type}) ✨
- "**classification**" - to predict categories
- "**regression**" - to predict numbers

**What type of prediction is this?** 🤔"""
        
        # Store task type and move to next state
        self.collected_params['task_types'] = [final_task_type]
        self.progress_data['current_step'] = 3
        self.current_state = self.state_flow[self.current_state]
        
        logger.info(f"STORED task_types: {self.collected_params['task_types']}")
        logger.info(f"Updated collected_params: {self.collected_params}")
        logger.info("==================================")
        
        return self._get_output_size_prompt(dataset)
    
    def _get_output_size_prompt(self, dataset: Dataset) -> dict:
        """Generate output size selection prompt."""
        message = f"""✅ **Target:** {self.collected_params['y_column'][0]} ({self.collected_params['task_types'][0]})

 {self._get_step_header()}: Output Size**

How many synthetic rows would you like to generate? Choose a preset below or type any number."""

        buttons = [
            {
                "id": "500",
                "text": "500",
                "value": "500",
                "recommended": False
            },
            {
                "id": "1000",
                "text": "1,000",
                "value": "1000",
                "recommended": False
            },
            {
                "id": "5000",
                "text": "5,000",
                "value": "5000",
                "recommended": False
            },
            {
                "id": "10000",
                "text": "10,000",
                "value": "10000",
                "recommended": False
            }
        ]

        return {
            "message": message,
            "buttons": buttons,
            "button_type": "single_select",
            "allow_text_input": True
        }
    
    async def _handle_output_size_input(self, user_input: str, dataset: Dataset) -> str:
        """Handle output size input."""
        user_input_lower = user_input.lower().strip()
        
        logger.info(f"=== OUTPUT SIZE SELECTION DEBUG ===")
        logger.info(f"Raw input: '{user_input}'")
        logger.info(f"Current collected_params: {self.collected_params}")
        
        # Try to extract number
        import re
        numbers = re.findall(r'\d+', user_input.replace(',', ''))
        logger.info(f"Extracted numbers from input: {numbers}")
        if numbers:
            try:
                final_size = int(numbers[0])
                logger.info(f"Parsed size from user input: {final_size}")
                # Validate reasonable range
                if final_size < 10:
                    logger.info(f"Size too small: {final_size}")
                    return f"""❌ **Size too small**

Minimum recommended: 10 samples
**Please specify a larger number.**"""
                elif final_size > 1000000:
                    logger.info(f"Size too large: {final_size}")
                    return f"""❌ **Size too large**

Maximum recommended: 1,000,000 samples
**Please specify a smaller number.**"""
            except ValueError:
                logger.info(f"ValueError parsing number")
                return f"""❌ **Please specify a number**

**Examples:**
- "**1000**" - Generate 1,000 samples
- "**5000**" - Generate 5,000 samples

**How many synthetic samples would you like?**"""
        else:
            return f"""❌ **Please specify a number**

**Examples:**
- "**1000**" - Generate 1,000 samples
- "**5000**" - Generate 5,000 samples

**How many synthetic samples would you like?**"""
        
        # Store output size and move to next state
        self.collected_params['output_number'] = final_size
        self.progress_data['current_step'] = 4
        self.current_state = self.state_flow[self.current_state]
        
        logger.info(f"STORED output_number: {self.collected_params['output_number']}")
        logger.info(f"Updated collected_params: {self.collected_params}")
        logger.info("===================================")
        
        return self._get_excluded_columns_prompt(dataset)
    
    def _get_excluded_columns_prompt(self, dataset: Dataset) -> dict:
        """Generate excluded columns prompt."""
        # Auto-detect potential exclusions
        suggested_exclusions = []
        for col in dataset.info.columns:
            # Check for ID-like columns
            if any(keyword in col.name.lower() for keyword in ['id', 'index', 'key']):
                if col.unique_count == dataset.info.total_rows:  # Unique identifier
                    suggested_exclusions.append(col.name)
        
        # Store suggestions
        self.progress_data['suggested_exclusions'] = suggested_exclusions
        
        base_message = f"""✅ **Target:** {self.collected_params['y_column'][0]} ({self.collected_params['task_types'][0]})
✅ **Output:** {self.collected_params['output_number']:,} synthetic samples

 {self._get_step_header()}: Final Configuration**

**Optional: Exclude any columns from processing?**"""
        
        # Create buttons for each column (excluding target column)
        buttons = []
        target_column = self.collected_params['y_column'][0]
        
        for col in dataset.info.columns:
            if col.name != target_column:  # Don't include target column in exclusion options
                is_suggested = col.name in suggested_exclusions
                buttons.append({
                    "id": f"exclude_{col.name.replace(' ', '_').lower()}",
                    "text": f"{col.name} ({col.data_type})",
                    "value": col.name,
                    "recommended": is_suggested
                })
        
        if suggested_exclusions:
            message = f"""{base_message}

**I detected these ID-like columns:**
{', '.join(suggested_exclusions)}

**Options:**
- Say "**auto**" - Exclude the ID columns I found ✨
- Say "**none**" - Include all columns
- Say specific column names - "exclude column1, column2"

**What would you prefer?** 🤔"""
        else:
            message = f"""{base_message}

All columns look useful for prediction.

**Options:**
- Say "**none**" - Include all columns (recommended) ✨
- Say specific column names - "exclude column1, column2"

**Any columns to exclude?** 🤔"""

        return {
            "message": message,
            "buttons": buttons,
            "button_type": "multi_select",
            "allow_text_input": True
        }
    
    async def _handle_excluded_columns_input(self, user_input: str, dataset: Dataset) -> str:
        """Handle excluded columns input."""
        user_input_lower = user_input.lower().strip()
        suggested_exclusions = self.progress_data.get('suggested_exclusions', [])
        
        excluded_columns = []
        
        if user_input == '__multi_select__':
            # Direct list passed via progress_data to avoid string parsing
            excluded_columns = self.progress_data.get('pending_exclusions', [])
        elif any(word in user_input_lower for word in ['none', 'no', 'all', 'include']):
            excluded_columns = []
        elif user_input_lower == 'auto' and suggested_exclusions:
            excluded_columns = suggested_exclusions
        else:
            # Manual typing fallback - parse column names from user input
            for col in dataset.info.columns:
                if col.name.lower() in user_input_lower:
                    excluded_columns.append(col.name)
        
        self.collected_params['excluded_columns'] = excluded_columns
        self.current_state = self.state_flow[self.current_state]
        return self._get_completion_validation_prompt()
    
    def _get_completion_validation_prompt(self) -> dict:
        """Generate completion validation prompt."""
        return {
            "message": f"{self._get_step_header()}: Dataset Completion & Validation\n\n⚗️ Experimental Feature — Stable release coming in a future update.\n\n💳 Not free — Credits will be deducted for each cell processed. Not available on the free tier.\n\nWhat it does:\n• Completion: Searches for and fills missing data cells\n• Validation: Checks whether existing values are accurate\n\n⚠️ Recommendation: Skip this step unless you have credits and specifically need it.",
            "buttons": [
                {"id": "cv_skip", "text": "Skip — Recommended", "value": "skip", "recommended": True},
                {"id": "cv_both", "text": "Enable Both (Uses Credits)", "value": "both", "recommended": False},
                {"id": "cv_completion_only", "text": "Completion Only (Uses Credits)", "value": "completion_only", "recommended": False},
                {"id": "cv_validation_only", "text": "Validation Only (Uses Credits)", "value": "validation_only", "recommended": False}
            ],
            "button_type": "single_select",
            "allow_text_input": True
        }

    def _get_anomaly_detection_prompt(self) -> dict:
        """Generate anomaly detection prompt."""
        return {
            "message": f"{self._get_step_header()}: Anomaly Detection\n\nI can detect and clean anomalies in your data before synthesis.\n\n• Skip — no anomaly detection\n• Custom Selection — choose from 14 available operations",
            "buttons": [
                {"id": "anomaly_skip", "text": "Skip", "value": "skip", "recommended": False},
                {"id": "anomaly_custom", "text": "Custom Selection", "value": "custom", "recommended": False}
            ],
            "button_type": "single_select",
            "allow_text_input": True
        }


    async def _handle_completion_validation_input(self, user_input: str, dataset: Dataset, user: User):
        """Handle completion validation input with complex state machine logic."""
        user_input_lower = user_input.lower().strip()
        value = user_input_lower
        
        # Check if we have a cv_sub_state set yet (top level vs sub-state)
        cv_sub_state = self.progress_data.get('cv_sub_state')
        
        if not cv_sub_state:
            # Top level - initial choice
            if value == "skip":
                self.collected_params['enable_completion'] = False
                self.collected_params['enable_validation'] = False
                self.collected_params['completion_params'] = {"enabled": False}
                self.collected_params['validation_params'] = {"enabled": False}
                self.current_state = ConfigurationState.ANOMALY_DETECTION
                next_prompt = self._get_anomaly_detection_prompt()
                if isinstance(next_prompt, dict):
                    next_prompt['message'] = "✅ Skipped — no credits will be used.\n\n" + next_prompt['message']
                    return next_prompt
                return next_prompt
            
            elif value in ["both", "completion_only", "validation_only"]:
                self.progress_data['cv_choice'] = value
                self.progress_data['cv_sub_state'] = 'awaiting_confirmation'
                return {
                    "message": "⚠️ Paid Feature Confirmation\n\nThis will use credits from your account.\nNote: Processing is slower than standard steps as this is experimental.\n\nAre you sure?",
                    "buttons": [
                        {"id": "cv_go_back", "text": "Go back, skip instead", "value": "skip", "recommended": True},
                        {"id": "cv_confirm", "text": "Yes, I have credits — proceed", "value": "confirm_paid", "recommended": False}
                    ],
                    "button_type": "single_select",
                    "allow_text_input": True
                }
        
        elif cv_sub_state == 'awaiting_confirmation':
            if value == "skip":
                # Handle same as top-level skip
                self.collected_params['enable_completion'] = False
                self.collected_params['enable_validation'] = False
                self.collected_params['completion_params'] = {"enabled": False}
                self.collected_params['validation_params'] = {"enabled": False}
                self.current_state = ConfigurationState.ANOMALY_DETECTION
                next_prompt = self._get_anomaly_detection_prompt()
                if isinstance(next_prompt, dict):
                    next_prompt['message'] = "✅ Skipped — no credits will be used.\n\n" + next_prompt['message']
                    return next_prompt
                return next_prompt
            
            elif value == "confirm_paid":
                choice = self.progress_data['cv_choice']
                if choice in ['both', 'completion_only']:
                    self.progress_data['cv_sub_state'] = 'asking_completion_mode'
                    return {
                        "message": "💳 Reminder: This feature uses credits.\n\nCompletion Mode:\n• Fast: Quick processing, basic accuracy\n• Accurate: Slower processing, higher quality\n\nWhich mode?",
                        "buttons": [
                            {"id": "cv_fast", "text": "Fast", "value": "fast", "recommended": True},
                            {"id": "cv_accurate", "text": "Accurate", "value": "accurate", "recommended": False}
                        ],
                        "button_type": "single_select",
                        "allow_text_input": True
                    }
        
        elif cv_sub_state == 'asking_completion_mode':
            self.collected_params['completion_mode'] = 'fast' if 'fast' in value else 'accurate'
            self.progress_data['cv_sub_state'] = 'asking_completion_columns'
            return {
                "message": "Column Selection for Completion:\n• All Columns: Process entire dataset\n• Custom Selection: Choose specific columns\n\nWhich approach?",
                "buttons": [
                    {"id": "cv_all_cols", "text": "All Columns", "value": "all", "recommended": True},
                    {"id": "cv_custom_cols", "text": "Custom Selection", "value": "custom", "recommended": False}
                ],
                "button_type": "single_select",
                "allow_text_input": True
            }
        
        elif cv_sub_state == 'asking_completion_columns':
            self.collected_params['completion_columns'] = 'all' if 'all' in value else 'custom'
            choice = self.progress_data['cv_choice']
            
            if choice == 'completion_only':
                # Build and store completion_params, set enable_validation=False
                self.collected_params['enable_completion'] = True
                self.collected_params['enable_validation'] = False
                self.collected_params['completion_params'] = {
                    "enabled": True,
                    "mode": self.collected_params.get('completion_mode', 'fast'),
                    "columns": self.collected_params.get('completion_columns', 'all')
                }
                self.collected_params['validation_params'] = {"enabled": False}
                self.current_state = ConfigurationState.ANOMALY_DETECTION
                next_prompt = self._get_anomaly_detection_prompt()
                if isinstance(next_prompt, dict):
                    next_prompt['message'] = "✅ Completion configured.\n\n" + next_prompt['message']
                    return next_prompt
                return next_prompt
            else:
                self.progress_data['cv_sub_state'] = 'asking_validation_mode'
                return {
                    "message": "💳 Reminder: This feature uses credits.\n\nValidation Mode:\n• Fast: Quick validation checks\n• Accurate: Thorough validation analysis\n\nWhich mode?",
                    "buttons": [
                        {"id": "cv_val_fast", "text": "Fast", "value": "fast", "recommended": True},
                        {"id": "cv_val_accurate", "text": "Accurate", "value": "accurate", "recommended": False}
                    ],
                    "button_type": "single_select",
                    "allow_text_input": True
                }
        
        elif cv_sub_state == 'asking_validation_mode':
            self.collected_params['validation_mode'] = 'fast' if 'fast' in value else 'accurate'
            self.progress_data['cv_sub_state'] = 'asking_validation_action'
            return {
                "message": "Validation Action:\n• Mark Only: Flag issues without changing data\n• Overwrite: Fix issues by replacing incorrect values\n\nWhich action?",
                "buttons": [
                    {"id": "cv_mark_only", "text": "Mark Only", "value": "mark_only", "recommended": True},
                    {"id": "cv_overwrite", "text": "Overwrite", "value": "overwrite", "recommended": False}
                ],
                "button_type": "single_select",
                "allow_text_input": True
            }
        
        elif cv_sub_state == 'asking_validation_action':
            self.collected_params['validation_action'] = value
            choice = self.progress_data['cv_choice']
            
            # Final configuration
            self.collected_params['enable_completion'] = choice in ['both', 'completion_only']
            self.collected_params['enable_validation'] = choice in ['both', 'validation_only']
            self.collected_params['completion_params'] = {
                "enabled": self.collected_params['enable_completion'],
                "mode": self.collected_params.get('completion_mode', 'fast'),
                "columns": self.collected_params.get('completion_columns', 'all')
            }
            self.collected_params['validation_params'] = {
                "enabled": self.collected_params['enable_validation'],
                "mode": self.collected_params.get('validation_mode', 'fast'),
                "action": self.collected_params.get('validation_action', 'mark_only'),
                "columns": "all"
            }
            
            self.current_state = ConfigurationState.ANOMALY_DETECTION
            next_prompt = self._get_anomaly_detection_prompt()
            if isinstance(next_prompt, dict):
                next_prompt['message'] = "✅ Completion & Validation configured.\n\n" + next_prompt['message']
                return next_prompt
            return next_prompt
        
        # If we get here, return to anomaly detection (fallback)
        self.current_state = ConfigurationState.ANOMALY_DETECTION
        return self._get_anomaly_detection_prompt()
    
    async def _handle_anomaly_detection_input(self, user_input: str, dataset: Dataset, user: User):
        """Handle anomaly detection input with complex state machine logic."""
        user_input_lower = user_input.lower().strip()
        value = user_input_lower
        
        # Check if we have an anomaly_sub_state set yet (top level vs sub-state)
        anomaly_sub_state = self.progress_data.get('anomaly_sub_state')
        
        if not anomaly_sub_state:
            # Top level - initial choice
            if value == "skip":
                self.collected_params['enable_anomaly_detection'] = False
                self.collected_params['anomaly_params'] = self._build_anomaly_params(set())
                self.current_state = ConfigurationState.VALIDATION
                next_prompt = self._get_validation_prompt()
                if isinstance(next_prompt, dict):
                    next_prompt['message'] = "✅ Anomaly detection skipped.\n\n" + next_prompt['message']
                    return next_prompt
                return next_prompt
            
            elif value == "custom":
                self.progress_data['anomaly_sub_state'] = 'custom_selecting'
                # Build buttons list — all 14 params as chips with group property
                buttons = []
                for group_name, group_params in self.ANOMALY_PARAM_GROUPS.items():
                    for key, label in group_params:
                        buttons.append({
                            "id": f"anomaly_{key}",
                            "text": label,
                            "value": key,
                            "group": group_name,
                            "recommended": key in self.ANOMALY_RECOMMENDED,
                            "selected": key in self.ANOMALY_RECOMMENDED
                        })
                return {
                    "message": "Custom Anomaly Detection\n\nSelect which operations to enable.\nPre-selected are the 8 recommended operations.",
                    "buttons": buttons,
                    "button_type": "multi_select",
                    "allow_text_input": False
                }
        
        elif anomaly_sub_state == 'custom_selecting':
            # Parse selected items from multi_select_confirm
            logger.info(f"Anomaly detection - Raw user input: {repr(user_input)}")
            selected = []
            if user_input == 'none' or user_input == '':
                selected = []
                logger.info("Anomaly detection - No items selected")
            else:
                # Handle comma-separated keys from multi-select interface
                # Remove any 'include ' prefix if present
                clean_input = user_input
                if user_input.startswith('include '):
                    clean_input = user_input[8:]
                    logger.info(f"Anomaly detection - Removed 'include ' prefix, clean input: {clean_input}")
                selected = [s.strip() for s in clean_input.split(',') if s.strip()]
                logger.info(f"Anomaly detection - Parsed selected items: {selected}")
            
            self.collected_params['enable_anomaly_detection'] = len(selected) > 0
            self.collected_params['anomaly_params'] = self._build_anomaly_params(set(selected))
            self.current_state = ConfigurationState.VALIDATION
            next_prompt = self._get_validation_prompt()
            if isinstance(next_prompt, dict):
                next_prompt['message'] = f"✅ {len(selected)} operations selected.\n\n" + next_prompt['message']
                return next_prompt
            return next_prompt
        
        # If we get here, return to validation (fallback)
        self.current_state = ConfigurationState.VALIDATION
        next_prompt = self._get_validation_prompt()
        if isinstance(next_prompt, dict):
            next_prompt['message'] = "✅ Anomaly detection configured.\n\n" + next_prompt['message']
            return next_prompt
        return next_prompt
    
    
    def _get_advanced_options_prompt(self) -> dict:
        """Generate advanced options prompt."""
        excluded_info = ""
        if self.collected_params.get('excluded_columns'):
            excluded_info = f"\n✅ **Excluded:** {', '.join(self.collected_params['excluded_columns'])}"
        
        message = f"""✅ **Target:** {self.collected_params['y_column'][0]} ({self.collected_params['task_types'][0]})
✅ **Output:** {self.collected_params['output_number']:,} synthetic samples{excluded_info}

 **Advanced Options (Optional)**

**Processing Tools:**
- Data cleaning and quality enhancement
- Missing data handling
- Correlation analysis
- Advanced synthesis algorithms

**Options:**
- Say "**default**" - Use optimal settings for your data (recommended)
- Say "**advanced**" - Customize processing tools
- Say "**ready**" - Start processing now

**What would you prefer?**"""

        buttons = [
            {
                "id": "default",
                "text": "Default (Recommended)",
                "value": "default",
                "recommended": True
            },
            {
                "id": "advanced",
                "text": "Advanced",
                "value": "advanced",
                "recommended": False
            },
            {
                "id": "ready",
                "text": "Ready",
                "value": "ready",
                "recommended": False
            }
        ]

        return {
            "message": message,
            "buttons": buttons,
            "button_type": "single_select",
            "allow_text_input": True
        }
    
    async def _handle_advanced_options_input(self, user_input: str, dataset: Dataset, user: User) -> str:
        """Handle advanced options input."""
        user_input_lower = user_input.lower().strip()
        
        # Set default tool configuration
        default_tools = {
            'enable_dtc': True,
            'enable_mdh': True,
            'enable_cds': True,
            'enable_dsm': True,
            'enable_dsg': True,
            'enable_anomaly_detection': dataset.info.null_ratio > 0.1,
            'enable_pdf_report': True,
            'mdh_mode': 0 if dataset.info.null_ratio < 0.3 else 1,
            'text_mode': 1 if dataset.get_text_columns() else 0,
            'text_cleaning': True
        }
        
        if any(word in user_input_lower for word in ['ready', 'start', 'process', 'go']):
            # Skip advanced options, go straight to validation
            self.collected_params.update(default_tools)
            self.current_state = ConfigurationState.VALIDATION
            return self._get_validation_prompt()
        elif 'advanced' in user_input_lower:
            # For now, just use defaults but acknowledge advanced request
            self.collected_params.update(default_tools)
            self.collected_params['enable_anomaly_detection'] = True  # Enable more features
            self.current_state = self.state_flow[self.current_state]
            return f"""✅ **Advanced processing enabled**

I've configured enhanced processing tools for optimal results.

{self._get_validation_prompt()}"""
        else:
            # Default configuration
            self.collected_params.update(default_tools)
            self.current_state = self.state_flow[self.current_state]
            return self._get_validation_prompt()
    
    def _get_validation_prompt(self) -> dict:
        """Generate final validation prompt."""
        excluded_info = ""
        if self.collected_params.get('excluded_columns'):
            excluded_info = f"\n• **Excluded columns:** {', '.join(self.collected_params['excluded_columns'])}"
        
        message = f"""🎉 **Configuration Complete - Ready for Processing!**

**📋 Your Configuration Summary:**
• **Target column:** {self.collected_params['y_column'][0]}
• **Task type:** {self.collected_params['task_types'][0]}
• **Output size:** {self.collected_params['output_number']:,} synthetic samples{excluded_info}
• **Processing:** Optimized for your dataset

**🚀 Ready to start processing?**
- Say "**start**" or "**begin**" - Start processing now ✨
- Say "**back**" - Modify any settings
- Say "**summary**" - Show detailed configuration

**Your synthetic data will be ready in 5-15 minutes!** ⏱️"""

        buttons = [
            {
                "id": "start",
                "text": "Start Processing",
                "value": "start",
                "recommended": True
            },
            {
                "id": "review",
                "text": "Review Settings",
                "value": "summary",
                "recommended": False
            },
            {
                "id": "back",
                "text": "Go Back",
                "value": "back",
                "recommended": False
            }
        ]

        return {
            "message": message,
            "buttons": buttons,
            "button_type": "single_select",
            "allow_text_input": True
        }
    
    async def _handle_validation_input(self, user_input: str) -> str:
        """Handle validation/final confirmation input."""
        user_input_lower = user_input.lower().strip()
        
        # === ENHANCED START COMMAND DETECTION LOGGING ===
        logger.info("=== START COMMAND DETECTION DEBUG ===")
        logger.info(f"Raw user input: '{user_input}'")
        logger.info(f"Processed input: '{user_input_lower}'")
        logger.info(f"Current state before processing: {self.current_state.value}")
        logger.info(f"Current collected_params: {self.collected_params}")
        
        # BUG FIX: Add logic for validation state transition to complete
        if self.current_state == ConfigurationState.VALIDATION:
            confirmation_words = ["ready", "start", "yes", "confirm", "run", "begin", "go", "process", "proceed", "continue"]
            
            if user_input_lower in confirmation_words:
                self.current_state = ConfigurationState.COMPLETE
                logger.info("Configuration confirmed → transitioning to COMPLETE state")
                logger.info(f"State after transition: {self.current_state.value}")
                logger.info(f"is_complete() result: {self.is_complete()}")
                logger.info("=== CONFIGURATION MARKED AS COMPLETE ===")
                
                return "✅ **Configuration confirmed! Starting processing...**"
        
        # Enhanced "start" detection with multiple patterns (legacy support)
        start_patterns = ['start', 'begin', 'go', 'process', 'yes', 'proceed', 'continue', 'ready', 'confirm', 'run']
        start_detected = any(word in user_input_lower for word in start_patterns)
        
        logger.info(f"Start patterns checked: {start_patterns}")
        logger.info(f"Start detected: {start_detected}")
        
        if start_detected:
            logger.info("=== START COMMAND CONFIRMED - TRANSITIONING TO COMPLETE ===")
            
            # CRITICAL: Mark configuration as complete
            self.current_state = ConfigurationState.COMPLETE
            
            logger.info(f"State after transition: {self.current_state.value}")
            logger.info(f"is_complete() result: {self.is_complete()}")
            logger.info(f"Final collected_params keys: {list(self.collected_params.keys())}")
            logger.info(f"Final collected_params values: {self.collected_params}")
            logger.info("=== CONFIGURATION MARKED AS COMPLETE ===")
            
            return "✅ **Configuration confirmed! Starting processing...**"
            
        elif 'back' in user_input_lower:
            logger.info("User requested to go back")
            return """🔄 **Modify Configuration**

To change settings, please restart the configuration process.
Current settings are saved and can be reused.

**Say "restart config" to modify settings or "start" to proceed.**"""
            
        elif 'summary' in user_input_lower:
            logger.info("User requested summary")
            return self._get_detailed_summary()
            
        else:
            logger.info("No recognized command - showing confirmation prompt")
            return f"""**Please confirm to start processing:**

- Say "**start**" - Begin processing with current settings
- Say "**back**" - Modify configuration
- Say "**summary**" - Show detailed settings

**Ready to start?**"""
    
    def _get_detailed_summary(self) -> str:
        """Get detailed configuration summary."""
        summary_parts = [
            "📋 **Detailed Configuration Summary**",
            "",
            f"**Dataset:** {self.progress_data['dataset'].info.filename}",
            f"**Input size:** {self.progress_data['dataset'].info.total_rows:,} rows",
            "",
            "**Processing Configuration:**",
            f"• Target column: {self.collected_params['y_column'][0]}",
            f"• Task type: {self.collected_params['task_types'][0]}",
            f"• Output size: {self.collected_params['output_number']:,} samples",
        ]
        
        if self.collected_params.get('excluded_columns'):
            summary_parts.append(f"• Excluded columns: {', '.join(self.collected_params['excluded_columns'])}")
        
        summary_parts.extend([
            "",
            "**Processing Tools:**",
            f"• Data cleaning: {'✅ Enabled' if self.collected_params.get('enable_anomaly_detection') else '❌ Disabled'}",
            f"• Missing data handling: {'✅ Enabled' if self.collected_params.get('enable_mdh') else '❌ Disabled'}",
            f"• Correlation analysis: {'✅ Enabled' if self.collected_params.get('enable_cds') else '❌ Disabled'}",
            f"• Advanced synthesis: {'✅ Enabled' if self.collected_params.get('enable_dsg') else '❌ Disabled'}",
            "",
            "**Say 'start' to begin processing!**"
        ])
        
        return "\n".join(summary_parts)
    
    def get_collected_parameters(self) -> Dict[str, Any]:
        """Get all collected parameters."""
        # === PARAMETER RETRIEVAL LOGGING ===
        logger.info("=== PARAMETER RETRIEVAL DEBUG ===")
        logger.info(f"get_collected_parameters() called")
        logger.info(f"Current state: {self.current_state.value if self.current_state else 'None'}")
        logger.info(f"is_complete(): {self.is_complete()}")
        logger.info(f"Collected params keys: {list(self.collected_params.keys())}")
        logger.info(f"Collected params: {self.collected_params}")
        logger.info("==================================")
        
        return self.collected_params.copy()
    
    def get_progress_info(self) -> Dict[str, Any]:
        """Get current progress information."""
        return {
            'current_state': self.current_state.value if self.current_state else None,
            'current_step': self.progress_data.get('current_step', 0),
            'total_steps': self.progress_data.get('total_steps', 4),
            'collected_params': self.collected_params
        }
    
    def is_complete(self) -> bool:
        """Check if configuration is complete."""
        is_complete_result = self.current_state == ConfigurationState.COMPLETE
        
        # === COMPLETION CHECK LOGGING ===
        logger.info("=== COMPLETION CHECK DEBUG ===")
        logger.info(f"is_complete() called")
        logger.info(f"Current state: {self.current_state.value if self.current_state else 'None'}")
        logger.info(f"ConfigurationState.COMPLETE: {ConfigurationState.COMPLETE.value}")
        logger.info(f"is_complete result: {is_complete_result}")
        logger.info("===============================")
        
        return is_complete_result
    
    async def validate_configuration(self, dataset: Dataset, user: User) -> Dict[str, Any]:
        """
        Validate the collected configuration parameters.
        
        Args:
            dataset: Dataset information
            user: User context
            
        Returns:
            Validation result dictionary
        """
        try:
            # Import ReadinessJudge here to avoid circular imports
            from agent.core.readiness_judge import ReadinessJudge
            
            # Create readiness judge and validate
            readiness_judge = ReadinessJudge(self.claude_client)
            validation_result = await readiness_judge.validate_configuration(
                self.collected_params, dataset, user.context.dict()
            )
            
            return {
                'is_valid': validation_result.is_ready,
                'message': self._format_validation_message(validation_result),
                'blocking_issues': [issue.message for issue in validation_result.blocking_issues],
                'warnings': [warning.message for warning in validation_result.warnings]
            }
            
        except Exception as e:
            logger.error(f"Configuration validation failed: {e}")
            return {
                'is_valid': False,
                'message': f"Validation error: {e}",
                'blocking_issues': [str(e)],
                'warnings': []
            }
    
    def _format_validation_message(self, validation_result) -> str:
        """Format validation result into user-friendly message."""
        if validation_result.is_ready:
            return "Configuration is valid and ready for processing!"
        
        issues = []
        if validation_result.blocking_issues:
            issues.extend([f"❌ {issue.message}" for issue in validation_result.blocking_issues])
        
        if validation_result.warnings:
            issues.extend([f"⚠️ {warning.message}" for warning in validation_result.warnings])
        
        return "\n".join(issues) if issues else "Configuration validation completed."
    
    def get_backend_parameters(self) -> Dict[str, Any]:
        """
        Convert collected parameters to backend-compatible format.
        
        Returns:
            Parameters formatted for backend processing
        """
        # Map ConfigurationFlow parameters to backend format
        backend_params = self.collected_params.copy()
        
        # Ensure required backend parameters are present
        if 'session_id' not in backend_params:
            import uuid
            backend_params['session_id'] = str(uuid.uuid4())
        
        # Set default tool configurations if not present
        default_tools = {
            'enable_dtc': True,
            'enable_mdh': True,
            'enable_cds': True,
            'enable_dsm': True,
            'enable_dsg': True,
            'enable_pdf_report': True,
            'enable_anomaly_detection': backend_params.get('enable_anomaly_detection', True),
            'enable_dor': False
        }
        
        for tool, default_value in default_tools.items():
            if tool not in backend_params:
                backend_params[tool] = default_value
        
        # Set processing defaults
        processing_defaults = {
            'dsm_similariyP': 0.0,
            'dsg_zscore_limit': '3'
        }
        
        for param, default_value in processing_defaults.items():
            if param not in backend_params:
                backend_params[param] = default_value
        
        # Set advanced parameters defaults directly since they are no longer user-configurable
        backend_params.setdefault('mdh_mode', 1)
        backend_params.setdefault('text_mode', 0)
        backend_params.setdefault('text_cleaning', True)
        
        return backend_params
    
    def save_state(self) -> Dict[str, Any]:
        """
        Save current configuration state for persistence.
        
        Returns:
            State dictionary for persistence
        """
        return {
            'current_state': self.current_state.value if self.current_state else None,
            'collected_params': self.collected_params,
            'progress_data': self.progress_data
        }
    
    def load_state(self, state: Dict[str, Any]):
        """
        Load configuration state from persistence.
        
        Args:
            state: State dictionary from persistence
        """
        try:
            if state.get('current_state'):
                self.current_state = ConfigurationState(state['current_state'])
            
            self.collected_params = state.get('collected_params', {})
            self.progress_data = state.get('progress_data', {})
            
        except (ValueError, KeyError) as e:
            logger.error(f"Error loading configuration state: {e}")
            # Reset to initial state on error
            self.current_state = ConfigurationState.TARGET_COLUMN
            self.collected_params = {}
            self.progress_data = {}
    
    def go_back(self) -> str:
        """
        Navigate back to previous configuration step.
        
        Returns:
            Message for previous step
        """
        # Define reverse flow
        reverse_flow = {
            ConfigurationState.TASK_TYPE: ConfigurationState.TARGET_COLUMN,
            ConfigurationState.OUTPUT_SIZE: ConfigurationState.TASK_TYPE,
            ConfigurationState.EXCLUDED_COLUMNS: ConfigurationState.OUTPUT_SIZE,
            ConfigurationState.VALIDATION: ConfigurationState.ANOMALY_DETECTION,
            ConfigurationState.COMPLETE: ConfigurationState.VALIDATION
        }
        
        if self.current_state in reverse_flow:
            previous_state = reverse_flow[self.current_state]
            self.current_state = previous_state
            
            # Clear parameters for current and future steps
            if previous_state == ConfigurationState.TARGET_COLUMN:
                self.collected_params.clear()
                self.progress_data['current_step'] = 1
                return self._get_target_column_prompt(self.progress_data.get('dataset'))
            elif previous_state == ConfigurationState.TASK_TYPE:
                # Keep target column, clear rest
                target = self.collected_params.get('y_column', [])
                self.collected_params = {'y_column': target}
                self.progress_data['current_step'] = 2
                col_info = None  # Would need to get from dataset
                return self._get_task_type_prompt(target[0] if target else 'target', col_info)
            # Add more back navigation cases as needed
            
        return "Cannot go back further. Currently at the first step."
    
    def reset_configuration(self) -> str:
        """
        Reset configuration to start over.
        
        Returns:
            Reset confirmation message
        """
        self.current_state = ConfigurationState.TARGET_COLUMN
        self.collected_params.clear()
        self.progress_data = {
            'dataset': self.progress_data.get('dataset'),
            'user': self.progress_data.get('user'),
            'total_steps': 6,
            'current_step': 1
        }
        
        if self.progress_data.get('dataset'):
            return f"""🔄 **Configuration Reset**

Starting fresh configuration for {self.progress_data['dataset'].info.filename}.

{self._get_target_column_prompt(self.progress_data['dataset'])}"""
        else:
            return "🔄 **Configuration Reset** - Ready to start configuration when dataset is available."
    
    def handle_error_recovery(self, error_type: str, user_input: str) -> str:
        """
        Handle error recovery scenarios.
        
        Args:
            error_type: Type of error encountered
            user_input: User's input that caused the error
            
        Returns:
            Error recovery guidance
        """
        if error_type == "invalid_column":
            available_columns = []
            if self.progress_data.get('dataset'):
                available_columns = [col.name for col in self.progress_data['dataset'].info.columns[:5]]
            
            return f"""❌ **Column Not Found**

I couldn't find that column in your dataset.

**Available columns:** {', '.join(available_columns)}{'...' if len(available_columns) == 5 else ''}

**Try again:** Say the exact column name or number (1-{len(self.progress_data.get('dataset', {}).info.columns) if self.progress_data.get('dataset') else '?'})"""
        
        elif error_type == "invalid_task_type":
            return f"""❌ **Invalid Task Type**

Please specify either:
- "**classification**" - for predicting categories
- "**regression**" - for predicting numbers
- "**yes**" - to confirm my recommendation

**Try again:** What type of prediction is this?"""
        
        elif error_type == "invalid_number":
            return f"""❌ **Invalid Number**

Please specify a valid number for output size.

**Examples:**
- "**1000**" - Generate 1,000 samples
- "**default**" - Use my recommendation
- "**same**" - Same size as original dataset

**Try again:** How many synthetic samples would you like?"""
        
        elif error_type == "validation_failed":
            return f"""❌ **Configuration Validation Failed**

There's an issue with your current configuration.

**Options:**
- Say "**back**" - Go to previous step
- Say "**reset**" - Start configuration over
- Say "**help**" - Get detailed guidance

**What would you like to do?**"""
        
        else:
            return f"""❌ **Unexpected Error**

I encountered an issue processing your input: "{user_input}"

**Recovery options:**
- Try rephrasing your response
- Say "**back**" to go to previous step
- Say "**reset**" to start over
- Say "**help**" for guidance

**What would you like to do?**"""
    
    def get_help_message(self, current_state: Optional[ConfigurationState] = None) -> str:
        """
        Get context-sensitive help message.
        
        Args:
            current_state: Current configuration state (uses self.current_state if None)
            
        Returns:
            Help message for current state
        """
        state = current_state or self.current_state
        
        if state == ConfigurationState.TARGET_COLUMN:
            return """❓ **Help: Target Column Selection**

**What I need:** The column you want to predict/generate synthetic data for.

**How to respond:**
- Say a **number** (1, 2, 3...) from the list above
- Say the **exact column name** (e.g., "Chance of Admit")
- Ask for **recommendations** if unsure

**Examples:**
- "1" (selects first column)
- "I want to predict sales"
- "Which column do you recommend?"

**What happens next:** I'll confirm the task type (classification vs regression)"""
        
        elif state == ConfigurationState.TASK_TYPE:
            return """❓ **Help: Task Type Confirmation**

**What I need:** Confirmation of whether this is classification or regression.

**Classification:** Predicting categories (High/Low, Yes/No, Product Types)
**Regression:** Predicting numbers (prices, scores, quantities)

**How to respond:**
- "**yes**" - Confirm my recommendation
- "**classification**" - Override to classification
- "**regression**" - Override to regression

**What happens next:** I'll ask about output size"""
        
        elif state == ConfigurationState.OUTPUT_SIZE:
            return """❓ **Help: Output Size Selection**

**What I need:** How many synthetic samples to generate.

**How to respond:**
- "**default**" - Use my smart recommendation
- Any **number** - "1000", "5000", etc.
- "**same**" - Same size as your original dataset

**Considerations:**
- More samples = more diversity but longer processing
- 2-5x your original size is usually optimal
- Minimum: 10 samples, Maximum: 1,000,000

**What happens next:** I'll ask about excluding columns"""
        
        elif state == ConfigurationState.EXCLUDED_COLUMNS:
            return """❓ **Help: Column Exclusions**

**What I need:** Any columns to exclude from processing (optional).

**How to respond:**
- "**none**" - Include all columns
- "**auto**" - Exclude ID columns I detected
- Column names - "exclude column1, column2"

**Why exclude columns:**
- ID columns (no predictive value)
- Sensitive information
- Irrelevant features

**What happens next:** I'll ask about advanced options"""
        
        elif state == ConfigurationState.ADVANCED_OPTIONS:
            return """❓ **Help: Advanced Options**

**What I need:** Processing preferences (optional).

**How to respond:**
- "**default**" - Use optimal settings (recommended)
- "**advanced**" - Enable enhanced features
- "**ready**" - Skip to final validation

**Advanced features include:**
- Enhanced data cleaning
- Advanced anomaly detection
- Optimized processing algorithms

**What happens next:** Final configuration validation"""
        
        elif state == ConfigurationState.VALIDATION:
            return """❓ **Help: Final Validation**

**What I need:** Confirmation to start processing.

**How to respond:**
- "**start**" or "**begin**" - Start processing
- "**back**" - Modify configuration
- "**summary**" - Show detailed settings

**What happens next:** Your job will be submitted for processing (5-15 minutes)"""
        
        else:
            return """❓ **General Help**

**Navigation commands:**
- "**back**" - Go to previous step
- "**reset**" - Start configuration over
- "**help**" - Get context-sensitive help
- "**summary**" - Show current configuration

**At any time, you can:**
- Ask questions about the process
- Request explanations
- Get recommendations

**Need specific help?** Tell me what you're trying to do!"""
    
    def get_configuration_summary(self) -> str:
        """
        Get a comprehensive summary of current configuration.
        
        Returns:
            Detailed configuration summary
        """
        if not self.collected_params:
            return "📋 **Configuration Summary**\n\nNo parameters configured yet. Start by selecting a target column."
        
        summary_parts = [
            "📋 **Current Configuration Summary**",
            "",
            f"**Progress:** Step {self.progress_data.get('current_step', 0)} of {self.progress_data.get('total_steps', 4)}"
        ]
        
        if self.progress_data.get('dataset'):
            summary_parts.extend([
                "",
                f"**Dataset:** {self.progress_data['dataset'].info.filename}",
                f"**Size:** {self.progress_data['dataset'].info.total_rows:,} rows × {self.progress_data['dataset'].info.total_columns} columns"
            ])
        
        summary_parts.append("\n**Configured Parameters:**")
        
        if self.collected_params.get('y_column'):
            summary_parts.append(f"✅ **Target column:** {', '.join(self.collected_params['y_column'])}")
        else:
            summary_parts.append("⏳ **Target column:** Not selected")
        
        if self.collected_params.get('task_types'):
            summary_parts.append(f"✅ **Task type:** {', '.join(self.collected_params['task_types'])}")
        else:
            summary_parts.append("⏳ **Task type:** Not confirmed")
        
        if 'output_number' in self.collected_params:
            summary_parts.append(f"✅ **Output size:** {self.collected_params['output_number']:,} samples")
        else:
            summary_parts.append("⏳ **Output size:** Not set")
        
        if 'excluded_columns' in self.collected_params:
            if self.collected_params['excluded_columns']:
                summary_parts.append(f"✅ **Excluded columns:** {', '.join(self.collected_params['excluded_columns'])}")
            else:
                summary_parts.append("✅ **Excluded columns:** None (all columns included)")
        else:
            summary_parts.append("⏳ **Excluded columns:** Not configured")
        
        # Show tool configuration if available
        tool_count = sum(1 for key in self.collected_params.keys() if key.startswith('enable_') and self.collected_params[key])
        if tool_count > 0:
            summary_parts.append(f"✅ **Processing tools:** {tool_count} tools enabled")
        
        summary_parts.extend([
            "",
            f"**Current state:** {self.current_state.value.replace('_', ' ').title() if self.current_state else 'Not started'}",
            f"**Completion:** {'✅ Ready for processing' if self.is_complete() else '⏳ In progress'}"
        ])
        
        return "\n".join(summary_parts)
    
    def get_debug_info(self) -> Dict[str, Any]:
        """
        Get comprehensive debug information about the configuration state.
        
        Returns:
            Debug information dictionary
        """
        return {
            'current_state': self.current_state.value if self.current_state else None,
            'collected_params': self.collected_params.copy(),
            'progress_data': self.progress_data.copy(),
            'is_complete': self.is_complete(),
            'parameter_count': len(self.collected_params),
            'required_params_present': {
                'y_column': 'y_column' in self.collected_params,
                'task_types': 'task_types' in self.collected_params,
                'output_number': 'output_number' in self.collected_params
            },
            'state_flow_position': {
                'current': self.current_state.value if self.current_state else None,
                'next': self.state_flow.get(self.current_state).value if self.current_state and self.current_state in self.state_flow else None
            }
        }
