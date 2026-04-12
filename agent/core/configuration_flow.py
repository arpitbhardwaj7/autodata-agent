"""
Configuration Flow Manager for Sequential Parameter Collection.
Implements a state machine approach for user-friendly one-by-one parameter collection.

New states added:
  PRESET_PROFILE   — step 1: quick-start presets
  MEDIA_FILES      — step 6 (conditional): image + audio upload
  TOOL_SELECTOR    — step 9: tool + output file selection
  INSTRUCTIONS     — step 11: free-text prompt/instructions field

Enhancements:
  TARGET_COLUMN  — now multi-select
  TASK_TYPE      — per-column loop for multi-target
  ADVANCED_OPTIONS — each of 4 params asked individually
  VALIDATION     — full summary including all new params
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
    PRESET_PROFILE = "preset_profile"
    TARGET_COLUMN = "target_column"
    TASK_TYPE = "task_type"
    OUTPUT_SIZE = "output_size"
    EXCLUDED_COLUMNS = "excluded_columns"
    MEDIA_FILES = "media_files"
    COMPLETION_VALIDATION = "completion_validation"
    ANOMALY_DETECTION = "anomaly_detection"
    TOOL_SELECTOR = "tool_selector"
    ADVANCED_OPTIONS = "advanced_options"
    INSTRUCTIONS = "instructions"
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
        ],
    }

    ANOMALY_RECOMMENDED = {
        "currency_conversion", "numeric_range_conversion", "datetime_conversion",
        "whitespace_cleaning", "boolean_normalization",
        "textual_numeric_conversion", "ordinal_detection", "spelling_error_detection",
    }

    ALL_ANOMALY_OPS = {
        "currency_conversion", "numeric_range_conversion", "datetime_conversion",
        "whitespace_cleaning", "boolean_normalization",
        "textual_numeric_conversion", "ordinal_detection", "spelling_error_detection",
        "unit_standardization", "data_type_consistency",
        "phone_area_code_extraction", "email_domain_extraction",
        "special_character_analysis", "temporal_feature_extraction",
    }

    # Preset profiles — pre-fill tools, anomaly and advanced params
    PRESET_PROFILES = {
        "classification_quickstart": {
            "name": "Classification Quickstart",
            "description": "Balanced defaults optimised for classification tasks",
            "tools": {
                "enable_dtc": True, "enable_mdh": True, "enable_cds": True,
                "enable_dsm": True, "enable_dsg": True, "enable_dor": False,
                "enable_anomaly_detection": True,
            },
            "anomaly_ops": "recommended",
            "advanced": {"mdh_mode": 1, "zscore_limit": "3", "dsg_mode": "copula", "dsm_similariyP": 0.0},
        },
        "regression_quickstart": {
            "name": "Regression Quickstart",
            "description": "Optimised defaults for regression / numeric prediction tasks",
            "tools": {
                "enable_dtc": True, "enable_mdh": True, "enable_cds": True,
                "enable_dsm": True, "enable_dsg": True, "enable_dor": True,
                "enable_anomaly_detection": True,
            },
            "anomaly_ops": "recommended",
            "advanced": {"mdh_mode": 1, "zscore_limit": "3", "dsg_mode": "copula", "dsm_similariyP": 0.0},
        },
        "anomaly_focus": {
            "name": "Anomaly Focus",
            "description": "All 14 anomaly operations enabled, minimal synthesis",
            "tools": {
                "enable_dtc": True, "enable_mdh": True, "enable_cds": False,
                "enable_dsm": False, "enable_dsg": True, "enable_dor": True,
                "enable_anomaly_detection": True,
            },
            "anomaly_ops": "all",
            "advanced": {"mdh_mode": 1, "zscore_limit": "2.5", "dsg_mode": "copula", "dsm_similariyP": 0.0},
        },
        "data_cleaning_only": {
            "name": "Data Cleaning Only",
            "description": "Focus on cleaning and anomaly detection, synthesis disabled",
            "tools": {
                "enable_dtc": True, "enable_mdh": True, "enable_cds": True,
                "enable_dsm": False, "enable_dsg": False, "enable_dor": True,
                "enable_anomaly_detection": True,
            },
            "anomaly_ops": "recommended",
            "advanced": {"mdh_mode": 2, "zscore_limit": "3", "dsg_mode": "copula", "dsm_similariyP": 0.0},
        },
    }

    # Full ordered state flow (MEDIA_FILES is skipped when no media detected)
    STATE_ORDER = [
        ConfigurationState.PRESET_PROFILE,
        ConfigurationState.TARGET_COLUMN,
        ConfigurationState.TASK_TYPE,
        ConfigurationState.OUTPUT_SIZE,
        ConfigurationState.EXCLUDED_COLUMNS,
        ConfigurationState.MEDIA_FILES,
        ConfigurationState.COMPLETION_VALIDATION,
        ConfigurationState.ANOMALY_DETECTION,
        ConfigurationState.TOOL_SELECTOR,
        ConfigurationState.ADVANCED_OPTIONS,
        ConfigurationState.INSTRUCTIONS,
        ConfigurationState.VALIDATION,
        ConfigurationState.COMPLETE,
    ]

    def __init__(self, claude_client: ClaudeClient):
        self.claude_client = claude_client
        self.current_state: Optional[ConfigurationState] = None
        self.collected_params: Dict[str, Any] = {}
        self.progress_data: Dict[str, Any] = {}

    # ------------------------------------------------------------------ helpers

    def _get_step_header(self) -> str:
        step_map = {
            ConfigurationState.PRESET_PROFILE: (1, 11),
            ConfigurationState.TARGET_COLUMN: (2, 11),
            ConfigurationState.TASK_TYPE: (3, 11),
            ConfigurationState.OUTPUT_SIZE: (4, 11),
            ConfigurationState.EXCLUDED_COLUMNS: (5, 11),
            ConfigurationState.MEDIA_FILES: (6, 11),
            ConfigurationState.COMPLETION_VALIDATION: (7, 11),
            ConfigurationState.ANOMALY_DETECTION: (8, 11),
            ConfigurationState.TOOL_SELECTOR: (9, 11),
            ConfigurationState.ADVANCED_OPTIONS: (10, 11),
            ConfigurationState.INSTRUCTIONS: (11, 11),
        }
        current, total = step_map.get(self.current_state, (0, 11))
        return f"**Step {current} of {total}**"

    def _build_anomaly_params(self, enabled_set: set) -> dict:
        result = {}
        for group_params in self.ANOMALY_PARAM_GROUPS.values():
            for key, _label in group_params:
                result[key] = key in enabled_set
        return result

    def _detect_media(self, dataset: Dataset) -> Tuple[List[str], List[str]]:
        """Return (image_cols, audio_cols) detected in dataset."""
        image_cols: List[str] = []
        audio_cols: List[str] = []
        image_keywords = ["image", "img", "photo", "picture", "thumbnail"]
        audio_keywords = ["audio", "sound", "music", "wav", "mp3", "voice"]

        for col in dataset.info.columns:
            lower = col.name.lower()
            if any(k in lower for k in image_keywords):
                image_cols.append(col.name)
            elif any(k in lower for k in audio_keywords):
                audio_cols.append(col.name)

        # Also honour dataset.info.media_columns if populated
        if dataset.info.has_media_columns and dataset.info.media_columns:
            for col_name in dataset.info.media_columns:
                lower = col_name.lower()
                if any(k in lower for k in image_keywords) and col_name not in image_cols:
                    image_cols.append(col_name)
                elif any(k in lower for k in audio_keywords) and col_name not in audio_cols:
                    audio_cols.append(col_name)

        return image_cols, audio_cols

    def _apply_preset(self, preset_key: str):
        """Apply a preset profile to collected_params."""
        preset = self.PRESET_PROFILES[preset_key]
        self.collected_params["preset_profile"] = preset_key
        for k, v in preset["tools"].items():
            self.collected_params[k] = v
        for k, v in preset["advanced"].items():
            self.collected_params[k] = v

        if preset["anomaly_ops"] == "all":
            ops = self.ALL_ANOMALY_OPS
        else:
            ops = self.ANOMALY_RECOMMENDED
        self.collected_params["enable_anomaly_detection"] = True
        self.collected_params["anomaly_params"] = self._build_anomaly_params(ops)

    def _skip_media(self) -> bool:
        return (
            not self.progress_data.get("detected_image_cols")
            and not self.progress_data.get("detected_audio_cols")
        )

    # ---------------------------------------------------------------- lifecycle

    def start_configuration(self, dataset: Dataset, user: User) -> dict:
        self.current_state = ConfigurationState.PRESET_PROFILE
        img_cols, aud_cols = self._detect_media(dataset)
        self.progress_data = {
            "dataset": dataset,
            "user": user,
            "total_steps": 11,
            "current_step": 1,
            "detected_image_cols": img_cols,
            "detected_audio_cols": aud_cols,
        }
        return self._get_preset_profile_prompt(dataset)

    def get_response_message(self, response) -> str:
        if isinstance(response, dict):
            return response.get("message", "")
        return str(response)

    async def handle_user_input(
        self, user_input: str, dataset: Dataset, user: User
    ) -> Tuple[dict, bool]:
        if not self.current_state:
            return "❌ Configuration not started. Please restart.", False

        logger.info(f"=== CONFIG STATE={self.current_state.value} | input='{user_input}' ===")
        logger.info(f"Collected param keys: {list(self.collected_params.keys())}")

        try:
            state = self.current_state
            if state == ConfigurationState.PRESET_PROFILE:
                response = await self._handle_preset_profile_input(user_input, dataset)
            elif state == ConfigurationState.TARGET_COLUMN:
                response = await self._handle_target_column_input(user_input, dataset)
            elif state == ConfigurationState.TASK_TYPE:
                response = await self._handle_task_type_input(user_input, dataset)
            elif state == ConfigurationState.OUTPUT_SIZE:
                response = await self._handle_output_size_input(user_input, dataset)
            elif state == ConfigurationState.EXCLUDED_COLUMNS:
                response = await self._handle_excluded_columns_input(user_input, dataset)
            elif state == ConfigurationState.MEDIA_FILES:
                response = await self._handle_media_files_input(user_input, dataset)
            elif state == ConfigurationState.COMPLETION_VALIDATION:
                response = await self._handle_completion_validation_input(user_input, dataset, user)
            elif state == ConfigurationState.ANOMALY_DETECTION:
                response = await self._handle_anomaly_detection_input(user_input, dataset, user)
            elif state == ConfigurationState.TOOL_SELECTOR:
                response = await self._handle_tool_selector_input(user_input, dataset)
            elif state == ConfigurationState.ADVANCED_OPTIONS:
                response = await self._handle_advanced_options_input(user_input, dataset, user)
            elif state == ConfigurationState.INSTRUCTIONS:
                response = await self._handle_instructions_input(user_input, dataset)
            elif state == ConfigurationState.VALIDATION:
                response = await self._handle_validation_input(user_input)
            else:
                response = {"message": "✅ Configuration complete!", "buttons": [], "button_type": "none", "allow_text_input": False}

            is_complete = self.current_state == ConfigurationState.COMPLETE
            logger.info(f"New state={self.current_state.value} | complete={is_complete}")
            return response, is_complete

        except Exception as e:
            logger.error(f"Error in configuration flow: {e}", exc_info=True)
            return {"message": f"❌ Error: {e}. Please try again.", "buttons": [], "button_type": "single_select", "allow_text_input": True}, False

    # ================================================================
    # STEP 1 — PRESET PROFILE
    # ================================================================

    def _get_preset_profile_prompt(self, dataset: Dataset) -> dict:
        img_cols = self.progress_data.get("detected_image_cols", [])
        aud_cols = self.progress_data.get("detected_audio_cols", [])
        media_note = ""
        if img_cols:
            media_note += f"\n📸 Image columns detected: {', '.join(img_cols)}"
        if aud_cols:
            media_note += f"\n🔊 Audio columns detected: {', '.join(aud_cols)}"

        return {
            "message": (
                f"{self._get_step_header()}: Quick Start\n\n"
                f"**Dataset:** {dataset.info.filename} "
                f"({dataset.info.total_rows:,} rows × {dataset.info.total_columns} columns){media_note}\n\n"
                "Would you like to start from a **preset profile** or configure from scratch?\n\n"
                "Presets pre-fill tool selection, anomaly detection and advanced settings — "
                "you can still adjust anything as we go."
            ),
            "buttons": [
                {"id": "preset_cls", "text": "Classification Quickstart", "value": "classification_quickstart", "recommended": False},
                {"id": "preset_reg", "text": "Regression Quickstart", "value": "regression_quickstart", "recommended": False},
                {"id": "preset_anomaly", "text": "Anomaly Focus", "value": "anomaly_focus", "recommended": False},
                {"id": "preset_clean", "text": "Data Cleaning Only", "value": "data_cleaning_only", "recommended": False},
                {"id": "preset_scratch", "text": "Configure from Scratch", "value": "scratch", "recommended": True},
            ],
            "button_type": "single_select",
            "allow_text_input": True,
        }

    async def _handle_preset_profile_input(self, user_input: str, dataset: Dataset) -> dict:
        value = user_input.lower().strip()
        matched = None
        for key, preset in self.PRESET_PROFILES.items():
            if key in value or preset["name"].lower() in value:
                matched = key
                break

        if matched:
            self._apply_preset(matched)
            confirm = f"✅ **{self.PRESET_PROFILES[matched]['name']}** applied — {self.PRESET_PROFILES[matched]['description']}.\nYou can adjust any setting as we go.\n\n"
        else:
            self.collected_params["preset_profile"] = "scratch"
            confirm = "✅ Configuring from scratch.\n\n"

        self.current_state = ConfigurationState.TARGET_COLUMN
        self.progress_data["current_step"] = 2
        prompt = self._get_target_column_prompt(dataset)
        prompt["message"] = confirm + prompt["message"]
        return prompt

    # ================================================================
    # STEP 2 — TARGET COLUMN(S) — multi-select
    # ================================================================

    def _get_target_column_prompt(self, dataset: Dataset) -> dict:
        buttons = []
        for i, col in enumerate(dataset.info.columns[:12]):
            buttons.append({
                "id": f"col_{i}",
                "text": f"{col.name} ({col.data_type}) — {col.unique_count} unique",
                "value": col.name,
                "recommended": col.is_target_candidate,
            })

        return {
            "message": (
                f"{self._get_step_header()}: Target Column(s)\n"
                "💚 Green = recommended based on your data.\n\n"
                "**Which column(s) would you like to predict?**\n"
                "You can select **one or more** targets.\n\n"
                "- Click buttons, or type names separated by commas\n"
                "- Example: `churn_label` or `churn_label, revenue`"
            ),
            "buttons": buttons,
            "button_type": "multi_select",
            "allow_text_input": True,
        }

    async def _handle_target_column_input(self, user_input: str, dataset: Dataset) -> dict:
        user_input = user_input.strip()
        all_cols = dataset.info.columns
        selected: List[str] = []

        logger.info(f"Target column input: '{user_input}'")

        if user_input == "__multi_select__":
            pending = self.progress_data.get("pending_targets", [])
            selected = [c for c in pending if any(col.name == c for col in all_cols)]
        else:
            parts = [p.strip() for p in user_input.replace(";", ",").split(",")]
            for part in parts:
                if not part:
                    continue
                if part.isdigit():
                    idx = int(part) - 1
                    if 0 <= idx < len(all_cols):
                        selected.append(all_cols[idx].name)
                    continue
                for col in all_cols:
                    if col.name.lower() == part.lower() or part.lower() in col.name.lower():
                        if col.name not in selected:
                            selected.append(col.name)
                        break

        if not selected:
            col_list = ", ".join(f"{i+1}. {c.name}" for i, c in enumerate(all_cols[:8]))
            extra = "..." if len(all_cols) > 8 else ""
            return {
                "message": (
                    f"❌ **Column not found.**\n\n"
                    f"Available: {col_list}{extra}\n\n"
                    "Say a number, column name, or comma-separated names for multiple targets."
                ),
                "buttons": [],
                "button_type": "single_select",
                "allow_text_input": True,
            }

        self.collected_params["y_column"] = selected
        self.collected_params["task_types"] = []
        self.progress_data["current_step"] = 3
        self.current_state = ConfigurationState.TASK_TYPE

        logger.info(f"Selected targets: {selected}")
        return self._get_task_type_prompt(dataset)

    # ================================================================
    # STEP 3 — TASK TYPE (all columns in one message)
    # ================================================================

    def _infer_task_type(self, col_name: str, dataset: Dataset) -> str:
        """Infer classification or regression for a single column."""
        col_info = next((c for c in dataset.info.columns if c.name == col_name), None)
        if col_info and col_info.data_type == "numeric" and (col_info.unique_count or 0) > 20:
            return "regression"
        return "classification"

    def _get_task_type_prompt(self, dataset: Dataset) -> dict:
        """Show all target columns and their inferred task types in one message."""
        targets = self.collected_params["y_column"]

        lines = []
        confirm_parts = []
        for i, col_name in enumerate(targets):
            inferred = self._infer_task_type(col_name, dataset)
            self.progress_data[f"inferred_type_{i}"] = inferred
            col_info = next((c for c in dataset.info.columns if c.name == col_name), None)
            unique_hint = f"{col_info.unique_count} unique values" if col_info and col_info.unique_count else ""
            hint = f" — {unique_hint}" if unique_hint else ""
            lines.append(f"  **{i + 1}. {col_name}**{hint} → **{inferred.title()}**")
            confirm_parts.append(inferred.title())

        col_block = "\n".join(lines)
        confirm_label = "Confirm All — " + ", ".join(confirm_parts)

        correction_example = ""
        if len(targets) > 1:
            correction_example = (
                "\n\nTo correct any, say e.g. `2: regression` or `revenue: classification`"
            )

        return {
            "message": (
                f"✅ **Targets selected:** {', '.join(targets)}\n\n"
                f"{self._get_step_header()}: Task Type\n\n"
                f"Here are my recommendations:\n{col_block}\n\n"
                "- **Classification:** predicting categories (Yes/No, Tier, Label)\n"
                "- **Regression:** predicting numbers (price, score, percentage)\n\n"
                f"Say **confirm** to accept all, or specify any corrections."
                f"{correction_example}"
            ),
            "buttons": [
                {"id": "confirm_all", "text": confirm_label, "value": "confirm", "recommended": True},
            ],
            "button_type": "single_select",
            "allow_text_input": True,
        }

    async def _handle_task_type_input(self, user_input: str, dataset: Dataset) -> dict:
        value = user_input.lower().strip()
        targets = self.collected_params.get("y_column", [])

        confirm_words = ["yes", "confirm", "correct", "right", "ok", "yep", "sure", "all good", "looks good"]

        # ── Pending-confirmation sub-state ──────────────────────────────────────
        # When Claude has interpreted a free-text correction we show the user what
        # was understood and wait for an explicit confirm / re-do before committing.
        if self.progress_data.get("awaiting_task_type_confirm"):
            if any(w in value for w in confirm_words):
                # User confirmed — commit the pending types
                task_types = self.progress_data.pop("pending_task_types")
                self.progress_data.pop("awaiting_task_type_confirm", None)
                self.collected_params["task_types"] = task_types
                self.progress_data["current_step"] = 4
                self.current_state = ConfigurationState.OUTPUT_SIZE
                return self._get_output_size_prompt(dataset)
            else:
                # User wants to correct again — clear pending state and re-show prompt
                self.progress_data.pop("pending_task_types", None)
                self.progress_data.pop("awaiting_task_type_confirm", None)
                return self._get_task_type_prompt(dataset)
        # ────────────────────────────────────────────────────────────────────────

        # Build the inferred defaults
        task_types = [
            self.progress_data.get(f"inferred_type_{i}", self._infer_task_type(col, dataset))
            for i, col in enumerate(targets)
        ]

        if any(w in value for w in confirm_words):
            # User confirmed the displayed inferred types — commit directly
            pass
        else:
            # Claude interprets the free-text correction via tool use
            corrected = await self._parse_task_type_corrections(user_input, targets, task_types)

            if corrected != task_types:
                # Show the user what Claude understood and ask them to confirm
                lines = [
                    f"  **{col}** → **{t.title()}**"
                    for col, t in zip(targets, corrected)
                ]
                self.progress_data["pending_task_types"] = corrected
                self.progress_data["awaiting_task_type_confirm"] = True
                return {
                    "message": (
                        "Here's what I understood from your correction:\n\n"
                        + "\n".join(lines)
                        + "\n\nShall I proceed with these, or would you like to adjust again?"
                    ),
                    "buttons": [
                        {"id": "confirm_types", "text": "Yes, proceed", "value": "confirm", "recommended": True},
                        {"id": "redo_types", "text": "Let me correct again", "value": "redo", "recommended": False},
                    ],
                    "button_type": "single_select",
                    "allow_text_input": True,
                }
            # Corrections matched inferred — no visible change, no need to confirm
            task_types = corrected

        self.collected_params["task_types"] = task_types
        self.progress_data["current_step"] = 4
        self.current_state = ConfigurationState.OUTPUT_SIZE
        return self._get_output_size_prompt(dataset)

    async def _parse_task_type_corrections(
        self, user_input: str, targets: List[str], current_types: List[str]
    ) -> List[str]:
        """
        Use Claude tool use to interpret a free-text task-type correction.
        The tool schema enforces valid values, so no regex or JSON parsing is needed.
        Falls back to current_types unchanged if the call fails.
        """
        column_lines = "\n".join(
            f"  {i+1}. {col} — currently: {t}"
            for i, (col, t) in enumerate(zip(targets, current_types))
        )

        prompt = (
            "The user was shown target columns with inferred task types and asked to confirm "
            "or correct them.\n\n"
            f"Columns and their current task types:\n{column_lines}\n\n"
            f"The user replied: \"{user_input}\"\n\n"
            "Apply any corrections the user requested. If a column's type is ambiguous or "
            "the user didn't mention it, keep the current type."
        )

        try:
            result = await self.claude_client.call_with_tool(
                prompt,
                tool_name="update_task_types",
                tool_description=(
                    "Set the final task type for each target column in order. "
                    "Use 'classification' for categorical targets and 'regression' for numeric ones."
                ),
                tool_schema={
                    "type": "object",
                    "properties": {
                        "task_types": {
                            "type": "array",
                            "description": (
                                f"Task type for each of the {len(targets)} target columns, "
                                "in the same order they were listed"
                            ),
                            "items": {
                                "type": "string",
                                "enum": ["classification", "regression"],
                            },
                            "minItems": len(targets),
                            "maxItems": len(targets),
                        }
                    },
                    "required": ["task_types"],
                },
                max_tokens=200,
            )
            parsed = result["task_types"]
            if len(parsed) == len(targets):
                logger.info(f"Tool-based task type corrections: {parsed}")
                return parsed
            raise ValueError(f"Returned {len(parsed)} types for {len(targets)} targets")
        except Exception as e:
            logger.warning(f"_parse_task_type_corrections tool call failed ({e}), keeping inferred types")
            return current_types

    # ================================================================
    # STEP 4 — OUTPUT SIZE
    # ================================================================

    def _get_output_size_prompt(self, dataset: Dataset) -> dict:
        targets_str = ", ".join(
            f"{c} ({t})" for c, t in zip(
                self.collected_params["y_column"], self.collected_params["task_types"]
            )
        )
        return {
            "message": (
                f"✅ **Targets:** {targets_str}\n\n"
                f"{self._get_step_header()}: Output Size\n\n"
                "How many synthetic rows would you like to generate?"
            ),
            "buttons": [
                {"id": "500", "text": "500", "value": "500", "recommended": False},
                {"id": "1000", "text": "1,000", "value": "1000", "recommended": False},
                {"id": "5000", "text": "5,000", "value": "5000", "recommended": False},
                {"id": "10000", "text": "10,000", "value": "10000", "recommended": False},
            ],
            "button_type": "single_select",
            "allow_text_input": True,
        }

    async def _handle_output_size_input(self, user_input: str, dataset: Dataset) -> dict:
        import re
        numbers = re.findall(r"\d+", user_input.replace(",", ""))
        if not numbers:
            return {"message": "❌ Please specify a number. Example: 1000 or 5000", "buttons": [], "button_type": "single_select", "allow_text_input": True}

        size = int(numbers[0])
        if size < 10:
            return {"message": "❌ Minimum: 10 rows.", "buttons": [], "button_type": "single_select", "allow_text_input": True}
        if size > 1_000_000:
            return {"message": "❌ Maximum: 1,000,000 rows.", "buttons": [], "button_type": "single_select", "allow_text_input": True}

        self.collected_params["output_number"] = size
        self.progress_data["current_step"] = 5
        self.current_state = ConfigurationState.EXCLUDED_COLUMNS
        return self._get_excluded_columns_prompt(dataset)

    # ================================================================
    # STEP 5 — EXCLUDED COLUMNS
    # ================================================================

    def _get_excluded_columns_prompt(self, dataset: Dataset) -> dict:
        targets = self.collected_params.get("y_column", [])
        suggested = [
            col.name for col in dataset.info.columns
            if any(k in col.name.lower() for k in ["id", "index", "key", "uuid"])
            and col.unique_count == dataset.info.total_rows
        ]
        self.progress_data["suggested_exclusions"] = suggested

        buttons = [
            {
                "id": f"excl_{col.name.replace(' ', '_').lower()}",
                "text": f"{col.name} ({col.data_type})",
                "value": col.name,
                "recommended": col.name in suggested,
            }
            for col in dataset.info.columns if col.name not in targets
        ]

        if suggested:
            msg = (
                f"{self._get_step_header()}: Excluded Columns\n\n"
                f"I detected these ID-like columns that should likely be excluded:\n"
                f"**{', '.join(suggested)}**\n\n"
                '- "**auto**" — exclude detected ID columns ✨\n'
                '- "**none**" — include all columns\n'
                "- Or select specific columns above"
            )
        else:
            msg = (
                f"{self._get_step_header()}: Excluded Columns\n\n"
                "All columns look useful for prediction.\n\n"
                '- "**none**" — include all columns (recommended) ✨\n'
                "- Or select specific columns to exclude"
            )

        return {"message": msg, "buttons": buttons, "button_type": "multi_select", "allow_text_input": True}

    async def _handle_excluded_columns_input(self, user_input: str, dataset: Dataset) -> dict:
        lower = user_input.lower().strip()
        suggested = self.progress_data.get("suggested_exclusions", [])
        excluded: List[str] = []

        if user_input == "__multi_select__":
            excluded = self.progress_data.get("pending_exclusions", [])
        elif any(w in lower for w in ["none", "no", "all", "include", "skip"]):
            excluded = []
        elif lower == "auto" and suggested:
            excluded = suggested
        else:
            for col in dataset.info.columns:
                if col.name.lower() in lower:
                    excluded.append(col.name)

        self.collected_params["excluded_columns"] = excluded
        self.progress_data["current_step"] = 6

        if not self._skip_media():
            self.current_state = ConfigurationState.MEDIA_FILES
            return self._get_media_files_prompt(dataset)

        self.current_state = ConfigurationState.COMPLETION_VALIDATION
        return self._get_completion_validation_prompt()

    # ================================================================
    # STEP 6 — MEDIA FILES (conditional: image + audio)
    # ================================================================

    def _get_media_files_prompt(self, dataset: Dataset) -> dict:
        image_cols = self.progress_data.get("detected_image_cols", [])
        audio_cols = self.progress_data.get("detected_audio_cols", [])
        media_sub = self.progress_data.get("media_sub_state")

        if not media_sub:
            # Decide which to ask first
            media_sub = "image" if image_cols else "audio"
            self.progress_data["media_sub_state"] = media_sub

        if media_sub == "image":
            return {
                "message": (
                    f"{self._get_step_header()}: Image Files\n\n"
                    f"I detected {len(image_cols)} column(s) with image file path references:\n"
                    f"**{', '.join(image_cols)}**\n\n"
                    "Would you like to enable **image processing**?\n"
                    "If yes, upload the image files and choose a processing level."
                ),
                "buttons": [
                    {"id": "img_yes", "text": "Yes — enable image processing", "value": "yes", "recommended": False},
                    {"id": "img_no", "text": "No — skip images", "value": "no", "recommended": True},
                ],
                "button_type": "single_select",
                "allow_text_input": True,
            }
        else:
            return {
                "message": (
                    f"{self._get_step_header()}: Audio Files\n\n"
                    f"I detected {len(audio_cols)} column(s) with audio file path references:\n"
                    f"**{', '.join(audio_cols)}**\n\n"
                    "Would you like to enable **audio processing**?\n"
                    "If yes, upload the audio files (WAV, MP3, OGG, FLAC, AAC, M4A, WMA) and choose a processing level."
                ),
                "buttons": [
                    {"id": "aud_yes", "text": "Yes — enable audio processing", "value": "yes", "recommended": False},
                    {"id": "aud_no", "text": "No — skip audio", "value": "no", "recommended": True},
                ],
                "button_type": "single_select",
                "allow_text_input": True,
            }

    async def _handle_media_files_input(self, user_input: str, dataset: Dataset) -> dict:
        value = user_input.lower().strip()
        media_sub = self.progress_data.get("media_sub_state", "image")
        image_cols = self.progress_data.get("detected_image_cols", [])
        audio_cols = self.progress_data.get("detected_audio_cols", [])
        level_sub = self.progress_data.get("media_level_sub_state")

        # Sub-state: user is choosing processing level
        if level_sub:
            if "basic" in value or value == "1":
                level = 1
            elif "advanced" in value or value == "3":
                level = 3
            else:
                level = 2  # Standard

            if level_sub == "image_level":
                self.collected_params["image_mode"] = level
                self.collected_params["image_columns"] = image_cols
                self.progress_data.pop("media_level_sub_state", None)
                if audio_cols:
                    self.progress_data["media_sub_state"] = "audio"
                    return self._get_media_files_prompt(dataset)
            else:  # audio_level
                self.collected_params["audio_mode"] = level
                self.collected_params["audio_columns"] = audio_cols
                self.progress_data.pop("media_level_sub_state", None)

            self.current_state = ConfigurationState.COMPLETION_VALIDATION
            return self._get_completion_validation_prompt()

        # Top-level yes/no
        enabled = value in ("yes", "y", "enable", "yeah", "yep")

        if enabled:
            level_key = "image_level" if media_sub == "image" else "audio_level"
            self.progress_data["media_level_sub_state"] = level_key
            media_type = "Image" if media_sub == "image" else "Audio"
            return {
                "message": (
                    f"✅ {media_type} processing enabled.\n\n"
                    "**Processing level?**\n"
                    "- Basic: faster, lower quality\n"
                    "- Standard: balanced\n"
                    "- Advanced: slower, highest quality"
                ),
                "buttons": [
                    {"id": "basic", "text": "Basic", "value": "basic", "recommended": False},
                    {"id": "standard", "text": "Standard", "value": "standard", "recommended": True},
                    {"id": "advanced", "text": "Advanced", "value": "advanced", "recommended": False},
                ],
                "button_type": "single_select",
                "allow_text_input": True,
            }
        else:
            # Skipped
            if media_sub == "image":
                self.collected_params["image_mode"] = 0
                self.collected_params["image_columns"] = []
                if audio_cols:
                    self.progress_data["media_sub_state"] = "audio"
                    return self._get_media_files_prompt(dataset)
            else:
                self.collected_params["audio_mode"] = 0
                self.collected_params["audio_columns"] = []

            self.current_state = ConfigurationState.COMPLETION_VALIDATION
            return self._get_completion_validation_prompt()

    # ================================================================
    # STEP 7 — COMPLETION & VALIDATION (unchanged logic)
    # ================================================================

    def _get_completion_validation_prompt(self) -> dict:
        return {
            "message": (
                f"{self._get_step_header()}: Dataset Completion & Validation\n\n"
                "⚗️ Experimental Feature — Stable release coming in a future update.\n\n"
                "💳 Not free — Credits will be deducted for each cell processed. Not available on the free tier.\n\n"
                "What it does:\n"
                "• Completion: Searches for and fills missing data cells\n"
                "• Validation: Checks whether existing values are accurate\n\n"
                "⚠️ Recommendation: Skip unless you have credits and specifically need it."
            ),
            "buttons": [
                {"id": "cv_skip", "text": "Skip — Recommended", "value": "skip", "recommended": True},
                {"id": "cv_both", "text": "Enable Both (Uses Credits)", "value": "both", "recommended": False},
                {"id": "cv_comp", "text": "Completion Only (Uses Credits)", "value": "completion_only", "recommended": False},
                {"id": "cv_val", "text": "Validation Only (Uses Credits)", "value": "validation_only", "recommended": False},
            ],
            "button_type": "single_select",
            "allow_text_input": True,
        }

    async def _handle_completion_validation_input(self, user_input: str, dataset: Dataset, user: User) -> dict:
        value = user_input.lower().strip()
        cv_sub = self.progress_data.get("cv_sub_state")

        def _to_anomaly(prefix=""):
            self.current_state = ConfigurationState.ANOMALY_DETECTION
            p = self._get_anomaly_detection_prompt()
            if prefix:
                p["message"] = prefix + p["message"]
            return p

        if not cv_sub:
            if value == "skip":
                self.collected_params.update({
                    "enable_completion": False, "enable_validation": False,
                    "completion_params": {"enabled": False},
                    "validation_params": {"enabled": False},
                })
                return _to_anomaly("✅ Skipped — no credits used.\n\n")

            if value in ("both", "completion_only", "validation_only"):
                self.progress_data["cv_choice"] = value
                self.progress_data["cv_sub_state"] = "awaiting_confirmation"
                return {
                    "message": "⚠️ Paid Feature Confirmation\n\nThis will use credits from your account. Are you sure?",
                    "buttons": [
                        {"id": "cv_back", "text": "Go back, skip instead", "value": "skip", "recommended": True},
                        {"id": "cv_confirm", "text": "Yes, I have credits — proceed", "value": "confirm_paid", "recommended": False},
                    ],
                    "button_type": "single_select",
                    "allow_text_input": True,
                }

        elif cv_sub == "awaiting_confirmation":
            if value == "skip":
                self.collected_params.update({
                    "enable_completion": False, "enable_validation": False,
                    "completion_params": {"enabled": False},
                    "validation_params": {"enabled": False},
                })
                self.progress_data.pop("cv_sub_state", None)
                return _to_anomaly("✅ Skipped.\n\n")

            if value == "confirm_paid":
                choice = self.progress_data["cv_choice"]
                if choice in ("both", "completion_only"):
                    self.progress_data["cv_sub_state"] = "asking_completion_mode"
                    return {
                        "message": "💳 Completion Mode:\n• Fast: Quick processing\n• Accurate: Higher quality",
                        "buttons": [
                            {"id": "cv_fast", "text": "Fast", "value": "fast", "recommended": True},
                            {"id": "cv_accurate", "text": "Accurate", "value": "accurate", "recommended": False},
                        ],
                        "button_type": "single_select",
                        "allow_text_input": True,
                    }
                self.progress_data["cv_sub_state"] = "asking_validation_mode"
                return {
                    "message": "💳 Validation Mode:\n• Fast: Quick checks\n• Accurate: Thorough analysis",
                    "buttons": [
                        {"id": "cv_vfast", "text": "Fast", "value": "fast", "recommended": True},
                        {"id": "cv_vaccurate", "text": "Accurate", "value": "accurate", "recommended": False},
                    ],
                    "button_type": "single_select",
                    "allow_text_input": True,
                }

        elif cv_sub == "asking_completion_mode":
            self.collected_params["completion_mode"] = "fast" if "fast" in value else "accurate"
            self.progress_data["cv_sub_state"] = "asking_completion_columns"
            return {
                "message": "Column Selection for Completion:\n• All Columns\n• Custom Selection",
                "buttons": [
                    {"id": "cv_all", "text": "All Columns", "value": "all", "recommended": True},
                    {"id": "cv_custom", "text": "Custom Selection", "value": "custom", "recommended": False},
                ],
                "button_type": "single_select",
                "allow_text_input": True,
            }

        elif cv_sub == "asking_completion_columns":
            self.collected_params["completion_columns"] = "all" if "all" in value else "custom"
            choice = self.progress_data["cv_choice"]
            if choice == "completion_only":
                self.collected_params.update({
                    "enable_completion": True, "enable_validation": False,
                    "completion_params": {
                        "enabled": True,
                        "mode": self.collected_params.get("completion_mode", "fast"),
                        "columns": self.collected_params.get("completion_columns", "all"),
                    },
                    "validation_params": {"enabled": False},
                })
                self.progress_data.pop("cv_sub_state", None)
                return _to_anomaly("✅ Completion configured.\n\n")

            self.progress_data["cv_sub_state"] = "asking_validation_mode"
            return {
                "message": "💳 Validation Mode:",
                "buttons": [
                    {"id": "cv_vfast", "text": "Fast", "value": "fast", "recommended": True},
                    {"id": "cv_vaccurate", "text": "Accurate", "value": "accurate", "recommended": False},
                ],
                "button_type": "single_select",
                "allow_text_input": True,
            }

        elif cv_sub == "asking_validation_mode":
            self.collected_params["validation_mode"] = "fast" if "fast" in value else "accurate"
            self.progress_data["cv_sub_state"] = "asking_validation_action"
            return {
                "message": "Validation Action:\n• Mark Only: Flag issues, don't change data\n• Overwrite: Fix incorrect values",
                "buttons": [
                    {"id": "cv_mark", "text": "Mark Only", "value": "mark_only", "recommended": True},
                    {"id": "cv_over", "text": "Overwrite", "value": "overwrite", "recommended": False},
                ],
                "button_type": "single_select",
                "allow_text_input": True,
            }

        elif cv_sub == "asking_validation_action":
            self.collected_params["validation_action"] = value
            choice = self.progress_data["cv_choice"]
            self.collected_params.update({
                "enable_completion": choice in ("both", "completion_only"),
                "enable_validation": choice in ("both", "validation_only"),
                "completion_params": {
                    "enabled": choice in ("both", "completion_only"),
                    "mode": self.collected_params.get("completion_mode", "fast"),
                    "columns": self.collected_params.get("completion_columns", "all"),
                },
                "validation_params": {
                    "enabled": choice in ("both", "validation_only"),
                    "mode": self.collected_params.get("validation_mode", "fast"),
                    "action": self.collected_params.get("validation_action", "mark_only"),
                    "columns": "all",
                },
            })
            self.progress_data.pop("cv_sub_state", None)
            return _to_anomaly("✅ Completion & Validation configured.\n\n")

        # Fallback
        return _to_anomaly()

    # ================================================================
    # STEP 8 — ANOMALY DETECTION (+ "recommended" shortcut)
    # ================================================================

    def _get_anomaly_detection_prompt(self) -> dict:
        return {
            "message": (
                f"{self._get_step_header()}: Anomaly Detection\n\n"
                "I can detect and clean anomalies in your data before synthesis.\n\n"
                f"• **Skip** — no anomaly detection\n"
                f"• **Recommended 8** — use the 8 most useful operations ✨\n"
                f"• **Custom** — choose from all 14 operations"
            ),
            "buttons": [
                {"id": "anomaly_skip", "text": "Skip", "value": "skip", "recommended": False},
                {"id": "anomaly_recommended", "text": "Use Recommended 8", "value": "recommended", "recommended": True},
                {"id": "anomaly_custom", "text": "Custom Selection (14)", "value": "custom", "recommended": False},
            ],
            "button_type": "single_select",
            "allow_text_input": True,
        }

    async def _handle_anomaly_detection_input(self, user_input: str, dataset: Dataset, user: User) -> dict:
        value = user_input.lower().strip()
        anomaly_sub = self.progress_data.get("anomaly_sub_state")

        def _to_tools(prefix=""):
            self.current_state = ConfigurationState.TOOL_SELECTOR
            p = self._get_tool_selector_prompt()
            if prefix:
                p["message"] = prefix + p["message"]
            return p

        if not anomaly_sub:
            if value == "skip":
                self.collected_params["enable_anomaly_detection"] = False
                self.collected_params["anomaly_params"] = self._build_anomaly_params(set())
                return _to_tools("✅ Anomaly detection skipped.\n\n")

            if value == "recommended":
                self.collected_params["enable_anomaly_detection"] = True
                self.collected_params["anomaly_params"] = self._build_anomaly_params(self.ANOMALY_RECOMMENDED)
                return _to_tools(f"✅ {len(self.ANOMALY_RECOMMENDED)} recommended operations enabled.\n\n")

            if value == "custom":
                self.progress_data["anomaly_sub_state"] = "custom_selecting"
                buttons = []
                for group_name, group_params in self.ANOMALY_PARAM_GROUPS.items():
                    for key, label in group_params:
                        buttons.append({
                            "id": f"anomaly_{key}",
                            "text": label,
                            "value": key,
                            "group": group_name,
                            "recommended": key in self.ANOMALY_RECOMMENDED,
                            "selected": key in self.ANOMALY_RECOMMENDED,
                        })
                return {
                    "message": "Custom Anomaly Detection\n\nSelect which operations to enable. Pre-selected: 8 recommended.",
                    "buttons": buttons,
                    "button_type": "multi_select",
                    "allow_text_input": False,
                }

        elif anomaly_sub == "custom_selecting":
            selected: List[str] = []
            if user_input not in ("none", ""):
                clean = user_input[8:] if user_input.startswith("include ") else user_input
                selected = [s.strip() for s in clean.split(",") if s.strip()]

            self.collected_params["enable_anomaly_detection"] = len(selected) > 0
            self.collected_params["anomaly_params"] = self._build_anomaly_params(set(selected))
            self.progress_data.pop("anomaly_sub_state", None)
            return _to_tools(f"✅ {len(selected)} anomaly operations selected.\n\n")

        return _to_tools()

    # ================================================================
    # STEP 9 — TOOL SELECTOR (new)
    # ================================================================

    TOOL_LABELS = {
        "enable_dtc": "DTC — Data Type Conversion",
        "enable_mdh": "MDH — Missing Data Handling",
        "enable_dor": "DOR — Data Outlier Removal",
        "enable_cds": "CDS — Correlation Detection",
        "enable_dsm": "DSM — Data Similarity Matching",
        "enable_dsg": "DSG — Data Synthesis Generation",
        "enable_anomaly_detection": "Anomaly Detection",
    }

    OUTPUT_LABELS = {
        "dtc_output": "DTC output (CSV)",
        "mdh_output": "MDH output (CSV)",
        "dor_output": "DOR output (CSV)",
        "cds_output": "CDS output (CSV)",
        "dsm_output": "DSM output (CSV)",
        "dsg_output": "DSG synthetic data (CSV)",
        "multimodal_output": "Multimodal output",
        "pipeline_report_output": "PDF pipeline report",
        "anomaly_report_output": "Anomaly report",
    }

    def _current_tool_states(self) -> Dict[str, bool]:
        defaults = {
            "enable_dtc": True, "enable_mdh": True, "enable_dor": False,
            "enable_cds": True, "enable_dsm": True, "enable_dsg": True,
            "enable_anomaly_detection": False,
        }
        return {k: self.collected_params.get(k, defaults[k]) for k in defaults}

    def _default_output_states(self) -> Dict[str, bool]:
        return {
            "dtc_output": True, "mdh_output": True, "dor_output": True,
            "cds_output": True, "dsm_output": True, "dsg_output": True,
            "multimodal_output": True, "pipeline_report_output": True,
            "anomaly_report_output": self.collected_params.get("enable_anomaly_detection", False),
        }

    def _get_tool_selector_prompt(self) -> dict:
        tool_states = self._current_tool_states()
        self.progress_data["tool_states"] = tool_states
        self.progress_data.setdefault("output_states", self._default_output_states())

        status_lines = "\n".join(
            f"{'✅' if v else '❌'} {self.TOOL_LABELS[k]}"
            for k, v in tool_states.items()
        )
        return {
            "message": (
                f"{self._get_step_header()}: Output & Tool Selector\n\n"
                f"**Processing Tools** (current):\n{status_lines}\n\n"
                "- **keep** — use current settings ✨\n"
                "- **customize tools** — toggle which tools run\n"
                "- **customize outputs** — choose which files to generate"
            ),
            "buttons": [
                {"id": "tools_keep", "text": "Keep Current Settings", "value": "keep", "recommended": True},
                {"id": "tools_custom", "text": "Customize Tools", "value": "customize_tools", "recommended": False},
                {"id": "out_custom", "text": "Customize Outputs", "value": "customize_outputs", "recommended": False},
            ],
            "button_type": "single_select",
            "allow_text_input": True,
        }

    def _get_output_selector_prompt(self) -> dict:
        output_states = self.progress_data.get("output_states", self._default_output_states())
        buttons = [
            {
                "id": f"out_{k}",
                "text": self.OUTPUT_LABELS.get(k, k),
                "value": k,
                "recommended": v,
                "selected": v,
            }
            for k, v in output_states.items()
        ]
        return {
            "message": "**Output File Selector**\n\nChoose which files to generate from the pipeline:",
            "buttons": buttons,
            "button_type": "multi_select",
            "allow_text_input": False,
        }

    def _to_advanced(self, prefix: str = "") -> dict:
        self.current_state = ConfigurationState.ADVANCED_OPTIONS
        p = self._get_advanced_options_prompt()
        if prefix:
            p["message"] = prefix + p["message"]
        return p

    async def _handle_tool_selector_input(self, user_input: str, dataset: Dataset) -> dict:
        value = user_input.lower().strip()
        tool_sub = self.progress_data.get("tool_sub_state")

        if tool_sub == "selecting_tools":
            # Parse multi-select result
            selected: List[str] = []
            if user_input not in ("none", ""):
                clean = user_input[8:] if user_input.startswith("include ") else user_input
                selected = [s.strip() for s in clean.split(",") if s.strip()]

            for k in self.TOOL_LABELS:
                self.collected_params[k] = k in selected or k.replace("enable_", "") in selected
            self.progress_data.pop("tool_sub_state", None)
            # Proceed to output selector
            self.progress_data["tool_sub_state"] = "selecting_outputs"
            return self._get_output_selector_prompt()

        elif tool_sub == "selecting_outputs":
            selected = []
            if user_input not in ("none", ""):
                clean = user_input[8:] if user_input.startswith("include ") else user_input
                selected = [s.strip() for s in clean.split(",") if s.strip()]

            output_states = {k: k in selected for k in self.OUTPUT_LABELS}
            self.collected_params["output_preferences"] = output_states
            self.progress_data.pop("tool_sub_state", None)
            return self._to_advanced("✅ Output selection saved.\n\n")

        # Top-level choice
        if any(w in value for w in ["keep", "default", "yes", "ok", "done"]):
            self.collected_params["output_preferences"] = self.progress_data.get("output_states", self._default_output_states())
            return self._to_advanced()

        if "customize_tools" in value or ("tool" in value and "output" not in value):
            self.progress_data["tool_sub_state"] = "selecting_tools"
            tool_states = self._current_tool_states()
            buttons = [
                {
                    "id": f"tool_{k}",
                    "text": self.TOOL_LABELS[k],
                    "value": k,
                    "recommended": k not in ("enable_dor",),
                    "selected": v,
                }
                for k, v in tool_states.items()
            ]
            return {
                "message": "Select which tools to enable:",
                "buttons": buttons,
                "button_type": "multi_select",
                "allow_text_input": False,
            }

        if "customize_outputs" in value or "output" in value:
            self.progress_data["tool_sub_state"] = "selecting_outputs"
            return self._get_output_selector_prompt()

        # Fallback — keep defaults and continue
        self.collected_params["output_preferences"] = self.progress_data.get("output_states", self._default_output_states())
        return self._to_advanced()

    # ================================================================
    # STEP 10 — ADVANCED OPTIONS (individually surfaced)
    # ================================================================

    def _get_advanced_options_prompt(self) -> dict:
        return {
            "message": (
                f"{self._get_step_header()}: Advanced Parameters (optional)\n\n"
                "These have sensible defaults. Configure only if you have specific requirements.\n\n"
                '- "**default**" — use optimal settings ✨\n'
                '- "**configure**" — set each parameter individually'
            ),
            "buttons": [
                {"id": "adv_default", "text": "Use Defaults (Recommended)", "value": "default", "recommended": True},
                {"id": "adv_configure", "text": "Configure", "value": "configure", "recommended": False},
            ],
            "button_type": "single_select",
            "allow_text_input": True,
        }

    async def _handle_advanced_options_input(self, user_input: str, dataset: Dataset, user: User) -> dict:
        import re
        value = user_input.lower().strip()
        adv_sub = self.progress_data.get("adv_sub_state")

        def _to_instructions(prefix=""):
            self.current_state = ConfigurationState.INSTRUCTIONS
            p = self._get_instructions_prompt()
            if prefix:
                p["message"] = prefix + p["message"]
            return p

        if adv_sub == "asking_mdh_mode":
            mode_map = {"predictive": 2, "mean": 1, "mode": 1, "drop": 3, "flag": 0}
            mdh_mode = 1
            for k, v in mode_map.items():
                if k in value:
                    mdh_mode = v
                    break
            self.collected_params["mdh_mode"] = mdh_mode
            self.progress_data["adv_sub_state"] = "asking_zscore"
            return {
                "message": (
                    "**Outlier Z-score threshold** (default: 3.0)\n"
                    "Higher = less aggressive outlier removal. Recommended: 2.5–4.0.\n\n"
                    "Type a number or say \"default\":"
                ),
                "buttons": [
                    {"id": "z_25", "text": "2.5 (strict)", "value": "2.5", "recommended": False},
                    {"id": "z_30", "text": "3.0 (default)", "value": "3.0", "recommended": True},
                    {"id": "z_35", "text": "3.5 (lenient)", "value": "3.5", "recommended": False},
                ],
                "button_type": "single_select",
                "allow_text_input": True,
            }

        elif adv_sub == "asking_zscore":
            nums = re.findall(r"\d+\.?\d*", value)
            self.collected_params["zscore_limit"] = nums[0] if nums else "3"
            self.progress_data["adv_sub_state"] = "asking_similarity"
            return {
                "message": (
                    "**Data Similarity Threshold** (default: 0.0 = disabled)\n"
                    "Used by DSM to identify near-duplicate rows. 0.85–0.99 if enabled.\n\n"
                    "Type a value or say \"default\":"
                ),
                "buttons": [
                    {"id": "sim_off", "text": "0.0 — disabled (default)", "value": "0.0", "recommended": True},
                    {"id": "sim_85", "text": "0.85", "value": "0.85", "recommended": False},
                    {"id": "sim_95", "text": "0.95", "value": "0.95", "recommended": False},
                ],
                "button_type": "single_select",
                "allow_text_input": True,
            }

        elif adv_sub == "asking_similarity":
            nums = re.findall(r"\d+\.?\d*", value)
            self.collected_params["dsm_similariyP"] = float(nums[0]) if nums else 0.0
            self.progress_data["adv_sub_state"] = "asking_dsg_mode"
            return {
                "message": (
                    "**Data Synthesis Mode (DSG)**\n\n"
                    "• **Copula** — preserves correlations between columns (recommended)\n"
                    "• **GAN** — generative adversarial, more diverse but slower"
                ),
                "buttons": [
                    {"id": "dsg_copula", "text": "Copula (default)", "value": "copula", "recommended": True},
                    {"id": "dsg_gan", "text": "GAN", "value": "gan", "recommended": False},
                ],
                "button_type": "single_select",
                "allow_text_input": True,
            }

        elif adv_sub == "asking_dsg_mode":
            self.collected_params["dsg_mode"] = "gan" if "gan" in value else "copula"
            self.progress_data.pop("adv_sub_state", None)
            return _to_instructions("✅ Advanced parameters saved.\n\n")

        # Top-level
        if any(w in value for w in ["configure", "custom", "advanced", "yes"]):
            self.progress_data["adv_sub_state"] = "asking_mdh_mode"
            return {
                "message": "**Missing Data Handling Strategy**\n\nHow should missing values be filled?",
                "buttons": [
                    {"id": "mdh_mean", "text": "Mean/Mode Imputation (default)", "value": "mean", "recommended": True},
                    {"id": "mdh_pred", "text": "Predictive Fill (slower, more accurate)", "value": "predictive", "recommended": False},
                    {"id": "mdh_drop", "text": "Drop rows with missing data", "value": "drop", "recommended": False},
                    {"id": "mdh_flag", "text": "Flag only — don't fill", "value": "flag", "recommended": False},
                ],
                "button_type": "single_select",
                "allow_text_input": True,
            }

        # Use defaults
        self.collected_params.setdefault("mdh_mode", 1)
        self.collected_params.setdefault("zscore_limit", "3")
        self.collected_params.setdefault("dsm_similariyP", 0.0)
        self.collected_params.setdefault("dsg_mode", "copula")
        return _to_instructions()

    # ================================================================
    # STEP 11 — INSTRUCTIONS / PROMPT FIELD (new)
    # ================================================================

    def _get_instructions_prompt(self) -> dict:
        return {
            "message": (
                f"{self._get_step_header()}: Special Instructions (optional)\n\n"
                "Enter any special context or instructions for the data processing pipeline.\n\n"
                "**Examples:**\n"
                "- \"Preserve the class imbalance — dataset is 95% non-churn\"\n"
                "- \"Revenue column has mixed currency formats (USD and EUR)\"\n"
                "- \"Treat age values above 100 as data errors\"\n\n"
                'Say "**skip**" or "**none**" to proceed without instructions.'
            ),
            "buttons": [
                {"id": "instr_skip", "text": "No special instructions", "value": "skip", "recommended": True},
            ],
            "button_type": "single_select",
            "allow_text_input": True,
        }

    async def _handle_instructions_input(self, user_input: str, dataset: Dataset) -> dict:
        value = user_input.strip()
        if value.lower() in ("skip", "none", "no", "n/a", ""):
            self.collected_params["project_description"] = ""
        else:
            self.collected_params["project_description"] = value

        self.current_state = ConfigurationState.VALIDATION
        return self._get_validation_prompt()

    # ================================================================
    # VALIDATION — full summary
    # ================================================================

    def _get_validation_prompt(self) -> dict:
        p = self.collected_params
        targets = p.get("y_column", [])
        task_types = p.get("task_types", [])
        excluded = p.get("excluded_columns", [])

        target_lines = "\n".join(f"  • {c} → {t}" for c, t in zip(targets, task_types))

        # Media
        media_lines = []
        level_names = {0: "Disabled", 1: "Basic", 2: "Standard", 3: "Advanced"}
        img_mode = p.get("image_mode", 0)
        aud_mode = p.get("audio_mode", 0)
        if img_mode:
            media_lines.append(f"  • Images: {level_names.get(img_mode, img_mode)}, {len(p.get('image_columns', []))} column(s)")
        if aud_mode:
            media_lines.append(f"  • Audio: {level_names.get(aud_mode, aud_mode)}, {len(p.get('audio_columns', []))} column(s)")

        # Tools
        enabled_tools = [label for k, label in self.TOOL_LABELS.items() if p.get(k, False)]
        anomaly_count = sum(1 for v in p.get("anomaly_params", {}).values() if v)

        # CV
        cv_parts = []
        if p.get("enable_completion"):
            cv_parts.append("Completion")
        if p.get("enable_validation"):
            cv_parts.append("Validation")

        instructions = p.get("project_description", "")

        dataset_obj = self.progress_data.get("dataset")
        dataset_name = dataset_obj.info.filename if dataset_obj and hasattr(dataset_obj, "info") else "dataset"

        summary = (
            "🎉 **Configuration Complete — Ready to Process!**\n\n"
            "**📋 Summary:**\n"
            f"• **Dataset:** {dataset_name}\n"
            f"• **Targets:**\n{target_lines}\n"
            f"• **Output size:** {p.get('output_number', 0):,} synthetic rows\n"
            f"• **Excluded columns:** {', '.join(excluded) if excluded else 'none'}"
        )
        if media_lines:
            summary += "\n• **Media:**\n" + "\n".join(media_lines)
        summary += f"\n• **Completion & Validation:** {', '.join(cv_parts) if cv_parts else 'Skipped'}"
        summary += f"\n• **Anomaly Detection:** {'✅ ' + str(anomaly_count) + ' operations' if p.get('enable_anomaly_detection') else '❌ Skipped'}"
        summary += f"\n• **Tools enabled:** {', '.join(enabled_tools) if enabled_tools else 'none'}"
        if instructions:
            short = instructions[:80] + ("..." if len(instructions) > 80 else "")
            summary += f"\n• **Instructions:** {short}"
        summary += "\n\n**🚀 Ready to start?**\n- Say \"**start**\" to begin\n- Say \"**summary**\" for full details"

        return {
            "message": summary,
            "buttons": [
                {"id": "start", "text": "Start Processing", "value": "start", "recommended": True},
                {"id": "review", "text": "Review Settings", "value": "summary", "recommended": False},
            ],
            "button_type": "single_select",
            "allow_text_input": True,
        }

    async def _handle_validation_input(self, user_input: str) -> dict:
        value = user_input.lower().strip()
        logger.info(f"Validation input: '{value}'")

        start_words = ["start", "begin", "go", "process", "yes", "proceed", "continue", "ready", "confirm", "run"]
        if any(w in value for w in start_words):
            self.current_state = ConfigurationState.COMPLETE
            logger.info("Configuration marked COMPLETE")
            return {
                "message": "✅ **Configuration confirmed! Starting processing...**",
                "buttons": [],
                "button_type": "none",
                "allow_text_input": False,
            }

        if "summary" in value:
            return {
                "message": self._get_detailed_summary(),
                "buttons": [{"id": "start", "text": "Start Processing", "value": "start", "recommended": True}],
                "button_type": "single_select",
                "allow_text_input": True,
            }

        return {
            "message": 'Please say "**start**" to begin processing or "**summary**" to review settings.',
            "buttons": [{"id": "start", "text": "Start Processing", "value": "start", "recommended": True}],
            "button_type": "single_select",
            "allow_text_input": True,
        }

    def _get_detailed_summary(self) -> str:
        p = self.collected_params
        targets = p.get("y_column", [])
        task_types = p.get("task_types", [])
        dataset_obj = self.progress_data.get("dataset")
        dataset_name = dataset_obj.info.filename if dataset_obj and hasattr(dataset_obj, "info") else "dataset"
        total_rows = dataset_obj.info.total_rows if dataset_obj and hasattr(dataset_obj, "info") else 0
        total_cols = dataset_obj.info.total_columns if dataset_obj and hasattr(dataset_obj, "info") else 0
        level_names = {0: "Disabled", 1: "Basic", 2: "Standard", 3: "Advanced"}

        lines = [
            "📋 **Detailed Configuration Summary**", "",
            f"**Dataset:** {dataset_name}",
            f"**Input:** {total_rows:,} rows × {total_cols} columns",
            "", "**Targets:**",
        ]
        for col, tt in zip(targets, task_types):
            lines.append(f"  • {col} → {tt}")

        lines += [
            f"\n**Output size:** {p.get('output_number', 0):,} synthetic rows",
            f"**Excluded columns:** {', '.join(p.get('excluded_columns', [])) or 'none'}",
            "", "**Media Processing:**",
            f"  • Images: {level_names.get(p.get('image_mode', 0), 'Disabled')}, columns: {p.get('image_columns', [])}",
            f"  • Audio: {level_names.get(p.get('audio_mode', 0), 'Disabled')}, columns: {p.get('audio_columns', [])}",
            "", "**Completion & Validation:**",
            f"  • Completion: {'✅ Enabled' if p.get('enable_completion') else '❌ Disabled'}",
            f"  • Validation: {'✅ Enabled' if p.get('enable_validation') else '❌ Disabled'}",
            "", "**Anomaly Detection:**",
        ]
        anomaly_count = sum(1 for v in p.get("anomaly_params", {}).values() if v)
        lines.append(
            f"  {'✅ Enabled — ' + str(anomaly_count) + ' operations' if p.get('enable_anomaly_detection') else '❌ Disabled'}"
        )

        lines += ["", "**Processing Tools:**"]
        for k, label in self.TOOL_LABELS.items():
            lines.append(f"  {'✅' if p.get(k) else '❌'} {label}")

        lines += [
            "", "**Advanced Parameters:**",
            f"  • Missing data handling: mode {p.get('mdh_mode', 1)}",
            f"  • Outlier Z-score limit: {p.get('zscore_limit', '3')}",
            f"  • Similarity threshold: {p.get('dsm_similariyP', 0.0)}",
            f"  • DSG mode: {p.get('dsg_mode', 'copula')}",
        ]

        if p.get("output_preferences"):
            lines += ["", "**Output Files:**"]
            for k, v in p["output_preferences"].items():
                label = self.OUTPUT_LABELS.get(k, k)
                lines.append(f"  {'✅' if v else '❌'} {label}")

        if p.get("project_description"):
            lines += ["", f"**Instructions:** {p['project_description']}"]

        lines += ["", "**Say 'start' to begin processing!**"]
        return "\n".join(lines)

    # ================================================================
    # Public helpers
    # ================================================================

    def get_collected_parameters(self) -> Dict[str, Any]:
        logger.info(f"get_collected_parameters() | state={self.current_state.value if self.current_state else 'None'} | keys={list(self.collected_params.keys())}")
        return self.collected_params.copy()

    def get_progress_info(self) -> Dict[str, Any]:
        return {
            "current_state": self.current_state.value if self.current_state else None,
            "current_step": self.progress_data.get("current_step", 0),
            "total_steps": self.progress_data.get("total_steps", 11),
            "collected_params": self.collected_params,
        }

    def is_complete(self) -> bool:
        result = self.current_state == ConfigurationState.COMPLETE
        logger.info(f"is_complete(): state={self.current_state.value if self.current_state else 'None'} → {result}")
        return result

    async def validate_configuration(self, dataset: Dataset, user: User) -> Dict[str, Any]:
        try:
            from agent.core.readiness_judge import ReadinessJudge
            rj = ReadinessJudge(self.claude_client)
            result = await rj.validate_configuration(self.collected_params, dataset, user.context.dict())
            return {
                "is_valid": result.is_ready,
                "message": self._format_validation_message(result),
                "blocking_issues": [i.message for i in result.blocking_issues],
                "warnings": [w.message for w in result.warnings],
            }
        except Exception as e:
            logger.error(f"Validation error: {e}")
            return {"is_valid": False, "message": str(e), "blocking_issues": [str(e)], "warnings": []}

    def _format_validation_message(self, result) -> str:
        if result.is_ready:
            return "Configuration is valid and ready for processing!"
        issues = [f"❌ {i.message}" for i in result.blocking_issues]
        issues += [f"⚠️ {w.message}" for w in result.warnings]
        return "\n".join(issues) if issues else "Validation completed."

    def get_backend_parameters(self) -> Dict[str, Any]:
        params = self.collected_params.copy()
        if "session_id" not in params:
            import uuid
            params["session_id"] = str(uuid.uuid4())

        defaults = {
            "enable_dtc": True, "enable_mdh": True, "enable_cds": True,
            "enable_dsm": True, "enable_dsg": True, "enable_pdf_report": True,
            "enable_anomaly_detection": False, "enable_dor": False,
            "dsm_similariyP": 0.0, "dsg_zscore_limit": "3",
            "mdh_mode": 1, "text_mode": 0, "text_cleaning": True,
            "image_mode": 0, "audio_mode": 0,
            "image_columns": [], "audio_columns": [],
            "project_description": "",
        }
        for k, v in defaults.items():
            params.setdefault(k, v)
        return params

    def save_state(self) -> Dict[str, Any]:
        return {
            "current_state": self.current_state.value if self.current_state else None,
            "collected_params": self.collected_params,
            "progress_data": self.progress_data,
        }

    def load_state(self, state: Dict[str, Any]):
        try:
            if state.get("current_state"):
                self.current_state = ConfigurationState(state["current_state"])
            self.collected_params = state.get("collected_params", {})
            self.progress_data = state.get("progress_data", {})
        except (ValueError, KeyError) as e:
            logger.error(f"Error loading state: {e}")
            self.current_state = ConfigurationState.PRESET_PROFILE
            self.collected_params = {}
            self.progress_data = {}
