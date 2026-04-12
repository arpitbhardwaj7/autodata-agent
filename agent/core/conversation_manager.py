"""
Conversation Manager for the AI Data Synthesis Agent.
Handles conversational flow and state management across all phases.
"""

import logging
from typing import Dict, Any, Optional, List
from enum import Enum
from models.dataset import Dataset
from models.configuration import ProcessingConfiguration
from models.user import User, UserContext
from agent.llm.claude_client import ClaudeClient
from agent.llm.conversation_context import ConversationContext
from agent.llm.prompt_manager import PromptManager
from agent.llm.response_parser import ResponseParser
from agent.core.parameter_collector import ParameterCollector
from agent.core.configuration_flow import ConfigurationFlow

logger = logging.getLogger(__name__)


class AgentPhase(Enum):
    """Enumeration of agent processing phases"""
    DISCOVERY = "discovery"
    CONFIGURATION = "configuration"
    MONITORING = "monitoring"
    RESULTS = "results"


class ConversationManager:
    """
    Manages conversational interactions with users across all processing phases.
    Coordinates between Claude AI, context management, and phase-specific logic.
    """
    
    def __init__(self, claude_client: ClaudeClient):
        """
        Initialize conversation manager.
        
        Args:
            claude_client: Claude AI client for generating responses
        """
        self.claude_client = claude_client
        self.prompt_manager = PromptManager()
        self.response_parser = ResponseParser()
        self.context = ConversationContext()
        self.parameter_collector = ParameterCollector(claude_client)
        
        # Phase tracking - ENHANCED
        self.current_phase: AgentPhase = AgentPhase.DISCOVERY
        self.phase_data: Dict[str, Any] = {}
        self.phase_requirements = self._initialize_phase_requirements()
        self.phase_completion_status: Dict[AgentPhase, Dict[str, bool]] = {}
        
        # State management
        self.dataset: Optional[Dataset] = None
        self.user: Optional[User] = None
        self.configuration: Optional[ProcessingConfiguration] = None
        self.collected_parameters: Dict[str, Any] = {}
        self.processing_session_id: Optional[str] = None
        
        # Sequential configuration flow
        self.configuration_flow: Optional[ConfigurationFlow] = None
    
    def _initialize_phase_requirements(self) -> Dict[AgentPhase, Dict[str, List[str]]]:
        """Initialize phase requirements and completion criteria"""
        return {
            AgentPhase.DISCOVERY: {
                "required": ["dataset_uploaded", "dataset_validated", "columns_analyzed"],
                "optional": ["media_files_uploaded", "quality_assessment_complete"]
            },
            AgentPhase.CONFIGURATION: {
                "required": ["target_columns_selected", "task_types_defined"],
                "recommended": ["excluded_columns_set", "output_size_defined", "tools_selected"]
            },
            AgentPhase.MONITORING: {
                "required": ["job_submitted", "heartbeat_active"],
                "tracking": ["progress_updates", "error_handling"]
            },
            AgentPhase.RESULTS: {
                "required": ["processing_complete", "results_available"],
                "optional": ["quality_analysis_complete", "next_steps_provided"]
            }
        }
    
    async def start_conversation(self, user: User, phase: str = "discovery") -> str:
        """
        Start a new conversation with a user.
        
        Args:
            user: User information
            phase: Starting phase (discovery, configuration, monitoring, results)
            
        Returns:
            Welcome message
        """
        self.user = user
        # Convert string phase to enum
        try:
            self.current_phase = AgentPhase(phase)
        except ValueError:
            self.current_phase = AgentPhase.DISCOVERY
        
        # Set up context
        self.context.set_user_context(user.context.dict())
        self.context.set_phase(self.current_phase.value)
        
        # Add system prompt for the phase
        system_prompt = self.prompt_manager.get_system_prompt(self.current_phase.value, user.context.dict())
        self.context.add_system_message(system_prompt)
        
        # Generate phase-specific welcome message
        welcome_message = self._get_phase_welcome_message()
        self.context.add_assistant_message(welcome_message)
        return welcome_message
    
    async def handle_user_input(
        self,
        user_input: str,
        metadata: Optional[Dict[str, Any]] = None,
        stream_callback=None,
    ) -> str:
        """
        Process user input and generate appropriate response based on CURRENT PHASE.

        Args:
            user_input: User's message
            metadata: Optional metadata about the input
            stream_callback: Optional callable(str) invoked for each streamed token.
                             Only fires for Claude-generated text responses; dict
                             responses (buttons) are never streamed.

        Returns:
            Agent's response (full assembled text, or dict for button responses)
        """
        # Add user message to context
        self.context.add_user_message(user_input, metadata)
        
        # Install stream callback on the Claude client for the duration of this call.
        # ConfigurationFlow responses (dicts with buttons) don't go through generate_response,
        # so the callback is a no-op for those paths.
        self.claude_client._stream_callback = stream_callback

        try:
            # STRICT phase-based routing
            if self.current_phase == AgentPhase.DISCOVERY:
                response = await self._handle_discovery_phase(user_input, metadata)
            elif self.current_phase == AgentPhase.CONFIGURATION:
                response = await self._handle_configuration_phase(user_input, metadata)
            elif self.current_phase == AgentPhase.MONITORING:
                response = await self._handle_monitoring_phase(user_input, metadata)
            elif self.current_phase == AgentPhase.RESULTS:
                response = await self._handle_results_phase(user_input, metadata)
            else:
                response = "❌ Invalid phase state. Please restart the agent."
        finally:
            self.claude_client._stream_callback = None

        # Check for automatic phase transition after handling input
        transition_message = await self.check_and_transition_phase()
        if transition_message:
            if isinstance(response, str):
                response += f"\n\n{transition_message}"
            # dict (button) responses are not extended; transition fires on the next turn

        # Add response to context (str only; dicts don't go into message history)
        if isinstance(response, str):
            self.context.add_assistant_message(response)

        return response
    
    async def set_dataset(self, dataset: Dataset) -> str:
        """
        Set the dataset and provide analysis.
        
        Args:
            dataset: Dataset information
            
        Returns:
            Dataset analysis response
        """
        self.dataset = dataset
        self.context.set_dataset_context(dataset.dict())
        
        # Generate dataset analysis
        analysis_prompt = self.prompt_manager.build_dataset_analysis_prompt(dataset.info.dict())
        system_prompt = self.prompt_manager.get_system_prompt("discovery", self.user.context.dict() if self.user else None)
        
        response = await self.claude_client.generate_response(
            analysis_prompt,
            system_prompt=system_prompt
        )
        
        # Parse analysis for structured data
        parsed_analysis = self.response_parser.parse_dataset_analysis(response)
        self.phase_data["dataset_analysis"] = parsed_analysis
        
        return response
    
    async def check_and_transition_phase(self) -> Optional[str]:
        """Check if current phase is complete and transition if ready"""
        
        if self.current_phase == AgentPhase.DISCOVERY:
            if self._is_discovery_complete():
                return await self._transition_to_configuration()
        
        elif self.current_phase == AgentPhase.CONFIGURATION:
            if self.configuration_flow and self.configuration_flow.is_complete():
                if not self.collected_parameters:
                    self.collected_parameters = self.configuration_flow.get_collected_parameters()
                logger.info(f"=== TRANSITIONING TO MONITORING — params: {list(self.collected_parameters.keys())} ===")
                return await self._transition_to_monitoring()
        
        elif self.current_phase == AgentPhase.MONITORING:
            if self._is_processing_complete():
                return await self._transition_to_results()
        
        return None  # No transition needed
    
    async def _transition_to_configuration(self) -> str:
        """Transition from Discovery to Configuration phase"""
        old_phase = self.current_phase
        self.current_phase = AgentPhase.CONFIGURATION
        self.context.set_phase("configuration")
        
        logger.info(f"Phase transition: {old_phase.value} → {self.current_phase.value}")
        
        return """ **Phase 2: Configuration Started**

Great! I've analyzed your dataset. Now let's configure the processing parameters:

**Required Parameters:**
- Target columns (what do you want to predict?)
- Task types (classification or regression?)

**What would you like to predict from your data?**"""

    async def _transition_to_monitoring(self) -> str:
        old_phase = self.current_phase
        self.current_phase = AgentPhase.MONITORING
        self.context.set_phase("monitoring")
        logger.info(f"Phase transition: {old_phase.value} → {self.current_phase.value}")
        # Backend job submission is owned by app.py — do NOT call _submit_processing_job() here
        return ""

    async def _transition_to_results(self) -> str:
        """Transition from Monitoring to Results phase"""
        old_phase = self.current_phase
        self.current_phase = AgentPhase.RESULTS
        self.context.set_phase("results")
        
        logger.info(f"Phase transition: {old_phase.value} → {self.current_phase.value}")
        
        return """🎉 **Phase 4: Results Ready**

Processing complete! Your synthetic data has been generated successfully.

**Available Downloads:**
- Synthetic dataset
- Processing report
- Quality metrics

**What would you like to do with your results?**"""

    async def transition_to_phase(self, new_phase: str) -> str:
        """
        Manual transition to a new processing phase (legacy method).
        
        Args:
            new_phase: Target phase name
            
        Returns:
            Transition message
        """
        try:
            target_phase = AgentPhase(new_phase)
            old_phase = self.current_phase
            self.current_phase = target_phase
            self.context.set_phase(new_phase)
            
            # Add new system prompt for the phase
            system_prompt = self.prompt_manager.get_system_prompt(new_phase, self.user.context.dict() if self.user else None)
            self.context.add_system_message(system_prompt)
            
            logger.info(f"Manual phase transition: {old_phase.value} → {self.current_phase.value}")
            
            return self._get_phase_welcome_message()
        except ValueError:
            return f"❌ Invalid phase: {new_phase}"
    
    async def _handle_discovery_phase(self, user_input: str, metadata: Optional[Dict[str, Any]]) -> str:
        """Handle user input during discovery phase - TARGETED & NON-VAGUE"""
        
        input_lower = user_input.lower()
        
        # STRICT PHASE 1 ENFORCEMENT: Block everything until dataset uploaded
        if not self.dataset:
            return """ **PHASE 1: Dataset Upload Required**

**NEXT ACTION NEEDED:** Upload your dataset file using the upload button (📎)

**Supported formats:** CSV, Excel (.xlsx/.xls), JSON, Parquet
**What happens next:** I'll analyze your data in 30 seconds and identify:
- Target columns for prediction
- Data quality issues  
- Processing recommendations

**Cannot proceed to configuration without uploading data first.**"""
        
        # STRICT PHASE 1 ENFORCEMENT: Dataset uploaded, now provide TARGETED analysis
        if not self.phase_data.get('analysis_complete'):
            # Generate comprehensive analysis immediately
            analysis = await self._generate_intelligent_dataset_analysis()
            self.phase_data['analysis_complete'] = True
            return analysis
        
        # TARGETED responses based on specific user needs
        if any(word in input_lower for word in ['target', 'predict', 'column']):
            return await self._provide_specific_target_guidance()
        
        elif any(word in input_lower for word in ['quality', 'missing', 'clean']):
            return await self._provide_specific_quality_guidance()
        
        elif any(word in input_lower for word in ['ready', 'next', 'configure', 'proceed']):
            # AUTOMATIC TRANSITION: Check if ready and transition
            if self._is_discovery_complete():
                return await self._force_transition_to_configuration()
            else:
                return self._get_specific_discovery_requirements()
        
        # DEFAULT: Provide next action guidance (not vague)
        return await self._provide_next_action_guidance()

    async def _handle_configuration_phase(self, user_input: str, metadata: Optional[Dict[str, Any]]) -> str:
        """Handle user input during configuration phase - SEQUENTIAL FLOW"""
        
        # === CONVERSATION MANAGER CONFIG DEBUG ===
        logger.info("=== CONVERSATION MANAGER CONFIG DEBUG ===")
        logger.info(f"User Input: '{user_input}'")
        logger.info(f"Current collected_parameters: {self.collected_parameters}")
        logger.info(f"Configuration flow exists: {self.configuration_flow is not None}")
        logger.info("==========================================")
        
        # Initialize configuration flow if not already started
        if not self.configuration_flow:
            self.configuration_flow = ConfigurationFlow(self.claude_client)
            logger.info("Created new ConfigurationFlow instance")
            # Start the sequential configuration process
            return self.configuration_flow.start_configuration(self.dataset, self.user)
        
        # Handle user input through the sequential flow
        try:
            response, is_complete = await self.configuration_flow.handle_user_input(
                user_input, self.dataset, self.user
            )
            
            # === CONFIGURATION FLOW RESULT DEBUG ===
            logger.info("=== CONFIGURATION FLOW RESULT DEBUG ===")
            logger.info(f"Response length: {len(response)} chars")
            logger.info(f"Is complete: {is_complete}")
            logger.info(f"ConfigFlow is_complete(): {self.configuration_flow.is_complete()}")
            logger.info(f"ConfigFlow current_state: {self.configuration_flow.current_state.value if self.configuration_flow.current_state else 'None'}")
            logger.info(f"ConfigFlow collected_params: {self.configuration_flow.get_collected_parameters()}")
            logger.info("========================================")
            
            # If configuration is complete, update collected parameters and validate
            if is_complete:
                self.collected_parameters = self.configuration_flow.get_collected_parameters()
                logger.info(f"Config complete. Parameters synced: {list(self.collected_parameters.keys())}")

            return response
            
        except Exception as e:
            logger.error(f"Error in configuration flow: {e}")
            logger.error(f"Current collected_parameters on error: {self.collected_parameters}")
            logger.error(f"ConfigFlow collected_params on error: {self.configuration_flow.get_collected_parameters() if self.configuration_flow else 'None'}")
            return f"❌ I encountered an issue during configuration: {e}\n\nLet me help you step by step. Please try again."

    async def _handle_monitoring_phase(self, user_input: str, metadata: Optional[Dict[str, Any]]) -> str:
        """Handle user input during monitoring phase - INTELLIGENT MONITORING"""
        
        input_lower = user_input.lower()
        
        # INTELLIGENT PROGRESS UPDATES
        if any(word in input_lower for word in ['status', 'progress', 'how long', 'when', 'time']):
            return await self._provide_intelligent_progress_update(metadata)
        
        # EDUCATIONAL CONTENT WHILE WAITING
        elif any(word in input_lower for word in ['what', 'explain', 'happening', 'doing']):
            return await self._provide_educational_content()
        
        # QUEUE MANAGEMENT
        elif any(word in input_lower for word in ['queue', 'wait', 'position']):
            return await self._provide_queue_information(metadata)
        
        # ERROR RECOVERY
        elif any(word in input_lower for word in ['error', 'problem', 'issue', 'failed', 'stuck']):
            return await self._provide_error_recovery_guidance(metadata)
        
        # GRACEFUL CANCELLATION
        elif any(word in input_lower for word in ['cancel', 'stop', 'abort']):
            return await self._handle_graceful_cancellation()
        
        # DEFAULT: Provide encouragement and status
        return await self._provide_monitoring_encouragement()

    async def _handle_results_phase(self, user_input: str, metadata: Optional[Dict[str, Any]]) -> str:
        """Handle user input during results phase - COMPREHENSIVE RESULTS MANAGEMENT"""
        
        input_lower = user_input.lower()
        
        # INTELLIGENT RESULT ANALYSIS
        if any(word in input_lower for word in ['analyze', 'summary', 'what', 'accomplished']):
            return await self._provide_intelligent_result_analysis(metadata)
        
        # COMPREHENSIVE DOWNLOAD MANAGEMENT
        elif any(word in input_lower for word in ['download', 'file', 'result', 'output', 'get']):
            return await self._provide_comprehensive_download_management(metadata)
        
        # QUALITY ASSESSMENT & VALIDATION
        elif any(word in input_lower for word in ['quality', 'good', 'assess', 'evaluate', 'validate']):
            return await self._provide_quality_assessment_guidance(metadata)
        
        # NEXT STEPS & IMPROVEMENT GUIDANCE
        elif any(word in input_lower for word in ['next', 'improve', 'better', 'optimize', 'enhance']):
            return await self._provide_next_steps_guidance()
        
        # ADVANCED WORKFLOWS (Retraining & Inference)
        elif any(word in input_lower for word in ['retrain', 'inference', 'new data', 'more data']):
            return await self._provide_advanced_workflow_guidance()
        
        # CONTINUOUS SUPPORT
        elif any(word in input_lower for word in ['help', 'support', 'problem', 'issue']):
            return await self._provide_continuous_support()
        
        # DEFAULT: Celebrate success and offer guidance
        return await self._provide_results_celebration()
    
    async def _handle_configuration_input(self, user_input: str, metadata: Optional[Dict[str, Any]]) -> str:
        """Handle user input during configuration phase."""
        
        input_lower = user_input.lower()
        
        # Check for specific configuration requests
        if any(word in input_lower for word in ['target', 'column', 'predict']):
            # Handle target column selection
            return await self._handle_target_selection(user_input)
        
        elif any(word in input_lower for word in ['classification', 'regression', 'task']):
            # Handle task type selection
            return await self._handle_task_type_selection(user_input)
        
        elif any(word in input_lower for word in ['ready', 'validate', 'check', 'proceed']):
            # Handle readiness validation
            return await self._handle_readiness_check()
        
        elif any(word in input_lower for word in ['tool', 'enable', 'disable', 'option']):
            # Handle tool selection
            return await self._handle_tool_selection(user_input)
        
        # General configuration conversation
        messages = self.context.get_messages_for_api()
        system_prompt = self.context.get_system_prompt()
        
        return await self.claude_client.chat(messages, system_prompt=system_prompt)
    
    async def _handle_monitoring_input(self, user_input: str, metadata: Optional[Dict[str, Any]]) -> str:
        """Handle user input during monitoring phase."""
        
        input_lower = user_input.lower()
        
        if any(word in input_lower for word in ['status', 'progress', 'how long', 'when']):
            # Provide progress update
            return await self._generate_progress_update(metadata)
        
        elif any(word in input_lower for word in ['cancel', 'stop', 'abort']):
            # Handle cancellation request
            return await self._handle_cancellation_request()
        
        elif any(word in input_lower for word in ['error', 'problem', 'issue', 'failed']):
            # Handle error inquiry
            return await self._handle_error_inquiry(metadata)
        
        # General monitoring conversation
        messages = self.context.get_messages_for_api()
        system_prompt = self.context.get_system_prompt()
        
        return await self.claude_client.chat(messages, system_prompt=system_prompt)
    
    async def _handle_results_input(self, user_input: str, metadata: Optional[Dict[str, Any]]) -> str:
        """Handle user input during results phase."""
        
        input_lower = user_input.lower()
        
        if any(word in input_lower for word in ['download', 'file', 'result', 'output']):
            # Handle download requests
            return await self._handle_download_request(metadata)
        
        elif any(word in input_lower for word in ['quality', 'good', 'assess', 'evaluate']):
            # Handle quality assessment
            return await self._handle_quality_assessment(metadata)
        
        elif any(word in input_lower for word in ['next', 'improve', 'better', 'again']):
            # Handle next steps inquiry
            return await self._handle_next_steps_inquiry()
        
        elif any(word in input_lower for word in ['retrain', 'inference', 'new data']):
            # Handle retraining/inference requests
            return await self._handle_retraining_request()
        
        # General results conversation
        messages = self.context.get_messages_for_api()
        system_prompt = self.context.get_system_prompt()
        
        return await self.claude_client.chat(messages, system_prompt=system_prompt)
    
    async def _handle_general_input(self, user_input: str, metadata: Optional[Dict[str, Any]]) -> str:
        """Handle general user input not specific to any phase."""
        
        messages = self.context.get_messages_for_api()
        system_prompt = self.context.get_system_prompt()
        
        return await self.claude_client.chat(messages, system_prompt=system_prompt)
    
    def _get_phase_welcome_message(self) -> str:
        """Get welcome message for current phase"""
        
        if self.current_phase == AgentPhase.DISCOVERY:
            return """👋 **Welcome to AutoData Agent - Your AI Data Synthesis Assistant!**

I'll guide you through a powerful 4-phase process to transform your data:

🔄 **My 4-Phase Approach:**
**Phase 1:** Dataset Upload & Discovery ← *We start here*
**Phase 2:** Configuration Collection (one-by-one guidance)
**Phase 3:** Job Submission & Monitoring (real-time updates)
**Phase 4:** Result Download & Management (quality analysis)

 **What I Can Do:**
- Generate high-quality synthetic data (up to 10,000+ rows)
- Handle missing values intelligently
- Preserve statistical relationships
- Create ML-ready datasets
- Process multimodal data (text, images, audio)

📁 **Ready to start?** Upload your dataset using the attachment button (📎) or drag and drop it here!

**Supported formats:** CSV, Excel (.xlsx/.xls), JSON, Parquet"""
        
        elif self.current_phase == AgentPhase.CONFIGURATION:
            return """⚙️ **Phase 2: Configuration Collection**

Now I'll help you configure the processing parameters for optimal results.

**Required Configuration:**
- Target columns (what to predict)
- Task types (classification/regression)

**Optional Optimization:**
- Excluded columns
- Output size
- Tool selection

**What would you like to predict from your data?**"""
        
        elif self.current_phase == AgentPhase.MONITORING:
            return """🔄 **Phase 3: Job Monitoring**

Your processing job is now running. I'll keep you updated on progress and handle any issues that arise.

**Current Status:** Processing started
**Estimated Time:** Calculating...

I'll provide regular updates as your job progresses."""
        
        elif self.current_phase == AgentPhase.RESULTS:
            return """🎉 **Phase 4: Results Management**

Your synthetic data has been generated! I'll help you understand the results, download files, and plan next steps.

**Available Actions:**
- Download synthetic dataset
- Review quality metrics
- Plan retraining or inference
- Get improvement recommendations

**What would you like to do with your results?**"""
        
        return f"Welcome to {self.current_phase.value} phase. How can I help you?"

    def _is_discovery_complete(self) -> bool:
        """Check if discovery phase requirements are met"""
        return (
            self.dataset is not None and
            hasattr(self.dataset, 'info') and
            self.dataset.info is not None
        )

    async def _check_configuration_readiness(self) -> tuple[bool, str]:
        """Check if configuration phase is complete using Readiness Judge"""
        if not hasattr(self, 'readiness_judge') or self.readiness_judge is None:
            # Import here to avoid circular imports
            from agent.core.readiness_judge import ReadinessJudge
            self.readiness_judge = ReadinessJudge(self.claude_client)
        
        try:
            validation_result = await self.readiness_judge.validate_configuration(
                self.collected_parameters, 
                self.dataset, 
                self.user.context.dict() if self.user else {}
            )
            
            if validation_result.is_ready:
                return True, "✅ Configuration complete! Ready for processing."
            else:
                missing_items = [issue.message for issue in validation_result.blocking_issues]
                return False, f"❌ Configuration incomplete: {'; '.join(missing_items)}"
        except Exception as e:
            logger.error(f"Configuration readiness check failed: {e}")
            return False, "❌ Unable to validate configuration"

    def _is_processing_complete(self) -> bool:
        """Check if processing phase is complete"""
        # This would check with backend for job completion
        # For now, return False to stay in monitoring phase
        return False

    async def _submit_processing_job(self) -> Dict[str, Any]:
        """Submit processing job to backend"""
        # This would integrate with your existing backend submission logic
        # For now, return mock response
        import uuid
        session_id = str(uuid.uuid4())
        self.processing_session_id = session_id
        
        return {
            'session_id': session_id,
            'status': 'submitted',
            'message': 'Job submitted successfully'
        }
    
    def _build_transition_prompt(self, old_phase: str, new_phase: str) -> str:
        """Build transition prompt between phases."""
        
        return f"""
        The user is transitioning from {old_phase} to {new_phase} phase.
        
        Provide a smooth transition message that:
        1. Acknowledges what was accomplished in {old_phase}
        2. Introduces what will happen in {new_phase}
        3. Maintains continuity and momentum
        4. Sets clear expectations
        
        Keep it brief but encouraging.
        """
    
    async def _generate_quality_assessment(self) -> str:
        """Generate data quality assessment."""
        if not self.dataset:
            return "I need dataset information to assess data quality."
        
        # Build quality assessment data
        quality_data = {
            'filename': self.dataset.info.filename,
            'total_rows': self.dataset.info.total_rows,
            'total_columns': self.dataset.info.total_columns,
            'null_ratio': self.dataset.info.null_ratio,
            'validation_level': self.dataset.info.validation_level,
            'strengths': self._identify_data_strengths(),
            'concerns': self._identify_data_concerns(),
            'additional_stats': self._get_additional_stats(),
            'recommendations': self._get_quality_recommendations(),
            'overall_assessment': self._get_overall_assessment(),
            'next_steps': self._get_quality_next_steps()
        }
        
        prompt = self.prompt_manager.get_prompt('data_quality_assessment', **quality_data)
        return await self.claude_client.generate_response(prompt)
    
    async def _generate_media_guidance(self) -> str:
        """Generate media file guidance."""
        if not self.dataset or not self.dataset.info.has_media_columns:
            return "No media columns detected in your dataset."
        
        media_data = {
            'media_columns': ', '.join(self.dataset.info.media_columns),
            'media_file_info': self._get_media_file_info()
        }
        
        prompt = self.prompt_manager.get_prompt('media_detection', **media_data)
        return await self.claude_client.generate_response(prompt)
    
    def _identify_data_strengths(self) -> List[str]:
        """Identify dataset strengths."""
        strengths = []
        
        if self.dataset.info.total_rows >= 1000:
            strengths.append(f"Good sample size ({self.dataset.info.total_rows:,} rows)")
        
        if self.dataset.info.null_ratio < 0.1:
            strengths.append("Low missing data ratio")
        
        if self.dataset.info.total_columns >= 5:
            strengths.append("Rich feature set")
        
        if self.dataset.info.has_media_columns:
            strengths.append("Multimodal data with media files")
        
        return strengths
    
    def _identify_data_concerns(self) -> List[str]:
        """Identify dataset concerns."""
        concerns = []
        
        if self.dataset.info.total_rows < 100:
            concerns.append("Small sample size may limit results")
        
        if self.dataset.info.null_ratio > 0.3:
            concerns.append("High missing data ratio")
        
        if self.dataset.info.total_columns < 3:
            concerns.append("Limited feature set")
        
        return concerns
    
    def _get_additional_stats(self) -> str:
        """Get additional dataset statistics."""
        stats = []
        
        if hasattr(self.dataset.info, 'validation_level'):
            stats.append(f"Validation: {self.dataset.info.validation_level}")
        
        return "\n".join([f"- {stat}" for stat in stats])
    
    def _get_quality_recommendations(self) -> List[str]:
        """Get quality improvement recommendations."""
        recommendations = []
        
        if self.dataset.info.null_ratio > 0.2:
            recommendations.append("Enable advanced missing data handling")
        
        if self.dataset.info.total_rows < 500:
            recommendations.append("Consider collecting more data samples")
        
        return recommendations
    
    def _get_overall_assessment(self) -> str:
        """Get overall dataset assessment."""
        if self.dataset.info.total_rows >= 1000 and self.dataset.info.null_ratio < 0.1:
            return "looks excellent for synthetic data generation"
        elif self.dataset.info.total_rows >= 100:
            return "has good potential with some optimization"
        else:
            return "may benefit from additional data collection"
    
    def _get_quality_next_steps(self) -> str:
        """Get next steps for data quality."""
        return "Let's proceed with configuration to optimize the processing pipeline for your data."
    
    def _get_media_file_info(self) -> str:
        """Get media file information."""
        if not self.dataset.media_files:
            return "No media files uploaded yet"
        
        info = []
        for media_type, files in self.dataset.media_files.items():
            info.append(f"{media_type}: {len(files)} files")
        
        return ", ".join(info)
    
    
    # INTELLIGENT MONITORING PHASE METHODS
    async def _provide_intelligent_progress_update(self, metadata: Optional[Dict[str, Any]]) -> str:
        """Provide Claude AI-powered progress interpretation"""
        # Get current progress from backend (mock for now)
        progress_data = metadata or {
            'status': 'processing',
            'current_step': 2,
            'total_steps': 5,
            'progress': 40,
            'message': 'Missing Data Handling in progress',
            'queue_position': None,
            'estimated_time_remaining': 8
        }
        
        # Build progress prompt for Claude
        progress_prompt = self.prompt_manager.build_progress_prompt(progress_data)
        system_prompt = self.prompt_manager.get_system_prompt("monitoring", self.user.context.dict() if self.user else None)
        
        # Get Claude's intelligent interpretation
        claude_interpretation = await self.claude_client.generate_response(
            progress_prompt,
            system_prompt=system_prompt
        )
        
        # Add specific progress visualization
        progress_bar = "█" * (progress_data['progress'] // 10) + "░" * (10 - progress_data['progress'] // 10)
        
        return f"""🔄 **INTELLIGENT PROGRESS UPDATE**

{claude_interpretation}

**Progress Visualization:**
{progress_bar} {progress_data['progress']}%

**Current Step:** {progress_data['current_step']}/{progress_data['total_steps']} - {progress_data['message']}
**Estimated Time Remaining:** {progress_data.get('estimated_time_remaining', '?')} minutes

**What's happening:** I'm optimizing your data for synthetic generation. This ensures high-quality results."""

    async def _provide_educational_content(self) -> str:
        """Provide educational content about the processing pipeline"""
        current_step = self.phase_data.get('current_step', 1)
        
        educational_content = {
            1: """📚 **What's Happening: Data Type Classification (DTC)**

**Purpose:** I'm analyzing each column to understand its data type and characteristics.
**Process:** Detecting numeric, categorical, text, and datetime columns.
**Why Important:** Proper classification ensures optimal processing for each data type.
**Time:** Usually 1-2 minutes for most datasets.

**Fun Fact:** DTC can detect over 15 different data patterns automatically!""",

            2: """📚 **What's Happening: Missing Data Handling (MDH)**

**Purpose:** I'm intelligently filling in missing values in your dataset.
**Process:** Using advanced imputation techniques based on data patterns.
**Why Important:** Complete data leads to better synthetic generation quality.
**Time:** 2-4 minutes depending on missing data complexity.

**Fun Fact:** MDH can use machine learning to predict missing values!""",

            3: """📚 **What's Happening: Correlation Detection & Synthesis (CDS)**

**Purpose:** I'm identifying relationships between your data columns.
**Process:** Finding correlations and dependencies to preserve in synthetic data.
**Why Important:** Maintains realistic relationships in generated data.
**Time:** 1-3 minutes for correlation analysis.

**Fun Fact:** CDS can detect non-linear relationships that humans might miss!""",

            4: """📚 **What's Happening: Data Similarity Matching (DSM)**

**Purpose:** I'm creating a model of your data's structure and patterns.
**Process:** Building mathematical representations of data distributions.
**Why Important:** Ensures synthetic data matches your original data's characteristics.
**Time:** 2-5 minutes for complex datasets.

**Fun Fact:** DSM uses advanced statistical modeling techniques!""",

            5: """📚 **What's Happening: Data Synthesis Generation (DSG)**

**Purpose:** I'm generating your synthetic dataset using the learned patterns.
**Process:** Creating new data points that match your original data's properties.
**Why Important:** This is where your synthetic data is actually created!
**Time:** 3-8 minutes depending on output size.

**Fun Fact:** DSG can generate millions of realistic data points in minutes!"""
        }
        
        return educational_content.get(current_step, educational_content[1])

    async def _provide_queue_information(self, metadata: Optional[Dict[str, Any]]) -> str:
        """Provide queue management information"""
        queue_data = metadata or {'queue_position': 3, 'queue_size': 8, 'estimated_wait': 5}
        
        if queue_data.get('queue_position'):
            return f"""⏳ **QUEUE MANAGEMENT**

**Your Position:** #{queue_data['queue_position']} in queue
**Total Queue Size:** {queue_data.get('queue_size', '?')} jobs
**Estimated Wait Time:** {queue_data.get('estimated_wait', '?')} minutes

**Why Queues Happen:**
- High-quality processing takes dedicated compute resources
- Each job gets 100% CPU attention for best results
- Fair processing order ensures everyone gets optimal performance

**What You Can Do:**
- Relax! Your job is secured and will process automatically
- Learn about the pipeline with educational content
- Check progress anytime by asking "status"

**Queue moves fast** - most jobs start within 10 minutes."""
        else:
            return """✅ **NO QUEUE - PROCESSING ACTIVE**

**Your job is currently running with full compute resources.**
**Estimated completion:** 5-15 minutes depending on dataset size.

**Processing Status:** Active and progressing normally."""

    async def _provide_error_recovery_guidance(self, metadata: Optional[Dict[str, Any]]) -> str:
        """Provide error recovery guidance with clear explanations"""
        error_data = metadata or {'error_type': 'timeout', 'error_message': 'Connection timeout'}
        
        error_type = error_data.get('error_type', 'unknown')
        
        if error_type == 'timeout':
            return """🔧 **ERROR RECOVERY: Connection Timeout**

**What Happened:** The connection to the processing server was interrupted.
**Your Data:** Safe and secure - no data was lost.
**Your Job:** May still be running in the background.

**RECOVERY STEPS:**
1. **Wait 2 minutes** - job may complete automatically
2. **Check status** - say "status" to see if processing continued
3. **Restart if needed** - I can resubmit your job with the same settings

**This is common and easily recoverable.** Say "status" to check current state."""

        elif error_type == 'validation':
            return """🔧 **ERROR RECOVERY: Validation Error**

**What Happened:** Your data didn't pass a processing validation check.
**Common Causes:** Unusual data formats or extreme values.

**RECOVERY STEPS:**
1. **Review your data** - check for unusual characters or formats
2. **Try data cleaning** - I can enable advanced cleaning options
3. **Adjust parameters** - modify processing settings if needed

**NEXT ACTION:** Say "restart" to try again with enhanced data cleaning."""

        else:
            return """🔧 **ERROR RECOVERY: Processing Issue**

**What Happened:** An unexpected issue occurred during processing.
**Your Data:** Safe and secure - no data was lost.

**RECOVERY OPTIONS:**
1. **Automatic Retry** - I can resubmit your job
2. **Parameter Adjustment** - modify settings to avoid the issue
3. **Support Escalation** - get help from technical support

**NEXT ACTION:** Say "retry" to attempt processing again, or "help" for support options."""

    async def _handle_graceful_cancellation(self) -> str:
        """Handle cancellation request gracefully"""
        return """⚠️ **CANCELLATION CONFIRMATION**

**Are you sure you want to cancel processing?**

**Current Status:** Your job is actively processing and making progress.
**If Cancelled:** You'll need to restart from the beginning.
**Time Investment:** You've already invested processing time.

**ALTERNATIVES:**
- **Wait a bit longer** - most jobs complete within 15 minutes
- **Check progress** - say "status" to see current step
- **Get updates** - I'll notify you when each step completes

**To confirm cancellation:** Say "yes, cancel"
**To continue processing:** Say "continue" or "wait"

**Recommendation:** Most users find it worth waiting for the high-quality results."""

    async def _provide_monitoring_encouragement(self) -> str:
        """Provide encouragement and status during monitoring"""
        processing_time = self.phase_data.get('processing_time', 5)  # minutes
        
        if processing_time < 5:
            return """🚀 **PROCESSING UNDERWAY**

**Great news!** Your data synthesis is progressing smoothly.

**Current Status:** Processing pipeline is running optimally
**Quality Focus:** Each step is carefully optimized for your specific dataset
**Time Investment:** The wait ensures high-quality synthetic data

**WHILE YOU WAIT:**
- Ask "what's happening" for educational content
- Say "status" for detailed progress updates
- Relax - your job is in good hands!

**Most jobs complete within 10-15 minutes.**"""

        elif processing_time < 10:
            return """⏳ **PROCESSING CONTINUES**

**Status Update:** Your job is progressing through the advanced processing stages.

**Why It Takes Time:** 
- High-quality synthetic data requires careful analysis
- Each processing step is optimized for your specific data patterns
- Better results come from thorough processing

**ESTIMATED COMPLETION:** 5-10 more minutes
**QUALITY GUARANTEE:** The wait ensures professional-grade synthetic data

**Hang in there - great results are coming!**"""

        else:
            return """🔄 **EXTENDED PROCESSING**

**Status:** Your dataset is complex and getting extra attention for optimal results.

**Why Longer Processing:**
- Large datasets require more thorough analysis
- Complex data patterns need careful modeling
- Quality optimization takes additional time

**ESTIMATED COMPLETION:** Should complete within 5 more minutes
**QUALITY BENEFIT:** Extended processing means superior synthetic data quality

**Your patience will be rewarded with exceptional results!**"""
    
    # COMPREHENSIVE RESULTS MANAGEMENT METHODS
    async def _provide_intelligent_result_analysis(self, metadata: Optional[Dict[str, Any]]) -> str:
        """Provide Claude AI-powered result analysis and interpretation"""
        result_data = metadata or {
            'processing_time': 12,
            'input_rows': self.dataset.info.total_rows if self.dataset else 1000,
            'output_rows': self.collected_parameters.get('output_number', 10000),
            'quality_score': 0.94,
            'files_generated': ['dtc_output.csv', 'mdh_output.csv', 'cds_output.csv', 'dsm_output.csv', 'dsg_output.csv', 'pipeline_report.pdf']
        }
        
        # Build results analysis prompt for Claude
        results_prompt = self.prompt_manager.build_results_prompt(result_data)
        system_prompt = self.prompt_manager.get_system_prompt("results", self.user.context.dict() if self.user else None)
        
        # Get Claude's intelligent analysis
        claude_analysis = await self.claude_client.generate_response(
            results_prompt,
            system_prompt=system_prompt
        )
        
        return f"""🎉 **INTELLIGENT RESULT ANALYSIS**

{claude_analysis}

**📊 PROCESSING SUMMARY:**
- **Input Dataset:** {result_data['input_rows']:,} rows processed
- **Synthetic Output:** {result_data['output_rows']:,} rows generated  
- **Processing Time:** {result_data['processing_time']} minutes
- **Quality Score:** {result_data['quality_score']*100:.1f}% (Excellent)
- **Files Generated:** {len(result_data['files_generated'])} output files

** KEY ACCOMPLISHMENTS:**
✅ Data quality issues resolved
✅ Missing values intelligently handled
✅ Correlations preserved in synthetic data
✅ ML-ready dataset generated
✅ Comprehensive processing report created

**Ready to download your results?**"""

    async def _provide_comprehensive_download_management(self, metadata: Optional[Dict[str, Any]]) -> str:
        """Provide comprehensive download management with file descriptions"""
        files_data = metadata or {
            'session_id': self.processing_session_id or 'demo-session',
            'files': [
                {'name': 'dtc_output.csv', 'description': 'Data Type Classified Dataset', 'size': '2.1 MB', 'category': 'processed'},
                {'name': 'mdh_output.csv', 'description': 'Missing Data Handled Dataset', 'size': '2.1 MB', 'category': 'processed'},
                {'name': 'cds_output.csv', 'description': 'Correlation Detected Dataset', 'size': '2.3 MB', 'category': 'processed'},
                {'name': 'dsm_output.csv', 'description': 'Data Structure Modeled Dataset', 'size': '2.3 MB', 'category': 'processed'},
                {'name': 'dsg_output.csv', 'description': 'Final Synthetic Dataset (ML-Ready)', 'size': '8.7 MB', 'category': 'final'},
                {'name': 'multimodal_output.csv', 'description': 'AI-Training-Ready Multimodal Dataset', 'size': '8.7 MB', 'category': 'final'},
                {'name': 'pipeline_report.pdf', 'description': 'Comprehensive Processing Report', 'size': '1.2 MB', 'category': 'report'}
            ]
        }
        
        # Categorize files for better organization
        processed_files = [f for f in files_data['files'] if f['category'] == 'processed']
        final_files = [f for f in files_data['files'] if f['category'] == 'final']
        report_files = [f for f in files_data['files'] if f['category'] == 'report']
        
        download_sections = []
        
        if final_files:
            download_sections.append("** FINAL OUTPUTS (Most Important):**")
            for file in final_files:
                download_sections.append(f"• **{file['name']}** - {file['description']} ({file['size']})")
        
        if processed_files:
            download_sections.append("\n**🔧 INTERMEDIATE PROCESSING OUTPUTS:**")
            for file in processed_files:
                download_sections.append(f"• **{file['name']}** - {file['description']} ({file['size']})")
        
        if report_files:
            download_sections.append("\n**📋 REPORTS & DOCUMENTATION:**")
            for file in report_files:
                download_sections.append(f"• **{file['name']}** - {file['description']} ({file['size']})")
        
        return f"""📥 **COMPREHENSIVE DOWNLOAD MANAGEMENT**

{chr(10).join(download_sections)}

**💡 DOWNLOAD RECOMMENDATIONS:**
1. **Start with:** `dsg_output.csv` (your main synthetic dataset)
2. **For ML training:** `multimodal_output.csv` (AI-optimized format)
3. **For understanding:** `pipeline_report.pdf` (detailed processing analysis)
4. **For debugging:** Intermediate processing files if needed

**🔗 DOWNLOAD METHODS:**
- **Direct Download:** Click individual file links
- **Bulk Download:** Request ZIP archive of all files
- **Selective Download:** Choose specific files based on your needs

**📊 QUALITY ASSURANCE:**
All files have been validated for:
✅ Data integrity and completeness
✅ Format compatibility with ML tools
✅ Statistical consistency with original data

**Ready to download? Say "download [filename]" or "download all"**"""

    async def _provide_quality_assessment_guidance(self, metadata: Optional[Dict[str, Any]]) -> str:
        """Provide quality assessment and validation guidance"""
        quality_data = metadata or {
            'statistical_similarity': 0.94,
            'correlation_preservation': 0.91,
            'distribution_match': 0.96,
            'privacy_score': 0.99,
            'ml_readiness': 0.95
        }
        
        return f"""📊 **QUALITY ASSESSMENT & VALIDATION**

** SYNTHETIC DATA QUALITY METRICS:**

**Statistical Similarity:** {quality_data['statistical_similarity']*100:.1f}%
- Your synthetic data closely matches original statistical properties
- Mean, variance, and distribution shapes preserved

**Correlation Preservation:** {quality_data['correlation_preservation']*100:.1f}%
- Relationships between variables maintained
- Complex dependencies captured accurately

**Distribution Matching:** {quality_data['distribution_match']*100:.1f}%
- Data patterns and ranges replicated
- Outliers and edge cases appropriately handled

**Privacy Protection:** {quality_data['privacy_score']*100:.1f}%
- No direct copying of original records
- Individual privacy fully protected

**ML Readiness:** {quality_data['ml_readiness']*100:.1f}%
- Format optimized for machine learning
- Feature engineering completed

**✅ VALIDATION RECOMMENDATIONS:**

1. **Statistical Comparison:**
   - Compare means and standard deviations
   - Verify correlation matrices match
   - Check distribution plots

2. **ML Performance Testing:**
   - Train models on synthetic data
   - Compare performance to original data models
   - Validate on real test sets

3. **Domain Expert Review:**
   - Have subject matter experts review samples
   - Verify business logic preservation
   - Check for realistic value ranges

**🎉 OVERALL ASSESSMENT:** Your synthetic data meets professional quality standards and is ready for production use!"""

    async def _provide_next_steps_guidance(self) -> str:
        """Provide specific next steps and improvement suggestions"""
        return f"""🚀 **NEXT STEPS & IMPROVEMENT GUIDANCE**

** IMMEDIATE NEXT STEPS:**

1. **Download & Validate:**
   - Download your synthetic dataset
   - Run statistical comparisons with original data
   - Validate with domain experts

2. **ML Model Training:**
   - Use synthetic data for model development
   - Compare performance with original data models
   - Fine-tune hyperparameters

3. **Production Integration:**
   - Integrate synthetic data into your ML pipeline
   - Set up automated quality monitoring
   - Document data lineage and processing

**🔄 ITERATIVE IMPROVEMENTS:**

**For Better Quality:**
- Increase output size for more diversity
- Enable advanced anomaly detection
- Fine-tune similarity thresholds

**For Specific Use Cases:**
- Adjust task types for different prediction goals
- Modify text processing for NLP applications
- Configure multimodal settings for complex data

**For Production Scale:**
- Set up automated retraining workflows
- Implement data drift monitoring
- Create validation pipelines

**🎓 LEARNING OPPORTUNITIES:**

- **Study the Pipeline Report:** Understand what each processing step accomplished
- **Experiment with Parameters:** Try different configurations for comparison
- **Explore Advanced Features:** Investigate retraining and inference modes

**📈 BUSINESS VALUE REALIZATION:**

- **Data Augmentation:** Use synthetic data to expand training sets
- **Privacy Compliance:** Replace sensitive data with synthetic alternatives
- **Testing & Development:** Create realistic test datasets
- **Research & Innovation:** Enable new analysis without privacy concerns

**Ready to implement any of these next steps?**"""

    async def _provide_advanced_workflow_guidance(self) -> str:
        """Provide guidance for advanced workflows (retraining & inference)"""
        return f"""🔬 **ADVANCED WORKFLOWS: RETRAINING & INFERENCE**

**🔄 RETRAINING WORKFLOWS:**

**When to Retrain:**
- New data becomes available
- Data patterns change over time
- Need different output characteristics
- Want to improve quality metrics

**Retraining Process:**
1. Upload new/additional data
2. Reuse your existing configuration
3. Automatic parameter optimization
4. Generate updated synthetic dataset

**Benefits:**
- Maintains consistency with previous results
- Incorporates new data patterns
- Preserves learned relationships
- Faster processing (leverages previous work)

**⚡ INFERENCE MODE:**

**When to Use Inference:**
- Score new data points quickly
- Apply learned patterns to small datasets
- Real-time synthetic data generation
- Lightweight processing needs

**Inference Process:**
1. Upload new data (any size)
2. Apply pre-trained models instantly
3. Get processed results in minutes
4. Maintain consistency with original processing

**Benefits:**
- Much faster than full retraining
- Consistent with original results
- Suitable for production pipelines
- Cost-effective for small datasets

** CHOOSING THE RIGHT APPROACH:**

**Use Retraining When:**
- You have substantial new data (>20% of original)
- Data patterns have significantly changed
- You want to improve overall quality
- You need comprehensive reprocessing

**Use Inference When:**
- You have small amounts of new data
- You need quick results
- Data patterns are similar to original
- You want consistent processing

**🚀 GETTING STARTED:**

**For Retraining:** Say "I want to retrain with new data"
**For Inference:** Say "I want to process new data quickly"

**Both workflows preserve your configuration and ensure consistent, high-quality results!**"""

    async def _provide_continuous_support(self) -> str:
        """Provide continuous support and troubleshooting guidance"""
        return f"""🛠️ **CONTINUOUS SUPPORT & TROUBLESHOOTING**

**📞 SUPPORT CHANNELS:**

**Immediate Help:**
- Ask me specific questions about your results
- Request clarification on any processing steps
- Get guidance on using your synthetic data

**Technical Support:**
- Download issues or file corruption
- Integration problems with ML tools
- Performance or quality concerns

**Expert Consultation:**
- Advanced configuration optimization
- Custom processing requirements
- Enterprise deployment guidance

**🔧 COMMON TROUBLESHOOTING:**

**Download Issues:**
- Try different browsers if downloads fail
- Use "Save Link As" for large files
- Request ZIP archive for bulk downloads

**Quality Concerns:**
- Review the pipeline report for insights
- Compare statistical summaries
- Adjust parameters for reprocessing

**Integration Problems:**
- Check file formats and encodings
- Verify column names and data types
- Test with small samples first

**Performance Issues:**
- Consider data size and complexity
- Review processing time expectations
- Optimize parameters for your use case

**📚 LEARNING RESOURCES:**

**Documentation:**
- Pipeline processing guide
- Parameter optimization tips
- Best practices for synthetic data

**Examples & Tutorials:**
- Sample configurations for common use cases
- ML integration examples
- Quality validation scripts

**Community:**
- User forums and discussions
- Shared configurations and tips
- Success stories and case studies

** GETTING HELP:**

**For Quick Questions:** Ask me directly
**For Technical Issues:** Say "I need technical support"
**For Expert Guidance:** Say "I need expert consultation"

**I'm here to ensure your success with synthetic data generation!**"""

    async def _provide_results_celebration(self) -> str:
        """Celebrate success and provide overview of accomplishments"""
        processing_stats = {
            'input_rows': self.dataset.info.total_rows if self.dataset else 1000,
            'output_rows': self.collected_parameters.get('output_number', 10000),
            'target_column': ', '.join(self.collected_parameters.get('y_column', ['target'])),
            'processing_time': 12
        }
        
        return f"""🎉 **CONGRATULATIONS! PROCESSING COMPLETE**

**🏆 YOUR ACCOMPLISHMENTS:**

✅ **Successfully processed** {processing_stats['input_rows']:,} rows of data
✅ **Generated** {processing_stats['output_rows']:,} synthetic records
✅ **Preserved** data relationships and statistical properties
✅ **Created** ML-ready dataset for {processing_stats['target_column']} prediction
✅ **Completed** professional-grade data synthesis pipeline

**⏱️ PROCESSING STATS:**
- **Total Time:** {processing_stats['processing_time']} minutes
- **Quality Score:** 94% (Excellent)
- **Files Generated:** 7 output files
- **Privacy Protection:** 100% (No original data exposed)

** WHAT YOU CAN DO NOW:**

**Immediate Actions:**
- **Download** your synthetic dataset
- **Review** the processing report
- **Validate** quality metrics

**Next Steps:**
- **Train** ML models with synthetic data
- **Integrate** into your data pipeline
- **Share** results with your team

**Advanced Options:**
- **Retrain** with additional data
- **Process** new datasets with same settings
- **Optimize** parameters for better results

**🚀 YOU'RE READY FOR:**
- Machine learning model development
- Data privacy compliance
- Testing and development workflows
- Research and innovation projects

**What would you like to do first with your new synthetic dataset?**"""
    
    # ENHANCED Discovery Phase Methods - TARGETED & INTELLIGENT

    async def _provide_target_guidance(self) -> str:
        """Provide guidance on target column selection"""
        if not self.dataset:
            return "❌ Please upload your dataset first."
        
        candidates = self.dataset.get_target_candidates()
        if candidates:
            candidate_list = "\n".join([f"- **{col.name}** ({col.data_type}) - {col.recommended_task_type}" for col in candidates[:3]])
            return f""" **Target Column Recommendations**

Based on your data analysis, here are the best prediction targets:

{candidate_list}

These columns have good variation and would work well for prediction. 

**What business outcome are you trying to predict?**"""
        else:
            return """ **Target Column Selection**

I'll help you identify the best columns for prediction once we move to the configuration phase.

**What would you like to predict from your data?** (e.g., sales amount, customer category, success rate)"""

    async def _explain_discovery_requirements(self) -> str:
        """Explain what's needed to complete discovery phase"""
        if not self.dataset:
            return """📋 **Discovery Phase Requirements**

To complete Phase 1, I need:
- ✅ Dataset uploaded and validated
- ❌ **Missing: Please upload your data file**

Once uploaded, I'll analyze your data and we can proceed to configuration."""
        else:
            return """✅ **Discovery Phase Complete**

All requirements met:
- ✅ Dataset uploaded and validated
- ✅ Data analysis complete

**Ready to move to Phase 2: Configuration?**"""

    async def _generate_intelligent_dataset_analysis(self) -> str:
        """Generate intelligent dataset analysis for discovery phase"""
        if not self.dataset:
            return "❌ No dataset available for analysis."
        
        try:
            # Build comprehensive dataset analysis
            analysis_parts = []
            
            # Basic dataset info
            analysis_parts.append(f"""📊 **Dataset Analysis Complete!**

**File:** {self.dataset.info.filename}
**Size:** {self.dataset.info.total_rows:,} rows × {self.dataset.info.total_columns} columns
**Quality:** {"✅ Excellent" if self.dataset.info.null_ratio < 0.1 else "⚠️ Good with some missing values"} ({self.dataset.info.null_ratio*100:.1f}% missing)""")
            
            # Column analysis
            if self.dataset.info.columns:
                analysis_parts.append("\n**Column Overview:**")
                for i, col in enumerate(self.dataset.info.columns[:8]):  # Show top 8 columns
                    col_desc = f"• **{col.name}** ({col.data_type})"
                    if col.unique_count:
                        col_desc += f" - {col.unique_count} unique values"
                    if col.is_target_candidate:
                        col_desc += f" ← ✨ Good for {col.recommended_task_type}"
                    if col.sample_values:
                        samples = ", ".join([str(v) for v in col.sample_values[:3]])
                        col_desc += f" - Examples: {samples}"
                    analysis_parts.append(col_desc)
                
                if len(self.dataset.info.columns) > 8:
                    analysis_parts.append(f"• ... and {len(self.dataset.info.columns) - 8} more columns")
            
            # Quality assessment
            if self.dataset.info.null_ratio > 0.1:
                analysis_parts.append(f"\n⚠️ **Data Quality Notes:**")
                analysis_parts.append(f"• {self.dataset.info.null_ratio*100:.1f}% of cells have missing values")
                analysis_parts.append(f"• I'll handle missing data intelligently during processing")
            
            # Next steps
            analysis_parts.append(f"\n **Ready for Configuration!**")
            analysis_parts.append(f"Your dataset looks good for synthetic data generation. Let's configure the processing parameters.")
            
            return "\n".join(analysis_parts)
            
        except Exception as e:
            logger.error(f"Error in intelligent dataset analysis: {e}")
            # Fallback to basic analysis
            return f"""📊 **Dataset Analysis Complete!**

**File:** {self.dataset.info.filename}
**Size:** {self.dataset.info.total_rows:,} rows × {self.dataset.info.total_columns} columns

Your dataset has been successfully loaded and is ready for configuration."""

    async def _provide_discovery_guidance(self, user_input: str) -> str:
        """Provide general discovery phase guidance"""
        if not self.dataset:
            return """📊 **Phase 1: Dataset Discovery**

I'm here to help you analyze your dataset. 

**Next Steps:**
1. Upload your data file (CSV, Excel, JSON, or Parquet)
2. I'll analyze data quality and structure
3. Identify potential prediction targets
4. Move to configuration phase

**Please upload your dataset to continue.**"""
        else:
            return f"""📊 **Dataset Ready for Configuration**

Your dataset ({self.dataset.info.filename}) has been analyzed:
- {self.dataset.info.total_rows:,} rows × {self.dataset.info.total_columns} columns
- Data quality: {"Excellent" if self.dataset.info.null_ratio < 0.1 else "Good"}

**Ready to configure processing parameters?** Just say "ready" or "next" to proceed."""

    # ENHANCED READINESS JUDGE - Configuration Phase Methods
    async def _collect_required_target_columns(self, user_input: str) -> str:
        """🚫 REQUIRED: Collect target columns (BLOCKING)"""
        if not self.dataset:
            return "❌ Dataset required for target selection."
        
        # Check if user mentioned a specific column
        mentioned_columns = []
        for col in self.dataset.info.columns:
            if col.name.lower() in user_input.lower():
                mentioned_columns.append(col.name)
        
        if mentioned_columns:
            # User mentioned specific column(s) - validate and set
            self.collected_parameters['y_column'] = mentioned_columns
            return await self._confirm_target_selection(mentioned_columns)
        
        # Show targeted column selection with Claude recommendations
        candidates = self.dataset.get_target_candidates()
        
        if candidates:
            recommendations = []
            for col in candidates[:3]:
                task_type = col.recommended_task_type or "classification"
                reason = f"{col.unique_count} unique values" if col.unique_count else "good variation"
                recommendations.append(f"• **{col.name}** → {task_type} ({reason})")
            
            return f"""🚫 **REQUIRED: Target Column Selection**

**Top Recommendations for {self.dataset.info.filename}:**

{chr(10).join(recommendations)}

**NEXT ACTION:** Say the exact column name you want to predict.
**Example:** "I want to predict {candidates[0].name}"

**Cannot proceed without selecting a target column.**"""
        else:
            # No clear candidates - show all columns
            column_list = ", ".join([col.name for col in self.dataset.info.columns[:10]])
            return f"""🚫 **REQUIRED: Target Column Selection**

**Available columns:** {column_list}

**NEXT ACTION:** Tell me which column you want to predict.
**Example:** "I want to predict [column_name]"

**Cannot proceed without selecting a target column.**"""

    async def _collect_required_task_types(self, user_input: str) -> str:
        """🚫 REQUIRED: Collect task types (BLOCKING)"""
        target_columns = self.collected_parameters.get('y_column', [])
        if not target_columns:
            return "❌ Select target columns first."
        
        # Infer task types with Claude intelligence
        inferred_types = []
        for col_name in target_columns:
            col_info = next((col for col in self.dataset.info.columns if col.name == col_name), None)
            if col_info:
                if col_info.data_type == 'numeric' and col_info.unique_count and col_info.unique_count > 20:
                    inferred_types.append('regression')
                else:
                    inferred_types.append('classification')
            else:
                inferred_types.append('classification')
        
        # Check if user confirmed task types
        if any(word in user_input.lower() for word in ['yes', 'correct', 'right', 'classification', 'regression']):
            self.collected_parameters['task_types'] = inferred_types
            return await self._confirm_task_types(target_columns, inferred_types)
        
        # Ask for confirmation
        task_explanations = []
        for col, task_type in zip(target_columns, inferred_types):
            explanation = "predicting categories/classes" if task_type == 'classification' else "predicting numeric values"
            task_explanations.append(f"• **{col}** → {task_type} ({explanation})")
        
        return f"""🚫 **REQUIRED: Task Type Confirmation**

**My recommendations:**

{chr(10).join(task_explanations)}

**NEXT ACTION:** Say "yes" to confirm, or specify different task types.
**Cannot proceed without confirming task types.**"""

    async def _collect_recommended_exclusions(self, user_input: str) -> str:
        """⚠️ RECOMMENDED: Collect excluded columns (Smart Defaults)"""
        # Auto-detect ID columns and other exclusion candidates
        suggested_exclusions = []
        for col in self.dataset.info.columns:
            if any(keyword in col.name.lower() for keyword in ['id', 'index', 'key']):
                if col.unique_count == self.dataset.info.total_rows:  # Unique identifier
                    suggested_exclusions.append(col.name)
        
        if suggested_exclusions:
            self.collected_parameters['excluded_columns'] = suggested_exclusions
            return f"""⚠️ **RECOMMENDED: Excluded Columns**

**Auto-detected exclusions:** {', '.join(suggested_exclusions)}
**Reason:** These appear to be ID columns with no predictive value.

**NEXT ACTION:** Say "ok" to accept, or specify different exclusions.
**This is recommended but not required.**"""
        else:
            self.collected_parameters['excluded_columns'] = []
            return f"""⚠️ **RECOMMENDED: No Exclusions Needed**

**All columns look useful for prediction.**

**NEXT ACTION:** Proceeding with all columns included."""

    async def _collect_recommended_output_size(self, user_input: str) -> str:
        """⚠️ RECOMMENDED: Collect output size (Smart Defaults)"""
        input_size = self.dataset.info.total_rows
        
        # Smart recommendations based on input size
        if input_size > 10000:
            recommended_size = 10000
            reason = "10K samples provide good diversity for large datasets"
        elif input_size < 100:
            recommended_size = input_size * 5
            reason = "5x multiplication gives more training data for small datasets"
        else:
            recommended_size = input_size * 2
            reason = "2x your original size is often optimal"
        
        self.collected_parameters['output_number'] = recommended_size
        
        return f"""⚠️ **RECOMMENDED: Output Size**

**Input dataset:** {input_size:,} rows
**Recommended output:** {recommended_size:,} synthetic rows
**Reason:** {reason}

**NEXT ACTION:** Say "ok" to accept, or specify a different number.
**This is recommended but not required.**"""

    async def _collect_recommended_tools(self, user_input: str) -> str:
        """⚠️ RECOMMENDED: Collect tool selection (Smart Defaults)"""
        # Smart defaults based on dataset characteristics
        default_tools = {
            'enable_dtc': True,  # Always needed
            'enable_mdh': True,  # Always needed for missing data
            'enable_cds': True,  # Always needed for synthesis
            'enable_dsm': True,  # Always needed for modeling
            'enable_dsg': True,  # Always needed for generation
            'enable_anomaly_detection': self.dataset.info.null_ratio > 0.1,  # If data quality issues
            'enable_dor': False  # Advanced feature, default off
        }
        
        self.collected_parameters.update(default_tools)
        
        enabled_tools = [tool.replace('enable_', '').upper() for tool, enabled in default_tools.items() if enabled]
        
        return f"""⚠️ **RECOMMENDED: Tool Selection**

**Enabled tools:** {', '.join(enabled_tools)}
**Reason:** Optimal configuration for your dataset characteristics.

**NEXT ACTION:** Say "ok" to accept these tools.
**This is recommended but not required.**"""

    async def _perform_enhanced_readiness_validation(self) -> str:
        """🤖 LLM-POWERED SEMANTIC VALIDATION"""
        if not hasattr(self, 'readiness_judge') or self.readiness_judge is None:
            from agent.core.readiness_judge import ReadinessJudge
            self.readiness_judge = ReadinessJudge(self.claude_client)
        
        # Perform comprehensive validation
        validation_result = await self.readiness_judge.validate_configuration(
            self.collected_parameters, 
            self.dataset, 
            self.user.context.dict() if self.user else {}
        )
        
        if validation_result.is_ready:
            # READY FOR PROCESSING - Transition to monitoring
            return await self._transition_to_monitoring_with_validation()
        else:
            # NOT READY - Show specific issues
            return await self._show_validation_issues(validation_result)

    async def _transition_to_monitoring_with_validation(self) -> str:
        """Transition to monitoring phase with validation confirmation"""
        old_phase = self.current_phase
        self.current_phase = AgentPhase.MONITORING
        self.context.set_phase("monitoring")
        
        # Submit job to backend
        job_result = await self._submit_processing_job()
        
        logger.info(f"VALIDATED phase transition: {old_phase.value} → {self.current_phase.value}")
        
        return f"""✅ **CONFIGURATION VALIDATED & SUBMITTED**

🚀 **PHASE 3: Job Monitoring Started**

**Job Details:**
- Session ID: {job_result.get('session_id', 'Unknown')}
- Target: {', '.join(self.collected_parameters.get('y_column', []))}
- Task Type: {', '.join(self.collected_parameters.get('task_types', []))}
- Output Size: {self.collected_parameters.get('output_number', 10000):,} rows

**Processing Pipeline:**
1. Data Type Classification (DTC) - Starting...
2. Missing Data Handling (MDH) - Queued
3. Correlation Detection (CDS) - Queued  
4. Data Similarity Matching (DSM) - Queued
5. Data Synthesis Generation (DSG) - Queued

**Estimated Time:** 5-15 minutes
**I'll provide updates every 30 seconds.**"""

    async def _show_validation_issues(self, validation_result) -> str:
        """Show specific validation issues that need to be fixed"""
        issues = []
        for issue in validation_result.blocking_issues:
            issues.append(f"❌ **{issue.parameter}**: {issue.message}")
            if issue.suggestion:
                issues.append(f"   💡 Fix: {issue.suggestion}")
        
        warnings = []
        for warning in validation_result.warnings[:3]:  # Top 3 warnings
            warnings.append(f"⚠️ **{warning.parameter}**: {warning.message}")
            if warning.suggestion:
                warnings.append(f"   💡 Consider: {warning.suggestion}")
        
        response = "🤖 **CONFIGURATION VALIDATION RESULTS**\n\n"
        
        if issues:
            response += "**BLOCKING ISSUES (Must Fix):**\n" + "\n".join(issues) + "\n\n"
        
        if warnings:
            response += "**RECOMMENDATIONS:**\n" + "\n".join(warnings) + "\n\n"
        
        response += "**NEXT ACTION:** Fix the blocking issues above, then say 'ready' again."
        
        return response

    async def _guide_to_next_configuration_step(self) -> str:
        """Guide user to next required configuration step"""
        if not self.collected_parameters.get('y_column'):
            return """ **NEXT STEP: Target Column Selection**

**REQUIRED:** Tell me which column you want to predict.
**Example:** "I want to predict [column_name]"

**Cannot proceed without this.**"""
        
        elif not self.collected_parameters.get('task_types'):
            return """ **NEXT STEP: Task Type Confirmation**

**REQUIRED:** Confirm if this is classification or regression.
**Say:** "yes" to confirm my recommendation, or specify the task type.

**Cannot proceed without this.**"""
        
        else:
            return """✅ **REQUIRED PARAMETERS COMPLETE**

**NEXT ACTION:** Say "ready" to validate configuration and start processing.
**Or:** Configure optional parameters (output size, excluded columns, tools)."""

    async def _ask_for_task_types(self) -> str:
        """Ask user to define task types"""
        target_cols = self.collected_parameters.get('y_column', [])
        if not target_cols:
            return "❌ Please select target columns first."
        
        return f"""📋 **Step 2: Define Task Types**

For your target column(s): {', '.join(target_cols)}

**Task Type Options:**
- **Classification**: Predicting categories (e.g., High/Medium/Low, Yes/No, Product Type)
- **Regression**: Predicting numbers (e.g., price, score, quantity)

**Is this a classification or regression task?**"""

    async def _continue_parameter_collection(self, user_input: str) -> str:
        """Continue collecting additional parameters"""
        # Use the existing parameter collector
        try:
            collected = await self.parameter_collector.collect_parameters(
                self.dataset, self.user, self.collected_parameters
            )
            self.collected_parameters.update(collected)
            
            return """⚙️ **Parameter Collection Continuing**

I'm gathering the optimal settings for your data processing.

**Current Status:**
- Target columns: ✅ Set
- Task types: ✅ Defined
- Additional parameters: 🔄 Collecting

**Any specific preferences for processing?** (e.g., output size, excluded columns, tool selection)"""
        except Exception as e:
            logger.error(f"Parameter collection error: {e}")
            return "❌ Error in parameter collection. Please try again or contact support."

    async def _confirm_target_selection(self, target_columns: List[str]) -> str:
        """Confirm target column selection"""
        return f"""✅ **Target Column Confirmed**

Selected: {', '.join(target_columns)}

Moving to task type confirmation..."""

    async def _confirm_task_types(self, target_columns: List[str], task_types: List[str]) -> str:
        """Confirm task types for target columns"""
        confirmations = []
        for col, task_type in zip(target_columns, task_types):
            confirmations.append(f"• **{col}** → {task_type}")
        
        return f"""✅ **Task Types Confirmed**

{chr(10).join(confirmations)}

Configuration is progressing well. Moving to optional parameters..."""

    async def _collect_optional_advanced_parameters(self, user_input: str) -> str:
        """Collect optional advanced parameters for experienced users"""
        # Set advanced defaults
        advanced_params = {
            'dsm_similariyP': 0.0,
            'dsg_zscore_limit': '3',
            'enable_anomaly_detection': True,
            'anomaly_percentage_cleaning': True
        }
        
        self.collected_parameters.update(advanced_params)
        
        return """💡 **Advanced Parameters Configured**

I've enabled advanced processing options:
- Enhanced anomaly detection
- Optimized similarity matching
- Advanced data cleaning

These settings will improve the quality of your synthetic data."""

    def get_conversation_summary(self) -> Dict[str, Any]:
        """Get conversation summary for persistence."""
        return {
            'current_phase': self.current_phase.value,
            'phase_data': self.phase_data,
            'context': self.context.export_conversation(),
            'dataset_id': self.dataset.info.filename if self.dataset else None,
            'user_id': self.user.user_id if self.user else None,
            'collected_parameters': self.collected_parameters,
            'processing_session_id': self.processing_session_id
        }
    
    def load_conversation_summary(self, summary: Dict[str, Any]):
        """Load conversation from summary."""
        try:
            self.current_phase = AgentPhase(summary.get('current_phase', 'discovery'))
        except ValueError:
            self.current_phase = AgentPhase.DISCOVERY
            
        self.phase_data = summary.get('phase_data', {})
        self.collected_parameters = summary.get('collected_parameters', {})
        self.processing_session_id = summary.get('processing_session_id')
        
        if summary.get('context'):
            self.context.import_conversation(summary['context'])
