"""
Main entry point for the AI Data Synthesis Agent.
"""

import asyncio
import logging
import os
from typing import Optional
from pathlib import Path

from models.user import User, UserContext, UserPreferences, ExperienceLevel
from models.dataset import Dataset, DatasetInfo, ColumnInfo, DataType
from agent.llm.claude_client import ClaudeClient
from agent.core.conversation_manager import ConversationManager, AgentPhase
from agent.core.readiness_judge import ReadinessJudge

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DataSynthesisAgent:
    """
    Main AI Data Synthesis Agent class.
    Orchestrates the 4-phase workflow with Claude AI integration.
    """
    
    def __init__(self):
        """Initialize the agent."""
        self.claude_client: Optional[ClaudeClient] = None
        self.conversation_manager: Optional[ConversationManager] = None
        self.readiness_judge: Optional[ReadinessJudge] = None
        
        # Initialize components
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize agent components."""
        try:
            # Initialize Claude client
            self.claude_client = ClaudeClient()
            logger.info("Claude AI client initialized successfully")
            
            # Initialize conversation manager
            self.conversation_manager = ConversationManager(self.claude_client)
            logger.info("Conversation manager initialized")
            
            # Initialize readiness judge
            self.readiness_judge = ReadinessJudge(self.claude_client)
            logger.info("Readiness judge initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize agent components: {e}")
            raise
    
    async def start_interactive_session(self, user: Optional[User] = None):
        """
        Start an interactive session with the agent.
        
        Args:
            user: Optional user information
        """
        if not user:
            user = self._create_demo_user()
        
        print("🤖 AI Data Synthesis Agent - Phase-Driven Workflow")
        print("=" * 60)
        print("Welcome! I'll guide you through a targeted 4-phase process:")
        print()
        print("📊 Phase 1: Dataset Upload & Discovery")
        print("⚙️  Phase 2: Configuration Collection") 
        print("🔄 Phase 3: Job Submission & Monitoring")
        print("🎉 Phase 4: Result Download & Management")
        print()
        print("I'll automatically transition between phases when requirements are met.")
        print("=" * 60)
        print()
        
        # Start conversation in discovery phase
        try:
            welcome_message = await self.conversation_manager.start_conversation(user, "discovery")
            print(f"Agent: {welcome_message}")
            print()
            
            # Show current phase
            current_phase = self.conversation_manager.current_phase
            print(f"📍 Current Phase: {current_phase.value.title()}")
            print()
            
            # Interactive loop
            await self._interactive_loop()
            
        except Exception as e:
            logger.error(f"Error in interactive session: {e}")
            print(f"❌ Error: {e}")
    
    async def _interactive_loop(self):
        """Run the interactive conversation loop with phase tracking."""
        while True:
            try:
                # Show current phase status
                current_phase = self.conversation_manager.current_phase
                phase_indicator = {
                    "discovery": "📊",
                    "configuration": "⚙️",
                    "monitoring": "🔄", 
                    "results": "🎉"
                }.get(current_phase.value, "🤖")
                
                # Get user input with phase indicator
                user_input = input(f"{phase_indicator} You: ").strip()
                
                if not user_input:
                    continue
                
                # Handle special commands
                if user_input.lower() in ['quit', 'exit', 'bye']:
                    print("Agent: Goodbye! Thanks for using the AI Data Synthesis Agent.")
                    break
                
                elif user_input.lower() == 'help':
                    self._show_phase_help()
                    continue
                
                elif user_input.lower() == 'status':
                    self._show_phase_status()
                    continue
                
                elif user_input.lower().startswith('demo'):
                    await self._run_demo_scenario(user_input)
                    continue
                
                # Process user input through phase-driven system
                old_phase = current_phase
                response = await self.conversation_manager.handle_user_input(user_input)
                new_phase = self.conversation_manager.current_phase
                
                print(f"Agent: {response}")
                
                # Show phase transition if occurred
                if old_phase != new_phase:
                    print(f"\n🔄 Phase Transition: {old_phase.value.title()} → {new_phase.value.title()}")
                
                print()
                
            except KeyboardInterrupt:
                print("\n\nAgent: Session interrupted. Goodbye!")
                break
            except Exception as e:
                logger.error(f"Error processing user input: {e}")
                print(f"❌ Error: {e}")
                print()
    
    def _show_phase_help(self):
        """Show phase-specific help information."""
        current_phase = self.conversation_manager.current_phase
        
        print(f"\n📚 Help - {current_phase.value.title()} Phase")
        print("=" * 40)
        
        if current_phase == AgentPhase.DISCOVERY:
            print("📊 Phase 1: Dataset Upload & Discovery")
            print("- Upload your dataset file (CSV, Excel, JSON, Parquet)")
            print("- Ask for data analysis and quality assessment")
            print("- Get target column recommendations")
            print("- Say 'ready' when you want to proceed to configuration")
            
        elif current_phase == AgentPhase.CONFIGURATION:
            print("⚙️ Phase 2: Configuration Collection")
            print("- Select target columns for prediction")
            print("- Define task types (classification/regression)")
            print("- Configure excluded columns and output size")
            print("- Choose processing tools")
            print("- Say 'validate' to check readiness")
            
        elif current_phase == AgentPhase.MONITORING:
            print("🔄 Phase 3: Job Monitoring")
            print("- Check processing status and progress")
            print("- Monitor for errors or issues")
            print("- Cancel job if needed")
            print("- Wait for completion notification")
            
        elif current_phase == AgentPhase.RESULTS:
            print("🎉 Phase 4: Results Management")
            print("- Download synthetic dataset and reports")
            print("- Review quality metrics")
            print("- Plan retraining or inference")
            print("- Get improvement recommendations")
        
        print("\n🔧 General Commands:")
        print("- 'help': Show this help")
        print("- 'status': Show current phase status")
        print("- 'demo dataset': Load demo data")
        print("- 'quit': Exit the agent")
        print()

    def _show_phase_status(self):
        """Show current phase status and progress."""
        current_phase = self.conversation_manager.current_phase
        
        print(f"\n📍 Current Phase: {current_phase.value.title()}")
        print("=" * 40)
        
        # Show phase progress
        phases = ["discovery", "configuration", "monitoring", "results"]
        current_index = phases.index(current_phase.value)
        
        for i, phase in enumerate(phases):
            if i < current_index:
                print(f"✅ Phase {i+1}: {phase.title()}")
            elif i == current_index:
                print(f"🔄 Phase {i+1}: {phase.title()} ← Current")
            else:
                print(f"⏳ Phase {i+1}: {phase.title()}")
        
        # Show phase-specific status
        if current_phase == AgentPhase.DISCOVERY:
            dataset_status = "✅ Uploaded" if self.conversation_manager.dataset else "❌ Not uploaded"
            print(f"\nDataset: {dataset_status}")
            
        elif current_phase == AgentPhase.CONFIGURATION:
            params = self.conversation_manager.collected_parameters
            target_status = "✅ Set" if params.get('y_column') else "❌ Not set"
            task_status = "✅ Defined" if params.get('task_types') else "❌ Not defined"
            print(f"\nTarget columns: {target_status}")
            print(f"Task types: {task_status}")
            
        elif current_phase == AgentPhase.MONITORING:
            session_id = self.conversation_manager.processing_session_id
            print(f"\nProcessing session: {session_id or 'Not started'}")
            
        print()
    
    async def _run_demo_scenario(self, command: str):
        """Run demo scenarios."""
        if 'dataset' in command.lower():
            await self._demo_dataset_analysis()
        elif 'config' in command.lower():
            await self._demo_configuration()
        elif 'params' in command.lower():
            await self._demo_parameter_collection()
        else:
            print("Available demos: 'demo dataset', 'demo config', 'demo params'")
    
    async def _demo_dataset_analysis(self):
        """Demo dataset analysis."""
        print("\n Demo: Dataset Analysis")
        print("-" * 30)
        
        # Create demo dataset
        demo_dataset = self._create_demo_dataset()
        
        # Set dataset and get analysis
        try:
            analysis = await self.conversation_manager.set_dataset(demo_dataset)
            print(f"Agent: {analysis}")
            print()
        except Exception as e:
            print(f"❌ Demo error: {e}")
    
    async def _demo_configuration(self):
        """Demo configuration collection and validation."""
        print("\n⚙️ Demo: Parameter Collection & Validation")
        print("-" * 45)
        
        # Create demo dataset and user
        demo_dataset = self._create_demo_dataset()
        demo_user = self._create_demo_user()
        
        try:
            # Set up conversation manager with dataset
            await self.conversation_manager.set_dataset(demo_dataset)
            self.conversation_manager.user = demo_user
            self.conversation_manager.current_phase = "configuration"
            
            print(" Starting parameter collection...")
            
            # Demonstrate parameter collection
            collection_result = await self.conversation_manager.start_parameter_collection()
            print(f"Collection Result: {collection_result}")
            
            # Show collected parameters
            params = self.conversation_manager.collected_parameters
            print(f"\n📋 Collected Parameters:")
            for key, value in params.items():
                if key in ['y_column', 'task_types', 'project_description', 'mdh_mode', 'output_number']:
                    print(f"  - {key}: {value}")
            
            # Validate configuration
            print(f"\n🔍 Validating configuration...")
            validation_response = await self.conversation_manager._handle_readiness_check()
            print(f"Validation Response: {validation_response}")
            
            print()
            
        except Exception as e:
            print(f"❌ Demo error: {e}")
    
    async def _demo_parameter_collection(self):
        """Demo the complete parameter collection workflow."""
        print("\n🎛️ Demo: Complete Parameter Collection Workflow")
        print("-" * 50)
        
        # Create demo dataset and user
        demo_dataset = self._create_demo_dataset()
        demo_user = self._create_demo_user()
        
        try:
            # Initialize parameter collector
            from agent.core.parameter_collector import ParameterCollector
            collector = ParameterCollector(self.claude_client)
            
            print("🚀 Starting comprehensive parameter collection...")
            print("This demonstrates the manager's [1-5] priority system:\n")
            
            # Show priority classification
            print("📊 Parameter Priority Classification:")
            print("  [1] ALWAYS ASK - Target columns, project description, MDH mode")
            print("  [2] MAY ASK - Output size, text processing, tool selection")
            print("  [3] CONSIDER IF MENTIONED - Advanced anomaly detection")
            print("  [4] IRRELEVANT TO USER - Session IDs, file paths")
            print("  [5] UNAVAILABLE - Not implemented features")
            print()
            
            # Collect parameters
            collected = await collector.collect_parameters(demo_dataset, demo_user)
            
            print("✅ Parameter Collection Complete!")
            print("\n📋 Collected Parameters by Priority:")
            
            # Show Priority 1 parameters
            priority_1_params = ['y_column', 'project_description', 'excluded_columns', 'mdh_mode']
            print("\n🚫 Priority [1] - ALWAYS ASK (Blocking):")
            for param in priority_1_params:
                if param in collected:
                    print(f"  ✓ {param}: {collected[param]}")
            
            # Show Priority 2 parameters
            priority_2_params = ['task_types', 'output_number', 'text_mode', 'enable_anomaly_detection']
            print("\n⚠️ Priority [2] - MAY ASK (Context-dependent):")
            for param in priority_2_params:
                if param in collected:
                    print(f"  ✓ {param}: {collected[param]}")
            
            # Show Priority 3 defaults
            priority_3_params = ['anomaly_percentage_cleaning', 'dsg_mode', 'audio_dsg_mode']
            print("\n💡 Priority [3] - CONSIDER IF MENTIONED (Defaults set):")
            for param in priority_3_params:
                if param in collected:
                    print(f"  ✓ {param}: {collected[param]}")
            
            # Show Priority 4 automatic
            priority_4_params = ['session_id', 'idem_key', 'file_path']
            print("\n🔧 Priority [4] - IRRELEVANT TO USER (Automatic):")
            for param in priority_4_params:
                if param in collected:
                    print(f"  ✓ {param}: {str(collected[param])[:50]}...")
            
            print(f"\n📊 Total Parameters Collected: {len(collected)}")
            print("🎉 Ready for backend submission!")
            
        except Exception as e:
            print(f"❌ Demo error: {e}")
    
    def _create_demo_user(self) -> User:
        """Create a demo user for testing."""
        preferences = UserPreferences(
            experience_level=ExperienceLevel.INTERMEDIATE,
            preferred_explanations=True,
            verbose_progress=True
        )
        
        context = UserContext(
            preferences=preferences,
            session_history=[]
        )
        
        return User(
            user_id="demo_user",
            name="Demo User",
            context=context,
            is_authenticated=True
        )
    
    def _create_demo_dataset(self) -> Dataset:
        """Create a demo dataset for testing."""
        columns = [
            ColumnInfo(
                name="id",
                data_type=DataType.NUMERIC,
                null_count=0,
                unique_count=1000,
                sample_values=[1, 2, 3],
                is_target_candidate=False
            ),
            ColumnInfo(
                name="price",
                data_type=DataType.NUMERIC,
                null_count=5,
                unique_count=800,
                sample_values=[29.99, 45.50, 12.75],
                is_target_candidate=True,
                recommended_task_type="regression"
            ),
            ColumnInfo(
                name="category",
                data_type=DataType.CATEGORICAL,
                null_count=2,
                unique_count=5,
                sample_values=["Electronics", "Books", "Clothing"],
                is_target_candidate=True,
                recommended_task_type="classification"
            ),
            ColumnInfo(
                name="description",
                data_type=DataType.TEXT,
                null_count=10,
                unique_count=950,
                sample_values=["High quality product", "Best seller", "Limited edition"],
                is_target_candidate=False
            ),
            ColumnInfo(
                name="rating",
                data_type=DataType.NUMERIC,
                null_count=15,
                unique_count=50,
                sample_values=[4.5, 3.8, 4.9],
                is_target_candidate=True,
                recommended_task_type="regression"
            )
        ]
        
        dataset_info = DatasetInfo(
            filename="demo_products.csv",
            file_size_bytes=1024000,
            file_size_mb=1.0,
            total_rows=1000,
            total_columns=5,
            columns=columns,
            has_media_columns=False,
            validation_level="full",
            null_ratio=0.032,
            warnings=[]
        )
        
        return Dataset(
            info=dataset_info,
            file_path="/demo/demo_products.csv",
            created_at="2024-01-01T00:00:00"
        )


async def main():
    """Main entry point."""
    try:
        agent = DataSynthesisAgent()
        await agent.start_interactive_session()
    except Exception as e:
        logger.error(f"Failed to start agent: {e}")
        print(f"❌ Failed to start agent: {e}")
        print("\n💡 Make sure you have:")
        print("1. Set ANTHROPIC_API_KEY environment variable")
        print("2. Installed all required dependencies")
        print("3. Proper network connectivity")


if __name__ == "__main__":
    asyncio.run(main())