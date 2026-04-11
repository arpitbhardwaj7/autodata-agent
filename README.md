# AI Data Synthesis Agent

A conversational AI agent powered by Claude 3.5 Sonnet that guides users through a comprehensive 4-phase data synthesis workflow, integrating seamlessly with the existing Datatoolpacks backend.

## 🌟 Features

### 🤖 **Claude 3.5 Sonnet Integration**
- Natural language conversations throughout the entire workflow
- Context-aware responses based on user experience level
- Intelligent recommendations and guidance

### 📊 **4-Phase Workflow**

**Phase 1: Dataset Upload & Discovery**
- Intelligent dataset analysis and summarization
- Data quality assessment with actionable insights
- Media file detection and upload guidance
- Target column recommendations

**Phase 2: Configuration Collection with Readiness Judge**
- Conversational parameter collection
- Smart defaults based on data characteristics
- Comprehensive validation (required, recommended, optional)
- LLM-powered semantic validation

**Phase 3: Job Submission & Monitoring**
- Real-time progress updates with natural language explanations
- Queue position tracking and time estimates
- Error handling with clear recovery guidance
- Heartbeat monitoring and auto-cancellation prevention

**Phase 4: Result Download & Management**
- Intelligent result interpretation and explanation
- Quality assessment and improvement suggestions
- Retraining and inference workflow support
- Next steps guidance

### 🧠 **Advanced Capabilities**
- **Readiness Judge**: Multi-layer validation system ensuring configuration completeness
- **Context Management**: Maintains conversation history and user preferences
- **Response Parsing**: Structured extraction of insights from LLM responses
- **Error Recovery**: Graceful handling of failures with user-friendly explanations

## 🏗️ Architecture

```
Data-Synthesis-AI-Agent/
├── agent/                          # 🤖 AI Agent Core
│   ├── main.py                     # Agent entry point
│   ├── core/                       # Core components
│   │   ├── readiness_judge.py      # Configuration validation
│   │   ├── conversation_manager.py # Conversation flow
│   │   └── parameter_collector.py  # Parameter collection
│   ├── llm/                        # LLM Integration
│   │   ├── claude_client.py        # Claude API client
│   │   ├── prompt_manager.py       # Prompt templates
│   │   ├── conversation_context.py # Context management
│   │   └── response_parser.py      # Response parsing
│   ├── prompts/                    # Prompt templates
│   │   ├── system_prompts.py       # System prompts
│   │   ├── discovery_prompts.py    # Phase 1 prompts
│   │   ├── configuration_prompts.py # Phase 2 prompts
│   │   ├── monitoring_prompts.py   # Phase 3 prompts
│   │   └── results_prompts.py      # Phase 4 prompts
│   └── phases/                     # Phase implementations
├── models/                         # Data models
├── interfaces/                     # User interfaces
└── tests/                         # Test suite
```

## 🚀 Quick Start

### Prerequisites

1. **Python 3.8+**
2. **Claude API Key** from Anthropic
3. **Dependencies** (see requirements.txt)

### Installation

1. **Clone the repository:**
```bash
git clone <repository-url>
cd Data-Synthesis-AI-Agent
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Set up environment variables:**
```bash
export ANTHROPIC_API_KEY=your_claude_api_key_here
export BACKEND_BASE_URL=http://localhost:5000  # Your Datatoolpacks backend
```

4. **Run the agent:**
```bash
python scripts/run_agent.py
```

### Interactive Demo

```bash
# Start the agent
python scripts/run_agent.py

# Try these commands:
help                    # Show available commands
demo dataset           # Analyze a demo dataset
demo config            # Validate a demo configuration
```

## 💬 Usage Examples

### Dataset Discovery
```
You: I have a sales dataset with customer information
Agent: Exciting! I'd love to help you analyze your sales data. Can you tell me more about what columns you have and what business questions you're trying to answer?

You: I want to predict customer lifetime value
Agent: Perfect! Customer lifetime value prediction is a powerful use case. Based on typical sales datasets, I'd recommend looking at columns like purchase_amount, customer_age, purchase_frequency, and customer_segment as potential features...
```

### Configuration Guidance
```
You: What should I set for the output size?
Agent: Great question! For your dataset with 5,000 rows, I'd recommend starting with 10,000 synthetic samples. This gives you 2x your original data size, which is often optimal for:
- Training more robust models
- Having enough data for train/validation/test splits
- Maintaining statistical diversity
Would you like me to explain how output size affects quality?
```

### Readiness Validation
```
You: Am I ready to process?
Agent: Let me check your configuration...

✅ Required Parameters:
- Target columns: customer_lifetime_value ✓
- Task type: regression ✓

⚠️ Recommendations:
- Consider enabling TF-IDF for your product_description column
- Your output size (50,000) is quite large - consider 10,000 for better quality

Overall: Ready to process with minor optimizations suggested!
```

## 🔧 Configuration

### Environment Variables

```bash
# Claude AI Configuration
ANTHROPIC_API_KEY=your_api_key_here
CLAUDE_MODEL=claude-3-5-sonnet-20241022
CLAUDE_MAX_TOKENS=4096
CLAUDE_TEMPERATURE=0.7

# Agent Configuration
AGENT_LOG_LEVEL=INFO
AGENT_TIMEOUT_SECONDS=300
AGENT_MAX_RETRIES=3

# Backend Integration
BACKEND_BASE_URL=http://localhost:5000
BACKEND_TIMEOUT=30
```

### User Experience Levels

The agent adapts its communication style based on user experience:

- **Beginner**: Detailed explanations, avoids technical jargon
- **Intermediate**: Moderate detail with some technical terms
- **Advanced**: Efficient communication with technical language

## 🧪 Testing

```bash
# Run all tests
python -m pytest tests/

# Run specific test categories
python -m pytest tests/test_agent/
python -m pytest tests/test_integrations/

# Run with coverage
python -m pytest --cov=agent tests/
```

## 🔌 Backend Integration

The agent integrates with your existing Datatoolpacks backend through these endpoints:

- `POST /validate-csv` - Dataset validation and analysis
- `POST /process-data` - Job submission with idempotency
- `GET /progress/<session_id>` - Progress monitoring
- `POST /heartbeat/<session_id>` - Keep-alive mechanism
- `GET /result/<session_id>` - Result retrieval
- `POST /cancel/<session_id>` - Job cancellation

## 📈 Advanced Features

### Readiness Judge

Multi-layer validation system:
1. **Required Parameters**: Blocks submission if missing
2. **Data Consistency**: Validates logical constraints
3. **Recommended Parameters**: Warns about suboptimal settings
4. **LLM Semantic Analysis**: AI-powered configuration review

### Context Management

- Maintains conversation history across phases
- Preserves user preferences and experience level
- Tracks dataset information and processing state
- Supports conversation export/import for persistence

### Intelligent Prompting

- Phase-specific system prompts
- Dynamic prompt generation based on data characteristics
- User experience level adaptation
- Context-aware response generation

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Anthropic** for Claude 3.5 Sonnet
- **Datatoolpacks** backend integration
- **Pydantic** for data validation
- **AsyncIO** for concurrent processing

## 📞 Support

For questions, issues, or feature requests:

1. Check the [Issues](../../issues) page
2. Review the [Documentation](docs/)
3. Contact the development team

---

**Built with ❤️ for intelligent data synthesis workflows**