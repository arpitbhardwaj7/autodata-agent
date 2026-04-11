# AI Data Synthesis Agent - Web Interface

A beautiful, modern web interface for the AI Data Synthesis Agent with real-time chat, file upload, and comprehensive dashboard.

## 🎨 Features

- **Real-time Chat**: Conversational AI interface powered by Claude 3.5 Sonnet
- **File Upload**: Drag-and-drop support for CSV, Excel, JSON, and Parquet files
- **Progress Wizard**: Visual 4-phase workflow tracking
- **Dataset Visualization**: Comprehensive dataset analysis and column statistics
- **Configuration Dashboard**: Real-time parameter collection and validation
- **Responsive Design**: Works on desktop and mobile devices
- **Professional UI**: Based on Datatoolpack design system

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# From the web interface directory
cd interfaces/web
pip install -r requirements.txt

# Or install all project dependencies
cd ../../
pip install -r requirements.txt
```

### 2. Configure Environment

Set up your `.env` file in the project root:

```bash
# Claude AI Configuration
ANTHROPIC_API_KEY=your_api_key_here
CLAUDE_MODEL=claude-3-5-sonnet-20240620

# Web Interface Configuration
WEB_HOST=0.0.0.0
WEB_PORT=5001
FLASK_ENV=development

# File Upload Configuration
UPLOAD_FOLDER=uploads
SECRET_KEY=your-secret-key-here
```

### 3. Run the Web Interface

```bash
# Option 1: Using the startup script (recommended)
python interfaces/web/run_web.py

# Option 2: Direct Flask app
cd interfaces/web
python app.py

# Option 3: Using the main project script
python scripts/run_agent.py --web
```

### 4. Access the Interface

Open your browser and navigate to:
```
http://localhost:5001
```

## 🏗️ Architecture

```
Web Interface
├── Frontend (HTML/CSS/JS)
│   ├── Real-time Chat Interface
│   ├── File Upload with Progress
│   ├── Dataset Visualization
│   ├── Configuration Dashboard
│   └── Progress Wizard
├── Flask Backend
│   ├── WebSocket Handler (Socket.IO)
│   ├── File Upload Handler
│   ├── REST API Endpoints
│   └── Agent Integration
└── Agent Integration
    ├── Conversation Manager
    ├── Parameter Collector
    ├── Readiness Judge
    └── Backend Connector
```

## 📡 API Endpoints

### REST Endpoints

- `GET /` - Main chat interface
- `POST /upload` - File upload handler
- `GET /api/dataset-info` - Get current dataset information
- `GET /api/configuration` - Get current configuration status

### WebSocket Events

#### Client → Server
- `initialize_agent` - Initialize agent for session
- `load_dataset` - Load uploaded dataset into agent
- `user_message` - Send user message to agent
- `start_parameter_collection` - Begin parameter collection
- `validate_configuration` - Validate current configuration

#### Server → Client
- `agent_message` - Agent response message
- `user_message_echo` - Echo of user message
- `agent_typing` - Typing indicator
- `dataset_loaded` - Dataset successfully loaded
- `configuration_updated` - Configuration changed
- `error` - Error message

##  Usage Workflow

### Phase 1: Upload & Discovery
1. **Upload Dataset**: Drag and drop or click to upload CSV/Excel files
2. **Agent Analysis**: AI analyzes dataset structure and quality
3. **Dataset Summary**: View comprehensive dataset statistics

### Phase 2: Configuration Collection
1. **Target Selection**: Choose prediction columns through conversation
2. **Parameter Collection**: AI guides through parameter selection
3. **Validation**: Readiness Judge validates configuration completeness

### Phase 3: Job Submission
1. **Submit Job**: Send configuration to backend for processing
2. **Progress Monitoring**: Real-time updates on processing status
3. **Error Handling**: Automatic retry and error recovery

### Phase 4: Results Download
1. **Completion Notification**: Alert when processing is complete
2. **Download Results**: Access generated synthetic data
3. **Quality Assessment**: Review synthesis quality metrics

## 🛠️ Development

### File Structure

```
interfaces/web/
├── app.py                 # Flask application
├── run_web.py            # Startup script
├── requirements.txt      # Dependencies
├── templates/
│   └── index.html       # Main interface template
├── static/              # Static assets (if needed)
├── uploads/             # File upload directory
└── README.md           # This file
```

### Key Components

#### Flask App (`app.py`)
- WebSocket handling with Socket.IO
- File upload processing
- Agent integration
- Session management

#### Frontend (`templates/index.html`)
- Modern CSS with custom design system
- Real-time chat interface
- File upload with drag-and-drop
- Responsive layout
- Interactive dashboard

#### Startup Script (`run_web.py`)
- Environment validation
- Configuration loading
- Error handling
- Development server setup

### Customization

#### Styling
The interface uses CSS custom properties for easy theming:

```css
:root {
  --brand: #0070f2;
  --brand-dark: #0064d9;
  --brand-light: #e8f4ff;
  /* ... more variables */
}
```

#### Agent Integration
Modify `app.py` to customize agent behavior:

```python
# Custom agent initialization
agent = DataSynthesisAgent(
    custom_config=your_config
)

# Custom message handling
@socketio.on('custom_event')
def handle_custom_event(data):
    # Your custom logic here
    pass
```

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `ANTHROPIC_API_KEY` | Claude API key | Required |
| `CLAUDE_MODEL` | Claude model name | `claude-3-5-sonnet-20240620` |
| `WEB_HOST` | Web server host | `0.0.0.0` |
| `WEB_PORT` | Web server port | `5001` |
| `FLASK_ENV` | Flask environment | `development` |
| `UPLOAD_FOLDER` | File upload directory | `uploads` |
| `SECRET_KEY` | Flask secret key | Auto-generated |

### File Upload Limits

- **Max file size**: 16MB
- **Supported formats**: CSV, Excel (.xlsx, .xls), JSON, Parquet
- **Upload directory**: Configurable via `UPLOAD_FOLDER`

## 🚨 Troubleshooting

### Common Issues

1. **Port already in use**
   ```bash
   # Change port in .env file
   WEB_PORT=5002
   ```

2. **Missing API key**
   ```bash
   # Set in .env file
   ANTHROPIC_API_KEY=your_key_here
   ```

3. **File upload fails**
   ```bash
   # Check upload directory permissions
   mkdir -p uploads
   chmod 755 uploads
   ```

4. **WebSocket connection fails**
   ```bash
   # Check firewall settings
   # Ensure port 5001 is accessible
   ```

### Debug Mode

Enable debug mode for development:

```bash
export FLASK_ENV=development
python run_web.py
```

### Logs

Check application logs for detailed error information:

```bash
# Logs are printed to console
# For production, configure proper logging
```

## 🔒 Security Considerations

- **File Upload**: Validates file types and sizes
- **Session Management**: Uses Flask sessions for user isolation
- **API Keys**: Never exposed to client-side code
- **CORS**: Configured for development (adjust for production)

## 🚀 Production Deployment

For production deployment:

1. **Use a production WSGI server**:
   ```bash
   pip install gunicorn
   gunicorn --worker-class eventlet -w 1 app:app
   ```

2. **Configure reverse proxy** (nginx/Apache)
3. **Set production environment variables**
4. **Enable HTTPS**
5. **Configure proper logging**

## 📝 License

This web interface is part of the AI Data Synthesis Agent project and follows the same license terms.