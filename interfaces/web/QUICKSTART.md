# 🚀 Quick Start Guide - AI Data Synthesis Agent Web Interface

## ⚡ 30-Second Setup

1. **Install dependencies**:
   ```bash
   pip install -r interfaces/web/requirements.txt
   ```

2. **Start the web interface**:
   ```bash
   python interfaces/web/run_web.py
   ```

3. **Open your browser**:
   ```
   http://localhost:5001
   ```

4. **Optional - Set API key for full mode** (in project root `.env` file):
   ```bash
   ANTHROPIC_API_KEY=your_api_key_here
   CLAUDE_MODEL=claude-3-5-sonnet-20240620
   ```

##  What You'll See

### Beautiful Professional Interface
- **Datatoolpack Branding**: Professional shell header
- **Progress Wizard**: 4-phase workflow visualization
- **Real-time Chat**: Conversational AI interface
- **Dataset Dashboard**: Comprehensive data analysis
- **Configuration Panel**: Live parameter tracking

### Demo Mode vs Full Mode

#### 🎮 Demo Mode (No API Key Required)
- Beautiful UI with mock responses
- File upload functionality
- Interface demonstration
- Perfect for testing the design

#### 🤖 Full Mode (API Key Required)
- Real Claude 3.5 Sonnet integration
- Intelligent dataset analysis
- Conversational parameter collection
- Complete workflow automation

## 🔧 Troubleshooting

### Common Issues & Solutions

1. **✅ FIXED: auth_manager import error**
   - **Issue**: `No module named 'auth_manager'`
   - **Solution**: Fixed import paths in run_web.py
   - **Status**: Resolved! ✅

2. **Port 5001 already in use**
   ```bash
   # Change port in .env
   WEB_PORT=5002
   ```

3. **Missing dependencies**
   ```bash
   pip install Flask Flask-SocketIO python-dotenv eventlet
   ```

4. **API key not working**
   ```bash
   # Verify your key starts with sk-ant-
   echo $ANTHROPIC_API_KEY
   ```

5. **File upload fails**
   ```bash
   # Create uploads directory
   mkdir -p interfaces/web/uploads
   chmod 755 interfaces/web/uploads
   ```

## 🎨 Features Showcase

### 1. File Upload
- **Drag & Drop**: Beautiful upload zone
- **Multiple Formats**: CSV, Excel, JSON, Parquet
- **Progress Feedback**: Real-time upload status

### 2. Dataset Analysis
- **Smart Discovery**: AI analyzes your data structure
- **Column Statistics**: Null counts, data types, uniqueness
- **Target Recommendations**: AI suggests prediction columns

### 3. Parameter Collection
- **Conversational**: Natural language configuration
- **Priority System**: [1-5] parameter classification
- **Smart Defaults**: Intelligent parameter inference

### 4. Real-time Monitoring
- **WebSocket Integration**: Live updates
- **Progress Tracking**: Visual workflow status
- **Error Handling**: Graceful failure recovery

## 🌟 Pro Tips

1. **Best Experience**: Use Chrome or Firefox for full WebSocket support
2. **File Size**: Keep uploads under 16MB for best performance
3. **API Limits**: Claude API has rate limits - be patient with responses
4. **Development**: Set `FLASK_ENV=development` for debug mode

## 📱 Mobile Support

The interface is fully responsive and works great on:
- 📱 Mobile phones
- 📱 Tablets
- 💻 Desktop computers
- 🖥️ Large monitors

##  Next Steps

1. **Upload a dataset** to see the AI analysis
2. **Chat with the agent** about your data goals
3. **Configure parameters** through conversation
4. **Submit jobs** for processing (requires backend)

## 🆘 Need Help?

- **Documentation**: See `interfaces/web/README.md`
- **Issues**: Check the console for error messages
- **Testing**: Run `python interfaces/web/test_web.py`

---

**Ready to start?** Just run `python interfaces/web/run_web.py` and visit http://localhost:5001! 🚀