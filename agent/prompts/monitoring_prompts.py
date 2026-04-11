"""
Monitoring phase prompts for the AI Data Synthesis Agent.
"""

MONITORING_PROMPTS = {
    "processing_started": """🚀 **Processing Started!**

Your data synthesis job is now running through our advanced pipeline.

**Job Details:**
- Session ID: {session_id}
- Dataset: {filename} ({total_rows:,} rows)
- Target: {target_columns}
- Expected outputs: {expected_outputs}

**What's Happening:**
I'm processing your data through {total_steps} specialized steps, each designed to extract maximum value from your dataset while ensuring high-quality synthetic data generation.

**Stay Connected:**
I'll keep you updated every 20 seconds with progress reports. You can also cancel the job at any time if needed.

Let the magic begin! ✨""",

    "progress_update": """📊 **Progress Update**

**Current Status:** {status}
**Step:** {current_step}/{total_steps} - {message}
**Duration:** {duration_formatted}
{queue_info}

**What's Happening Now:**
{step_explanation}

{encouragement}

{time_estimate}""",

    "queued_status": """⏳ **In Processing Queue**

Your job is queued and will start processing soon.

**Queue Information:**
- Position: #{queue_position}
- Queue size: {queue_size}
- Active workers: {active_workers}
- Estimated wait: {estimated_wait}

**Why the Queue?**
Our processing pipeline uses dedicated resources to ensure high-quality results. The queue system ensures each job gets the full computational power it deserves.

**While You Wait:**
{waiting_tips}

Thanks for your patience! Your results will be worth the wait. """,

    "processing_steps": {
        "anomaly_detection": "🔍 **Anomaly Detection**: Scanning your data for quality issues and outliers. This ensures we're working with the cleanest possible dataset.",
        
        "data_type_conversion": "🔄 **Data Type Conversion**: Converting your data into ML-ready formats. Text becomes numbers, categories become features, and everything gets optimized.",
        
        "missing_data_handling": "🔧 **Missing Data Handling**: Intelligently handling missing values using advanced imputation techniques. No data point left behind!",
        
        "correlation_detection": "📊 **Correlation Detection**: Analyzing relationships between your variables to identify the most important features for prediction.",
        
        "data_similarity_matching": " **Data Similarity Matching**: Finding patterns and similarities in your data to improve synthetic generation quality.",
        
        "data_synthesis_generation": "🎲 **Data Synthesis Generation**: The grand finale! Generating high-quality synthetic data that maintains the statistical properties of your original dataset."
    },

    "long_running_job": """⏰ **Extended Processing**

Your job has been running for {duration_formatted}. This is normal for {reason}.

**Why It Takes Time:**
{explanation}

**What's Still Happening:**
- {current_activity}
- Quality checks and validations
- Optimization for best results

**Good News:**
- Processing is progressing normally
- No errors detected
- Results will be comprehensive

{encouragement}

Hang tight - we're creating something amazing with your data! 🌟""",

    "error_occurred": """❌ **Processing Error**

I encountered an issue while processing your data.

**Error Details:**
{error_message}

**What This Means:**
{error_explanation}

**How to Fix It:**
{solution_steps}

**Your Options:**
1. 🔄 **Retry**: I can restart the processing with the same configuration
2. ⚙️ **Adjust Settings**: Modify the configuration to avoid this issue
3. 📞 **Get Help**: Contact support for assistance with complex issues

Don't worry - errors happen, and they're usually easy to fix! What would you like to do?""",

    "cancellation_confirmed": """⏹️ **Processing Cancelled**

Your processing job has been successfully cancelled.

**What Happened:**
- Job stopped at step {current_step}/{total_steps}
- No charges applied for incomplete processing
- Partial results were not saved

**Your Options:**
1. 🔄 **Restart**: Begin processing again with the same configuration
2. ⚙️ **Modify**: Adjust settings and try a different approach
3. 📁 **New Dataset**: Upload a different dataset to process

Would you like to try again, or is there something else I can help you with?""",

    "heartbeat_lost": """💔 **Connection Issue**

I lost connection with your processing job, but don't worry!

**What's Happening:**
- Your job is likely still running on our servers
- I'm attempting to reconnect automatically
- No data or progress has been lost

**What You Can Do:**
- Wait for automatic reconnection (recommended)
- Refresh your browser/restart the application
- Check your internet connection

**Status:** {reconnection_status}

I'll keep trying to reconnect and update you as soon as I can! 🔄""",

    "processing_tips": {
        "first_time": "💡 **First Time?** This is exciting! You're about to see how AI can transform your data into valuable synthetic datasets. The process might seem complex, but I'll explain everything as we go.",
        
        "large_dataset": "📈 **Large Dataset Detected**: Your dataset is substantial, which means more comprehensive results but longer processing time. Perfect for production use cases!",
        
        "complex_features": "🧠 **Complex Features**: I detected advanced features in your data (text, media, or high-dimensional data). This enables sophisticated AI processing but requires more computational time.",
        
        "trial_user": "🆓 **Trial Processing**: You're using our trial version! This is a great way to explore our capabilities. Consider upgrading for larger datasets and faster processing.",
        
        "returning_user": "👋 **Welcome Back!** Great to see you again. Based on your previous sessions, I've optimized some settings for better results."
    }
}