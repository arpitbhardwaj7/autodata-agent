"""
Configuration phase prompts for the AI Data Synthesis Agent.
"""

CONFIGURATION_PROMPTS = {
    "target_column_selection": """ **Target Column Selection**

Let's identify what you want to predict from your dataset.

**Dataset:** {filename} ({total_rows:,} rows, {total_columns} columns)

**Available Columns:**
{columns_with_types}

**My Recommendations:**
{recommendations}

**Questions to Help You Decide:**
1. What business outcome are you trying to predict?
2. What decisions will you make with these predictions?
3. Do you want to predict categories (classification) or numbers (regression)?

Based on your data characteristics, I'm particularly excited about the potential of {top_recommendation}. What are your thoughts?""",

    "task_type_inference": """🤖 **Task Type Recommendations**

For your selected target column(s), here's what I recommend:

{task_type_recommendations}

**Why These Recommendations?**
{reasoning}

**Understanding the Difference:**
- **Classification**: Predicts categories (e.g., "High", "Medium", "Low" or "Yes", "No")
- **Regression**: Predicts continuous numbers (e.g., prices, scores, quantities)

Do these recommendations align with your goals, or would you like to adjust any of them?""",

    "parameter_collection": """⚙️ **Processing Configuration**

Now let's optimize the processing parameters for your specific needs.

**Current Configuration:**
{current_config}

**Parameter Recommendations:**

**🔧 Core Settings:**
{core_settings}

**📝 Text Processing:**
{text_settings}

**🎛️ Advanced Options:**
{advanced_settings}

**🛠️ Tool Selection:**
{tool_selection}

Each of these choices affects how your data is processed. Would you like me to explain any of these options in more detail?""",

    "readiness_validation": """✅ **Configuration Readiness Check**

Let me validate your configuration before we proceed...

**✅ Required Parameters:**
{required_status}

**⚠️ Recommendations:**
{recommendations_status}

**ℹ️ Optional Enhancements:**
{optional_status}

**Overall Status:** {overall_status}

{readiness_message}

{next_steps}""",

    "validation_blocking_issues": """🚫 **Configuration Issues Found**

I found some issues that need to be resolved before we can proceed:

**❌ Blocking Issues:**
{blocking_issues}

**⚠️ Warnings:**
{warnings}

**🔧 How to Fix:**
{solutions}

Don't worry - these are common issues and easy to fix! Let me help you resolve them one by one.""",

    "validation_success": """🎉 **Configuration Ready!**

Excellent! Your configuration looks great and is ready for processing.

**✅ What's Configured:**
- Target columns: {target_columns}
- Task types: {task_types}
- Processing tools: {enabled_tools}
- Output size: {output_size:,} samples
- Special settings: {special_settings}

**📊 Expected Processing:**
- Estimated time: {estimated_time}
- Output files: {expected_outputs}
- Processing steps: {processing_steps}

**🚀 Ready to Launch?**
Your data synthesis job is configured and ready to go! The processing will run through our advanced pipeline to generate high-quality synthetic data based on your specifications.

Shall we start the processing?""",

    "advanced_configuration": """🔬 **Advanced Configuration Options**

For users who want more control, here are additional options:

**🎵 Audio Processing:**
{audio_options}

**🖼️ Image Processing:**
{image_options}

**🧠 Model Settings:**
{model_options}

**📊 Data Quality:**
{quality_options}

**⚡ Performance:**
{performance_options}

These settings are optional but can significantly improve results for specific use cases. Would you like to customize any of these, or shall we proceed with the recommended defaults?""",

    "tool_selection_guide": """🛠️ **Processing Tools Selection**

Choose which tools to include in your processing pipeline:

**🔍 Anomaly Detection** {anomaly_status}
- Identifies and handles data quality issues
- Recommended for: Real-world datasets with potential errors
- Impact: Cleaner, more reliable results

**🔄 Data Type Conversion (DTC)** {dtc_status}
- Converts data into ML-ready formats
- Handles: Text, images, audio, categorical data
- Impact: Essential for most datasets

**🔧 Missing Data Handling (MDH)** {mdh_status}
- Intelligently handles missing values
- Options: Imputation or removal strategies
- Impact: Prevents data loss, improves quality

**📊 Correlation Detection (CDS)** {cds_status}
- Identifies relationships between variables
- Removes redundant features
- Impact: Faster processing, better models

** Data Similarity Matching (DSM)** {dsm_status}
- Finds similar patterns in your data
- Improves synthetic data quality
- Impact: More realistic generated samples

**🎲 Data Synthesis Generation (DSG)** {dsg_status}
- Generates the final synthetic dataset
- Multiple generation modes available
- Impact: Creates your target output

**Recommendation:** {tool_recommendation}

Would you like to customize the tool selection, or proceed with my recommendations?"""
}