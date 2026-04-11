"""
Results phase prompts for the AI Data Synthesis Agent.
"""

RESULTS_PROMPTS = {
    "processing_completed": """🎉 **Processing Complete!**

Congratulations! Your data synthesis job has finished successfully.

**Job Summary:**
- Session ID: {session_id}
- Processing time: {processing_time}
- Input: {input_summary}
- Output: {output_summary}

**What Was Accomplished:**
{accomplishments}

**Available Results:**
{available_files}

**Next Steps:**
{next_steps}

Your synthetic data is ready for download and use! 🚀""",

    "results_summary": """📊 **Results Summary**

**Processing Status:** ✅ {status}
**Session ID:** {session_id}
**Total Processing Time:** {processing_time}

**📁 Available Downloads:**
{output_files}

**📈 Quality Metrics:**
{quality_metrics}

**💡 Key Insights:**
{insights}

** Recommended Actions:**
{recommendations}

{download_instructions}""",

    "file_descriptions": {
        "dtc_output": "🔄 **Processed Features (dtc_output.csv)**\n- Your original data converted to ML-ready format\n- All categorical and text data properly encoded\n- Ready for direct use in machine learning models",
        
        "mdh_output": "🔧 **Clean Dataset (mdh_output.csv)**\n- Missing values handled intelligently\n- Data quality issues resolved\n- Optimized for analysis and modeling",
        
        "cds_output": "📊 **Feature Selection (cds_output.csv)**\n- Most important features identified\n- Redundant columns removed\n- Streamlined for better performance",
        
        "dsm_output": " **Similarity Analysis (dsm_output.csv)**\n- Data patterns and similarities identified\n- Clustering and grouping information\n- Insights into data structure",
        
        "dsg_output": "🎲 **Synthetic Dataset (dsg_output.csv)**\n- Brand new synthetic data generated\n- Maintains statistical properties of original\n- Safe to share without privacy concerns",
        
        "pipeline_report": "📋 **Processing Report (pipeline_report.pdf)**\n- Complete analysis of your data\n- Processing steps and decisions explained\n- Quality assessments and recommendations"
    },

    "download_guide": """📥 **Download Guide**

**How to Download Your Results:**

1. **Individual Files**: Click on any file name to download it directly
2. **Bulk Download**: Use the "Download All" option for convenience
3. **Preview**: Some files can be previewed before downloading

**File Formats:**
- **CSV Files**: Open in Excel, Google Sheets, or any data analysis tool
- **PDF Report**: Comprehensive analysis document
- **JSON Files**: Metadata and configuration information

**File Sizes:**
{file_sizes}

**Storage Duration:**
Your results will be available for download for {retention_period}. Make sure to save them locally!""",

    "quality_assessment": """🏆 **Quality Assessment**

**Synthetic Data Quality Score: {quality_score}/100**

**Quality Breakdown:**
✅ **Statistical Fidelity:** {statistical_score}/100
- How well the synthetic data matches original statistics
{statistical_details}

✅ **Privacy Protection:** {privacy_score}/100
- How well individual privacy is protected
{privacy_details}

✅ **Utility Preservation:** {utility_score}/100
- How useful the synthetic data is for analysis
{utility_details}

**Overall Assessment:**
{overall_assessment}

**Recommendations for Improvement:**
{improvement_suggestions}""",

    "next_steps_guide": """🚀 **What's Next?**

Now that you have your synthetic data, here are some great next steps:

**🔬 Immediate Actions:**
1. **Validate Results**: Compare synthetic vs. original data statistics
2. **Test Use Cases**: Try your intended analysis on the synthetic data
3. **Share Safely**: Use synthetic data for collaboration without privacy concerns

**📈 Advanced Applications:**
{advanced_applications}

**🔄 Iterative Improvement:**
{improvement_options}

**💡 Pro Tips:**
{pro_tips}

Ready to unlock the full potential of your synthetic data? Let me know if you need help with any of these next steps!""",

    "retraining_offer": """🔄 **Retraining Available**

Great news! This session is configured for retraining, which means you can:

**🆕 Process New Data:**
- Upload additional data with the same structure
- Generate more synthetic samples
- Refine your results with new information

**⚙️ Adjust Parameters:**
- Modify generation settings
- Try different output sizes
- Experiment with advanced options

** Inference Mode:**
- Score new data using the trained pipeline
- Get predictions without full reprocessing
- Fast results for ongoing analysis

**Would you like to:**
1. 📊 **Upload new data** for retraining
2. 🔍 **Run inference** on new samples  
3. ⚙️ **Adjust settings** and regenerate
4. ✅ **Continue with current results**

What sounds most interesting to you?""",

    "session_management": """📁 **Session Management**

**Current Session:**
- Name: {session_name}
- Created: {created_date}
- Status: {status}
- Retraining: {retraining_enabled}

**Session Actions:**
{session_actions}

**Organization Tips:**
- Give your sessions descriptive names
- Enable retraining for iterative projects
- Download important results promptly
- Keep notes about successful configurations

**History:**
You have {total_sessions} previous sessions. Would you like to review any of them or start a new project?""",

    "error_in_results": """⚠️ **Partial Results Available**

Your processing completed with some issues, but I was able to generate partial results.

**What Completed Successfully:**
{successful_steps}

**What Had Issues:**
{failed_steps}

**Available Downloads:**
{available_outputs}

**Issue Details:**
{error_details}

**Recommendations:**
{recommendations}

**Your Options:**
1. 📥 **Download partial results** and use what's available
2. 🔄 **Retry processing** with adjusted settings
3. 📞 **Get support** for complex issues

Even partial results can be valuable! What would you like to do?""",

    "trial_completion": """🎊 **Trial Session Complete!**

Congratulations on completing your trial processing session!

**What You Accomplished:**
{accomplishments}

**Trial Status:**
- Sessions used: {sessions_used}/3
- Remaining sessions: {sessions_remaining}

**🚀 Ready for More?**
{upgrade_benefits}

**Current Results:**
Your synthetic data is ready for download and includes everything you need to evaluate our platform's capabilities.

{next_steps}

Thank you for trying our platform! We're excited to see what you'll build with synthetic data. 🌟"""
}