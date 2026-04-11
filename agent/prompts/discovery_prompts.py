"""
Discovery phase prompts for the AI Data Synthesis Agent.
"""

DISCOVERY_PROMPTS = {
    # Keep only essential prompts that are still used
    "media_detection": """I've detected media columns in your dataset!

Media Columns Found:
{media_columns}

Media File Counts:
{media_file_info}

This is exciting! Your dataset includes references to media files, which opens up advanced AI processing possibilities.

Here's what I can help you with:
1. **Image Processing**: Extract features from images, analyze visual content, detect objects
2. **Audio Processing**: Analyze audio characteristics, extract acoustic features, process speech
3. **Multimodal Learning**: Combine media features with your tabular data for richer predictions

To proceed, you'll need to upload the corresponding media files. I can help validate that your uploaded files match the references in your dataset.

Would you like to upload your media files now, or would you prefer to process just the tabular data for this session?""",

    "data_quality_assessment": """Let me assess the quality of your dataset:

Dataset: {filename}
Size: {total_rows:,} rows × {total_columns} columns

Quality Assessment:
✅ **Strengths:**
{strengths}

⚠️ **Areas for Improvement:**
{concerns}

📊 **Data Characteristics:**
- Missing values: {null_ratio:.1%} of total data
- Validation level: {validation_level}
{additional_stats}

**Recommendations:**
{recommendations}

Overall, this dataset {overall_assessment}. {next_steps}"""
}
