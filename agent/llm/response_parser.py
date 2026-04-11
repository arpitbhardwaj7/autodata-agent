"""
Response parser for Claude AI responses in the Data Synthesis Agent.
"""

import json
import re
import logging
from typing import Dict, Any, List, Optional, Union
from enum import Enum

logger = logging.getLogger(__name__)


class ResponseType(str, Enum):
    """Types of responses from Claude."""
    ANALYSIS = "analysis"
    RECOMMENDATION = "recommendation"
    VALIDATION = "validation"
    EXPLANATION = "explanation"
    QUESTION = "question"
    CONFIRMATION = "confirmation"


class ResponseParser:
    """Parses and validates Claude AI responses."""
    
    def __init__(self):
        """Initialize response parser."""
        self.json_pattern = re.compile(r'```json\s*(.*?)\s*```', re.DOTALL)
        self.code_pattern = re.compile(r'```(\w+)?\s*(.*?)\s*```', re.DOTALL)
    
    def parse_dataset_analysis(self, response: str) -> Dict[str, Any]:
        """
        Parse dataset analysis response.
        
        Args:
            response: Raw response from Claude
            
        Returns:
            Parsed analysis data
        """
        try:
            # Try to extract JSON first
            json_match = self.json_pattern.search(response)
            if json_match:
                json_data = json.loads(json_match.group(1))
                return {
                    'type': ResponseType.ANALYSIS,
                    'summary': json_data.get('summary', ''),
                    'target_candidates': json_data.get('target_candidates', []),
                    'quality_notes': json_data.get('quality_notes', []),
                    'recommendations': json_data.get('recommendations', []),
                    'warnings': json_data.get('warnings', []),
                    'raw_response': response
                }
            
            # Fallback to text parsing
            return self._parse_analysis_text(response)
            
        except Exception as e:
            logger.warning(f"Error parsing dataset analysis: {e}")
            return {
                'type': ResponseType.ANALYSIS,
                'summary': response,
                'target_candidates': [],
                'quality_notes': [],
                'recommendations': [],
                'warnings': [],
                'raw_response': response
            }
    
    def parse_target_recommendations(self, response: str) -> Dict[str, Any]:
        """
        Parse target column recommendations.
        
        Args:
            response: Raw response from Claude
            
        Returns:
            Parsed recommendations
        """
        try:
            recommendations = []
            
            # Look for structured recommendations
            lines = response.split('\n')
            current_rec = {}
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                # Look for column names (often in quotes or bold)
                column_match = re.search(r'["\']([^"\']+)["\']|(\*\*[^*]+\*\*)', line)
                if column_match and ('recommend' in line.lower() or 'suggest' in line.lower()):
                    if current_rec:
                        recommendations.append(current_rec)
                    
                    column_name = column_match.group(1) or column_match.group(2).strip('*')
                    current_rec = {
                        'column': column_name,
                        'reasoning': '',
                        'task_type': self._extract_task_type(line),
                        'confidence': self._extract_confidence(line)
                    }
                
                # Collect reasoning
                elif current_rec and any(word in line.lower() for word in ['because', 'since', 'reason', 'good for']):
                    current_rec['reasoning'] += line + ' '
            
            # Add last recommendation
            if current_rec:
                recommendations.append(current_rec)
            
            return {
                'type': ResponseType.RECOMMENDATION,
                'recommendations': recommendations,
                'explanation': response,
                'raw_response': response
            }
            
        except Exception as e:
            logger.warning(f"Error parsing target recommendations: {e}")
            return {
                'type': ResponseType.RECOMMENDATION,
                'recommendations': [],
                'explanation': response,
                'raw_response': response
            }
    
    def parse_validation_result(self, response: str) -> Dict[str, Any]:
        """
        Parse validation result from Claude.
        
        Args:
            response: Raw response from Claude
            
        Returns:
            Parsed validation result
        """
        try:
            # Look for validation indicators
            is_valid = any(word in response.lower() for word in ['valid', 'good', 'ready', 'correct'])
            has_issues = any(word in response.lower() for word in ['issue', 'problem', 'error', 'missing', 'invalid'])
            
            # Extract issues and suggestions
            issues = self._extract_issues(response)
            suggestions = self._extract_suggestions(response)
            
            return {
                'type': ResponseType.VALIDATION,
                'is_valid': is_valid and not has_issues,
                'issues': issues,
                'suggestions': suggestions,
                'explanation': response,
                'raw_response': response
            }
            
        except Exception as e:
            logger.warning(f"Error parsing validation result: {e}")
            return {
                'type': ResponseType.VALIDATION,
                'is_valid': False,
                'issues': ['Unable to parse validation response'],
                'suggestions': [],
                'explanation': response,
                'raw_response': response
            }
    
    def parse_progress_explanation(self, response: str) -> Dict[str, Any]:
        """
        Parse progress explanation from Claude.
        
        Args:
            response: Raw response from Claude
            
        Returns:
            Parsed progress explanation
        """
        return {
            'type': ResponseType.EXPLANATION,
            'message': response.strip(),
            'encouragement': self._extract_encouragement(response),
            'estimated_time': self._extract_time_estimate(response),
            'raw_response': response
        }
    
    def parse_question_response(self, response: str) -> Dict[str, Any]:
        """
        Parse a question from Claude to the user.
        
        Args:
            response: Raw response from Claude
            
        Returns:
            Parsed question data
        """
        # Extract questions (lines ending with ?)
        questions = [line.strip() for line in response.split('\n') if line.strip().endswith('?')]
        
        # Extract options if present
        options = self._extract_options(response)
        
        return {
            'type': ResponseType.QUESTION,
            'questions': questions,
            'options': options,
            'context': response,
            'raw_response': response
        }
    
    def extract_json_from_response(self, response: str) -> Optional[Dict[str, Any]]:
        """
        Extract JSON data from response.
        
        Args:
            response: Raw response text
            
        Returns:
            Parsed JSON data or None
        """
        try:
            # Try to find JSON in code blocks
            json_match = self.json_pattern.search(response)
            if json_match:
                return json.loads(json_match.group(1))
            
            # Try to parse the entire response as JSON
            return json.loads(response)
            
        except (json.JSONDecodeError, AttributeError):
            return None
    
    def _parse_analysis_text(self, response: str) -> Dict[str, Any]:
        """Parse analysis from unstructured text."""
        lines = response.split('\n')
        
        summary = ""
        target_candidates = []
        quality_notes = []
        recommendations = []
        warnings = []
        
        current_section = None
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Identify sections
            lower_line = line.lower()
            if 'summary' in lower_line or 'overview' in lower_line:
                current_section = 'summary'
            elif 'target' in lower_line or 'predict' in lower_line:
                current_section = 'targets'
            elif 'quality' in lower_line or 'concern' in lower_line:
                current_section = 'quality'
            elif 'recommend' in lower_line:
                current_section = 'recommendations'
            elif 'warning' in lower_line or 'issue' in lower_line:
                current_section = 'warnings'
            else:
                # Add to current section
                if current_section == 'summary':
                    summary += line + ' '
                elif current_section == 'targets':
                    target_candidates.append(line)
                elif current_section == 'quality':
                    quality_notes.append(line)
                elif current_section == 'recommendations':
                    recommendations.append(line)
                elif current_section == 'warnings':
                    warnings.append(line)
        
        return {
            'type': ResponseType.ANALYSIS,
            'summary': summary.strip(),
            'target_candidates': target_candidates,
            'quality_notes': quality_notes,
            'recommendations': recommendations,
            'warnings': warnings,
            'raw_response': response
        }
    
    def _extract_task_type(self, text: str) -> str:
        """Extract task type from text."""
        text_lower = text.lower()
        if 'classification' in text_lower or 'classify' in text_lower or 'category' in text_lower:
            return 'classification'
        elif 'regression' in text_lower or 'predict' in text_lower or 'continuous' in text_lower:
            return 'regression'
        return 'unknown'
    
    def _extract_confidence(self, text: str) -> str:
        """Extract confidence level from text."""
        text_lower = text.lower()
        if 'highly recommend' in text_lower or 'strongly' in text_lower:
            return 'high'
        elif 'might' in text_lower or 'could' in text_lower or 'possibly' in text_lower:
            return 'low'
        return 'medium'
    
    def _extract_issues(self, text: str) -> List[str]:
        """Extract issues from validation text."""
        issues = []
        lines = text.split('\n')
        
        for line in lines:
            line = line.strip()
            if any(word in line.lower() for word in ['issue', 'problem', 'error', 'missing', 'invalid', 'concern']):
                issues.append(line)
        
        return issues
    
    def _extract_suggestions(self, text: str) -> List[str]:
        """Extract suggestions from validation text."""
        suggestions = []
        lines = text.split('\n')
        
        for line in lines:
            line = line.strip()
            if any(word in line.lower() for word in ['suggest', 'recommend', 'try', 'consider', 'should']):
                suggestions.append(line)
        
        return suggestions
    
    def _extract_encouragement(self, text: str) -> str:
        """Extract encouraging messages from progress text."""
        encouraging_phrases = []
        lines = text.split('\n')
        
        for line in lines:
            if any(word in line.lower() for word in ['great', 'excellent', 'good', 'progress', 'almost', 'nearly']):
                encouraging_phrases.append(line.strip())
        
        return ' '.join(encouraging_phrases)
    
    def _extract_time_estimate(self, text: str) -> Optional[str]:
        """Extract time estimates from progress text."""
        time_pattern = re.compile(r'(\d+)\s*(minute|second|hour)s?', re.IGNORECASE)
        match = time_pattern.search(text)
        
        if match:
            return f"{match.group(1)} {match.group(2)}s"
        
        return None
    
    def _extract_options(self, text: str) -> List[str]:
        """Extract multiple choice options from text."""
        options = []
        lines = text.split('\n')
        
        for line in lines:
            line = line.strip()
            # Look for numbered or lettered options
            if re.match(r'^[1-9]\.|^[a-z]\)|^-\s', line):
                options.append(line)
        
        return options