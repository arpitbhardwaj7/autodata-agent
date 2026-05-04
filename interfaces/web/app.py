"""
Flask Web Interface for AI Data Synthesis Agent
Beautiful UI with real-time chat that connects to Datatoolpacks backend
Enhanced with sequential configuration flow and intelligent agent integration
"""

import os
import json
import uuid
import requests
import threading
import time
import sys
import asyncio
from datetime import datetime, timedelta
from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from flask_socketio import SocketIO, emit
from flask_cors import CORS
from werkzeug.utils import secure_filename
import logging
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def _format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable form."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.1f} MB"

# Add project root to path for agent imports
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Verify the path was added correctly
logger = logging.getLogger(__name__)
logger.info(f"Added project root to Python path: {project_root}")
logger.info(f"Current working directory: {os.getcwd()}")
logger.info(f"Python path includes: {[p for p in sys.path[:3]]}")

# Import our enhanced agent classes
try:
    from agent.main import DataSynthesisAgent
    from agent.core.conversation_manager import AgentPhase
    from models.dataset import Dataset, DatasetInfo, ColumnInfo, DataType
    import pandas as pd
    logger.info("Successfully imported agent and models modules")
except ImportError as e:
    logger.error(f"Failed to import required modules: {e}")
    logger.error(f"Make sure you're running from the project root directory")
    logger.error(f"Project root should be: {project_root}")
    raise

# Configure logging first
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Flask app setup
app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'dev-secret-key-change-in-production')

# Enable CORS for client-side API calls
CORS(app, origins=["http://localhost:5001", "http://127.0.0.1:5001"])
# Use a local uploads folder relative to the web interface directory
upload_folder = os.getenv('UPLOAD_FOLDER', 'uploads')
if upload_folder.startswith('/path/to/'):
    upload_folder = 'uploads'  # Use local uploads folder instead of placeholder path
app.config['UPLOAD_FOLDER'] = upload_folder
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# SocketIO for real-time communication
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Backend configuration
BACKEND_BASE_URL = os.getenv('BACKEND_BASE_URL', 'https://autodata.datatoolpack.com')
BACKEND_TIMEOUT = int(os.getenv('BACKEND_TIMEOUT', '30'))

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


@app.before_request
def require_login():
    """Redirect unauthenticated requests to the login page."""
    exempt = (
        request.path.startswith('/login') or
        request.path.startswith('/socket.io') or
        request.path.startswith('/static')
    )
    if not exempt and not session.get('authenticated'):
        return redirect(url_for('login'))

# Allowed file extensions
ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls', 'json', 'parquet'}

def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


class BackendClient:
    """HTTP client for communicating with the Datatoolpacks backend."""

    def __init__(self, base_url: str, timeout: int = 30):
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.session = requests.Session()
        self.access_code = os.getenv('AUTODATA_ACCESS_CODE')
        self.authenticated = False
        self._csrf_token: str | None = None

    def authenticate(self):
        """Authenticate with the backend and fetch CSRF token."""
        if not self.access_code:
            logger.error("No access code configured")
            return False

        try:
            response = self.session.post(
                f"{self.base_url}/auth/login",
                json={'passcode': self.access_code},
                timeout=self.timeout
            )

            if response.status_code != 200:
                logger.error(f"Authentication failed: {response.status_code} - {response.text}")
                return False

            # Fetch CSRF token immediately after login
            csrf_resp = self.session.get(
                f"{self.base_url}/auth/csrf-token",
                timeout=self.timeout
            )
            csrf_resp.raise_for_status()
            self._csrf_token = csrf_resp.json().get("csrf_token")
            self.authenticated = True
            logger.info("Successfully authenticated and fetched CSRF token")
            return True

        except Exception as e:
            logger.error(f"Authentication error: {e}")
            return False
        
    def _make_request(self, method: str, endpoint: str, **kwargs):
        """Make HTTP request to backend with error handling and auto-authentication."""
        import time
        import json
        
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        kwargs.setdefault('timeout', self.timeout)
        
        # Enhanced request logging
        logger.info(f"🌐 BACKEND REQUEST: {method} {url}")
        logger.info(f"🔐 Authentication status: {self.authenticated}")
        
        # Log request data if present
        if 'data' in kwargs:
            if isinstance(kwargs['data'], dict):
                logger.info(f"📤 Request form data: {dict(list(kwargs['data'].items())[:5])}{'...' if len(kwargs['data']) > 5 else ''}")
            else:
                logger.info(f"📤 Request data type: {type(kwargs['data'])}")
        
        if 'json' in kwargs:
            logger.info(f"📤 Request JSON: {kwargs['json']}")
        
        if 'files' in kwargs:
            logger.info(f"📁 Request files: {list(kwargs['files'].keys())}")
        
        # Ensure we're authenticated before making any request
        if not self.authenticated:
            logger.info("🔑 Not authenticated, attempting authentication...")
            if not self.authenticate():
                logger.error("❌ Authentication failed - cannot make request")
                raise requests.exceptions.RequestException("Authentication failed")
        
        # Attach CSRF token to all POST requests
        if method.upper() == 'POST' and self._csrf_token:
            headers = kwargs.pop('headers', {})
            headers['X-CSRF-Token'] = self._csrf_token
            kwargs['headers'] = headers

        # Track request timing
        start_time = time.time()

        # First attempt
        try:
            logger.info(f"📤 Making {method} request to {url}")
            logger.info(f"⏱️  Timeout: {kwargs.get('timeout')} seconds")

            response = self.session.request(method, url, **kwargs)
            
            # Calculate response time
            response_time = time.time() - start_time
            
            # Enhanced response logging
            logger.info(f"📥 BACKEND RESPONSE: {response.status_code} {response.reason} ({response_time:.2f}s)")
            logger.info(f"📊 Response size: {len(response.content)} bytes")
            
            # Log response headers (key ones)
            important_headers = ['content-type', 'content-length', 'server', 'date']
            for header in important_headers:
                if header in response.headers:
                    logger.info(f"📋 Response {header}: {response.headers[header]}")
            
            # Log response content (with size limits)
            try:
                if response.headers.get('content-type', '').startswith('application/json'):
                    response_json = response.json()
                    # Truncate large responses for logging
                    if len(str(response_json)) > 2000:
                        logger.info(f"📄 Response JSON (truncated): {str(response_json)[:2000]}...")
                    else:
                        logger.info(f"📄 Response JSON: {response_json}")
                else:
                    # Non-JSON response
                    content_preview = response.text[:500] if response.text else '<empty>'
                    logger.info(f"📄 Response content: {content_preview}{'...' if len(response.text) > 500 else ''}")
            except Exception as json_error:
                logger.warning(f"⚠️ Could not parse response as JSON: {json_error}")
                content_preview = response.text[:500] if response.text else '<empty>'
                logger.info(f"📄 Response text: {content_preview}{'...' if len(response.text) > 500 else ''}")
            
            response.raise_for_status()
            logger.info(f"✅ Request successful: {method} {url}")
            return response
            
        except requests.exceptions.HTTPError as e:
            response_time = time.time() - start_time
            logger.error(f"🚫 HTTP Error: {e.response.status_code} - {e.response.reason} ({response_time:.2f}s)")
            
            # Log error response content
            try:
                if e.response.headers.get('content-type', '').startswith('application/json'):
                    error_json = e.response.json()
                    logger.error(f"❌ Error response JSON: {error_json}")
                else:
                    error_text = e.response.text[:1000] if e.response.text else '<empty>'
                    logger.error(f"❌ Error response text: {error_text}")
            except:
                logger.error(f"❌ Error response (raw): {e.response.text[:500]}")
            
            # Re-auth and retry on 401 (session expired) or 403 (CSRF invalid)
            if e.response.status_code in (401, 403):
                logger.info(f"🔄 Received {e.response.status_code}, re-authenticating...")
                self.authenticated = False
                if self.authenticate():
                    # Reattach fresh CSRF token for POST requests
                    if method.upper() == 'POST' and self._csrf_token:
                        headers = kwargs.pop('headers', {})
                        headers['X-CSRF-Token'] = self._csrf_token
                        kwargs['headers'] = headers
                    try:
                        logger.info("🔁 Retrying request after re-authentication...")
                        retry_start = time.time()
                        response = self.session.request(method, url, **kwargs)
                        retry_time = time.time() - retry_start
                        logger.info(f"📥 RETRY RESPONSE: {response.status_code} {response.reason} ({retry_time:.2f}s)")
                        response.raise_for_status()
                        logger.info(f"✅ Retry successful: {method} {url}")
                        return response
                    except requests.exceptions.RequestException as retry_e:
                        logger.error(f"💥 Backend request failed after re-authentication: {method} {url} - {retry_e}")
                        raise
                else:
                    logger.error("❌ Re-authentication failed, cannot retry request")
                    raise
            else:
                logger.error(f"💥 Backend request failed: {method} {url} - {e}")
                raise
                
        except requests.exceptions.RequestException as e:
            response_time = time.time() - start_time
            logger.error(f"💥 Request exception: {method} {url} - {e} ({response_time:.2f}s)")
            logger.error(f"🔍 Exception type: {type(e)}")
            raise
    
    def validate_csv(self, file_path, filename):
        """Validate CSV file with backend."""
        logger.info(f"📋 VALIDATE_CSV: Starting validation for {filename}")
        
        try:
            # Validate file exists before opening
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"File not found: {file_path}")
            
            file_size = os.path.getsize(file_path)
            logger.info(f"📁 File size: {file_size} bytes ({file_size/1024/1024:.2f} MB)")
            
            with open(file_path, 'rb') as f:
                files = {'file': (filename, f, 'text/csv')}
                response = self._make_request('POST', '/validate-csv', files=files)
                
            validation_data = response.json()
            
            # Enhanced validation response logging
            logger.info(f"✅ VALIDATION RESPONSE:")
            logger.info(f"   Filename: {filename}")
            logger.info(f"   Validation level: {validation_data.get('validation_level', 'unknown')}")
            
            if 'shape' in validation_data:
                rows, cols = validation_data['shape']
                logger.info(f"   Dataset shape: {rows:,} rows × {cols} columns")
            
            if 'file_size_mb' in validation_data:
                logger.info(f"   File size: {validation_data['file_size_mb']} MB")
            
            if 'null_ratio' in validation_data:
                null_pct = validation_data['null_ratio'] * 100
                logger.info(f"   Missing data: {null_pct:.1f}% of cells")
            
            if 'columns' in validation_data:
                logger.info(f"   Columns: {validation_data['columns'][:5]}{'...' if len(validation_data['columns']) > 5 else ''}")
            
            if 'missing_values' in validation_data:
                missing = validation_data['missing_values']
                if missing:
                    logger.info(f"   Columns with missing values: {list(missing.keys())[:3]}{'...' if len(missing) > 3 else ''}")
                else:
                    logger.info(f"   No missing values detected")
            
            if 'warnings' in validation_data:
                warnings = validation_data['warnings']
                if warnings:
                    logger.warning(f"   Validation warnings: {warnings}")
            
            if 'has_audio_column' in validation_data or 'has_image_column' in validation_data:
                media_info = []
                if validation_data.get('has_audio_column'):
                    media_info.append(f"audio files: {validation_data.get('audio_file_count', 0)}")
                if validation_data.get('has_image_column'):
                    media_info.append(f"image files: {validation_data.get('image_file_count', 0)}")
                if media_info:
                    logger.info(f"   Media content: {', '.join(media_info)}")
            
            logger.info(f"✅ CSV validation successful for {filename}")
            return validation_data
            
        except Exception as e:
            logger.error(f"💥 VALIDATE_CSV ERROR for {filename}: {e}")
            raise
    
    def validate_csv_fallback(self, file_path, filename):
        """Fallback CSV validation using local analysis."""
        logger.info(f"Using fallback validation for CSV file: {filename}")
        try:
            import pandas as pd
            import numpy as np
            
            # Read the CSV file
            df = pd.read_csv(file_path)
            
            # Calculate basic statistics
            shape = df.shape
            file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
            
            # Calculate missing values
            missing_values = {}
            for col in df.columns:
                missing_count = df[col].isnull().sum()
                if missing_count > 0:
                    missing_values[col] = int(missing_count)
            
            # Calculate null ratio
            total_cells = shape[0] * shape[1]
            null_cells = df.isnull().sum().sum()
            null_ratio = null_cells / total_cells if total_cells > 0 else 0
            
            # Create validation result similar to backend format
            validation_result = {
                'shape': list(shape),
                'file_size_mb': round(file_size_mb, 3),
                'missing_values': missing_values,
                'null_ratio': float(null_ratio),
                'columns': list(df.columns),
                'validation_level': 'local_fallback',
                'audio_file_count': 0,
                'image_file_count': 0,
                'has_audio_column': False,
                'has_image_column': False,
                'dataset_info': {
                    'filename': filename,
                    'rows': shape[0],
                    'columns': shape[1],
                    'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()}
                }
            }
            
            logger.info("Fallback validation successful for {filename}")
            return validation_result
            
        except Exception as e:
            logger.error(f"Fallback validation failed for {filename}: {e}")
            raise
    
    def process_data(self, form_data, files=None):
        """Submit data processing job to backend with proper file handling."""
        # Ensure we're sending multipart/form-data with both data and files
        logger.info(f"🔄 PROCESS_DATA: Starting job submission")
        logger.info(f"📋 Form data fields: {len(form_data)}")
        logger.info(f"📁 Files: {list(files.keys()) if files else 'None'}")
        
        # Log key form data values for debugging
        logger.info(f" Target columns: {form_data.get('yColumns')}")
        logger.info(f"🔢 Output size: {form_data.get('outputNumber')} (type: {type(form_data.get('outputNumber'))})")
        logger.info(f"📊 Task types: {form_data.get('taskTypes')}")
        
        try:
            # Handle file paths properly to avoid "read of closed file" error
            if files and 'file' in files:
                filename, file_path = files['file']
                logger.info(f"📁 Processing file: {filename} from {file_path}")
                
                # Validate file exists and is readable
                if not os.path.exists(file_path):
                    raise FileNotFoundError(f"File not found: {file_path}")
                
                # Open file within the request context to ensure it stays open
                with open(file_path, 'rb') as f:
                    files_data = {'file': (filename, f, 'text/csv')}
                    response = self._make_request('POST', '/process-data', data=form_data, files=files_data)
            else:
                response = self._make_request('POST', '/process-data', data=form_data)
            
            # Parse and log response details
            response_data = response.json()
            
            # Enhanced response logging for process_data
            logger.info(f"🚀 PROCESS_DATA RESPONSE:")
            logger.info(f"   Status: {response_data.get('status', 'unknown')}")
            logger.info(f"   Session ID: {response_data.get('session_id', 'not provided')}")
            logger.info(f"   Message: {response_data.get('message', 'no message')}")
            
            if 'job_id' in response_data:
                logger.info(f"   Job ID: {response_data['job_id']}")
            
            if 'estimated_time' in response_data:
                logger.info(f"   Estimated time: {response_data['estimated_time']}")
            
            if 'queue_position' in response_data:
                logger.info(f"   Queue position: {response_data['queue_position']}")
            
            # Log any additional response fields
            extra_fields = {k: v for k, v in response_data.items() 
                          if k not in ['status', 'session_id', 'message', 'job_id', 'estimated_time', 'queue_position']}
            if extra_fields:
                logger.info(f"   Additional fields: {extra_fields}")
            
            logger.info(f"✅ PROCESS_DATA: Job submission successful!")
            return response_data
            
        except Exception as e:
            logger.error(f"💥 PROCESS_DATA ERROR: {e}")
            logger.error(f"🔍 Exception type: {type(e)}")
            if hasattr(e, 'response') and e.response:
                logger.error(f"📄 Error response status: {e.response.status_code}")
                logger.error(f"📄 Error response text: {e.response.text[:1000]}")
            raise
    
    def get_progress(self, session_id):
        """Get processing progress from backend."""
        logger.info(f"📊 GET_PROGRESS: Checking progress for session {session_id}")
        
        try:
            response = self._make_request('GET', f'/progress/{session_id}')
            raw = response.json()
            
            # Normalize field names — backend returns progress_percentage and step
            progress_data = raw.copy()
            if 'progress_percentage' in raw:
                progress_data['progress'] = raw['progress_percentage']
            if 'step' in raw:
                progress_data['current_step'] = raw['step']
            
            logger.info(f"📈 PROGRESS RESPONSE:")
            logger.info(f"   Session: {session_id}")
            logger.info(f"   Status: {progress_data.get('status', 'unknown')}")
            logger.info(f"   Progress: {progress_data.get('progress', 0)}%")
            logger.info(f"   Current step: {progress_data.get('current_step', 'unknown')}")
            logger.info(f"   Message: {progress_data.get('message', 'no message')}")
            
            return progress_data
            
        except Exception as e:
            logger.error(f"💥 GET_PROGRESS ERROR for session {session_id}: {e}")
            raise
    
    def get_result(self, session_id):
        """Get processing result from backend."""
        logger.info(f" GET_RESULT: Fetching results for session {session_id}")
        
        try:
            response = self._make_request('GET', f'/result/{session_id}')
            result_data = response.json()
            
            # Enhanced result logging
            logger.info(f"🎉 RESULT RESPONSE:")
            logger.info(f"   Session: {session_id}")
            logger.info(f"   Status: {result_data.get('status', 'unknown')}")
            logger.info(f"   Processing time: {result_data.get('processing_time', 'unknown')}")
            
            if 'files' in result_data:
                files = result_data['files']
                logger.info(f"   Generated files: {len(files)}")
                for i, file_info in enumerate(files[:5]):  # Log first 5 files
                    filename = file_info.get('name', file_info.get('filename', 'unknown'))
                    size = file_info.get('size', 'unknown')
                    description = file_info.get('description', 'no description')
                    logger.info(f"     {i+1}. {filename} ({size}) - {description}")
                if len(files) > 5:
                    logger.info(f"     ... and {len(files) - 5} more files")
            
            if 'statistics' in result_data:
                stats = result_data['statistics']
                logger.info(f"   Statistics: {stats}")
            
            if 'quality_metrics' in result_data:
                metrics = result_data['quality_metrics']
                logger.info(f"   Quality metrics: {metrics}")
            
            if 'download_urls' in result_data:
                logger.info(f"   Download URLs available: {len(result_data['download_urls'])}")
            
            # Log any errors or warnings
            if 'errors' in result_data:
                logger.warning(f"   Errors reported: {result_data['errors']}")
            
            if 'warnings' in result_data:
                logger.warning(f"   Warnings: {result_data['warnings']}")
            
            return result_data
            
        except Exception as e:
            logger.error(f"💥 GET_RESULT ERROR for session {session_id}: {e}")
            raise
    
    def cancel_session(self, session_id):
        """Cancel processing session."""
        response = self._make_request('POST', f'/cancel/{session_id}')
        return response.json()
    
    def heartbeat(self, session_id):
        """Send heartbeat for session."""
        response = self._make_request('POST', f'/heartbeat/{session_id}')
        return response.json()
    
    def health_check(self):
        """Check backend health."""
        try:
            response = self._make_request('GET', '/health')
            return response.json()
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {'status': 'unhealthy'}


# Initialize backend client
backend_client = BackendClient(BACKEND_BASE_URL, BACKEND_TIMEOUT)

# Global storage for uploaded files and processing sessions
uploaded_files = {}
processing_sessions = {}

# Global progress monitoring state
progress_monitors = {}  # session_id -> monitor_thread
monitor_lock = threading.Lock()

# Global agent instances for each session
agent_instances = {}  # session_id -> DataSynthesisAgent
agent_lock = threading.Lock()

def get_or_create_agent(session_id):
    """Get or create an agent instance for a session."""
    with agent_lock:
        if session_id not in agent_instances:
            try:
                agent = DataSynthesisAgent()
                user = agent._create_demo_user()
                agent_instances[session_id] = {
                    'agent': agent,
                    'user': user,
                    'initialized': False
                }
                logger.info(f"Created new agent instance for session {session_id}")
            except Exception as e:
                logger.error(f"Failed to create agent for session {session_id}: {e}")
                return None
        return agent_instances[session_id]

def create_dataset_from_validation(validation_result, file_path):
    """Create a Dataset object from backend validation result."""
    try:
        # Read the CSV to get additional info
        df = pd.read_csv(file_path)
        
        # Create column info from validation result
        columns = []
        column_names = validation_result.get('columns', df.columns.tolist())
        
        for col_name in column_names:
            if col_name in df.columns:
                col_data = df[col_name]
                
                # Determine data type
                if pd.api.types.is_numeric_dtype(col_data):
                    data_type = DataType.NUMERIC
                elif pd.api.types.is_categorical_dtype(col_data) or col_data.dtype == 'object':
                    data_type = DataType.CATEGORICAL
                else:
                    data_type = DataType.TEXT
                
                # Calculate statistics
                null_count = col_data.isnull().sum()
                unique_count = col_data.nunique()
                sample_values = col_data.dropna().head(3).tolist()
                
                # Determine if it's a target candidate
                is_target_candidate = False
                recommended_task_type = None
                
                if data_type == DataType.NUMERIC and unique_count > 10:
                    is_target_candidate = True
                    if unique_count > 20:
                        recommended_task_type = "regression"
                    else:
                        recommended_task_type = "classification"
                elif data_type == DataType.CATEGORICAL and 2 <= unique_count <= 10:
                    is_target_candidate = True
                    recommended_task_type = "classification"
                
                columns.append(ColumnInfo(
                    name=col_name,
                    data_type=data_type,
                    null_count=int(null_count),
                    unique_count=int(unique_count),
                    sample_values=sample_values,
                    is_target_candidate=is_target_candidate,
                    recommended_task_type=recommended_task_type
                ))
        
        # Create dataset info
        file_size_bytes = os.path.getsize(file_path)
        dataset_info = DatasetInfo(
            filename=os.path.basename(file_path),
            file_size_bytes=file_size_bytes,
            file_size_mb=file_size_bytes / (1024 * 1024),
            total_rows=len(df),
            total_columns=len(df.columns),
            columns=columns,
            has_media_columns=False,
            validation_level=validation_result.get('validation_level', 'full'),
            null_ratio=validation_result.get('null_ratio', 0),
            warnings=validation_result.get('warnings', [])
        )
        
        # Create dataset object
        dataset = Dataset(
            info=dataset_info,
            file_path=file_path,
            created_at=datetime.now().isoformat()
        )
        
        return dataset
        
    except Exception as e:
        logger.error(f"Error creating dataset from validation: {e}")
        return None


def start_progress_monitor(session_id, socket_id=None):
    with monitor_lock:
        if session_id in progress_monitors:
            return
        monitor_thread = threading.Thread(
            target=monitor_session_progress,
            args=(session_id, socket_id),
            daemon=True,
            name=f"ProgressMonitor-{session_id}"
        )
        progress_monitors[session_id] = {
            'thread': monitor_thread,
            'started_at': datetime.now(),
            'socket_id': socket_id
        }
        monitor_thread.start()
        logger.info(f"Started progress monitor for session {session_id} → socket {socket_id}")


def format_dataset_for_ui(dataset_info) -> dict:
    """Format dataset information for UI display."""
    if not dataset_info:
        return {}
    
    # Get basic dataset info
    total_rows = dataset_info.get('shape', [0, 0])[0] if dataset_info.get('shape') else dataset_info.get('rows', 0)
    total_columns = dataset_info.get('shape', [0, 0])[1] if dataset_info.get('shape') else dataset_info.get('columns', 0)
    missing_values = dataset_info.get('missing_values', {})
    all_columns = dataset_info.get('columns', [])
    
    # Create columns_info for ALL columns, not just those with missing values
    columns_info = []
    for col_name in all_columns:
        null_count = missing_values.get(col_name, 0)  # Default to 0 if column not in missing_values
        null_percentage = round((null_count / total_rows) * 100, 1) if total_rows > 0 else 0
        
        columns_info.append({
            'name': col_name,
            'null_count': null_count,
            'null_percentage': null_percentage,
        })
    
    return {
        'filename': dataset_info.get('filename', 'Unknown'),
        'rows': total_rows,
        'columns': total_columns,
        'file_size_mb': dataset_info.get('file_size_mb', 0),
        'null_ratio': round(dataset_info.get('null_ratio', 0) * 100, 1) if dataset_info.get('null_ratio') else 0,
        'columns_info': columns_info
    }


def generate_dataset_summary_message(validation_result, file_info):
    """Generate a comprehensive dataset summary message with HTML structure."""
    try:
        # Read the CSV to get column details
        df = pd.read_csv(file_info['path'])
        
        # Basic info
        filename = file_info['filename']
        rows, cols = validation_result.get('shape', [len(df), len(df.columns)])
        file_size_mb = validation_result.get('file_size_mb', file_info['size'] / (1024 * 1024))
        null_ratio = validation_result.get('null_ratio', 0)
        
        # 1. Header line with quality badge
        if file_size_mb < 1:
            size_str = f"{file_size_mb * 1024:.0f} KB"
        else:
            size_str = f"{file_size_mb:.1f} MB"
        
        # Quality badge logic
        if null_ratio < 0.05:
            quality_badge = "✅ Excellent"
        elif null_ratio < 0.15:
            quality_badge = "✅ Good"
        elif null_ratio < 0.30:
            quality_badge = "⚠️ Some missing values"
        else:
            quality_badge = "🔧 Needs attention"
        
        header = f"{filename} · {rows:,} rows × {cols} columns · {size_str} · {quality_badge}"
        
        # 2. HTML table with column analysis
        table_rows = []
        target_candidates = []
        
        # Get validation data for null percentage calculation
        total_rows = validation_result.get('shape', [1, 0])[0] or 1
        missing_values = validation_result.get('missing_values', {})
        columns_list = validation_result.get('columns', df.columns.tolist())
        
        # Process columns (max 12)
        for i, col in enumerate(columns_list):
            if i >= 12:
                remaining = len(columns_list) - 12
                table_rows.append(f'<tr><td colspan="4" style="border: 1px solid #d9dbdd; padding: 5px 12px; text-align: center; font-style: italic;">...and {remaining} more</td></tr>')
                break
            
            # Use exact column name from validation_result for lookup
            col_name = col
            
            # Get column data from DataFrame for accurate analysis
            if col_name in df.columns:
                col_data = df[col_name]
                unique_count = col_data.nunique()
                
                # Calculate NULL count and percentage directly from DataFrame
                actual_null_count = col_data.isnull().sum()
                null_pct = round((actual_null_count / total_rows) * 100, 1) if total_rows > 0 else 0
                
                # Determine type
                if pd.api.types.is_numeric_dtype(col_data):
                    col_type = "numeric"
                    # Target candidate analysis for numeric
                    if unique_count > 20:
                        target_candidates.append((col_name, unique_count, "regression"))
                    elif 2 <= unique_count <= 10:
                        target_candidates.append((col_name, unique_count, "classification"))
                else:
                    col_type = "categorical"
                    # Target candidate analysis for categorical
                    if 2 <= unique_count <= 10:
                        target_candidates.append((col_name, unique_count, "classification"))
                    elif unique_count == 2:
                        target_candidates.append((col_name, 2, "binary classification"))
            else:
                # Fallback if column not in DataFrame - use validation data
                col_type = "unknown"
                unique_count = 0
                actual_null_count = missing_values.get(col_name, 0)
                null_pct = round((actual_null_count / total_rows) * 100, 1) if total_rows > 0 else 0
            
            # Format unique count with icons
            unique_str = f"{unique_count:,}"
            if unique_count == rows:  # ID column
                unique_str += ' <span style="color:#e76500">⚠️</span>'
            elif (col_type == "categorical" and 2 <= unique_count <= 10) or (col_type == "numeric" and unique_count > 20):
                unique_str += ' <span style="color:#107e3e">✨</span>'
            
            # Format nulls - show actual percentage, not just validation data
            if null_pct > 0:
                nulls_str = f'<span style="color:#e76500">{null_pct}%</span>'
            else:
                nulls_str = "0%"
            
            table_rows.append(f'<tr><td style="border: 1px solid #d9dbdd; padding: 5px 12px;">{col_name}</td><td style="border: 1px solid #d9dbdd; padding: 5px 12px;">{col_type}</td><td style="border: 1px solid #d9dbdd; padding: 5px 12px;">{unique_str}</td><td style="border: 1px solid #d9dbdd; padding: 5px 12px;">{nulls_str}</td></tr>')
        
        # Build HTML table
        table_html = f"""<table style="border-collapse: collapse; font-family: monospace; font-size: 13px; margin: 8px 0; width: 100%;">
<tr><th style="border: 1px solid #d9dbdd; padding: 5px 12px; background: #f5f6f7;">Column</th><th style="border: 1px solid #d9dbdd; padding: 5px 12px; background: #f5f6f7;">Type</th><th style="border: 1px solid #d9dbdd; padding: 5px 12px; background: #f5f6f7;">Unique</th><th style="border: 1px solid #d9dbdd; padding: 5px 12px; background: #f5f6f7;">Nulls</th></tr>
{''.join(table_rows)}
</table>"""
        
        # 3. Target recommendations (plain text, max 3)
        recommendations = []
        # Filter out ID columns (unique count == total rows)
        filtered_candidates = [(col, unique_count, task_type) for col, unique_count, task_type in target_candidates if unique_count != rows]
        
        for col, unique_count, task_type in filtered_candidates[:3]:
            if unique_count == 2:
                recommendations.append(f"• {col} → binary classification ✨")
            elif task_type == "classification" and 3 <= unique_count <= 10:
                recommendations.append(f"• {col} → classification ✨")
            elif task_type == "regression":
                recommendations.append(f"• {col} → regression")
        
        # Build final HTML
        html_parts = [header, table_html]
        
        # Add target recommendations if any
        if recommendations:
            html_parts.append("Target Recommendations")
            html_parts.extend(recommendations)
        
        # Final line
        html_parts.append("Ready for configuration — I'll guide you through 6 steps.")
        
        # Wrap in div
        content = "<br>".join(html_parts)
        return f'<div style="font-family: sans-serif; font-size: 13.5px; line-height: 1.8;">{content}</div>'
        
    except Exception as e:
        logger.error(f"Error generating dataset summary: {e}")
        # Fallback to basic summary
        filename = file_info['filename']
        rows, cols = validation_result.get('shape', [0, 0])
        return f'<div style="font-family: sans-serif; font-size: 13.5px; line-height: 1.8;">{filename} · {rows:,} rows × {cols} columns · Unknown size · ⚠️ Analysis incomplete<br><br>Ready for configuration - I\'ll guide you through 6 steps.</div>'


@app.route('/login', methods=['GET'])
def login():
    """Login page."""
    if session.get('authenticated'):
        return redirect(url_for('index'))
    return render_template('login.html')


@app.route('/login', methods=['POST'])
def do_login():
    """Verify access passcode against the backend."""
    passcode = request.form.get('passcode', '').replace(' ', '')
    if not passcode:
        return render_template('login.html', error="Please enter your access passcode.")
    try:
        resp = requests.post(
            f"{BACKEND_BASE_URL}/auth/login",
            json={'passcode': passcode},
            timeout=BACKEND_TIMEOUT
        )
        if resp.status_code == 200:
            session['authenticated'] = True
            session['session_id'] = str(uuid.uuid4())
            backend_client.access_code = passcode
            backend_client.authenticate()
            return redirect(url_for('index'))
        else:
            return render_template('login.html', error="Invalid access code. Please try again.")
    except Exception as e:
        logger.error(f"Login error: {e}")
        return render_template('login.html', error="Could not reach the server. Please try again.")


@app.route('/logout')
def logout():
    """Clear session and return to login."""
    session.clear()
    return redirect(url_for('login'))


@app.route('/')
def index():
    """Main chat interface."""
    if 'session_id' not in session:
        session['session_id'] = str(uuid.uuid4())

    return render_template('index.html',
        session_id=session['session_id'],
        backend_url=BACKEND_BASE_URL
    )


@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload."""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'File type not allowed'}), 400
        
        # Save file locally
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        unique_filename = f"{timestamp}_{filename}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(file_path)
        
        # Store file info
        file_info = {
            'filename': filename,
            'path': file_path,
            'size': os.path.getsize(file_path)
        }
        
        session['uploaded_file'] = file_info
        session_id = session.get('session_id', str(uuid.uuid4()))
        uploaded_files[session_id] = file_info
        
        logger.info(f"File uploaded: {filename} -> {file_path} for session {session_id}")
        
        return jsonify({
            'success': True,
            'filename': filename,
            'size': os.path.getsize(file_path),
            'message': f'Successfully uploaded {filename}',
            'session_id': session_id
        })
        
    except Exception as e:
        logger.error(f"Upload error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/dataset-info')
def get_dataset_info():
    """Get current dataset information."""
    try:
        session_id = session.get('session_id')
        if not session_id or session_id not in uploaded_files:
            return jsonify({'error': 'No dataset loaded'}), 404
        
        # Return stored dataset info if available
        if session_id in processing_sessions and 'dataset_info' in processing_sessions[session_id]:
            dataset_info = format_dataset_for_ui(processing_sessions[session_id]['dataset_info'])
            return jsonify(dataset_info)
        
        # Return basic file info
        file_info = uploaded_files[session_id]
        return jsonify({
            'filename': file_info['filename'],
            'size': file_info['size']
        })
        
    except Exception as e:
        logger.error(f"Dataset info error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/configuration')
def get_configuration():
    """Get current configuration status."""
    try:
        session_id = session.get('session_id')
        if not session_id or session_id not in processing_sessions:
            return jsonify({'error': 'No configuration available'}), 404
        
        config = processing_sessions[session_id].get('configuration', {})
        return jsonify(config)
        
    except Exception as e:
        logger.error(f"Configuration error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/auth/token')
def get_auth_token():
    """Get authentication token for client-side API calls."""
    try:
        # Ensure backend client is authenticated
        if not backend_client.authenticated:
            if not backend_client.authenticate():
                return jsonify({'error': 'Authentication failed'}), 401
        
        # Return session cookies that can be used for API calls
        # Note: In a real implementation, you might want to create a JWT token
        return jsonify({
            'authenticated': True,
            'backend_url': BACKEND_BASE_URL,
            'session_cookies': dict(backend_client.session.cookies)
        })
        
    except Exception as e:
        logger.error(f"Token generation error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/proxy/<path:endpoint>', methods=['GET', 'POST', 'PUT', 'DELETE'])
def api_proxy(endpoint):
    """Proxy API calls to the backend with authentication."""
    try:
        # Ensure authentication
        if not backend_client.authenticated:
            if not backend_client.authenticate():
                return jsonify({'error': 'Authentication failed'}), 401
        
        # Forward the request to the backend
        url = f"{BACKEND_BASE_URL}/{endpoint}"
        kwargs = {
            'method': request.method,
            'headers': dict(request.headers),
            'data': request.data,
            'params': request.args
        }
        
        response = backend_client._make_request(request.method, endpoint, **kwargs)
        
        # Return the response
        return jsonify(response.json()), response.status_code
        
    except Exception as e:
        logger.error(f"API proxy error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/session-status/<session_id>')
def get_session_status(session_id):
    """Get session status as fallback when socket events are missed."""
    try:
        # First check local cache
        for sid, sdata in processing_sessions.items():
            if sdata.get('backend_session_id') == session_id:
                if sdata.get('status') == 'completed' and sdata.get('completed_result'):
                    return jsonify({'status': 'completed', 'result': sdata['completed_result']})
                break
        
        # Fall back to backend
        progress = backend_client.get_progress(session_id)
        if progress.get('status') == 'completed':
            result = backend_client.get_result(session_id)
            return jsonify({'status': 'completed', 'result': result})
        return jsonify({'status': progress.get('status'), 'progress': progress.get('progress', 0)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


def monitor_session_progress(session_id, socket_id=None):
    """Monitor processing progress. Uses room= to target specific client."""
    logger.info(f"Monitor started: session={session_id} socket={socket_id}")

    def _emit(event, data):
        # Always look up the current socket_id in case of reconnect
        current_socket_id = None
        for sid, sdata in processing_sessions.items():
            if sdata.get('backend_session_id') == session_id:
                current_socket_id = sdata.get('socket_id')
                break
        if not current_socket_id:
            current_socket_id = socket_id  # fallback to captured value
        
        if current_socket_id:
            socketio.emit(event, data, room=current_socket_id)
        else:
            socketio.emit(event, data)
        logger.info(f"Emitted {event} → room={current_socket_id}")

    max_attempts = 120
    attempt = 0
    last_progress = -1

    time.sleep(1)  # Let backend create progress record

    try:
        while attempt < max_attempts:
            attempt += 1
            try:
                # Heartbeat
                try:
                    backend_client.heartbeat(session_id)
                except Exception as hb_err:
                    logger.warning(f"Heartbeat failed: {hb_err}")

                # Progress check
                progress_data = backend_client.get_progress(session_id)
                current_progress = progress_data.get('progress', 0)
                status = progress_data.get('status', 'unknown')

                logger.info(f"Poll {attempt}: {current_progress}% ({status}) socket={socket_id}")

                if current_progress != last_progress or attempt % 4 == 0:
                    _emit('progress_update', {
                        'session_id': session_id,
                        'progress': current_progress,
                        'status': status,
                        'message': progress_data.get('message', ''),
                        'current_step': progress_data.get('current_step'),
                        'total_steps': progress_data.get('total_steps'),
                        'timestamp': datetime.now().isoformat()
                    })
                    last_progress = current_progress

                if status in ['completed', 'failed', 'cancelled']:
                    logger.info(f"Processing {status} for {session_id}")
                    if status == 'completed':
                        try:
                            result_data = backend_client.get_result(session_id)
                            download_files = []
                            for f in result_data.get('files', []):
                                download_files.append({
                                    'filename': f['name'],
                                    'name': f['name'],
                                    'display_name': f.get('description', f['name']),
                                    'description': f.get('description', f['name']),
                                    'size': f.get('size', 0),
                                    'size_human': _format_file_size(f.get('size', 0)),
                                    'download_url': f"{backend_client.base_url}/download/{session_id}/{f['name']}"
                                })
                            
                            # Store result for fallback REST polling
                            for sid, sdata in processing_sessions.items():
                                if sdata.get('backend_session_id') == session_id:
                                    sdata['status'] = 'completed'
                                    sdata['completed_result'] = result_data  # ← store full result
                                    break
                            
                            _emit('processing_complete', {
                                'session_id': session_id,
                                'status': 'completed',
                                'download_files': download_files,
                                'output_shape': result_data.get('output_shape', []),
                                'processing_time_seconds': result_data.get('processing_time_seconds', 0),
                                'timestamp': datetime.now().isoformat()
                            })
                        except Exception as e:
                            logger.error(f"Result fetch error: {e}")
                            _emit('processing_complete', {
                                'session_id': session_id,
                                'status': 'completed',
                                'download_files': [],
                                'timestamp': datetime.now().isoformat()
                            })
                    else:
                        _emit('processing_cancelled', {
                            'session_id': session_id,
                            'status': status,
                            'message': progress_data.get('message', f'Processing {status}'),
                            'timestamp': datetime.now().isoformat()
                        })
                    break

                time.sleep(2)

            except Exception as e:
                logger.error(f"Monitor poll error: {e}", exc_info=True)
                time.sleep(2)

    except Exception as e:
        logger.error(f"Monitor fatal error: {e}", exc_info=True)
    finally:
        with monitor_lock:
            if session_id in progress_monitors:
                del progress_monitors[session_id]
        logger.info(f"Monitor stopped: session={session_id}")


# SocketIO Event Handlers
@socketio.on('connect')
def handle_connect():
    """Handle client connection."""
    logger.info(f"Client connected: {request.sid}")
    emit('status', {'message': 'Connected to AutoData Agent'})


@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection."""
    logger.info(f"Client disconnected: {request.sid}")


@socketio.on('initialize_agent')
def handle_initialize_agent(data=None):
    """Initialize the agent for a new session."""
    client_session_id = (data or {}).get('session_id')
    
    if client_session_id and client_session_id in processing_sessions:
        session_id = client_session_id
        session['session_id'] = session_id
        processing_sessions[session_id]['socket_id'] = request.sid
        
        # Check if processing is active — don't show welcome message
        session_data = processing_sessions[session_id]
        if session_data.get('status') in ['processing', 'completed']:
            # Don't reinitialize — just update socket and return silently
            emit('status', {'message': 'Session resumed'})
            return
    else:
        session_id = session.get('session_id', str(uuid.uuid4()))
        session['session_id'] = session_id
        logger.info(f"New or unknown session: {session_id}")
    
    # Always update socket_id
    if session_id in processing_sessions:
        processing_sessions[session_id]['socket_id'] = request.sid
        logger.info(f"Updated socket_id for session {session_id} → {request.sid}")
    
    # Always update socket_id on every initialize_agent event
    if session_id and session_id in processing_sessions:
        processing_sessions[session_id]['socket_id'] = request.sid
        logger.info(f"Updated socket_id for reconnected session {session_id} → {request.sid}")
        
        # If a backend session already completed, re-emit processing_complete to new socket
        if session_id in processing_sessions:
            session_data = processing_sessions[session_id]
            processing_sessions[session_id]['socket_id'] = request.sid
            
            backend_session_id = session_data.get('backend_session_id')
            if backend_session_id and session_data.get('status') == 'processing':
                # Check if already completed on backend
                try:
                    progress = backend_client.get_progress(backend_session_id)
                    if progress.get('status') == 'completed':
                        result_data = backend_client.get_result(backend_session_id)
                        download_files = []
                        for f in result_data.get('files', []):
                            download_files.append({
                                'filename': f['name'],
                                'name': f['name'],
                                'display_name': f.get('description', f['name']),
                                'description': f.get('description', f['name']),
                                'size': f.get('size', 0),
                                'size_human': _format_file_size(f.get('size', 0)),
                                'download_url': f"{backend_client.base_url}/download/{backend_session_id}/{f['name']}"
                            })
                        emit('processing_complete', {
                            'session_id': backend_session_id,
                            'status': 'completed',
                            'download_files': download_files,
                            'output_shape': result_data.get('output_shape', []),
                            'processing_time_seconds': result_data.get('processing_time_seconds', 0),
                            'timestamp': datetime.now().isoformat()
                        })
                        session_data['status'] = 'completed'
                        logger.info(f"Re-emitted processing_complete to reconnected socket {request.sid}")
                except Exception as e:
                    logger.warning(f"Could not re-emit processing_complete on reconnect: {e}")
    
    logger.info(f"Initializing enhanced agent for session {session_id}")
    
    # Get or create agent instance
    agent_data = get_or_create_agent(session_id)
    if not agent_data:
        emit('error', {'message': 'Failed to initialize agent'})
        return
    
    # Initialize conversation if not already done
    if not agent_data['initialized']:
        try:
            # Start conversation in discovery phase
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            welcome_message = loop.run_until_complete(
                agent_data['agent'].conversation_manager.start_conversation(
                    agent_data['user'], 'discovery'
                )
            )
            
            agent_data['initialized'] = True
            
            emit('agent_message', {
                'message': welcome_message,
                'timestamp': datetime.now().isoformat()
            })
            
            loop.close()
            
        except Exception as e:
            logger.error(f"Error initializing conversation: {e}")
            # Fallback to basic welcome message
            welcome_message = """👋 **Welcome to AutoData Agent - Your AI Data Synthesis Assistant!**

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

            emit('agent_message', {
                'message': welcome_message,
                'timestamp': datetime.now().isoformat()
            })
    else:
        # Agent already initialized, send status message
        emit('agent_message', {
            'message': "👋 **Welcome back!** I'm ready to help with your data synthesis needs. Upload a dataset to get started!",
            'timestamp': datetime.now().isoformat()
        })


def _trigger_backend_processing(session_id: str, collected_config: dict, session_data: dict):
    """
    Makes the actual POST /process-data call.
    Must be called from within a SocketIO event handler so that emit() has an active request context.
    """
    file_info = session_data.get('file_info')
    if not file_info:
        emit('error', {'message': '❌ No file found. Please re-upload your dataset.'})
        return

    backend_task_types = []
    for t in collected_config.get('task_types', []):
        t_lower = t.lower()
        if t_lower == 'regression':
            backend_task_types.append('r')
        elif t_lower == 'classification':
            backend_task_types.append('c')
        else:
            backend_task_types.append(t)

    # Build output_preferences from agent-collected selection (or fall back to all-enabled defaults)
    _agent_output_prefs = collected_config.get('output_preferences', {})
    _output_preferences = {
        "dtc_output":            _agent_output_prefs.get('dtc_output', True),
        "mdh_output":            _agent_output_prefs.get('mdh_output', True),
        "dor_output":            _agent_output_prefs.get('dor_output', True),
        "cds_output":            _agent_output_prefs.get('cds_output', True),
        "dsm_output":            _agent_output_prefs.get('dsm_output', True),
        "dsg_output":            _agent_output_prefs.get('dsg_output', True),
        "dtc_use_tool":          collected_config.get('enable_dtc', True),
        "mdh_use_tool":          collected_config.get('enable_mdh', True),
        "dor_use_tool":          collected_config.get('enable_dor', False),
        "cds_use_tool":          collected_config.get('enable_cds', True),
        "dsm_use_tool":          collected_config.get('enable_dsm', True),
        "dsg_use_tool":          collected_config.get('enable_dsg', True),
        "multimodal_output":     _agent_output_prefs.get('multimodal_output', True),
        "pipeline_report_output": _agent_output_prefs.get('pipeline_report_output', True),
        "anomaly_report_output": _agent_output_prefs.get('anomaly_report_output', False),
    }

    form_data = {
        'yColumns':          json.dumps(collected_config.get('y_column', [])),
        'taskTypes':         json.dumps(backend_task_types),
        'outputNumber':      str(collected_config.get('output_number', 1000)),
        'excludedColumns':   json.dumps(collected_config.get('excluded_columns', [])),
        'outputPreferences': json.dumps(_output_preferences),
        'anomalyParams': json.dumps(collected_config.get('anomaly_params', {})),
        'completionParams': json.dumps(
            collected_config.get('completion_params', {"enabled": False})
        ),
        'validationParams': json.dumps(
            collected_config.get('validation_params', {"enabled": False})
        ),
        'textMode':         str(collected_config.get('text_mode', 0)),
        'textCleaning':     'true' if collected_config.get('text_cleaning', True) else 'false',
        'audioMode':        str(collected_config.get('audio_mode', 0)),
        'imageMode':        str(collected_config.get('image_mode', 0)),
        'audioColumns':     json.dumps(collected_config.get('audio_columns', [])),
        'imageColumns':     json.dumps(collected_config.get('image_columns', [])),
        'mdhMode':          str(collected_config.get('mdh_mode', 1)),
        'similarityP':      str(collected_config.get('dsm_similariyP', 0.0)),
        'zscoreLimit':      str(collected_config.get('zscore_limit', '3')),
        'retraining':       'false',
        'promptText':       collected_config.get('project_description', ''),
    }

    logger.info(f"POST /process-data → y={collected_config.get('y_column')}, "
                f"tasks={backend_task_types}, output={collected_config.get('output_number')}")

    try:
        files = {'file': (file_info['filename'], file_info['path'])}
        result = backend_client.process_data(form_data, files)

        # Use the backend's session_id for progress polling, not the local Flask session_id
        backend_session_id = result.get('session_id', session_id)
        session_data['backend_session_id'] = backend_session_id
        session_data['socket_id'] = request.sid  # ← always use current request.sid here
        processing_sessions[session_id]['socket_id'] = request.sid
        processing_sessions[session_id]['backend_session_id'] = backend_session_id
        logger.info(f"Backend session_id: {backend_session_id} (local: {session_id})")
        logger.info(f"Stored socket_id: {request.sid} for session {session_id}")

        session_data['status'] = 'processing'
        session_data['processing_result'] = result
        socket_id = session_data.get('socket_id')
        logger.info(f"Starting monitor with socket_id: {socket_id}")
        start_progress_monitor(backend_session_id, socket_id)

        emit('processing_started', {
            'session_id': backend_session_id,
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"/process-data call failed: {e}", exc_info=True)
        emit('error', {'message': f'Failed to start processing: {str(e)}'})


@socketio.on('button_click')
def handle_button_click(data):
    button_value = data.get('value')
    session_id = session.get('session_id')
    if not session_id or not button_value:
        return
    # Re-use the existing user_message logic by calling handle_user_message directly
    handle_user_message({'message': str(button_value)})


@socketio.on('multi_select_confirm')
def handle_multi_select_confirm(data):
    selected_items = data.get('selected_items', [])
    session_id = session.get('session_id')
    
    if session_id:
        if session_id not in processing_sessions:
            processing_sessions[session_id] = {}
        processing_sessions[session_id]['socket_id'] = request.sid
    
    # Store selected items directly in session, then trigger message
    if session_id and session_id in processing_sessions:
        processing_sessions[session_id]['pending_exclusions'] = selected_items
    
    if not selected_items:
        message = 'none'
    else:
        message = ', '.join(selected_items)
    handle_user_message({'message': message})


@socketio.on('toggle_confirm')  
def handle_toggle_confirm(data):
    value = data.get('value', 'default')
    handle_user_message({'message': str(value)})


@socketio.on('user_message')
def handle_user_message(data):
    """Handle user message using enhanced conversation manager."""
    message = data.get('message', '').strip()
    session_id = session.get('session_id')
    
    # Always keep socket_id current for this session
    if session_id:
        if session_id not in processing_sessions:
            processing_sessions[session_id] = {}
        processing_sessions[session_id]['socket_id'] = request.sid
        logger.info(f"Stored socket_id {request.sid} for session {session_id}")
    
    if not message:
        return
    
    logger.info(f"Enhanced user message from {session_id}: {message[:100]}...")
    
    # === WEB INTERFACE CONFIG DEBUG ===
    logger.info("=== WEB INTERFACE CONFIG DEBUG ===")
    logger.info(f"Session ID: {session_id}")
    logger.info(f"User Message: '{message}'")
    logger.info(f"Processing session exists: {session_id in processing_sessions}")
    if session_id in processing_sessions:
        logger.info(f"Processing session status: {processing_sessions[session_id].get('status', 'unknown')}")
        logger.info(f"Processing session config: {processing_sessions[session_id].get('configuration', {})}")
    logger.info("===================================")
    
    # Echo user message
    emit('user_message_echo', {
        'message': message,
        'timestamp': datetime.now().isoformat()
    })
    
    # Show typing indicator
    emit('agent_typing', {'typing': True})
    
    # Get agent instance
    agent_data = get_or_create_agent(session_id)
    if not agent_data:
        emit('agent_message', {
            'message': "❌ Sorry, I couldn't initialize the agent. Please refresh the page.",
            'timestamp': datetime.now().isoformat()
        })
        emit('agent_typing', {'typing': False})
        return
    
    try:
        # Use enhanced conversation manager
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        # === BEFORE AGENT PROCESSING DEBUG ===
        logger.info("=== BEFORE AGENT PROCESSING DEBUG ===")
        if hasattr(agent_data['agent'], 'conversation_manager'):
            cm = agent_data['agent'].conversation_manager
            logger.info(f"Agent phase: {cm.current_phase.value if cm.current_phase else 'None'}")
            logger.info(f"Agent collected_parameters: {cm.collected_parameters}")
            if hasattr(cm, 'configuration_flow') and cm.configuration_flow:
                logger.info(f"ConfigFlow collected_params: {cm.configuration_flow.get_collected_parameters()}")
                logger.info(f"ConfigFlow current_state: {cm.configuration_flow.current_state.value if cm.configuration_flow.current_state else 'None'}")
        logger.info("======================================")
        
        # Pass pending exclusions into configuration flow if present
        if session_id and session_id in processing_sessions:
            pending = processing_sessions[session_id].pop('pending_exclusions', None)
            if pending is not None and agent_data['agent'].conversation_manager.configuration_flow:
                agent_data['agent'].conversation_manager.configuration_flow.progress_data['pending_exclusions'] = pending

        # Streaming setup: capture socket room before entering the async loop
        sid = request.sid
        chunks_emitted: list = []

        def _on_stream_chunk(chunk: str):
            chunks_emitted.append(chunk)
            socketio.emit('agent_message_chunk', {'chunk': chunk}, room=sid)

        response = loop.run_until_complete(
            agent_data['agent'].conversation_manager.handle_user_input(
                message, stream_callback=_on_stream_chunk
            )
        )

        # === AFTER AGENT PROCESSING DEBUG ===
        logger.info("=== AFTER AGENT PROCESSING DEBUG ===")
        if hasattr(agent_data['agent'], 'conversation_manager'):
            cm = agent_data['agent'].conversation_manager
            logger.info(f"Agent phase: {cm.current_phase.value if cm.current_phase else 'None'}")
            logger.info(f"Agent collected_parameters: {cm.collected_parameters}")
            if hasattr(cm, 'configuration_flow') and cm.configuration_flow:
                logger.info(f"ConfigFlow collected_params: {cm.configuration_flow.get_collected_parameters()}")
                logger.info(f"ConfigFlow current_state: {cm.configuration_flow.current_state.value if cm.configuration_flow.current_state else 'None'}")
        logger.info("=====================================")

        # Emit response: dict → buttons, streamed text → done signal, fallback → full message
        if isinstance(response, dict):
            emit('agent_message_with_buttons', {
                'message': response.get('message', ''),
                'buttons': response.get('buttons', []),
                'button_type': response.get('button_type', 'single'),
                'allow_text_input': response.get('allow_text_input', True),
                'timestamp': datetime.now().isoformat()
            })
        elif chunks_emitted:
            # Chunks were streamed token-by-token; signal the client that the message is complete
            socketio.emit('agent_message_done', {'timestamp': datetime.now().isoformat()}, room=sid)
        elif response and response.strip():
            # Non-Claude hard-coded response (e.g. "please upload a dataset first")
            emit('agent_message', {
                'message': response,
                'timestamp': datetime.now().isoformat()
            })

        cm = agent_data['agent'].conversation_manager

        if (cm.current_phase == AgentPhase.MONITORING
                and not getattr(cm, '_processing_triggered', False)):

            cm._processing_triggered = True
            logger.info("🚀 Phase=MONITORING detected → calling /process-data")

            config_flow = getattr(cm, 'configuration_flow', None)
            collected_config = (config_flow.get_collected_parameters()
                                if config_flow else cm.collected_parameters)

            logger.info(f"Collected config keys: {list(collected_config.keys())}")

            if collected_config.get('y_column'):
                session_data = processing_sessions.get(session_id, {})
                _trigger_backend_processing(session_id, collected_config, session_data)
            else:
                emit('error', {'message': '❌ No target column found. Please reconfigure.'})

        loop.close()

    except Exception as e:
        logger.error(f"Error in enhanced message handling: {e}")
        emit('agent_message', {
            'message': "❌ Sorry, I encountered an error. Please try again.",
            'timestamp': datetime.now().isoformat()
        })
    finally:
        # Emit current configuration state to update the right panel
        try:
            cm = agent_data['agent'].conversation_manager
            config_flow = getattr(cm, 'configuration_flow', None)
            collected = config_flow.get_collected_parameters() if config_flow else cm.collected_parameters
            
            excluded = collected.get('excluded_columns', [])
            if isinstance(excluded, list):
                excluded_count = len(excluded)
            elif isinstance(excluded, int):
                excluded_count = excluded
            else:
                excluded_count = 0
            
            emit('configuration_updated', {
                'target_column': ', '.join(collected.get('y_column', [])) if collected.get('y_column') else None,
                'task_type': ', '.join(collected.get('task_types', [])) if collected.get('task_types') else None,
                'output_number': collected.get('output_number', 10000),
                'excluded_columns': excluded_count,
                'mdh_mode': 'Auto' if collected.get('mdh_mode', 1) == 1 else 'Manual',
                'completion_validation': 'Enabled' if collected.get('enable_data_completion') else 'Disabled' if 'enable_data_completion' in collected else None,
                'anomaly_detection': 'Enabled' if collected.get('enable_anomaly_detection') else 'Disabled' if 'enable_anomaly_detection' in collected else None,
                'advanced_params': 'Set' if collected.get('mdh_mode') is not None else None,
                'is_ready': bool(collected.get('y_column') and collected.get('task_types'))
            })
        except Exception as e:
            logger.warning(f"Could not emit configuration update: {e}")
        
        emit('agent_typing', {'typing': False})


@socketio.on('load_dataset')
def handle_load_dataset(data):
    """Handle dataset loading with enhanced analysis."""
    session_id = data.get('session_id') or session.get('session_id')
    
    # Always keep socket_id current for this session
    if session_id:
        if session_id not in processing_sessions:
            processing_sessions[session_id] = {}
        processing_sessions[session_id]['socket_id'] = request.sid
        logger.info(f"Stored socket_id {request.sid} for session {session_id}")
    
    if not session_id or session_id not in uploaded_files:
        emit('error', {'message': 'No file uploaded for this session'})
        return
    
    file_info = uploaded_files[session_id]
    
    # Get agent instance
    agent_data = get_or_create_agent(session_id)
    if not agent_data:
        emit('error', {'message': 'Failed to get agent instance'})
        return
    
    try:
        emit('agent_typing', {'typing': True})
        
        # Validate CSV with backend
        try:
            validation_result = backend_client.validate_csv(file_info['path'], file_info['filename'])
            logger.info(f"Backend validation successful for {file_info['filename']}")
        except Exception as e:
            logger.warning(f"Backend validation failed, using fallback: {e}")
            validation_result = backend_client.validate_csv_fallback(file_info['path'], file_info['filename'])
        
        # Create enhanced dataset object
        dataset = create_dataset_from_validation(validation_result, file_info['path'])
        if not dataset:
            emit('error', {'message': 'Failed to create dataset object'})
            return
        
        # Format dataset info for UI
        dataset_info = format_dataset_for_ui(validation_result)
        
        # Store in processing session
        processing_sessions[session_id] = {
            'dataset_info': validation_result,
            'file_info': file_info,
            'configuration': {},
            'status': 'dataset_loaded',
            'dataset_object': dataset
        }
        
        # Emit dataset loaded event
        emit('dataset_loaded', {**dataset_info, 'session_id': session_id})
        
        # FIRST MESSAGE: Generate and emit dataset summary
        summary_message = generate_dataset_summary_message(validation_result, file_info)
        emit('agent_message', {
            'message': summary_message,
            'timestamp': datetime.now().isoformat()
        })
        
        # Add a small delay before the second message
        time.sleep(1.5)
        
        # Set dataset in agent and start configuration directly
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            # Set dataset without verbose analysis
            agent_data['agent'].conversation_manager.dataset = dataset
            agent_data['agent'].conversation_manager.context.set_dataset_context(dataset.dict())
            
            # Transition directly to configuration phase
            from agent.core.conversation_manager import AgentPhase
            agent_data['agent'].conversation_manager.current_phase = AgentPhase.CONFIGURATION
            agent_data['agent'].conversation_manager.context.set_phase("configuration")
            
            # Start configuration flow directly
            if not agent_data['agent'].conversation_manager.configuration_flow:
                from agent.core.configuration_flow import ConfigurationFlow
                agent_data['agent'].conversation_manager.configuration_flow = ConfigurationFlow(
                    agent_data['agent'].conversation_manager.claude_client
                )
            
            # SECOND MESSAGE: Get the useful configuration message directly with proper column listing
            config_message = agent_data['agent'].conversation_manager.configuration_flow.start_configuration(
                dataset, agent_data['user']
            )
            
            # Check if config_message is a dict for button support
            if isinstance(config_message, dict):
                emit('agent_message_with_buttons', {
                    'message': config_message.get('message', ''),
                    'buttons': config_message.get('buttons', []),
                    'button_type': config_message.get('button_type', 'single'),
                    'allow_text_input': config_message.get('allow_text_input', True),
                    'timestamp': datetime.now().isoformat()
                })
            else:
                emit('agent_message', {
                    'message': config_message,
                    'timestamp': datetime.now().isoformat()
                })
            
            loop.close()
            
        except Exception as e:
            logger.error(f"Configuration startup failed: {e}")
            logger.error(f"Exception details: {type(e).__name__}: {str(e)}")
            
            # IMPROVED FALLBACK: Create a proper column listing message
            try:
                # Read the CSV to get column details for fallback
                df = pd.read_csv(file_info['path'])
                
                # Build column options with numbers (similar to ConfigurationFlow logic)
                column_options = []
                for i, col in enumerate(df.columns[:8]):  # Show top 8 columns
                    col_data = df[col]
                    
                    # Determine data type
                    if pd.api.types.is_numeric_dtype(col_data):
                        data_type = "numeric"
                        unique_count = col_data.nunique()
                        
                        # Add recommendation for good target candidates
                        if unique_count > 20:
                            recommendation = " ← **✨ Recommended for regression**"
                        elif 2 <= unique_count <= 10:
                            recommendation = " ← **✨ Recommended for classification**"
                        else:
                            recommendation = ""
                    else:
                        data_type = "categorical"
                        unique_count = col_data.nunique()
                        if 2 <= unique_count <= 10:
                            recommendation = " ← **✨ Recommended for classification**"
                        else:
                            recommendation = ""
                    
                    # Add sample values
                    sample_values = col_data.dropna().head(3).tolist()
                    samples_str = ", ".join([str(v) for v in sample_values]) if sample_values else "no samples"
                    
                    option = f"{i+1}. **{col}** ({data_type}) - {unique_count} unique values{recommendation}"
                    if sample_values:
                        option += f" - Examples: {samples_str}"
                    
                    column_options.append(option)
                
                fallback_message = f""" **Step 1 of 4: Target Column Selection**

**Dataset:** {file_info['filename']} ({validation_result.get('shape', [0, 0])[0]:,} rows × {validation_result.get('shape', [0, 0])[1]} columns)

**Which column would you like to predict?**

{chr(10).join(column_options)}

**Instructions:**
- Say the **number** (1, 2, 3...) or **exact column name**
- Example: "1" or "{df.columns[0]}"

**Which column should I predict?** """
                
            except Exception as fallback_error:
                logger.error(f"Fallback column listing also failed: {fallback_error}")
                # Ultimate fallback - basic message
                fallback_message = f""" **Step 1 of 4: Target Column Selection**

**Dataset:** {file_info['filename']} ({validation_result.get('shape', [0, 0])[0]:,} rows × {validation_result.get('shape', [0, 0])[1]} columns)

**Available columns:** {', '.join(validation_result.get('columns', [])[:5])}{'...' if len(validation_result.get('columns', [])) > 5 else ''}

**Which column would you like to predict?**

Please tell me the name of the column you want to predict, and I'll help you configure the processing parameters."""
            
            emit('agent_message', {
                'message': fallback_message,
                'timestamp': datetime.now().isoformat()
            })
        
    except Exception as e:
        logger.error(f"Dataset loading error: {e}")
        emit('error', {'message': f'Dataset loading failed: {str(e)}'})
    finally:
        emit('agent_typing', {'typing': False})


@socketio.on('start_processing')
def handle_start_processing():
    """Handle processing start request."""
    session_id = session.get('session_id')
    
    if not session_id or session_id not in processing_sessions:
        emit('error', {'message': 'No dataset loaded'})
        return
    
    session_data = processing_sessions[session_id]
    file_info = session_data.get('file_info')
    
    if not file_info:
        emit('error', {'message': 'No file information available'})
        return
    
    try:
        emit('agent_typing', {'typing': True})
        
        # === START PROCESSING DEBUG ===
        logger.info("=== START PROCESSING DEBUG ===")
        logger.info(f"Session ID: {session_id}")
        logger.info(f"Session data keys: {list(session_data.keys())}")
        logger.info(f"File info: {file_info}")
        
        # Get agent configuration if available
        agent_data = get_or_create_agent(session_id)
        collected_config = {}
        if agent_data and hasattr(agent_data['agent'], 'conversation_manager'):
            cm = agent_data['agent'].conversation_manager
            collected_config = cm.collected_parameters
            logger.info(f"Agent collected_parameters: {collected_config}")
            if hasattr(cm, 'configuration_flow') and cm.configuration_flow:
                config_flow_params = cm.configuration_flow.get_collected_parameters()
                logger.info(f"ConfigFlow collected_params: {config_flow_params}")
                # Use ConfigFlow parameters if available
                if config_flow_params:
                    collected_config = config_flow_params
        
        # Prepare form data for backend submission using agent configuration
        # Extract parameters from agent configuration
        y_columns = collected_config.get('y_column', ['GRE Score'])  # Default fallback
        task_types = collected_config.get('task_types', ['r'])  # Default fallback
        output_number = str(collected_config.get('output_number', 10000))  # Default fallback
        excluded_columns = collected_config.get('excluded_columns', [])
        
        # Convert task types to backend format
        backend_task_types = []
        for task_type in task_types:
            if task_type.lower() == 'regression':
                backend_task_types.append('r')
            elif task_type.lower() == 'classification':
                backend_task_types.append('c')
            else:
                backend_task_types.append(task_type)  # Keep as-is if already in backend format
        
        _agent_out_prefs = collected_config.get('output_preferences', {})
        _output_prefs = {
            "dtc_output":             _agent_out_prefs.get('dtc_output', True),
            "mdh_output":             _agent_out_prefs.get('mdh_output', True),
            "dor_output":             _agent_out_prefs.get('dor_output', True),
            "cds_output":             _agent_out_prefs.get('cds_output', True),
            "dsm_output":             _agent_out_prefs.get('dsm_output', True),
            "dsg_output":             _agent_out_prefs.get('dsg_output', True),
            "dtc_use_tool":           collected_config.get('enable_dtc', True),
            "mdh_use_tool":           collected_config.get('enable_mdh', True),
            "dor_use_tool":           collected_config.get('enable_dor', False),
            "cds_use_tool":           collected_config.get('enable_cds', True),
            "dsm_use_tool":           collected_config.get('enable_dsm', True),
            "dsg_use_tool":           collected_config.get('enable_dsg', True),
            "multimodal_output":      _agent_out_prefs.get('multimodal_output', True),
            "pipeline_report_output": _agent_out_prefs.get('pipeline_report_output', True),
            "anomaly_report_output":  _agent_out_prefs.get('anomaly_report_output', False),
        }

        form_data = {
            'yColumns': json.dumps(y_columns),
            'taskTypes': json.dumps(backend_task_types),
            'outputNumber': output_number,
            'excludedColumns': json.dumps(excluded_columns),
            'outputPreferences': json.dumps(_output_prefs),
            'anomalyParams': json.dumps(collected_config.get('anomaly_params', {})),
            'completionParams': json.dumps(
                collected_config.get('completion_params', {"enabled": False})
            ),
            'validationParams': json.dumps(
                collected_config.get('validation_params', {"enabled": False})
            ),
            'zscoreLimit': str(collected_config.get('zscore_limit', '3')),
            'mdhMode': str(collected_config.get('mdh_mode', 1)),
            'textCleaning': 'true' if collected_config.get('text_cleaning', True) else 'false',
            'textMode': str(collected_config.get('text_mode', 0)),
            'audioMode': str(collected_config.get('audio_mode', 0)),
            'imageMode': str(collected_config.get('image_mode', 0)),
            'audioColumns': json.dumps(collected_config.get('audio_columns', [])),
            'imageColumns': json.dumps(collected_config.get('image_columns', [])),
            'similarityP': str(collected_config.get('dsm_similariyP', 0.0)),
            'retraining': 'false',
            'promptText': collected_config.get('project_description', ''),
        }
        
        logger.info(f"Backend Form Data: {form_data}")
        logger.info("===============================")
        
        # Submit to backend
        files = {'file': (file_info['filename'], file_info['path'])}
        result = backend_client.process_data(form_data, files)
        
        # Start progress monitoring
        start_progress_monitor(session_id)
        
        # Update session status
        session_data['status'] = 'processing'
        session_data['processing_result'] = result
        
        emit('agent_message', {
            'message': f"""🚀 **Processing Started!**

Your data synthesis job has been submitted successfully:

📋 **Job Details:**
- **Session ID**: {session_id}
- **Status**: Processing
- **Estimated Time**: 5-15 minutes

⏱️ **What's happening now:**
1. **DTC**: Data Type Classification
2. **MDH**: Missing Data Handling  
3. **CDS**: Categorical Data Synthesis
4. **DSM**: Data Structure Modeling
5. **DSG**: Data Synthesis Generation

I'll keep you updated on the progress! You can also check the progress manually anytime.""",
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Processing start error: {e}")
        emit('error', {'message': f'Failed to start processing: {str(e)}'})
    finally:
        emit('agent_typing', {'typing': False})


@socketio.on('check_progress')
def handle_check_progress(data):
    """Handle progress check request."""
    session_id = data.get('session_id') or session.get('session_id')
    
    try:
        progress_data = backend_client.get_progress(session_id)
        
        emit('progress_update', {
            'session_id': session_id,
            'progress': progress_data.get('progress', 0),
            'status': progress_data.get('status', 'unknown'),
            'message': progress_data.get('message', ''),
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Progress check error: {e}")
        emit('error', {'message': f'Failed to check progress: {str(e)}'})


@socketio.on('cancel_processing')
def handle_cancel_processing(data):
    """Handle processing cancellation."""
    session_id = data.get('session_id') or session.get('session_id')
    
    try:
        result = backend_client.cancel_session(session_id)
        
        emit('processing_cancelled', {
            'session_id': session_id,
            'message': result.get('message', 'Processing cancelled'),
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Cancellation error: {e}")
        emit('error', {'message': f'Failed to cancel processing: {str(e)}'})


@socketio.on('request_download_links')
def handle_request_download_links(data):
    """Handle download links request."""
    session_id = data.get('session_id') or session.get('session_id')
    
    try:
        # Try to get result from backend
        result_data = backend_client.get_result(session_id)
        
        # Extract download links
        download_links = []
        if 'files' in result_data:
            for file_info in result_data['files']:
                download_links.append({
                    'filename': file_info.get('name', file_info.get('filename', 'unknown')),
                    'download_url': f"{BACKEND_BASE_URL}/download/{session_id}/{file_info.get('name', file_info.get('filename', 'unknown'))}",
                    'display_name': file_info.get('description', file_info.get('display_name', file_info.get('name', 'Unknown File'))),
                    'size': file_info.get('size', 'Unknown')
                })
        
        if download_links:
            emit('download_links_available', {
                'session_id': session_id,
                'download_links': download_links
            })
        else:
            emit('error', {'message': 'No download files found. Processing may not be complete.'})
            
    except Exception as e:
        logger.error(f"Download links request error: {e}")
        emit('error', {'message': f'Failed to get download links: {str(e)}'})


# Helper functions for message handling
def handle_download_request(session_id):
    """Handle download-related requests."""
    if session_id not in processing_sessions:
        emit('agent_message', {
            'message': "❌ No processing session found. Please upload a dataset and complete processing first.",
            'timestamp': datetime.now().isoformat()
        })
        return
    
    # Try to get download links
    try:
        result_data = backend_client.get_result(session_id)
        
        download_message = """📥 **Download Links Available!**

Your processed files are ready for download:

🔗 **Available Files:**
"""
        
        if 'files' in result_data:
            for i, file_info in enumerate(result_data['files'], 1):
                filename = file_info.get('name', 'unknown')
                description = file_info.get('description', filename)
                download_message += f"\n{i}. **{description}**\n   `{BACKEND_BASE_URL}/download/{session_id}/{filename}`"
        else:
            download_message += "\n⚠️ No files found in result. Processing may still be in progress."
        
        emit('agent_message', {
            'message': download_message,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        emit('agent_message', {
            'message': f"❌ Unable to retrieve download links: {str(e)}",
            'timestamp': datetime.now().isoformat()
        })


def handle_configuration_request(session_id, message):
    """Handle configuration-related requests."""
    if session_id not in processing_sessions:
        emit('agent_message', {
            'message': "❌ No dataset loaded. Please upload a dataset first.",
            'timestamp': datetime.now().isoformat()
        })
        return
    
    # Simple configuration guidance
    config_message = """⚙️ **Configuration Help**

Here are the key parameters you can configure:

 **Target Column**: The column you want to predict/synthesize
📊 **Task Type**: Classification (categories) or Regression (numbers)
🔢 **Output Size**: Number of synthetic rows to generate (default: 10,000)
🛠️ **Tools**: Which processing tools to use (DTC, MDH, CDS, DSM, DSG)

**Current Status**: Ready for processing with default settings.

Would you like to modify any of these settings, or shall we proceed with processing?"""

    emit('agent_message', {
        'message': config_message,
        'timestamp': datetime.now().isoformat()
    })




def handle_general_conversation(session_id, message):
    """Handle general conversation."""
    # Simple response based on keywords
    if any(keyword in message.lower() for keyword in ['help', 'what', 'how']):
        help_message = """💡 **How I can help you:**

🔄 **Data Processing Pipeline:**
1. Upload your dataset (CSV, Excel, JSON, Parquet)
2. I'll analyze and validate your data
3. Configure synthesis parameters through conversation
4. Process with AI-powered tools (DTC, MDH, CDS, DSM, DSG)
5. Download synthetic dataset and reports

📊 **What I can do:**
- Generate synthetic data that preserves statistical properties
- Handle missing values intelligently
- Create ML-ready datasets
- Process multi-modal data (text, audio, images)
- Generate detailed processing reports

🚀 **Ready to start?** Upload your dataset and let's begin!"""
    else:
        help_message = """👋 I'm here to help with your data synthesis needs!

Upload a dataset to get started, or ask me about:
- Data processing capabilities
- Synthetic data generation
- Configuration options
- Download procedures

What would you like to know?"""
    
    emit('agent_message', {
        'message': help_message,
        'timestamp': datetime.now().isoformat()
    })


if __name__ == '__main__':
    logger.info("Starting AutoData Web Interface...")
    logger.info(f"Backend URL: {BACKEND_BASE_URL}")
    logger.info(f"Upload folder: {app.config['UPLOAD_FOLDER']}")
    
    # Test backend connection (non-blocking)
    try:
        # Set a shorter timeout for startup health check
        original_timeout = backend_client.timeout
        backend_client.timeout = 5  # 5 second timeout for startup
        health = backend_client.health_check()
        logger.info(f"Backend health check: {health}")
        backend_client.timeout = original_timeout
    except Exception as e:
        logger.warning(f"Backend health check failed (this is normal if backend is offline): {e}")
        logger.info("Application will continue to run - backend connection will be attempted when needed")
    
    # Run the application
    socketio.run(
        app,
        host='0.0.0.0',
        port=5001,
        debug=True,
        allow_unsafe_werkzeug=True
    )
