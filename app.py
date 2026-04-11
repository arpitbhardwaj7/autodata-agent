from flask import Flask, request, jsonify, send_file, session
from flask_cors import CORS
import auth_manager
import os
import uuid
import hashlib
import pandas as pd
from datetime import datetime, timedelta
import tempfile
from werkzeug.utils import secure_filename
import subprocess
import json
from sklearn.model_selection import train_test_split
from dotenv import load_dotenv
from cpu_client import cpu_client
import threading
from threading import Event, Lock, Thread
from codes_logic import dtc, mdh, cds, dsm, dsg
from sklearn.linear_model import LinearRegression, LogisticRegression
from codes_logic.map_errors import (
    is_ycolumn_textual,
    is_outnumber_above_rowno,
    excluded_columns_existence,
    generic_error_code,
    datapath_sanity,
    zero_variance_check,
    schema_validation,
    range_constraints,
    unified_validation_pipeline,
    join_findings
)
import time  # added for durations
from output_config_manager import output_config_manager
# Initialize database on app startup
from database import init_db, SessionLocal
from models import User, UserProcessingHistory, ApiKey, UserAdvancedParameters, SessionUsageTracking
from size_constants import BYTES_PER_MB
# API-related imports
import api_key_manager
import api_usage_tracker
import session_usage_manager
import stripe_manager
from universal_converter import universal_converterD, detect_file_format, read_file_with_sampling, FORMAT_ERROR_GUIDANCE

# Initialize database tables
try:
    print("Initializing database...")
    init_db()
    print("Database initialized successfully")
except Exception as e:
    print(f"Warning: Database initialization failed: {e}")
    print("Application will continue but database features may not work")

# Initialize role API key limits
try:
    from api_key_limit_manager import initialize_default_role_limits
    print("Initializing role API key limits...")
    initialize_default_role_limits()
    print("Role API key limits initialized successfully")
except Exception as e:
    print(f"Warning: Role API key limit initialization failed: {e}")
    print("API key creation may not work properly")

# ----------------------------
# Env and Flask
# ----------------------------
load_dotenv()
app = Flask(__name__, static_folder="out", static_url_path='')

if os.getenv('FLASK_ENV') == 'production':
    allowed_origins = os.getenv('ALLOWED_ORIGINS',
                                'https://auto.data.datatoolpack.com,http://auto.data.datatoolpack.com')
    CORS(app, origins=allowed_origins.split(','), supports_credentials=True)
else:
    CORS(app, supports_credentials=True)

# Register External API Blueprint
try:
    from api_v1 import api_v1
    app.register_blueprint(api_v1)
    print("Registered External API Blueprint at /api/v1")
except Exception as e:
    print(f"Warning: Failed to register External API Blueprint: {e}")

UPLOAD_FOLDER = os.getenv('UPLOAD_FOLDER', '/mnt/raid/temp_data_storage/uploads')
RESULTS_FOLDER = os.getenv('RESULTS_FOLDER', '/mnt/raid/temp_data_storage/results')
ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls', 'parquet', 'json', 'feather', 'orc'}
ALLOWED_IMAGE_EXTENSIONS = {'jpg', 'jpeg', 'png', 'gif', 'bmp', 'webp', 'tiff', 'svg'}
ALLOWED_SOUND_EXTENSIONS = {'mp3', 'wav', 'ogg', 'flac', 'aac', 'm4a', 'wma'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULTS_FOLDER'] = RESULTS_FOLDER

# set allowed base dir from the effective config, not the env default
ALLOWED_BASE_DIR = os.path.abspath(app.config['RESULTS_FOLDER'])

app.config['MAX_CONTENT_LENGTH'] = int(os.getenv('MAX_CONTENT_LENGTH', '5000000000'))  # 5GB decimal (base-1000)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'dev-key-change-in-production')

# Session configuration for persistence and security
from datetime import timedelta

app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(hours=24)  # 24 hour session
app.config['SESSION_COOKIE_NAME'] = 'dtpterminal_session'  # Unique session name

# Session configuration for HTTPS production
if os.getenv('FLASK_ENV') == 'production':
    app.config['SESSION_COOKIE_SECURE'] = True  # Only send over HTTPS
    app.config['SESSION_COOKIE_HTTPONLY'] = True  # Prevent XSS attacks
    app.config['SESSION_COOKIE_SAMESITE'] = None  # Allow cross-origin for API calls
    app.config['SESSION_COOKIE_DOMAIN'] = None  # Let Flask handle domain automatically
    app.config['SESSION_COOKIE_PATH'] = '/'  # Cookie available for entire site
else:
    # Development settings
    app.config['SESSION_COOKIE_SECURE'] = False
    app.config['SESSION_COOKIE_HTTPONLY'] = True
    app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
    app.config['SESSION_COOKIE_DOMAIN'] = None
    app.config['SESSION_COOKIE_PATH'] = '/'

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

# ----------------------------
# In memory stores
# ----------------------------
from shared_state import (
    progress_store, result_store, memory_outputs_store, memory_outputs_lock,
    task_registry, task_lock, idempotency_store, idempotency_lock
)

# Auto cancel config
IDLE_TIMEOUT_SECONDS = int(os.getenv('IDLE_TIMEOUT_SECONDS', '60'))
JANITOR_INTERVAL_SECONDS = int(os.getenv('JANITOR_INTERVAL_SECONDS', '5'))


class Cancelled(Exception):
    pass


# ----------------------------
# Helpers
# ----------------------------
def now_utc():
    return datetime.utcnow()


def register_task(session_id, thread, cancel_event):
    with task_lock:
        task_registry[session_id] = {
            "thread": thread,
            "cancel": cancel_event,
            "last_seen": now_utc(),
            "created_at": now_utc()
        }


def touch_task(session_id):
    with task_lock:
        info = task_registry.get(session_id)
        if info:
            info["last_seen"] = now_utc()


def get_cancel_event(session_id):
    with task_lock:
        info = task_registry.get(session_id)
        return info["cancel"] if info else None


def cleanup_task(session_id):
    with task_lock:
        task_registry.pop(session_id, None)
    # Also clear memory outputs for the session
    clear_memory_outputs(session_id)


def update_progress(session_id, step, message, current_step=None, total_steps=None, status_override=None,
                    duration_seconds=None):
    # track set style, consistent across all stages
    if status_override:
        status = status_override
    else:
        if step < 0:
            status = 'error'
        elif total_steps and current_step and current_step >= total_steps:
            status = 'completed'
        else:
            status = 'processing'
    progress_store[session_id] = {
        'step': step,
        'message': message,
        'current_step': current_step,
        'total_steps': total_steps,
        'timestamp': datetime.now().isoformat(),
        'status': status,
        'duration_seconds': round(float(duration_seconds), 3) if duration_seconds is not None else None  # new field
    }


def check_cancel(cancel_event: Event, session_id: str):
    # cooperative cancel
    if cancel_event and cancel_event.is_set():
        update_progress(session_id, -2, "Processing cancelled by user", -2, 8, status_override='cancelled')
        raise Cancelled("Cancelled by user")


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def allowed_image_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_IMAGE_EXTENSIONS


def allowed_sound_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_SOUND_EXTENSIONS


def sha256_file(path):
    # file hash for idempotency
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256_jsonable(obj):
    # params hash for idempotency
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def sane_datapath_check(path, session_dir):
    # path must live under the session results directory, no traversal, no absolute escapes
    abs_path = os.path.abspath(path)
    abs_session = os.path.abspath(session_dir)
    if not abs_path.startswith(abs_session + os.sep):
        raise ValueError("Invalid datapath detected, path escapes session directory")
    if '..' in os.path.relpath(abs_path, abs_session).split(os.sep):
        raise ValueError("Invalid datapath detected, traversal attempt")
    if not abs_path.startswith(ALLOWED_BASE_DIR):
        raise ValueError("Invalid datapath detected, outside allowed base directory")
    return True


def store_memory_output(session_id: str, output_name: str, dataframe: pd.DataFrame):
    """Store a DataFrame in memory for the given session"""
    with memory_outputs_lock:
        if session_id not in memory_outputs_store:
            memory_outputs_store[session_id] = {}
        memory_outputs_store[session_id][output_name] = dataframe
        print(f"Stored {output_name} in memory for session {session_id}")


def get_memory_output(session_id: str, output_name: str = None):
    """Retrieve a DataFrame from memory storage"""
    with memory_outputs_lock:
        session_data = memory_outputs_store.get(session_id, {})
        if output_name:
            return session_data.get(output_name)
        return session_data


def clear_memory_outputs(session_id: str):
    """Clear all memory outputs for a session"""
    with memory_outputs_lock:
        if session_id in memory_outputs_store:
            del memory_outputs_store[session_id]
            print(f"Cleared memory outputs for session {session_id}")


def get_user_id_from_session():
    """Extract user ID from session - prioritized for account login"""
    from flask import session
    return session.get('account_user_id') or session.get('user_id') or 'anonymous'


def conditional_save_output(dataframe: pd.DataFrame, output_name: str, session_id: str,
                            output_dir: str, user_config: dict):
    """
    Save output based on user configuration (disk, memory, or both)

    Args:
        dataframe: The DataFrame to save
        output_name: Name of the output (e.g., 'dtc_output', 'mdh_output')
        session_id: Session identifier
        output_dir: Directory for disk storage
        user_config: User's output configuration
    """
    config = user_config.get(output_name, {"disk": True, "memory": False})

    # Save to disk if configured
    if config.get("disk", True):
        file_path = os.path.join(output_dir, f"{output_name}.csv")
        dataframe.to_csv(file_path, index=False)
        print(f"Saved {output_name} to disk: {file_path}")

    # Save to memory if configured
    if config.get("memory", False):
        store_memory_output(session_id, output_name, dataframe)


# ----------------------------
# Janitor
# ----------------------------

def janitor_loop():
    while True:
        try:
            with task_lock:
                to_cancel = []
                for sid, info in list(task_registry.items()):
                    last_seen = info.get("last_seen") or info.get("created_at") or now_utc()
                    if now_utc() - last_seen > timedelta(seconds=IDLE_TIMEOUT_SECONDS):
                        to_cancel.append(sid)
            for sid in to_cancel:
                ce = get_cancel_event(sid)
                if ce:
                    ce.set()
                    update_progress(sid, -2, "Auto cancelled due to inactivity", -2, 8, status_override='cancelled')
                    result_store[sid] = {'status': 'cancelled', 'message': 'Auto cancelled due to inactivity'}
                    cleanup_task(sid)
        except Exception:
            pass
        finally:
            threading.Event().wait(JANITOR_INTERVAL_SECONDS)


Thread(target=janitor_loop, daemon=True).start()


# ----------------------------
# Routes
# ----------------------------
@app.route('/progress/<session_id>', methods=['GET'])
def get_progress(session_id):
    # Get progress from CPU workers
    status_data = cpu_client.get_status(session_id)
    progress_data = status_data.get('progress', {})

    # Return progress with additional system info
    if progress_data:
        # Add queue information for user feedback
        if progress_data.get('status') == 'queued':
            queue_pos = status_data.get('queue_position')
            if queue_pos:
                progress_data['message'] = f"In queue position #{queue_pos}"

        progress_data['queue_info'] = {
            'queue_size': status_data.get('queue_size', 0),
            'active_workers': status_data.get('active_workers', 0),
            'server_status': status_data.get('server_status', 'unknown')
        }

    return jsonify(progress_data)


@app.route('/result/<session_id>', methods=['GET'])
def get_result(session_id):
    # Get result from CPU workers
    status_data = cpu_client.get_status(session_id)
    result_data = status_data.get('result', {})

    # Record processing history for all users and handle trial-specific logic
    result_status = result_data.get('status')
    if result_status in ('completed', 'failed'):
        # Check for authentication - Prioritize Account Login (Email/Password) over Dashboard (Passcode)
        user_id = session.get('account_user_id') or session.get('user_id')
        
        if user_id:
            try:
                with SessionLocal() as db:
                    user = db.query(User).filter_by(id=user_id).first()
                    if user:
                        # Check if we've already logged this processing
                        existing_history = db.query(UserProcessingHistory).filter_by(
                            user_id=user_id,
                            session_id=session_id
                        ).first()

                        if not existing_history:
                            # Record processing history for ALL users (not just Trial)
                            file_size = result_data.get('file_info', {}).get('file_size', 0)

                            # Load processing request data for extended history
                            session_dir = os.path.join(app.config['RESULTS_FOLDER'], session_id)
                            config_path = os.path.join(session_dir, 'processing_request.json')

                            session_name = None
                            retraining_enabled = False
                            original_filename = None
                            total_rows = None
                            total_columns = None
                            processing_parameters = None

                            if os.path.exists(config_path):
                                try:
                                    with open(config_path, 'r') as f:
                                        request_config = json.load(f)

                                    params = request_config.get('parameters', {})
                                    file_info = request_config.get('file_info', {})
                                    csv_analysis = request_config.get('csv_analysis', {})

                                    session_name = params.get('session_name')
                                    retraining_enabled = params.get('retraining', False)
                                    original_filename = file_info.get('original_filename')
                                    total_rows = csv_analysis.get('total_rows')
                                    total_columns = csv_analysis.get('total_columns')

                                    # Store full parameters as JSON when retraining is enabled
                                    if retraining_enabled:
                                        processing_parameters = json.dumps(params)
                                except Exception as e:
                                    print(f"Warning: Failed to load processing request config: {e}")

                            history_entry = UserProcessingHistory(
                                user_id=user_id,
                                session_id=session_id,
                                file_size_bytes=file_size,
                                status=result_status,
                                session_name=session_name,
                                retraining_enabled=retraining_enabled,
                                original_filename=original_filename,
                                total_rows=total_rows,
                                total_columns=total_columns,
                                processing_parameters=processing_parameters
                            )
                            db.add(history_entry)

                            # Decrement trial uploads ONLY for successful completions for Trial users (role_id = 1)
                            # Failed attempts do NOT decrement trial uploads
                            if result_status == 'completed' and user.role_id == 1:
                                if user.trial_uploads_remaining > 0:
                                    user.trial_uploads_remaining -= 1
                                    print(
                                        f"Trial user {user.name} now has {user.trial_uploads_remaining} uploads remaining")

                            db.commit()
                            print(f"Recorded {result_status} processing history for user {user.name} (ID: {user_id}, Role: {user.role_id})")
            except Exception as e:
                print(f"Processing history recording failed: {e}")

        # Update session usage tracking status
        if user_id and result_status in ('completed', 'failed'):
            try:
                session_usage_manager.mark_session_completed(session_id, result_status)
            except Exception as e:
                print(f"Warning: Failed to update session usage tracking: {e}")

    return jsonify(result_data)


@app.route('/heartbeat/<session_id>', methods=['POST'])
def heartbeat(session_id):
    touch_task(session_id)
    return jsonify({'ok': True, 'ts': now_utc().isoformat()})


@app.route('/cancel/<session_id>', methods=['POST'])
def cancel_session(session_id):
    # 1. Try to find the task in legacy registry
    with task_lock:
        info = task_registry.get(session_id)
    
    cancelled_something = False

    # 2. Legacy Cancellation
    if info:
        # Set the cancel event to stop the processing thread
        cancel_event = info['cancel']
        cancel_event.set()

        # Update progress to show cancelling status
        update_progress(session_id, -2, "Cancelling, please wait...", -2, 8, status_override='cancelling')

        # Wait for thread to finish with timeout
        thread = info['thread']
        thread.join(timeout=5)

        # Clean up task registry
        cleanup_task(session_id)
        cancelled_something = True

    # 3. CPU Client Cancellation (New Architecture)
    # This handles jobs submitted via cpu_client (process_data endpoint)
    if cpu_client.cancel_job(session_id):
        cancelled_something = True

    if not cancelled_something:
        return jsonify({'ok': True, 'message': 'No active task for this session'}), 200

    # 4. Post-Cancellation Cleanup & Logging (Common)
    
    # Set final cancelled status in both stores for consistency
    result_store[session_id] = {'status': 'cancelled', 'message': 'Processing cancelled by user'}
    update_progress(session_id, -2, "Processing cancelled by user", -2, 8, status_override='cancelled')

    # Record cancelled processing in history for all authenticated users
    user_id = session.get('account_user_id') or session.get('user_id')
    if user_id:
        try:
            with SessionLocal() as db:
                user = db.query(User).filter_by(id=user_id).first()
                if user:
                    # Check if we've already logged this processing
                    existing_history = db.query(UserProcessingHistory).filter_by(
                        user_id=user_id,
                        session_id=session_id
                    ).first()

                    if not existing_history:
                        # Record cancelled processing history
                        history_entry = UserProcessingHistory(
                            user_id=user_id,
                            session_id=session_id,
                            file_size_bytes=0,  # We don't have file size info here
                            status='cancelled'
                        )
                        db.add(history_entry)
                        db.commit()
                        print(f"Recorded cancelled processing history for user {user.name} (ID: {user_id})")

                    # Update session usage tracking
                    try:
                        session_usage_manager.mark_session_completed(session_id, 'cancelled')
                    except Exception as e:
                        print(f"Warning: Failed to update session usage tracking: {e}")
        except Exception as e:
            print(f"Failed to record cancelled processing history: {e}")

    return jsonify({'ok': True, 'status': 'cancelled'})


@app.route('/validate-csv', methods=['POST'])
@auth_manager.require_auth
def validate_csv():
    t0 = time.time()
    temp_path = None
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        file = request.files['file']
        if file.filename == '' or not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file'}), 400

        # Preserve original extension for universal_converter
        original_ext = os.path.splitext(file.filename)[1] if '.' in file.filename else '.csv'
        temp_path = os.path.join(tempfile.gettempdir(), f"validate_{uuid.uuid4().hex}{original_ext}")
        file.save(temp_path)

        # Get file size for smart validation strategy
        from size_constants import BYTES_PER_MB
        file_size = os.path.getsize(temp_path)
        file_size_mb = file_size / BYTES_PER_MB  # Decimal MB (base-1000)

        # Trial user file size check (1MB decimal limit = 1,000,000 bytes)
        user_id = session.get('account_user_id') or session.get('user_id')
        if user_id:
            try:
                with SessionLocal() as db:
                    user = db.query(User).filter_by(id=user_id).first()
                    if user and user.role_id == 1:  # Trial user (role_id = 1)
                        MAX_TRIAL_FILE_SIZE_MB = 1  # 1.00 MB decimal (1,000,000 bytes)
                        if file_size_mb > MAX_TRIAL_FILE_SIZE_MB:
                            if temp_path and os.path.exists(temp_path):
                                os.unlink(temp_path)
                            return jsonify({
                                'error': f'Trial users can only upload files up to {MAX_TRIAL_FILE_SIZE_MB}MB. Your file is {round(file_size_mb, 2)}MB. Please upgrade to process larger files.'
                            }), 403
            except Exception as e:
                print(f"Trial user check failed: {e}")

        if file_size_mb < 50:
            tx0 = time.time()
            df = read_file_with_sampling(temp_path)

            # Check for media columns
            has_audio_column = 'audio_file_name' in df.columns
            has_image_column = 'image_file_name' in df.columns
            audio_file_count = 0
            image_file_count = 0

            if has_audio_column:
                audio_file_count = df['audio_file_name'].dropna().nunique()
            if has_image_column:
                image_file_count = df['image_file_name'].dropna().nunique()

            # Calculate total null ratio for Dataset Completion pricing
            total_cells = df.size
            total_nulls = df.isnull().sum().sum()
            null_ratio = float(total_nulls / total_cells) if total_cells > 0 else 0.0

            result = {
                'columns': list(df.columns),
                'shape': df.shape,
                'missing_values': df.isnull().sum().to_dict(),
                'file_size_mb': round(file_size_mb, 2),
                'validation_level': 'full',
                'dataset_info': {
                    'rows': len(df),
                    'columns': len(df.columns),
                    'null_ratio': null_ratio
                },
                'has_audio_column': has_audio_column,
                'has_image_column': has_image_column,
                'audio_file_count': audio_file_count,
                'image_file_count': image_file_count
            }
            if len(df) < 100:
                result['warning'] = "Low sample size, please collect new samples for better performance."
            tx1 = time.time()
            print("small file size, csv reading", tx1 - tx0)
        elif file_size_mb < 200:
            tx0 = time.time()
            df_header = read_file_with_sampling(temp_path, nrows=0)
            df_sample = read_file_with_sampling(temp_path, nrows=1000)
            # Estimate total rows for large files
            estimated_rows = int((file_size * len(df_sample)) / os.path.getsize(temp_path)) if len(
                df_sample) > 0 else None

            # Check for media columns (header only for performance)
            has_audio_column = 'audio_file_name' in df_header.columns
            has_image_column = 'image_file_name' in df_header.columns

            result = {
                'columns': list(df_header.columns),
                'shape': [estimated_rows, len(df_header.columns)],
                'missing_values': df_sample.isnull().sum().to_dict(),
                'file_size_mb': round(file_size_mb, 2),
                'validation_level': 'sampled',
                'note': f'Large file ({round(file_size_mb, 1)}MB) - validation based on first 1000 rows',
                'dataset_info': {
                    'rows': estimated_rows or 'Unknown',
                    'columns': len(df_header.columns),
                    'null_ratio': 0.1  # Default fallback for large sampled files
                },
                'has_audio_column': has_audio_column,
                'has_image_column': has_image_column,
                'audio_file_count': None,  # Not counted for performance
                'image_file_count': None   # Not counted for performance
            }
            if estimated_rows and estimated_rows < 100:
                result['warning'] = "Low sample size, please collect new samples for better performance."
            tx1 = time.time()
            print("mid file size, csv reading", tx1 - tx0)
        else:
            tx0 = time.time()
            df_header = read_file_with_sampling(temp_path, nrows=0)

            # Check for media columns (header only for performance)
            has_audio_column = 'audio_file_name' in df_header.columns
            has_image_column = 'image_file_name' in df_header.columns

            result = {
                'columns': list(df_header.columns),
                'shape': [None, len(df_header.columns)],
                'missing_values': {},
                'file_size_mb': round(file_size_mb, 2),
                'validation_level': 'header_only',
                'note': f'Very large file ({round(file_size_mb / 1024, 1)}GB) - header-only validation',
                'dataset_info': {
                    'rows': 'Unknown (Very large file)',
                    'columns': len(df_header.columns),
                    'null_ratio': 0.1  # Default fallback
                },
                'has_audio_column': has_audio_column,
                'has_image_column': has_image_column,
                'audio_file_count': None,  # Not counted for performance
                'image_file_count': None   # Not counted for performance
            }
            tx1 = time.time()
            print("large file size, csv reading", tx1 - tx0)

        print("mb_file_size", file_size_mb)
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)
        t1 = time.time()
        t_elapsed = t1 - t0
        for i in range(5):
            print(t_elapsed)

        return jsonify(result)

    except Exception as e:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except:
                pass

        try:
            if temp_path and file:
                file.save(temp_path)
                df_header = read_file_with_sampling(temp_path, nrows=0)
                if os.path.exists(temp_path):
                    os.unlink(temp_path)

                return jsonify({
                    'columns': list(df_header.columns),
                    'shape': [None, len(df_header.columns)],
                    'missing_values': {},
                    'validation_level': 'emergency_header_only',
                    'note': 'Full validation failed, showing columns only',
                    'warning': 'Column detection succeeded but full validation failed'
                })
        except:
            pass

        return jsonify({'error': f'Error validating file: {str(e)[:200]}'}), 400


@app.route('/upload-images', methods=['POST'])
@auth_manager.require_auth
def upload_images():
    """Handle multiple image file uploads"""
    try:
        if 'files' not in request.files:
            return jsonify({'error': 'No files provided'}), 400

        files = request.files.getlist('files')
        if not files or all(f.filename == '' for f in files):
            return jsonify({'error': 'No files selected'}), 400

        # Create session-specific directory
        session_id = str(uuid.uuid4())
        session_upload_dir = os.path.join(UPLOAD_FOLDER, session_id, 'images')
        os.makedirs(session_upload_dir, exist_ok=True)

        uploaded_files = []
        for file in files:
            if file and file.filename and allowed_image_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(session_upload_dir, filename)
                file.save(filepath)

                file_size = os.path.getsize(filepath)
                uploaded_files.append({
                    'filename': filename,
                    'size': file_size,
                    'size_mb': round(file_size / BYTES_PER_MB, 2),  # Decimal MB
                    'path': filepath
                })
            elif file and file.filename:
                return jsonify({'error': f'Invalid image file: {file.filename}. Allowed formats: {", ".join(ALLOWED_IMAGE_EXTENSIONS)}'}), 400

        if not uploaded_files:
            return jsonify({'error': 'No valid image files uploaded'}), 400

        return jsonify({
            'success': True,
            'session_id': session_id,
            'files': uploaded_files,
            'count': len(uploaded_files)
        })

    except Exception as e:
        return jsonify({'error': f'Error uploading images: {str(e)}'}), 400


@app.route('/upload-sounds', methods=['POST'])
@auth_manager.require_auth
def upload_sounds():
    """Handle multiple sound file uploads"""
    try:
        if 'files' not in request.files:
            return jsonify({'error': 'No files provided'}), 400

        files = request.files.getlist('files')
        if not files or all(f.filename == '' for f in files):
            return jsonify({'error': 'No files selected'}), 400

        # Create session-specific directory
        session_id = str(uuid.uuid4())
        session_upload_dir = os.path.join(UPLOAD_FOLDER, session_id, 'sounds')
        os.makedirs(session_upload_dir, exist_ok=True)

        uploaded_files = []
        for file in files:
            if file and file.filename and allowed_sound_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(session_upload_dir, filename)
                file.save(filepath)

                file_size = os.path.getsize(filepath)
                uploaded_files.append({
                    'filename': filename,
                    'size': file_size,
                    'size_mb': round(file_size / BYTES_PER_MB, 2),  # Decimal MB
                    'path': filepath
                })
            elif file and file.filename:
                return jsonify({'error': f'Invalid sound file: {file.filename}. Allowed formats: {", ".join(ALLOWED_SOUND_EXTENSIONS)}'}), 400

        if not uploaded_files:
            return jsonify({'error': 'No valid sound files uploaded'}), 400

        return jsonify({
            'success': True,
            'session_id': session_id,
            'files': uploaded_files,
            'count': len(uploaded_files)
        })

    except Exception as e:
        return jsonify({'error': f'Error uploading sounds: {str(e)}'}), 400


@app.route('/validate-media-files', methods=['POST'])
@auth_manager.require_auth
def validate_media_files():
    """
    Validate that uploaded media files have corresponding entries in CSV columns.
    Checks audio/image files against selected columns (or default 'audio_file_name'/'image_file_name').
    """
    temp_path = None
    try:
        # Get CSV file from upload
        if 'csv' not in request.files:
            return jsonify({'error': 'No CSV file provided'}), 400

        csv_file = request.files['csv']
        media_type = request.form.get('mediaType')  # 'audio' or 'image'
        uploaded_filenames = request.form.getlist('uploadedFilenames')
        
        # Get selected columns (optional, sent as JSON string arrays)
        audio_columns_json = request.form.get('audioColumns', '[]')
        image_columns_json = request.form.get('imageColumns', '[]')
        
        try:
            audio_columns = json.loads(audio_columns_json)
        except:
            audio_columns = []
            
        try:
            image_columns = json.loads(image_columns_json)
        except:
            image_columns = []

        if not csv_file or not media_type or not uploaded_filenames:
            return jsonify({'error': 'Missing required parameters'}), 400

        if media_type not in ['audio', 'image']:
            return jsonify({'error': 'Invalid media type. Must be "audio" or "image"'}), 400

        # Save file to temporary file (preserve extension)
        original_ext = os.path.splitext(csv_file.filename)[1] if '.' in csv_file.filename else '.csv'
        temp_path = os.path.join(tempfile.gettempdir(), f"validate_media_{uuid.uuid4().hex}{original_ext}")
        csv_file.save(temp_path)

        # Determine target columns based on media type
        target_columns = []
        default_col = 'audio_file_name' if media_type == 'audio' else 'image_file_name'
        
        if media_type == 'audio':
            target_columns = audio_columns if audio_columns else [default_col]
        else:
            target_columns = image_columns if image_columns else [default_col]

        # Read file and check for columns
        try:
            df = universal_converterD(temp_path)
        except Exception as e:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)
            return jsonify({'error': f'Error reading file: {str(e)}'}), 400

        # Check if all target columns exist
        missing_cols = [col for col in target_columns if col not in df.columns]
        if missing_cols:
            # If user selected columns and they are missing, that's an error
            # If we are using defaults and they are missing, that's also an error (but maybe user didn't select any)
            return jsonify({
                'valid': False,
                'column_found': False,
                'uploaded_files_without_match': uploaded_filenames,
                'total_uploaded': len(uploaded_filenames),
                'total_matched': 0,
                'message': f'Columns {missing_cols} not found in CSV. Please ensure your CSV has the selected media columns.'
            }), 200

        # Get all filenames from ALL selected columns
        csv_filenames_set = set()
        for col in target_columns:
            # Add all non-null values from this column
            col_files = df[col].dropna().astype(str).tolist()
            
            # Extract filenames from potential paths (handling / and \)
            cleaned_files = []
            for f in col_files:
                if not f: continue
                # Replace backslash with forward slash, then split by forward slash and take last part
                f_name = f.replace('\\', '/').split('/')[-1]
                cleaned_files.append(f_name)
                
            csv_filenames_set.update(cleaned_files)

        # Check each uploaded file against aggregated CSV filenames
        uploaded_files_without_match = []
        for uploaded_file in uploaded_filenames:
            if uploaded_file not in csv_filenames_set:
                uploaded_files_without_match.append(uploaded_file)

        # Build response
        total_uploaded = len(uploaded_filenames)
        total_matched = total_uploaded - len(uploaded_files_without_match)
        valid = len(uploaded_files_without_match) == 0

        columns_str = ", ".join(target_columns)
        if valid:
            message = f'All {total_uploaded} uploaded {media_type} file(s) have corresponding entries in columns: {columns_str}.'
        else:
            message = f'{len(uploaded_files_without_match)} uploaded {media_type} file(s) have no corresponding entry in columns: {columns_str}.'

        # Cleanup temp file
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)

        return jsonify({
            'valid': valid,
            'column_found': True,
            'uploaded_files_without_match': uploaded_files_without_match,
            'total_uploaded': total_uploaded,
            'total_matched': total_matched,
            'message': message
        }), 200

    except Exception as e:
        # Cleanup temp file on error
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except:
                pass
        return jsonify({'error': f'Error validating media files: {str(e)}'}), 400


@app.route('/process-data', methods=['POST'])
def process_data():
    print("overall started")
    try:
        # Check for authentication - Prioritize Account Login (Email/Password) over Dashboard (Passcode)
        user_id = session.get('account_user_id') or (session.get('account_user_id') or session.get('user_id'))
        
        if not user_id:
            return jsonify({'error': 'Authentication required'}), 401
            
        idem_key = request.headers.get('Idempotency-Key') or request.form.get('idempotencyKey')
        if idem_key:
            with idempotency_lock:
                rec = idempotency_store.get(idem_key)
                if rec and rec.get('status') in ('processing', 'completed'):
                    existing_sid = rec['session_id']
                    progress = progress_store.get(existing_sid, {})
                    result = result_store.get(existing_sid, {})
                    return jsonify({
                        'success': True,
                        'session_id': existing_sid,
                        'message': 'Reused previous request due to idempotency key',
                        'status': progress.get('status') or result.get('status') or 'processing',
                        'heartbeat_interval_seconds': 20,
                        'idle_timeout_seconds': IDLE_TIMEOUT_SECONDS
                    }), 200

        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400

        print("the form")
        print(request.form.to_dict())

        file = request.files['file']
        y_column = request.form.get('yColumns')
        import ast
        y_column = ast.literal_eval(y_column)
        output_number = request.form.get('outputNumber', '10000')
        # Handle empty output_number (allow users to skip DSG)
        if output_number and output_number.strip() == '':
            output_number = None

        # Extract additional parameters from frontend
        excluded_columns_json = request.form.get('excludedColumns', '[]')
        text_mode = request.form.get('textMode', '0')
        text_cleaning = request.form.get('textCleaning', 'true')
        task_types_json = request.form.get('taskTypes', '[]')  # Changed from taskType to taskTypes (JSON array)
        shared = request.form.get('shared', 'false').lower() == 'true'
        output_preferences_json = request.form.get('outputPreferences', None)

        # NEW: Extract anomaly detection parameters from frontend
        anomaly_currency_conversion = request.form.get('currencyConversion', 'true').lower() == 'true'
        anomaly_numeric_range_conversion = request.form.get('numericRangeConversion', 'true').lower() == 'true'
        anomaly_date_time_conversion = request.form.get('dateTimeConversion', 'true').lower() == 'true'
        anomaly_whitespace_cleaning = request.form.get('whitespaceCleaningAnomaly', 'true').lower() == 'true'
        anomaly_boolean_normalization = request.form.get('booleanNormalization', 'true').lower() == 'true'
        anomaly_textual_numeric_conversion = request.form.get('textualNumericConversion', 'true').lower() == 'true'
        anomaly_ordinal_detection = request.form.get('ordinalDetection', 'true').lower() == 'true'
        anomaly_spelling_error_detection = request.form.get('spellingErrorDetection', 'true').lower() == 'true'
        anomaly_unit_standardization = request.form.get('unitStandardization', 'false').lower() == 'true'
        anomaly_data_type_consistency = request.form.get('dataTypeConsistency', 'false').lower() == 'true'
        anomaly_phone_area_code_extraction = request.form.get('phoneAreaCodeExtraction', 'false').lower() == 'true'
        anomaly_email_domain_extraction = request.form.get('emailDomainExtraction', 'false').lower() == 'true'
        anomaly_special_character_analysis = request.form.get('specialCharacterAnalysis', 'false').lower() == 'true'
        anomaly_temporal_feature_extraction = request.form.get('temporalFeatureExtraction', 'false').lower() == 'true'

        # NEW: Extract DTC parameters
        # Check both keys: frontend uses 'audioMode', backend historically used 'audioProcessingMode'
        audio_processing_mode = request.form.get('audioMode') or request.form.get('audioProcessingMode', '3')
        try:
            audio_processing_mode = int(audio_processing_mode)
        except:
            audio_processing_mode = 3

        # Check both keys: frontend uses 'imageMode', backend historically used 'imageProcessingMode'
        image_processing_mode = request.form.get('imageMode') or request.form.get('imageProcessingMode', '2')
        try:
            image_processing_mode = int(image_processing_mode)
        except:
            image_processing_mode = 2
        
        # NEW: Extract Audio/Image Columns (JSON arrays)
        audio_columns_json = request.form.get('audioColumns', '[]')
        image_columns_json = request.form.get('imageColumns', '[]')
        try:
            audio_columns = json.loads(audio_columns_json)
        except:
            audio_columns = []
        try:
            image_columns = json.loads(image_columns_json)
        except:
            image_columns = []

        # NEW: Extract MDH parameters
        mdh_mode = request.form.get('mdhMode', '1')  # Default to 2D-Removal

        # NEW: Extract DSM parameters
        data_similarity_threshold = request.form.get('dataSimilarityThreshold', '0')

        # NEW: Extract DSG parameters
        zscore_limit = request.form.get('zscoreLimit', '3')
        dsg_mode = request.form.get('dsgMode', 'copula')

        # NEW: Project description/prompt
        project_description = request.form.get('projectDescription', '')

        # NEW: Retraining parameter
        retraining = request.form.get('retraining', 'false').lower() == 'true'

        # NEW: Extract Dataset Completion parameters
        completion_params_json = request.form.get('completionParams', '{}')
        try:
            completion_params = json.loads(completion_params_json)
        except:
            completion_params = {}

        # Extract session_name from request if provided
        session_name = request.form.get('sessionName', '').strip() or None

        # NEW: Tool enabling/disabling parameters (checkboxes in Tool Selector)
        enable_anomaly_detection = request.form.get('enableAnomalyDetection', 'false').lower() == 'true'
        enable_dtc = request.form.get('enableDTC', 'true').lower() == 'true'  # Default enabled
        enable_mdh = request.form.get('enableMDH', 'true').lower() == 'true'  # Default enabled
        enable_dor = request.form.get('enableDOR', 'false').lower() == 'true'  # NEW: Data Outlier Removal
        enable_cds = request.form.get('enableCDS', 'true').lower() == 'true'  # Default enabled
        enable_dsm = request.form.get('enableDSM', 'true').lower() == 'true'  # Default enabled
        enable_dsg = request.form.get('enableDSG', 'true').lower() == 'true'  # Default enabled

        # Parse excluded columns from JSON
        try:
            excluded_columns = json.loads(excluded_columns_json)
        except:
            excluded_columns = []

        # Parse task_types from JSON array
        try:
            task_types = json.loads(task_types_json)
            if not isinstance(task_types, list):
                task_types = ['c'] * len(y_column) if isinstance(y_column, list) else ['c']
        except:
            # Default to classification if parsing fails
            task_types = ['c'] * len(y_column) if isinstance(y_column, list) else ['c']

        # Convert text_mode to integer
        try:
            text_mode = int(text_mode)
        except:
            text_mode = 0

        # Convert text_cleaning to boolean
        try:
            text_cleaning = text_cleaning.lower() == 'true'
        except:
            text_cleaning = True

        # Convert audio/image processing modes to integers
        try:
            audio_processing_mode = int(audio_processing_mode)
        except:
            audio_processing_mode = 3

        try:
            image_processing_mode = int(image_processing_mode)
        except:
            image_processing_mode = 2

        # Convert MDH mode to integer
        try:
            mdh_mode = int(mdh_mode)
        except:
            mdh_mode = 1  # Default to 2D-Removal

        # Convert DSM similarity threshold to float
        try:
            data_similarity_threshold = float(data_similarity_threshold)
        except:
            data_similarity_threshold = 0.0

        # Convert DSG z-score limit to string (it can be "3" or other values)
        zscore_limit = str(zscore_limit)

        # Parse output preferences
        user_id = get_user_id_from_session()
        if output_preferences_json:
            try:
                user_output_preferences = json.loads(output_preferences_json)
                # Convert boolean preferences to old config format for backward compatibility
                user_output_config = {
                    output_type: {"disk": selected, "memory": False}
                    for output_type, selected in user_output_preferences.items()
                    if output_type.endswith('_output')  # Only convert output preferences
                }

                # Ensure pipeline_report_output exists in config
                if 'pipeline_report_output' not in user_output_config:
                    user_output_config['pipeline_report_output'] = {"disk": True, "memory": False}

                # Override enable flags from outputPreferences if provided
                # This ensures the tool enable/disable settings from the frontend are respected
                if 'anormaly_detection_use_tool' in user_output_preferences:
                    enable_anomaly_detection = user_output_preferences.get('anormaly_detection_use_tool', False)
                if 'dtc_use_tool' in user_output_preferences:
                    enable_dtc = user_output_preferences.get('dtc_use_tool', True)
                if 'mdh_use_tool' in user_output_preferences:
                    enable_mdh = user_output_preferences.get('mdh_use_tool', True)
                if 'dor_use_tool' in user_output_preferences:
                    enable_dor = user_output_preferences.get('dor_use_tool', True)
                if 'cds_use_tool' in user_output_preferences:
                    enable_cds = user_output_preferences.get('cds_use_tool', True)
                if 'dsm_use_tool' in user_output_preferences:
                    enable_dsm = user_output_preferences.get('dsm_use_tool', True)
                if 'dsg_use_tool' in user_output_preferences:
                    enable_dsg = user_output_preferences.get('dsg_use_tool', True)
            except:
                user_output_config = output_config_manager.get_user_config(user_id)
        else:
            user_output_config = output_config_manager.get_user_config(user_id)

        schema_json = request.form.get('schema')
        ranges_json = request.form.get('ranges')
        schema_obj = json.loads(schema_json) if schema_json else None
        ranges_obj = json.loads(ranges_json) if ranges_json else None

        if not file or file.filename == '' or not y_column:
            return jsonify({'error': 'Missing file or y column' + str(request.form.to_dict())}), 400
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type'}), 400

        session_id = str(uuid.uuid4())
        session_dir = os.path.join(app.config['RESULTS_FOLDER'], session_id)
        os.makedirs(session_dir, exist_ok=True)

        filename = secure_filename(file.filename)
        input_path = os.path.join(session_dir, f"input_{filename}")
        sane_datapath_check(os.path.join(session_dir, "dummy.txt"), session_dir)
        file.save(input_path)

        # Handle image files if provided
        image_files = request.files.getlist('imageFiles')
        image_paths = []
        if image_files:
            images_dir = os.path.join(session_dir, 'images')
            os.makedirs(images_dir, exist_ok=True)

            # Check trial user image size limits
            user_id_check = (session.get('account_user_id') or session.get('user_id'))
            if user_id_check:
                try:
                    with SessionLocal() as db:
                        user = db.query(User).filter_by(id=user_id_check).first()
                        if user and user.role_id == 1:  # Trial user
                            MAX_TRIAL_IMAGE_SIZE_MB = 1  # 1.00 MB decimal (1,000,000 bytes)
                            total_image_size = 0
                            for img_file in image_files:
                                if img_file and img_file.filename:
                                    # Get file size by seeking to end
                                    img_file.seek(0, 2)  # Seek to end
                                    size = img_file.tell()
                                    img_file.seek(0)  # Reset to beginning
                                    total_image_size += size

                            total_image_size_mb = total_image_size / BYTES_PER_MB  # Decimal MB
                            if total_image_size_mb > MAX_TRIAL_IMAGE_SIZE_MB:
                                # Clean up session dir
                                if os.path.exists(session_dir):
                                    import shutil
                                    shutil.rmtree(session_dir)
                                return jsonify({
                                    'error': f'Trial users can upload up to {MAX_TRIAL_IMAGE_SIZE_MB}MB of images. Your images total {total_image_size_mb:.2f}MB. Please upgrade to upload more.'
                                }), 403
                except Exception as e:
                    print(f"Trial user image check failed: {e}")

            for img_file in image_files:
                if img_file and img_file.filename and allowed_image_file(img_file.filename):
                    img_filename = secure_filename(img_file.filename)
                    img_path = os.path.join(images_dir, img_filename)
                    img_file.save(img_path)
                    image_paths.append(img_path)
                    print(f"Saved image file: {img_filename}")

        # Handle sound files if provided
        sound_files = request.files.getlist('soundFiles')
        sound_paths = []
        if sound_files:
            sounds_dir = os.path.join(session_dir, 'sounds')
            os.makedirs(sounds_dir, exist_ok=True)

            # Check trial user sound size limits
            user_id_check = (session.get('account_user_id') or session.get('user_id'))
            if user_id_check:
                try:
                    with SessionLocal() as db:
                        user = db.query(User).filter_by(id=user_id_check).first()
                        if user and user.role_id == 1:  # Trial user
                            MAX_TRIAL_SOUND_SIZE_MB = 1  # 1.00 MB decimal (1,000,000 bytes)
                            total_sound_size = 0
                            for sound_file in sound_files:
                                if sound_file and sound_file.filename:
                                    # Get file size by seeking to end
                                    sound_file.seek(0, 2)  # Seek to end
                                    size = sound_file.tell()
                                    sound_file.seek(0)  # Reset to beginning
                                    total_sound_size += size

                            total_sound_size_mb = total_sound_size / BYTES_PER_MB  # Decimal MB
                            if total_sound_size_mb > MAX_TRIAL_SOUND_SIZE_MB:
                                # Clean up session dir
                                if os.path.exists(session_dir):
                                    import shutil
                                    shutil.rmtree(session_dir)
                                return jsonify({
                                    'error': f'Trial users can upload up to {MAX_TRIAL_SOUND_SIZE_MB}MB of sounds. Your sounds total {total_sound_size_mb:.2f}MB. Please upgrade to upload more.'
                                }), 403
                except Exception as e:
                    print(f"Trial user sound check failed: {e}")

            for sound_file in sound_files:
                if sound_file and sound_file.filename and allowed_sound_file(sound_file.filename):
                    sound_filename = secure_filename(sound_file.filename)
                    sound_path = os.path.join(sounds_dir, sound_filename)
                    sound_file.save(sound_path)
                    sound_paths.append(sound_path)
                    print(f"Saved sound file: {sound_filename}")

        file_hash = sha256_file(input_path)
        params_hash = sha256_jsonable({'y_column': y_column, 'output_number': output_number,
                                       'excluded_columns': excluded_columns, 'text_mode': text_mode,
                                       'text_cleaning': text_cleaning, 'task_types': task_types,
                                       'schema': schema_obj, 'ranges': ranges_obj})

        df = universal_converterD(input_path)

        # Calculate null ratio for billing
        try:
            total_cells = df.size
            total_nulls = df.isnull().sum().sum()
            dataset_null_ratio = float(total_nulls / total_cells) if total_cells > 0 else 0.0
        except Exception as e:
            print(f"Warning: Failed to calculate null ratio: {e}")
            dataset_null_ratio = 0.0

        # Trial user processing check
        user_id = (session.get('account_user_id') or session.get('user_id'))
        if user_id:
            try:
                with SessionLocal() as db:
                    user = db.query(User).filter_by(id=user_id).first()
                    if user and user.role_id == 1:  # Trial user (role_id = 1)
                        if user.trial_uploads_remaining <= 0:
                            # Clean up uploaded file
                            if os.path.exists(input_path):
                                os.unlink(input_path)
                            if os.path.exists(session_dir):
                                import shutil
                                shutil.rmtree(session_dir)
                            return jsonify({
                                'error': 'Trial upload limit reached. You have used all 3 free processing attempts. Please upgrade to continue.'
                            }), 403
                        print(f"Trial user {user.name} has {user.trial_uploads_remaining} uploads remaining")
            except Exception as e:
                print(f"Trial user processing check failed: {e}")

        # Prepare warning message for low sample size
        warning_message = None
        if len(df) < 100:
            warning_message = "Low sample size, please collect new samples for better performance."

        request_data = {
            'session_id': session_id,
            'parameters': {
                'target_column': y_column,
                'output_number': output_number,
                'excluded_columns': excluded_columns,
                'text_mode': text_mode,
                'text_cleaning': text_cleaning,
                'task_types': task_types,
                'shared': shared,
                'session_name': session_name,
                'retraining': retraining,
                'audio_processing_mode': audio_processing_mode,
                'image_processing_mode': image_processing_mode,
                'audio_columns': audio_columns,
                'image_columns': image_columns,
                'data_similarity_threshold': data_similarity_threshold,
                'zscore_limit': zscore_limit,
                'project_description': project_description,
                'enable_anomaly_detection': enable_anomaly_detection,
                'enable_dtc': enable_dtc,
                'enable_mdh': enable_mdh,
                'enable_dor': enable_dor,
                'enable_cds': enable_cds,
                'enable_dsm': enable_dsm,
                'enable_dsg': enable_dsg
            },
            'file_info': {
                'original_filename': filename,
                'file_path': input_path,
                'file_size': os.path.getsize(input_path),
                'file_hash': file_hash,
                'timestamp': datetime.now().isoformat()
            },
            'csv_analysis': {
                'total_rows': len(df),
                'total_columns': len(df.columns),
                'columns': list(df.columns)
            },
            'status': 'saved',
            'created_at': datetime.now().isoformat()
        }
        with open(os.path.join(session_dir, "processing_request.json"), 'w') as f:
            json.dump(request_data, f, indent=2)

        if idem_key:
            with idempotency_lock:
                idempotency_store[idem_key] = {
                    'session_id': session_id,
                    'file_hash': file_hash,
                    'params_hash': params_hash,
                    'status': 'processing',
                    'created_at': datetime.now().isoformat()
                }

        # Submit job to CPU workers (100% CPU access, non-threaded)
        job_data = {
            # Core parameters
            'session_id': session_id,
            'file_path': input_path,
            'y_column': y_column,
            'output_number': output_number,
            'excluded_columns': excluded_columns,
            'text_mode': text_mode,
            'text_cleaning': text_cleaning,
            'task_types': task_types,
            'schema_obj': schema_obj,
            'ranges_obj': ranges_obj,
            'idem_key': idem_key,
            'user_output_config': user_output_config,
            'project_description': project_description,
            'retraining': retraining,  # NEW: retraining flag
            'completionParams': completion_params, # NEW: Dataset Completion params

            # NEW: Tool enabling/disabling flags
            'enable_anomaly_detection': enable_anomaly_detection,
            'enable_dtc': enable_dtc,
            'enable_mdh': enable_mdh,
            'enable_dor': enable_dor,  # NEW: Data Outlier Removal
            'enable_cds': enable_cds,
            'enable_dsm': enable_dsm,
            'enable_dsg': enable_dsg,
            'enable_pdf_report': user_output_config.get('pipeline_report_output', {}).get("disk", True),  # PDF report generation (respects user preference)

            # NEW: Anomaly Detection GROUP 0 parameters
            'anomaly_id_column_detection': True,  # Always enabled for now
            'anomaly_distribution_analysis': True,  # Always enabled for now

            # NEW: Anomaly Detection GROUP 1 parameters (Basic - from frontend)
            'anomaly_currency_conversion': anomaly_currency_conversion,
            'anomaly_percentage_cleaning': True,  # Always enabled for now
            'anomaly_date_standardization': anomaly_date_time_conversion,
            'anomaly_time_conversion': anomaly_date_time_conversion,
            'anomaly_numeric_range_conversion': anomaly_numeric_range_conversion,
            'anomaly_phone_area_code_extraction': anomaly_phone_area_code_extraction,
            'anomaly_email_domain_extraction': anomaly_email_domain_extraction,
            'anomaly_whitespace_cleaning': anomaly_whitespace_cleaning,
            'anomaly_boolean_normalization': anomaly_boolean_normalization,

            # NEW: Anomaly Detection GROUP 2 parameters (Advanced - from frontend)
            'anomaly_textual_numeric_conversion': anomaly_textual_numeric_conversion,
            'anomaly_ordinal_detection': anomaly_ordinal_detection,
            'anomaly_spelling_error_detection': anomaly_spelling_error_detection,
            'anomaly_unit_standardization': anomaly_unit_standardization,
            'anomaly_temporal_feature_extraction': anomaly_temporal_feature_extraction,
            'anomaly_special_character_analysis': anomaly_special_character_analysis,
            'anomaly_data_type_consistency': anomaly_data_type_consistency,
            'anomaly_text_length_analysis': False,  # Default to false for now

            # DTC parameters (with new audio/image modes)
            'dtc_OHElimit': None,  # Let cpu_worker use defaults
            'dtc_withdatetime': None,
            'dtc_seq_max_len': None,
            'dtc_seq_min_freq': None,
            'dtc_seq_max_features': None,
            'dtc_tfidf_max_features': None,
            'dtc_tfidf_ngram_range': None,
            'dtc_text_mode': text_mode,
            'dtc_audio_mode': audio_processing_mode,  # NEW: from frontend
            'dtc_image_mode': image_processing_mode,  # NEW: from frontend
            'dtc_audio_columns': audio_columns,
            'dtc_image_columns': image_columns,
            'dtc_audio_base_path': os.path.join(session_dir, 'sounds') if sound_paths else None,  # NEW: base path for audio files
            'dtc_image_base_path': os.path.join(session_dir, 'images') if image_paths else None,  # NEW: base path for image files

            # MDH parameters (let cpu_worker use defaults for now)
            'mdh_mode': mdh_mode,  # NEW: 0 = Imputation, 1 = 2D-Removal
            'mdh_testdata': None,
            'mdh_nooftrials': None,
            'mdh_noratios': None,
            'mdh_nrmaxi': None,
            'mdh_nrmaxc': None,
            'mdh_nrmini': None,
            'mdh_nrminc': None,
            'mdh_index_minM': None,
            'mdh_column_minM': None,
            'mdh_index_maxM': None,
            'mdh_column_maxM': None,

            # DSM parameters (with new similarity threshold)
            'dsm_no_target_columns': None,
            'dsm_similariyP': data_similarity_threshold,  # NEW: from frontend

            # DSG parameters (with new z-score limit)
            'dsg_zscore_limit': zscore_limit,  # NEW: from frontend
            'dsg_mode': dsg_mode,  # NEW: 'copula' or 'gan'

            # Audio processing mode for DSG stage
            'audio_dsg_mode': 'match',  # Default to match mode
        }

        # Create session usage tracking record for billing
        if user_id:
            try:
                input_file_size = os.path.getsize(input_path)
                input_rows = len(df)

                # Parse output_number for DSG multiplier calculation
                output_rows = None
                if output_number and output_number.strip() != '':
                    try:
                        output_rows = int(output_number)
                    except ValueError:
                        output_rows = None

                tools_config = {
                    'anomaly_used': enable_anomaly_detection,
                    'dtc_used': enable_dtc,
                    'mdh_used': enable_mdh,
                    'cds_used': enable_cds,
                    'dsm_used': enable_dsm,
                    'dsg_used': enable_dsg
                }
                # Calculate media sizes from saved paths
                audio_size_total = sum(os.path.getsize(p) for p in sound_paths) if sound_paths else 0
                image_size_total = sum(os.path.getsize(p) for p in image_paths) if image_paths else 0

                # Extract completion metrics for tracking
                comp_config = {
                    'completion_column_count': len(completion_params.get('filling_columns', [])) if completion_params.get('completion_enabled') else 0,
                    'validation_column_count': len(completion_params.get('validation_columns', [])) if completion_params.get('validation_enabled') else 0,
                    'completion_mode': completion_params.get('completion_mode', 'fast'),
                    'validation_mode': completion_params.get('validation_mode', 'fast'),
                    'null_ratio': dataset_null_ratio  # We need to ensure this is available in scope
                }

                session_usage_manager.create_session_usage_record(
                    user_id=user_id,
                    session_id=session_id,
                    input_size_bytes=input_file_size,
                    tools_config=tools_config,
                    session_type='dashboard',
                    input_row_count=input_rows,
                    output_sample_size=output_rows,
                    audio_size_bytes=audio_size_total,
                    image_size_bytes=image_size_total,
                    completion_config=comp_config
                )
                
                # Deduct credits immediately for dashboard usage (Pre-charge)
                session_usage_manager.deduct_credits_for_session(
                    session_id=session_id
                )
                
            except Exception as e:
                print(f"Warning: Failed to create session usage tracking record or deduct credits: {e}")

        # Submit to CPU worker (non-threaded, 100% CPU)
        job_id = cpu_client.submit_job(job_data)
        if not job_id:
            return jsonify({'error': 'Failed to submit job to CPU workers'}), 500

        print(f"Job {session_id} submitted to CPU workers for 100% CPU processing")

        response_data = {
            'success': True,
            'session_id': session_id,
            'message': f'Processing started, CSV, {len(df)} rows, {len(df.columns)} columns',
            'status': 'processing',
            'heartbeat_interval_seconds': 20,
            'idle_timeout_seconds': IDLE_TIMEOUT_SECONDS,
            'dataset_info': {
                'rows': len(df),
                'columns': len(df.columns)
            }
        }

        if warning_message:
            response_data['warning'] = warning_message
        return jsonify(response_data)

    except Exception as e:
        return jsonify({'error': f'Error, {str(e)}'}), 500


@app.route('/inference', methods=['POST'])
def inference():
    """
    Lightweight inference endpoint for scoring new data.

    Pipeline: Anomaly Detection → DTC → MDH → CDS
    Outputs: features.csv + y_columns.csv (separate files)

    Expected form data:
        - file: CSV file to score
        - original_session_id: Session ID of the original training run
    """
    from inference_retraining.process_inference import execute_inference

    try:
        # Validate request
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400

        file = request.files['file']
        original_session_id = request.form.get('original_session_id')

        # Extract enable_anomaly_detection parameter
        # Note: This will be validated against the original session config in execute_inference
        enable_anomaly_detection_override = request.form.get('enableAnomalyDetection', None)
        if enable_anomaly_detection_override is not None:
            enable_anomaly_detection = enable_anomaly_detection_override.lower() == 'true'
        else:
            enable_anomaly_detection = None  # Will use original session's setting

        if not original_session_id:
            return jsonify({'error': 'Missing original_session_id parameter'}), 400

        if file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400

        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Only CSV files are allowed.'}), 400

        # Verify original session exists and user has access to it
        user_id = (session.get('account_user_id') or session.get('user_id'))
        if user_id:
            try:
                with SessionLocal() as db:
                    # Check if the original session belongs to this user
                    existing_history = db.query(UserProcessingHistory).filter_by(
                        user_id=user_id,
                        session_id=original_session_id
                    ).first()

                    if not existing_history:
                        return jsonify({
                            'error': 'Original session not found or you do not have access to it',
                            'original_session_id': original_session_id
                        }), 404

                    if existing_history.status != 'completed':
                        return jsonify({
                            'error': f'Original session status is {existing_history.status}, not completed',
                            'original_session_id': original_session_id
                        }), 400

            except Exception as e:
                print(f"Database query failed: {e}")
                return jsonify({'error': 'Failed to verify original session'}), 500

        # Save uploaded file to temporary location
        import tempfile
        temp_dir = tempfile.mkdtemp()
        filename = secure_filename(file.filename)
        temp_file_path = os.path.join(temp_dir, filename)
        file.save(temp_file_path)

        # Execute inference pipeline
        result_data = execute_inference(
            new_data_path=temp_file_path,
            original_session_id=original_session_id,
            results_folder=app.config['RESULTS_FOLDER'],
            enable_anomaly_detection=enable_anomaly_detection
        )

        # Clean up temporary file
        try:
            import shutil
            shutil.rmtree(temp_dir)
        except Exception as e:
            print(f"Warning: Failed to clean up temp directory: {e}")

        # Log this inference in database if successful
        if result_data.get('status') == 'success' and user_id:
            try:
                with SessionLocal() as db:
                    # Log the inference
                    new_session_id = result_data.get('new_session_id')
                    history_entry = UserProcessingHistory(
                        user_id=user_id,
                        session_id=new_session_id,
                        file_size_bytes=os.path.getsize(temp_file_path) if os.path.exists(temp_file_path) else 0,
                        status='completed'
                    )
                    db.add(history_entry)
                    db.commit()
            except Exception as e:
                print(f"Warning: Failed to log inference: {e}")

        # Return result
        if result_data.get('status') == 'success':
            return jsonify(result_data), 200
        else:
            return jsonify(result_data), 400

    except Exception as e:
        import traceback
        return jsonify({
            'error': f'Inference failed: {str(e)}',
            'traceback': traceback.format_exc()
        }), 500


@app.route('/retraining', methods=['POST'])
def retraining():
    """
    Full retraining endpoint with DSM/DSG.

    Pipeline: Anomaly Detection → DTC → MDH → DOR → Split → CDS → DSM → DSG
    Output: retraining_output.csv (combined features + y-columns)

    Expected form data:
        - file: CSV file for retraining
        - original_session_id: Session ID of the original training run
        - run_dsm: Optional boolean (default True)
        - run_dsg: Optional boolean (default True)
    """
    from inference_retraining.process_retraining import execute_retraining
    print(request.form.keys())
    print("the keys")
    try:
        # Validate request
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400

        file = request.files['file']
        original_session_id = request.form.get('original_session_id')

        if not original_session_id:
            return jsonify({'error': 'Missing original_session_id parameter'}), 400

        if file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400

        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Only CSV files are allowed.'}), 400

        # Parse optional parameters
        run_dsm = request.form.get('run_dsm', 'true').lower() == 'true'
        run_dsg = request.form.get('run_dsg', 'true').lower() == 'true'

        # Extract DSG output_number if provided
        output_number = request.form.get('output_sample_size', None)
        print(output_number)
        if output_number:
            output_number = str(output_number)  # Ensure it's a string

        # Extract enable_anomaly_detection parameter
        # Note: This will be validated against the original session config in execute_retraining
        enable_anomaly_detection_override = request.form.get('enableAnomalyDetection', None)
        if enable_anomaly_detection_override is not None:
            enable_anomaly_detection = enable_anomaly_detection_override.lower() == 'true'
        else:
            enable_anomaly_detection = None  # Will use original session's setting

        # Verify original session exists and user has access to it
        user_id = (session.get('account_user_id') or session.get('user_id'))
        if user_id:
            try:
                with SessionLocal() as db:
                    # Check if the original session belongs to this user
                    existing_history = db.query(UserProcessingHistory).filter_by(
                        user_id=user_id,
                        session_id=original_session_id
                    ).first()

                    if not existing_history:
                        return jsonify({
                            'error': 'Original session not found or you do not have access to it',
                            'original_session_id': original_session_id
                        }), 404

                    if existing_history.status != 'completed':
                        return jsonify({
                            'error': f'Original session status is {existing_history.status}, not completed',
                            'original_session_id': original_session_id
                        }), 400

            except Exception as e:
                print(f"Database query failed: {e}")
                return jsonify({'error': 'Failed to verify original session'}), 500

        # Save uploaded file to temporary location
        import tempfile
        temp_dir = tempfile.mkdtemp()
        filename = secure_filename(file.filename)
        temp_file_path = os.path.join(temp_dir, filename)
        file.save(temp_file_path)

        # Execute retraining pipeline
        result_data = execute_retraining(
            new_data_path=temp_file_path,
            original_session_id=original_session_id,
            results_folder=app.config['RESULTS_FOLDER'],
            run_dsm=run_dsm,
            run_dsg=run_dsg,
            enable_anomaly_detection=enable_anomaly_detection,
            output_number=output_number  # FIX: Pass through DSG target count
        )

        # Clean up temporary file
        try:
            import shutil
            shutil.rmtree(temp_dir)
        except Exception as e:
            print(f"Warning: Failed to clean up temp directory: {e}")

        # Log this retraining in database if successful
        if result_data.get('status') == 'success' and user_id:
            try:
                with SessionLocal() as db:
                    # Log the retraining
                    new_session_id = result_data.get('new_session_id')
                    history_entry = UserProcessingHistory(
                        user_id=user_id,
                        session_id=new_session_id,
                        file_size_bytes=os.path.getsize(temp_file_path) if os.path.exists(temp_file_path) else 0,
                        status='completed'
                    )
                    db.add(history_entry)
                    db.commit()
            except Exception as e:
                print(f"Warning: Failed to log retraining: {e}")

        # Return result
        if result_data.get('status') == 'success':
            return jsonify(result_data), 200
        else:
            return jsonify(result_data), 400

    except Exception as e:
        import traceback
        return jsonify({
            'error': f'Retraining failed: {str(e)}',
            'traceback': traceback.format_exc()
        }), 500


@app.route('/inference-retraining', methods=['POST'])
def inference_retraining():
    """
    DEPRECATED: Use /inference or /retraining instead.

    This endpoint is maintained for backward compatibility and delegates to /inference.
    For lightweight scoring, use /inference.
    For full retraining with DSM/DSG, use /retraining.

    Expected form data:
        - file: New CSV file to transform
        - original_session_id: Session ID of the original processing run
    """
    import warnings
    from inference_retraining.process_inference import execute_inference

    # Log deprecation warning
    warnings.warn(
        "The /inference-retraining endpoint is deprecated. "
        "Use /inference for lightweight scoring or /retraining for full pipeline with DSM/DSG.",
        DeprecationWarning,
        stacklevel=2
    )
    print("⚠️  DEPRECATION WARNING: /inference-retraining is deprecated. Use /inference or /retraining instead.")

    try:
        # Validate request
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400

        file = request.files['file']
        original_session_id = request.form.get('original_session_id')

        if not original_session_id:
            return jsonify({'error': 'Missing original_session_id parameter'}), 400

        if file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400

        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Only CSV files are allowed.'}), 400

        # Verify original session exists and user has access to it
        user_id = (session.get('account_user_id') or session.get('user_id'))
        if user_id:
            try:
                with SessionLocal() as db:
                    # Check if the original session belongs to this user
                    existing_history = db.query(UserProcessingHistory).filter_by(
                        user_id=user_id,
                        session_id=original_session_id
                    ).first()

                    if not existing_history:
                        return jsonify({
                            'error': 'Original session not found or you do not have access to it',
                            'original_session_id': original_session_id
                        }), 404

                    if existing_history.status != 'completed':
                        return jsonify({
                            'error': f'Original session status is {existing_history.status}, not completed',
                            'original_session_id': original_session_id
                        }), 400

            except Exception as e:
                print(f"Database query failed: {e}")
                return jsonify({'error': 'Failed to verify original session'}), 500

        # Save uploaded file to temporary location
        import tempfile
        temp_dir = tempfile.mkdtemp()
        filename = secure_filename(file.filename)
        temp_file_path = os.path.join(temp_dir, filename)
        file.save(temp_file_path)

        # Execute inference pipeline (lightweight, for backward compatibility)
        result_data = execute_inference(
            new_data_path=temp_file_path,
            original_session_id=original_session_id,
            results_folder=app.config['RESULTS_FOLDER']
        )

        # Add deprecation notice to response
        if result_data.get('status') == 'success':
            result_data['deprecation_warning'] = (
                'This endpoint is deprecated. Use /inference or /retraining instead.'
            )

        # Clean up temporary file
        try:
            import shutil
            shutil.rmtree(temp_dir)
        except Exception as e:
            print(f"Warning: Failed to clean up temp directory: {e}")

        # Log this inference in database if successful
        if result_data.get('status') == 'success' and user_id:
            try:
                with SessionLocal() as db:
                    # Log the inference (legacy endpoint)
                    new_session_id = result_data.get('new_session_id')
                    history_entry = UserProcessingHistory(
                        user_id=user_id,
                        session_id=new_session_id,
                        file_size_bytes=os.path.getsize(temp_file_path) if os.path.exists(temp_file_path) else 0,
                        status='completed'
                    )
                    db.add(history_entry)
                    db.commit()
            except Exception as e:
                print(f"Warning: Failed to log inference: {e}")

        # Return result
        if result_data.get('status') == 'success':
            return jsonify(result_data), 200
        else:
            return jsonify(result_data), 400

    except Exception as e:
        import traceback
        return jsonify({
            'error': f'Inference failed (deprecated endpoint): {str(e)}',
            'deprecation_warning': 'This endpoint is deprecated. Use /inference or /retraining instead.',
            'traceback': traceback.format_exc()
        }), 500


@app.route('/download/<session_id>/<path:filename>')
def download_file(session_id, filename):
    try:
        file_path = os.path.join(app.config['RESULTS_FOLDER'], session_id, filename)
        if not os.path.exists(file_path):
            return jsonify({'error': f'File not found at {file_path}'}), 404
        return send_file(file_path, as_attachment=True, download_name=os.path.basename(filename))
    except Exception as e:
        return jsonify({'error': f'Download error, {str(e)}'}), 500


@app.route('/health')
def health_check():
    try:
        upload_exists = os.path.exists(UPLOAD_FOLDER)
        results_exists = os.path.exists(RESULTS_FOLDER)
        modules_importable = True
        try:
            from codes_logic import dtc, mdh, cds, dsm, dsg
        except ImportError:
            modules_importable = False
        status = {
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'checks': {
                'upload_folder': upload_exists,
                'results_folder': results_exists,
                'modules': modules_importable
            }
        }
        if all(status['checks'].values()):
            return jsonify(status), 200
        else:
            status['status'] = 'degraded'
            return jsonify(status), 503
    except Exception as e:
        return jsonify({
            'status': 'unhealthy',
            'error': f'{e}',
            'timestamp': datetime.now().isoformat()
        }), 503


@app.route('/')
def index():
    return app.send_static_file('index.html')


# ----------------------------
# Authentication Routes
# ----------------------------
@app.route('/auth/login', methods=['POST'])
def auth_login():
    return auth_manager.login_user()


@app.route('/auth/admin-login', methods=['POST'])
def auth_admin_login():
    print("admin login")
    return auth_manager.admin_login()


@app.route('/auth/logout', methods=['POST'])
def auth_logout():
    return auth_manager.logout_user()


@app.route('/auth/status', methods=['GET'])
def auth_status():
    return auth_manager.get_auth_status()


@app.route('/auth/debug', methods=['GET'])
def auth_debug():
    """Debug endpoint to check session and cookie status"""
    from flask import session, request
    debug_info = {
        'session_data': dict(session),
        'session_permanent': session.permanent,
        'cookies_received': dict(request.cookies),
        'origin': request.headers.get('Origin', 'No Origin'),
        'user_agent': request.headers.get('User-Agent', 'No User Agent'),
        'authenticated': session.get('authenticated', False),
        'user_id': session.get('user_id', None),
        'flask_env': os.getenv('FLASK_ENV', 'development')
    }
    return jsonify(debug_info)


@app.route('/auth/signup', methods=['POST'])
def auth_signup():
    """User self-registration endpoint"""
    return auth_manager.register_user()


@app.route('/auth/email-login', methods=['POST'])
def auth_email_login():
    """Email-based login endpoint"""
    return auth_manager.login_user_with_email()


@app.route('/auth/trial-status', methods=['GET'])
@auth_manager.require_auth
def auth_trial_status():
    """Get trial user status (uploads remaining)"""
    return auth_manager.get_trial_status()


@app.route('/auth/account-login', methods=['POST'])
def auth_account_login():
    """Account management login endpoint (separate from main login)"""
    return auth_manager.account_login()


@app.route('/auth/account-logout', methods=['POST'])
def auth_account_logout():
    """Account management logout endpoint"""
    return auth_manager.account_logout()


import phone_manager

@app.route('/auth/account-status', methods=['GET'])
def auth_account_status():
    """Check account authentication status"""
    return auth_manager.account_status()


@app.route('/api/account/phone/send-code', methods=['POST'])
@auth_manager.require_account_auth
def api_send_phone_code():
    """Send verification code to phone number"""
    try:
        data = request.get_json()
        phone_number = data.get('phone_number')
        
        if not phone_number:
            return jsonify({'error': 'Phone number is required'}), 400
            
        success, message, code = phone_manager.send_verification_code(phone_number)
        
        if success:
            response = {'success': True, 'message': message}
            if code: # Dev mode or testing
                response['code'] = code
            return jsonify(response)
        else:
            return jsonify({'error': message}), 400
            
    except Exception as e:
        print(f"Error sending phone code: {e}")
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/api/account/phone/verify', methods=['POST'])
@auth_manager.require_account_auth
def api_verify_phone_code():
    """Verify phone code and link to account"""
    try:
        data = request.get_json()
        phone_number = data.get('phone_number')
        code = data.get('code')
        
        if not phone_number or not code:
            return jsonify({'error': 'Phone number and code are required'}), 400
            
        # 1. Verify code
        success, message = phone_manager.verify_code_logic(phone_number, code)
        if not success:
            return jsonify({'error': message}), 400
            
        # 2. Link to user
        user_id = session.get('account_user_id')
        link_success, link_message = phone_manager.link_phone_to_user(user_id, phone_number)
        
        if link_success:
            return jsonify({'success': True, 'message': link_message})
        else:
            return jsonify({'error': link_message}), 400
            
    except Exception as e:
        print(f"Error verifying phone: {e}")
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/api/account/profile', methods=['GET'])
@auth_manager.require_account_auth
def api_account_profile():
    """Get account profile information"""
    return auth_manager.get_account_profile()


@app.route('/api/account/regenerate-passcode', methods=['POST'])
@auth_manager.require_account_auth
def api_regenerate_passcode():
    """Regenerate user passcode"""
    return auth_manager.regenerate_passcode()


@app.route('/api/account/deactivate', methods=['POST'])
@auth_manager.require_account_auth
def api_deactivate_account():
    """Deactivate user account"""
    return auth_manager.deactivate_account()


@app.route('/api/account/usage-stats', methods=['GET'])
@auth_manager.require_account_auth
def api_usage_stats():
    """Get user processing usage statistics"""
    return auth_manager.get_usage_statistics()


@app.route('/api/anomaly-parameters', methods=['GET'])
@auth_manager.require_auth
def get_anomaly_parameters():
    """Get user's anomaly detection parameters"""
    try:
        from anomaly_config_manager import anomaly_config_manager
        user_id = get_user_id_from_session()
        parameters = anomaly_config_manager.get_user_parameters(user_id)

        return jsonify({
            'success': True,
            'parameters': parameters,
            'user_id': user_id,
            'available_parameters': anomaly_config_manager.get_parameter_names()
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to get anomaly parameters: {str(e)}'
        }), 500


@app.route('/api/anomaly-parameters', methods=['POST'])
@auth_manager.require_auth
def set_anomaly_parameters():
    """Set user's anomaly detection parameters"""
    try:
        from anomaly_config_manager import anomaly_config_manager
        user_id = get_user_id_from_session()

        parameters_data = request.get_json()

        if not parameters_data:
            return jsonify({
                'success': False,
                'error': 'No parameters data provided'
            }), 400

        success = anomaly_config_manager.set_user_parameters(user_id, parameters_data)

        if success:
            result_params = anomaly_config_manager.get_user_parameters(user_id)
            return jsonify({
                'success': True,
                'message': 'Anomaly detection parameters saved successfully',
                'parameters': result_params
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to save anomaly detection parameters'
            }), 500

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to set anomaly parameters: {str(e)}'
        }), 500


@app.route('/api/anomaly-parameters/reset', methods=['POST'])
@auth_manager.require_auth
def reset_anomaly_parameters():
    """Reset user's anomaly detection parameters to defaults"""
    try:
        from anomaly_config_manager import anomaly_config_manager
        user_id = get_user_id_from_session()

        success = anomaly_config_manager.reset_user_parameters(user_id)

        if success:
            default_parameters = anomaly_config_manager.get_default_parameters()
            return jsonify({
                'success': True,
                'message': 'Anomaly detection parameters reset to defaults',
                'parameters': default_parameters
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to reset anomaly detection parameters'
            }), 500

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to reset anomaly parameters: {str(e)}'
        }), 500


@app.route('/api/completion-parameters', methods=['GET'])
@auth_manager.require_auth
def get_completion_parameters():
    """Get user's dataset completion parameters"""
    try:
        from completion_config_manager import completion_config_manager
        user_id = get_user_id_from_session()
        parameters = completion_config_manager.get_user_parameters(user_id)

        return jsonify({
            'success': True,
            'parameters': parameters,
            'user_id': user_id,
            'available_parameters': completion_config_manager.get_parameter_names()
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to get completion parameters: {str(e)}'
        }), 500


@app.route('/api/completion-parameters', methods=['POST'])
@auth_manager.require_auth
def set_completion_parameters():
    """Set user's dataset completion parameters"""
    try:
        from completion_config_manager import completion_config_manager
        user_id = get_user_id_from_session()

        parameters_data = request.get_json()

        if not parameters_data:
            return jsonify({
                'success': False,
                'error': 'No parameters data provided'
            }), 400

        success = completion_config_manager.set_user_parameters(user_id, parameters_data)

        if success:
            result_params = completion_config_manager.get_user_parameters(user_id)
            return jsonify({
                'success': True,
                'message': 'Dataset completion parameters saved successfully',
                'parameters': result_params
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to save dataset completion parameters'
            }), 500

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to set completion parameters: {str(e)}'
        }), 500


@app.route('/api/completion-parameters/reset', methods=['POST'])
@auth_manager.require_auth
def reset_completion_parameters():
    """Reset user's dataset completion parameters to defaults"""
    try:
        from completion_config_manager import completion_config_manager
        user_id = get_user_id_from_session()

        success = completion_config_manager.reset_user_parameters(user_id)

        if success:
            default_parameters = completion_config_manager.get_default_parameters()
            return jsonify({
                'success': True,
                'message': 'Dataset completion parameters reset to defaults',
                'parameters': default_parameters
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to reset dataset completion parameters'
            }), 500

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to reset completion parameters: {str(e)}'
        }), 500


@app.route('/api/advanced-parameters', methods=['GET'])
@auth_manager.require_auth
def get_advanced_parameters():
    """Get user's advanced parameters"""
    try:
        from advanced_config_manager import advanced_config_manager
        user_id = get_user_id_from_session()
        parameters = advanced_config_manager.get_user_parameters(user_id)

        return jsonify({
            'success': True,
            'parameters': parameters,
            'user_id': user_id,
            'available_parameters': advanced_config_manager.get_parameter_names()
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to get advanced parameters: {str(e)}'
        }), 500


@app.route('/api/advanced-parameters', methods=['POST'])
@auth_manager.require_auth
def set_advanced_parameters():
    """Set user's advanced parameters"""
    try:
        from advanced_config_manager import advanced_config_manager
        user_id = get_user_id_from_session()

        parameters_data = request.get_json()

        if not parameters_data:
            return jsonify({
                'success': False,
                'error': 'No parameters data provided'
            }), 400

        success = advanced_config_manager.set_user_parameters(user_id, parameters_data)

        if success:
            result_params = advanced_config_manager.get_user_parameters(user_id)
            return jsonify({
                'success': True,
                'message': 'Advanced parameters saved successfully',
                'parameters': result_params
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to save advanced parameters'
            }), 500

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to set advanced parameters: {str(e)}'
        }), 500


@app.route('/api/advanced-parameters/reset', methods=['POST'])
@auth_manager.require_auth
def reset_advanced_parameters():
    """Reset user's advanced parameters to defaults"""
    try:
        from advanced_config_manager import advanced_config_manager
        user_id = get_user_id_from_session()

        success = advanced_config_manager.reset_user_parameters(user_id)

        if success:
            default_parameters = advanced_config_manager.get_default_parameters()
            return jsonify({
                'success': True,
                'message': 'Advanced parameters reset to defaults',
                'parameters': default_parameters
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to reset advanced parameters'
            }), 500

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to reset advanced parameters: {str(e)}'
        }), 500



# ----------------------------
# Admin Routes
# ----------------------------
@app.route('/admin/users', methods=['GET'])
@auth_manager.require_admin_auth
def admin_get_users():
    return auth_manager.get_all_users()


@app.route('/admin/users', methods=['POST'])
@auth_manager.require_admin_auth
def admin_create_user():
    return auth_manager.create_user()


@app.route('/admin/users/<user_id>', methods=['PUT'])
@auth_manager.require_admin_auth
def admin_update_user(user_id):
    return auth_manager.update_user(user_id)


@app.route('/admin/users/<user_id>', methods=['DELETE'])
@auth_manager.require_admin_auth
def admin_delete_user(user_id):
    return auth_manager.delete_user(user_id)


@app.route('/admin/statistics', methods=['GET'])
@auth_manager.require_admin_auth
def admin_get_statistics():
    return auth_manager.get_user_statistics()


# Global error storage for webhook notifications
global_error_store = {'hasError': False, 'message': None, 'type': None, 'timestamp': None}

# Webhook storage and management
webhook_store = {}  # webhook_id -> {'url': str, 'events': list, 'secret': str, 'created_at': str, 'active': bool}

import requests
import hmac
import hashlib
import queue


def update_global_error(message, error_type=None):
    """Update the global error state for real-time error display"""
    global global_error_store
    error_data = {
        'hasError': True,
        'message': message,
        'type': error_type or 'system',
        'timestamp': datetime.now().isoformat()
    }
    global_error_store = error_data

    # Broadcast to SSE clients for real-time updates
    broadcast_to_sse_clients('error', error_data)

    # Trigger webhook notifications
    send_webhook_notification('error', {
        'message': message,
        'type': error_type or 'system',
        'timestamp': datetime.now().isoformat()
    })


def clear_global_error():
    """Clear the global error state"""
    global global_error_store
    global_error_store = {'hasError': False, 'message': None, 'type': None, 'timestamp': None}

    # Broadcast clear event to SSE clients
    broadcast_to_sse_clients('clear', {})


def send_webhook_notification(event_type, data):
    """Send webhook notifications to all registered webhooks for the given event type"""
    for webhook_id, webhook in webhook_store.items():
        if not webhook.get('active', True):
            continue
        if event_type not in webhook.get('events', []):
            continue

        try:
            payload = {
                'event': event_type,
                'data': data,
                'timestamp': datetime.now().isoformat(),
                'webhook_id': webhook_id
            }

            headers = {'Content-Type': 'application/json'}

            # Add signature if secret is provided
            if webhook.get('secret'):
                payload_str = json.dumps(payload, sort_keys=True)
                signature = hmac.new(
                    webhook['secret'].encode('utf-8'),
                    payload_str.encode('utf-8'),
                    hashlib.sha256
                ).hexdigest()
                headers['X-Webhook-Signature'] = f'sha256={signature}'

            # Send webhook with timeout and retry logic
            response = requests.post(
                webhook['url'],
                json=payload,
                headers=headers,
                timeout=10
            )
            response.raise_for_status()

        except Exception as e:
            print(f"Failed to send webhook {webhook_id} to {webhook['url']}: {e}")
            # Could implement retry logic or webhook failure tracking here


@app.route('/error-display', methods=['GET'])
def error_display():
    """Endpoint for ErrorPopup.tsx to check for system-wide errors"""
    return jsonify(global_error_store)


@app.route('/error-display', methods=['DELETE'])
def clear_error_display():
    """Endpoint to manually clear the error display"""
    clear_global_error()
    return jsonify({'message': 'Error display cleared successfully'})


@app.route('/test-error', methods=['POST'])
def test_error():
    """Test endpoint to trigger an error notification for testing"""
    data = request.get_json() or {}
    message = data.get('message', 'Test error notification')
    error_type = data.get('type', 'test')

    update_global_error(message, error_type)
    return jsonify({
        'message': 'Test error triggered successfully',
        'error_data': global_error_store
    })


# SSE clients storage
sse_clients = set()


@app.route('/error-stream')
def error_stream():
    """Server-Sent Events stream for real-time error notifications"""

    def event_stream():
        # Add this client to the set of connected clients
        import queue
        client_queue = queue.Queue()
        sse_clients.add(client_queue)

        try:
            # Send current error state immediately
            if global_error_store.get('hasError'):
                yield f"data: {json.dumps({'event': 'error', 'data': global_error_store})}\n\n"
            else:
                yield f"data: {json.dumps({'event': 'clear', 'data': {}})}\n\n"

            # Keep connection alive and send updates
            while True:
                try:
                    # Wait for new messages with timeout
                    message = client_queue.get(timeout=30)
                    yield f"data: {json.dumps(message)}\n\n"
                except queue.Empty:
                    # Send heartbeat to keep connection alive
                    yield f"data: {json.dumps({'event': 'heartbeat', 'timestamp': datetime.now().isoformat()})}\n\n"
                except GeneratorExit:
                    break
        finally:
            # Remove client when connection closes
            sse_clients.discard(client_queue)

    from flask import Response
    return Response(event_stream(), mimetype='text/plain', headers={
        'Cache-Control': 'no-cache',
        'Connection': 'keep-alive',
        'Access-Control-Allow-Origin': '*',
        'Access-Control-Allow-Headers': 'Cache-Control'
    })


def broadcast_to_sse_clients(event_type, data):
    """Broadcast message to all connected SSE clients"""
    if not sse_clients:
        return

    message = {'event': event_type, 'data': data, 'timestamp': datetime.now().isoformat()}
    disconnected_clients = set()

    for client_queue in sse_clients:
        try:
            client_queue.put_nowait(message)
        except queue.Full:
            # Client queue is full, mark for removal
            disconnected_clients.add(client_queue)
        except Exception:
            # Client is disconnected, mark for removal
            disconnected_clients.add(client_queue)

    # Remove disconnected clients
    for client in disconnected_clients:
        sse_clients.discard(client)


# Webhook management endpoints
@app.route('/webhooks', methods=['POST'])
def create_webhook():
    """Register a new webhook for error notifications"""
    data = request.get_json()

    if not data or not data.get('url'):
        return jsonify({'error': 'URL is required'}), 400

    webhook_id = str(uuid.uuid4())
    webhook = {
        'url': data['url'],
        'events': data.get('events', ['error']),  # Default to error events
        'secret': data.get('secret'),
        'created_at': datetime.now().isoformat(),
        'active': True
    }

    # Validate URL format
    try:
        from urllib.parse import urlparse
        parsed = urlparse(webhook['url'])
        if not parsed.scheme or not parsed.netloc:
            return jsonify({'error': 'Invalid URL format'}), 400
    except Exception:
        return jsonify({'error': 'Invalid URL format'}), 400

    # Validate events
    valid_events = ['error', 'warning', 'info', 'success']
    if not all(event in valid_events for event in webhook['events']):
        return jsonify({'error': f'Invalid event types. Valid events: {valid_events}'}), 400

    webhook_store[webhook_id] = webhook

    return jsonify({
        'webhook_id': webhook_id,
        'message': 'Webhook created successfully',
        'webhook': {k: v for k, v in webhook.items() if k != 'secret'}  # Don't return secret
    }), 201


@app.route('/webhooks', methods=['GET'])
def list_webhooks():
    """List all registered webhooks"""
    webhooks = {}
    for webhook_id, webhook in webhook_store.items():
        webhooks[webhook_id] = {k: v for k, v in webhook.items() if k != 'secret'}
    return jsonify({'webhooks': webhooks})


@app.route('/webhooks/<webhook_id>', methods=['GET'])
def get_webhook(webhook_id):
    """Get details of a specific webhook"""
    webhook = webhook_store.get(webhook_id)
    if not webhook:
        return jsonify({'error': 'Webhook not found'}), 404

    return jsonify({k: v for k, v in webhook.items() if k != 'secret'})


@app.route('/webhooks/<webhook_id>', methods=['PUT'])
def update_webhook(webhook_id):
    """Update an existing webhook"""
    webhook = webhook_store.get(webhook_id)
    if not webhook:
        return jsonify({'error': 'Webhook not found'}), 404

    data = request.get_json()
    if not data:
        return jsonify({'error': 'No data provided'}), 400

    # Update fields
    if 'url' in data:
        webhook['url'] = data['url']
    if 'events' in data:
        valid_events = ['error', 'warning', 'info', 'success']
        if not all(event in valid_events for event in data['events']):
            return jsonify({'error': f'Invalid event types. Valid events: {valid_events}'}), 400
        webhook['events'] = data['events']
    if 'secret' in data:
        webhook['secret'] = data['secret']
    if 'active' in data:
        webhook['active'] = bool(data['active'])

    webhook_store[webhook_id] = webhook

    return jsonify({
        'message': 'Webhook updated successfully',
        'webhook': {k: v for k, v in webhook.items() if k != 'secret'}
    })


@app.route('/webhooks/<webhook_id>', methods=['DELETE'])
def delete_webhook(webhook_id):
    """Delete a webhook"""
    if webhook_id not in webhook_store:
        return jsonify({'error': 'Webhook not found'}), 404

    del webhook_store[webhook_id]
    return jsonify({'message': 'Webhook deleted successfully'})


@app.route('/webhooks/test/<webhook_id>', methods=['POST'])
def test_webhook(webhook_id):
    """Test a webhook by sending a test notification"""
    webhook = webhook_store.get(webhook_id)
    if not webhook:
        return jsonify({'error': 'Webhook not found'}), 404

    test_data = {
        'message': 'This is a test webhook notification',
        'type': 'test',
        'timestamp': datetime.now().isoformat()
    }

    try:
        payload = {
            'event': 'test',
            'data': test_data,
            'timestamp': datetime.now().isoformat(),
            'webhook_id': webhook_id
        }

        headers = {'Content-Type': 'application/json'}

        if webhook.get('secret'):
            payload_str = json.dumps(payload, sort_keys=True)
            signature = hmac.new(
                webhook['secret'].encode('utf-8'),
                payload_str.encode('utf-8'),
                hashlib.sha256
            ).hexdigest()
            headers['X-Webhook-Signature'] = f'sha256={signature}'

        response = requests.post(
            webhook['url'],
            json=payload,
            headers=headers,
            timeout=10
        )
        response.raise_for_status()

        return jsonify({
            'message': 'Test webhook sent successfully',
            'response_status': response.status_code
        })

    except Exception as e:
        return jsonify({
            'error': f'Failed to send test webhook: {str(e)}',
            'webhook_url': webhook['url']
        }), 500


# ----------------------------
# Output Configuration Routes
# ----------------------------
@app.route('/api/output-preferences', methods=['GET'])
@auth_manager.require_auth
def get_output_preferences():
    """Get user's output file preferences"""
    try:
        user_id = get_user_id_from_session()
        preferences = output_config_manager.get_user_preferences(user_id)

        return jsonify({
            'success': True,
            'preferences': preferences,
            'user_id': user_id,
            'available_outputs': output_config_manager.get_output_types()
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to get output preferences: {str(e)}'
        }), 500


@app.route('/api/output-config', methods=['GET'])
@auth_manager.require_auth
def get_output_config():
    """Get user's output configuration preferences (legacy endpoint)"""
    try:
        user_id = get_user_id_from_session()
        config = output_config_manager.get_user_config(user_id)

        return jsonify({
            'success': True,
            'config': config,
            'user_id': user_id,
            'available_outputs': output_config_manager.get_output_types()
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to get output configuration: {str(e)}'
        }), 500


@app.route('/api/output-preferences', methods=['POST'])
@auth_manager.require_auth
def set_output_preferences():
    """Set user's output file preferences"""
    try:
        print(f"DEBUG: Output preferences API called")
        print(f"DEBUG: Request headers: {dict(request.headers)}")
        print(f"DEBUG: Session data: {dict(session)}")
        print(f"DEBUG: Cookies: {request.cookies}")

        user_id = get_user_id_from_session()
        print(f"DEBUG: User ID from session: {user_id}")

        preferences_data = request.get_json()
        print(f"DEBUG: Preferences data received: {preferences_data}")

        if not preferences_data:
            return jsonify({
                'success': False,
                'error': 'No preferences data provided'
            }), 400

        success = output_config_manager.set_user_preferences(user_id, preferences_data)
        print(f"DEBUG: Save success: {success}")

        if success:
            result_prefs = output_config_manager.get_user_preferences(user_id)
            print(f"DEBUG: Saved preferences verification: {result_prefs}")
            return jsonify({
                'success': True,
                'message': 'Output preferences saved successfully',
                'preferences': result_prefs
            })
        else:
            # Check logs for detailed error
            import logging
            error_msg = 'Failed to save output preferences - check server logs for details'
            print(f"ERROR: {error_msg}")
            return jsonify({
                'success': False,
                'error': error_msg
            }), 500

    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"DEBUG: Exception in set_output_preferences: {str(e)}")
        print(f"DEBUG: Full traceback:\n{error_trace}")
        return jsonify({
            'success': False,
            'error': f'Failed to set output preferences: {str(e)}'
        }), 500


@app.route('/api/output-config', methods=['POST'])
@auth_manager.require_auth
def set_output_config():
    """Set user's output configuration preferences (legacy endpoint)"""
    try:
        user_id = get_user_id_from_session()
        data = request.get_json()

        if not data or 'config' not in data:
            return jsonify({
                'success': False,
                'error': 'Missing configuration data'
            }), 400

        # Convert old format to new preferences format if needed
        config_data = data['config']
        if all(isinstance(v, dict) and 'disk' in v for v in config_data.values()):
            # Old format: convert to new boolean preferences
            preferences = {k: v.get('disk', True) for k, v in config_data.items()}
            success = output_config_manager.set_user_preferences(user_id, preferences)
        else:
            # Assume it's already in new format
            success = output_config_manager.set_user_preferences(user_id, config_data)

        if success:
            return jsonify({
                'success': True,
                'message': 'Output configuration updated successfully',
                'user_id': user_id
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to update configuration'
            }), 500

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to set output configuration: {str(e)}'
        }), 500


@app.route('/api/output-preferences/reset', methods=['POST'])
@auth_manager.require_auth
def reset_output_preferences():
    """Reset user's output preferences to default"""
    try:
        user_id = get_user_id_from_session()
        success = output_config_manager.reset_user_preferences(user_id)

        if success:
            default_preferences = output_config_manager.get_default_preferences()
            return jsonify({
                'success': True,
                'message': 'Output preferences reset to default',
                'preferences': default_preferences
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to reset preferences'
            }), 500

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to reset output preferences: {str(e)}'
        }), 500


@app.route('/api/output-config/reset', methods=['POST'])
@auth_manager.require_auth
def reset_output_config():
    """Reset user's output configuration to default (legacy endpoint)"""
    try:
        user_id = get_user_id_from_session()
        success = output_config_manager.reset_user_preferences(user_id)

        if success:
            default_config = output_config_manager.get_default_config()
            return jsonify({
                'success': True,
                'message': 'Output configuration reset to default',
                'config': default_config
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to reset configuration'
            }), 500

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to reset output configuration: {str(e)}'
        }), 500


@app.route('/api/memory-outputs/<session_id>', methods=['GET'])
@auth_manager.require_auth
def get_memory_outputs_list(session_id):
    """Get list of available memory outputs for a session"""
    try:
        memory_outputs = get_memory_output(session_id)

        output_list = []
        for output_name, dataframe in memory_outputs.items():
            output_list.append({
                'name': output_name,
                'rows': len(dataframe),
                'columns': len(dataframe.columns),
                'size_mb': round(dataframe.memory_usage(deep=True).sum() / BYTES_PER_MB, 2),  # Decimal MB
                'column_names': list(dataframe.columns)
            })

        return jsonify({
            'success': True,
            'session_id': session_id,
            'outputs': output_list,
            'total_outputs': len(output_list)
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to get memory outputs: {str(e)}'
        }), 500


@app.route('/api/memory-outputs/<session_id>/<output_name>', methods=['GET'])
@auth_manager.require_auth
def download_memory_output(session_id, output_name):
    """Download a specific memory output as CSV"""
    try:
        dataframe = get_memory_output(session_id, output_name)

        if dataframe is None:
            return jsonify({
                'success': False,
                'error': f'Output {output_name} not found in memory for session {session_id}'
            }), 404

        # Get the format parameter (default to CSV)
        format_type = request.args.get('format', 'csv').lower()

        if format_type == 'json':
            # Return as JSON
            return jsonify({
                'success': True,
                'session_id': session_id,
                'output_name': output_name,
                'data': dataframe.to_dict('records'),
                'columns': list(dataframe.columns),
                'rows': len(dataframe)
            })
        else:
            # Return as CSV file
            from io import StringIO
            output = StringIO()
            dataframe.to_csv(output, index=False)
            csv_content = output.getvalue()

            from flask import Response
            return Response(
                csv_content,
                mimetype='text/csv',
                headers={
                    'Content-Disposition': f'attachment; filename={output_name}.csv',
                    'Content-Length': str(len(csv_content))
                }
            )

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to download memory output: {str(e)}'
        }), 500


@app.route('/api/memory-outputs/<session_id>', methods=['DELETE'])
@auth_manager.require_auth
def clear_session_memory_outputs(session_id):
    """Clear all memory outputs for a session"""
    try:
        clear_memory_outputs(session_id)

        return jsonify({
            'success': True,
            'message': f'Cleared all memory outputs for session {session_id}'
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to clear memory outputs: {str(e)}'
        }), 500


# ============================================================================
# API Account Endpoints - For API Key Management and Usage Tracking
# ============================================================================

@app.route('/api/account/api-profile', methods=['GET'])
@auth_manager.require_account_auth
def get_api_profile():
    """Get user's API profile including credits and limits - READ ONLY"""
    try:
        user_id = session.get('account_user_id')
        if not user_id:
            return jsonify({'error': 'Not authenticated'}), 401

        profile_stats = api_usage_tracker.get_api_profile_stats(user_id)

        if 'error' in profile_stats:
            return jsonify({'error': profile_stats['error']}), 404

        return jsonify({
            'success': True,
            'profile': profile_stats
        })

    except Exception as e:
        print(f"Error getting API profile: {e}")
        return jsonify({'error': 'Failed to get API profile'}), 500


@app.route('/api/account/api-keys', methods=['GET'])
@auth_manager.require_account_auth
def list_user_api_keys():
    """List user's personal API keys (showing prefix only) - READ ONLY"""
    try:
        user_id = session.get('account_user_id')
        if not user_id:
            return jsonify({'error': 'Not authenticated'}), 401

        all_keys = api_key_manager.get_user_api_keys(user_id, include_inactive=False)

        # Filter to only personal keys (where owner_user_id is None)
        api_keys = [key for key in all_keys if key.get('owner_user_id') is None]

        return jsonify({
            'success': True,
            'api_keys': api_keys
        })

    except Exception as e:
        print(f"Error listing API keys: {e}")
        return jsonify({'error': 'Failed to list API keys'}), 500


@app.route('/api/account/api-keys', methods=['POST'])
@auth_manager.require_account_auth
def create_user_api_key():
    """Generate new API key for user"""
    try:
        user_id = session.get('account_user_id')
        if not user_id:
            return jsonify({'error': 'Not authenticated'}), 401

        data = request.get_json() or {}
        key_name = data.get('name')

        # Check if user can create more keys
        limit_check = api_key_manager.check_api_key_limit(user_id)
        if 'error' in limit_check:
            return jsonify({'error': limit_check['error']}), 400

        if not limit_check.get('can_create'):
            return jsonify({
                'error': f"API key limit reached. You have {limit_check['current_count']} of {limit_check['limit']} keys."
            }), 400

        # Create the key
        result = api_key_manager.create_api_key(user_id, name=key_name)

        if 'error' in result:
            return jsonify({'error': result['error']}), 400

        return jsonify({
            'success': True,
            'message': 'API key created successfully',
            'api_key': result['api_key'],  # Full key shown only once
            'key_id': result['key_id'],
            'key_prefix': result['key_prefix'],
            'name': result.get('name'),
            'created_at': result['created_at'],
            'warning': 'Save this key now! You will not be able to see it again.'
        })

    except Exception as e:
        print(f"Error creating API key: {e}")
        return jsonify({'error': 'Failed to create API key'}), 500


@app.route('/api/account/api-keys/<key_id>/rotate', methods=['POST'])
@auth_manager.require_account_auth
def rotate_user_api_key(key_id):
    """Rotate (regenerate) a specific API key"""
    try:
        user_id = session.get('account_user_id')
        if not user_id:
            return jsonify({'error': 'Not authenticated'}), 401

        result = api_key_manager.rotate_api_key(key_id, user_id)

        if 'error' in result:
            return jsonify({'error': result['error']}), 400

        return jsonify({
            'success': True,
            'message': result.get('message', 'API key rotated successfully'),
            'api_key': result['api_key'],  # Full key shown only once
            'key_id': result['key_id'],
            'key_prefix': result['key_prefix'],
            'name': result.get('name'),
            'warning': 'Save this new key now! Your old key is no longer valid.'
        })

    except Exception as e:
        print(f"Error rotating API key: {e}")
        return jsonify({'error': 'Failed to rotate API key'}), 500


@app.route('/api/account/api-keys/<key_id>', methods=['DELETE'])
@auth_manager.require_account_auth
def revoke_user_api_key(key_id):
    """Revoke/delete an API key"""
    try:
        user_id = session.get('account_user_id')
        if not user_id:
            return jsonify({'error': 'Not authenticated'}), 401

        result = api_key_manager.revoke_api_key(key_id, user_id)

        if 'error' in result:
            return jsonify({'error': result['error']}), 400

        return jsonify({
            'success': True,
            'message': result.get('message', 'API key revoked successfully')
        })

    except Exception as e:
        print(f"Error revoking API key: {e}")
        return jsonify({'error': 'Failed to revoke API key'}), 500


@app.route('/api/account/api-usage-by-tool', methods=['GET'])
@auth_manager.require_account_auth
def get_api_usage_by_tool():
    """Get usage statistics broken down by tool - READ ONLY"""
    try:
        user_id = session.get('account_user_id')
        if not user_id:
            return jsonify({'error': 'Not authenticated'}), 401

        usage_by_tool = api_usage_tracker.get_user_usage_by_tool(user_id)

        return jsonify({
            'success': True,
            'usage_by_tool': usage_by_tool
        })

    except Exception as e:
        print(f"Error getting usage by tool: {e}")
        return jsonify({'error': 'Failed to get usage by tool'}), 500


@app.route('/api/account/api-sessions', methods=['GET'])
@auth_manager.require_account_auth
def get_api_session_history():
    """Get API session history - READ ONLY"""
    try:
        user_id = session.get('account_user_id')
        if not user_id:
            return jsonify({'error': 'Not authenticated'}), 401

        # Get optional query parameters
        limit = request.args.get('limit', 50, type=int)
        status_filter = request.args.get('status')

        sessions = api_usage_tracker.get_user_session_history(
            user_id,
            limit=limit,
            status_filter=status_filter
        )

        return jsonify({
            'success': True,
            'sessions': sessions
        })

    except Exception as e:
        print(f"Error getting session history: {e}")
        return jsonify({'error': 'Failed to get session history'}), 500


# ============================================================================
# Admin API Endpoints
# ============================================================================

@app.route('/auth/admin/users/<user_id>/api-keys', methods=['GET'])
@auth_manager.require_admin_auth
def admin_view_user_api_keys(user_id):
    """Admin can view any user's API keys"""
    try:
        api_keys = api_key_manager.get_user_api_keys(user_id, include_inactive=True)

        return jsonify({
            'success': True,
            'user_id': user_id,
            'api_keys': api_keys
        })

    except Exception as e:
        print(f"Error viewing user API keys: {e}")
        return jsonify({'error': 'Failed to view user API keys'}), 500


@app.route('/auth/admin/users/<user_id>/api-usage', methods=['GET'])
@auth_manager.require_admin_auth
def admin_view_user_api_usage(user_id):
    """Admin can view any user's API usage"""
    try:
        # Get usage summary
        usage_summary = api_usage_tracker.get_usage_summary(user_id)

        # Get usage by tool
        usage_by_tool = api_usage_tracker.get_user_usage_by_tool(user_id)

        # Get recent sessions
        sessions = api_usage_tracker.get_user_session_history(user_id, limit=20)

        return jsonify({
            'success': True,
            'user_id': user_id,
            'usage_summary': usage_summary,
            'usage_by_tool': usage_by_tool,
            'recent_sessions': sessions
        })

    except Exception as e:
        print(f"Error viewing user API usage: {e}")
        return jsonify({'error': 'Failed to view user API usage'}), 500


@app.route('/auth/admin/users/<user_id>/adjust-credits', methods=['POST'])
@auth_manager.require_admin_auth
def admin_adjust_credits(user_id):
    """Admin manually adds or deducts credits - ONLY MANUAL CREDIT ADJUSTMENT"""
    return auth_manager.admin_adjust_user_credits(user_id)


@app.route('/auth/admin/users/<user_id>/api-keys/generate', methods=['POST'])
@auth_manager.require_admin_auth
def admin_generate_api_key(user_id):
    """Admin generates a new API key for a user - shows key ONCE (like passcode regeneration)"""
    try:
        data = request.get_json() or {}
        key_name = data.get('name', None)

        # Check if user exists
        with get_db() as db:
            user = db.query(User).filter_by(id=user_id).first()
            if not user:
                return jsonify({'error': 'User not found'}), 404

            # Check if user has reached their key limit
            existing_keys_count = db.query(ApiKey).filter_by(user_id=user_id, active=True).count()
            if existing_keys_count >= user.api_key_limit:
                return jsonify({'error': f'User has reached their API key limit ({user.api_key_limit})'}), 400

        # Generate new API key
        new_key_data = api_key_manager.create_api_key(user_id, name=key_name)

        return jsonify({
            'success': True,
            'api_key': new_key_data['api_key'],  # Full key shown ONCE
            'key_prefix': new_key_data['key_prefix'],
            'name': new_key_data['name'],
            'message': 'API key generated successfully. Save this key - it will not be shown again.'
        })

    except Exception as e:
        print(f"Error generating API key for user: {e}")
        return jsonify({'error': 'Failed to generate API key'}), 500


@app.route('/auth/admin/users/<user_id>/api-keys/<key_id>/reset', methods=['POST'])
@auth_manager.require_admin_auth
def admin_reset_api_key(user_id, key_id):
    """Admin resets an existing API key - generates new value, shows ONCE (like passcode regeneration)"""
    try:
        with get_db() as db:
            # Get the existing key
            api_key = db.query(ApiKey).filter_by(id=key_id, user_id=user_id).first()
            if not api_key:
                return jsonify({'error': 'API key not found'}), 404

            key_name = api_key.name

        # Delete the old key
        api_key_manager.revoke_api_key(key_id)

        # Generate a new key with the same name
        new_key_data = api_key_manager.create_api_key(user_id, name=key_name)

        return jsonify({
            'success': True,
            'api_key': new_key_data['api_key'],  # Full key shown ONCE
            'key_prefix': new_key_data['key_prefix'],
            'name': new_key_data['name'],
            'message': 'API key reset successfully. Save this key - it will not be shown again.'
        })

    except Exception as e:
        print(f"Error resetting API key: {e}")
        return jsonify({'error': 'Failed to reset API key'}), 500


@app.route('/auth/admin/users/<user_id>/api-keys/<key_id>/revoke', methods=['DELETE'])
@auth_manager.require_admin_auth
def admin_revoke_api_key(user_id, key_id):
    """Admin revokes a user's API key"""
    try:
        with get_db() as db:
            # Verify the key belongs to the user
            api_key = db.query(ApiKey).filter_by(id=key_id, user_id=user_id).first()
            if not api_key:
                return jsonify({'error': 'API key not found'}), 404

        # Revoke the key
        success = api_key_manager.revoke_api_key(key_id)

        if success:
            return jsonify({
                'success': True,
                'message': 'API key revoked successfully'
            })
        else:
            return jsonify({'error': 'Failed to revoke API key'}), 500

    except Exception as e:
        print(f"Error revoking API key: {e}")
        return jsonify({'error': 'Failed to revoke API key'}), 500


# ============================================================================
# Team API Keys Management Endpoints
# ============================================================================

@app.route('/api/account/team-api-keys', methods=['GET'])
@auth_manager.require_account_auth
def list_team_api_keys():
    """Get team API keys created for team members"""
    try:
        user_id = session.get('account_user_id')
        if not user_id:
            return jsonify({'error': 'User not authenticated'}), 401

        # Get all API keys with full details
        all_keys = api_key_manager.get_user_api_keys(user_id, include_inactive=False)

        # Filter to only team keys (where owner_user_id is NOT NULL - meaning it's a team key)
        api_keys = [key for key in all_keys if key.get('owner_user_id') is not None]

        # Get usage summary for the user
        from api_key_usage_tracker import get_user_all_keys_usage_summary
        usage_summary = get_user_all_keys_usage_summary(user_id)

        # Get limit info
        from api_key_limit_manager import can_create_api_key, get_user_effective_limit, get_user_current_key_count
        can_create, reason = can_create_api_key(user_id)
        current_count = get_user_current_key_count(user_id)
        effective_limit = get_user_effective_limit(user_id)

        # Add limit info and daily usage to each key (frontend expects it on each object)
        from datetime import date
        from database import get_db
        from models import ApiKeyDailyUsage

        for key in api_keys:
            key['can_create_more'] = can_create
            key['current_count'] = current_count
            key['effective_limit'] = effective_limit

            # Get today's usage data
            with get_db() as db:
                today = date.today()
                daily_usage = db.query(ApiKeyDailyUsage).filter_by(
                    api_key_id=key['id'],
                    usage_date=today
                ).first()

                key['daily_credits_used'] = daily_usage.credits_used if daily_usage else 0.0
                key['daily_request_count'] = daily_usage.request_count if daily_usage else 0

        return jsonify({
            'success': True,
            'api_keys': api_keys,
            'usage_summary': usage_summary
        })

    except Exception as e:
        print(f"Error listing team API keys: {e}")
        return jsonify({'error': 'Failed to retrieve API keys'}), 500


@app.route('/api/account/team-api-keys', methods=['POST'])
@auth_manager.require_account_auth
def create_team_api_key():
    """Create a new team API key with limits and permissions"""
    try:
        user_id = session.get('account_user_id')
        if not user_id:
            return jsonify({'error': 'User not authenticated'}), 401

        data = request.get_json() or {}

        # Extract parameters
        name = data.get('name')
        email = data.get('email')
        description = data.get('description')
        daily_credit_limit = data.get('daily_credit_limit')
        lifetime_credit_limit = data.get('lifetime_credit_limit')
        tool_permissions = data.get('tool_permissions', {})

        # Create API key
        result = api_key_manager.create_api_key(
            user_id=user_id,
            name=name,
            email=email,
            description=description,
            daily_credit_limit=daily_credit_limit,
            lifetime_credit_limit=lifetime_credit_limit,
            tool_permissions=tool_permissions,
            owner_user_id=user_id
        )

        if result and 'error' not in result:
            return jsonify(result), 201
        else:
            return jsonify(result or {'error': 'Failed to create API key'}), 400

    except Exception as e:
        print(f"Error creating team API key: {e}")
        return jsonify({'error': 'Failed to create API key'}), 500


@app.route('/api/account/api-keys/<key_id>', methods=['PUT'])
@auth_manager.require_account_auth
def update_api_key_endpoint(key_id):
    """Update an API key's metadata and permissions"""
    try:
        user_id = session.get('account_user_id')
        if not user_id:
            return jsonify({'error': 'User not authenticated'}), 401

        data = request.get_json() or {}

        # Validate at least one tool is allowed if tool_permissions provided
        if 'tool_permissions' in data:
            perms = data['tool_permissions']
            if not any([
                perms.get('allow_anomaly'),
                perms.get('allow_dtc'),
                perms.get('allow_mdh'),
                perms.get('allow_cds'),
                perms.get('allow_dsm'),
                perms.get('allow_dsg')
            ]):
                return jsonify({'error': 'At least one tool must be allowed'}), 400

        # Update API key
        result = api_key_manager.update_api_key(key_id, user_id, data)

        if result and result.get('success'):
            return jsonify(result), 200
        else:
            return jsonify(result or {'error': 'Failed to update API key'}), 400

    except Exception as e:
        print(f"Error updating API key: {e}")
        return jsonify({'error': 'Failed to update API key'}), 500


@app.route('/api/account/team-api-keys/<key_id>/usage', methods=['GET'])
@auth_manager.require_account_auth
def get_api_key_usage(key_id):
    """Get detailed usage statistics for an API key"""
    try:
        user_id = session.get('account_user_id')
        if not user_id:
            return jsonify({'error': 'User not authenticated'}), 401

        from api_key_usage_tracker import get_api_key_usage_stats, get_usage_chart_data

        # Get usage stats
        usage_stats = get_api_key_usage_stats(key_id)
        if not usage_stats:
            return jsonify({'error': 'API key not found'}), 404

        # Get chart data for last 30 days
        chart_data = get_usage_chart_data(key_id, days=30)

        return jsonify({
            'success': True,
            'usage_stats': usage_stats,
            'chart_data': chart_data
        })

    except Exception as e:
        print(f"Error getting API key usage: {e}")
        return jsonify({'error': 'Failed to retrieve usage data'}), 500


@app.route('/api/admin/role-limits', methods=['GET'])
@auth_manager.require_admin_auth
def get_role_limits():
    """Admin: Get API key limits for all roles"""
    try:
        from api_key_limit_manager import get_all_role_limits
        role_limits = get_all_role_limits()

        return jsonify({
            'success': True,
            'role_limits': role_limits
        })

    except Exception as e:
        print(f"Error getting role limits: {e}")
        return jsonify({'error': 'Failed to retrieve role limits'}), 500


@app.route('/api/admin/role-limits/<int:role_id>', methods=['PUT'])
@auth_manager.require_admin_auth
def update_role_limit(role_id):
    """Admin: Update API key limit for a specific role"""
    try:
        data = request.get_json() or {}
        max_api_keys = data.get('max_api_keys')

        if max_api_keys is None or max_api_keys < 0:
            return jsonify({'error': 'Invalid max_api_keys value'}), 400

        from api_key_limit_manager import set_role_limit
        result = set_role_limit(role_id, max_api_keys)

        if result:
            return jsonify({
                'success': True,
                'role_limit': result
            })
        else:
            return jsonify({'error': 'Failed to update role limit'}), 500

    except Exception as e:
        print(f"Error updating role limit: {e}")
        return jsonify({'error': 'Failed to update role limit'}), 500


@app.route('/api/admin/users/<user_id>/api-key-limit', methods=['PUT'])
@auth_manager.require_admin_auth
def set_user_api_key_limit_override(user_id):
    """Admin: Set or clear user-specific API key limit override"""
    try:
        data = request.get_json() or {}
        max_api_keys = data.get('max_api_keys')  # Can be None to clear override

        if max_api_keys is not None and max_api_keys < 0:
            return jsonify({'error': 'Invalid max_api_keys value'}), 400

        from api_key_limit_manager import set_user_limit_override
        result = set_user_limit_override(user_id, max_api_keys)

        if result:
            return jsonify({
                'success': True,
                'user': result
            })
        else:
            return jsonify({'error': 'Failed to update user limit override'}), 500

    except Exception as e:
        print(f"Error setting user API key limit override: {e}")
        return jsonify({'error': 'Failed to update user limit'}), 500


@app.route('/api/admin/users/<user_id>/api-key-limit-info', methods=['GET'])
@auth_manager.require_admin_auth
def get_user_limit_info(user_id):
    """Admin: Get comprehensive API key limit info for a user"""
    try:
        from api_key_limit_manager import get_user_limit_info
        limit_info = get_user_limit_info(user_id)

        if limit_info:
            return jsonify({
                'success': True,
                'limit_info': limit_info
            })
        else:
            return jsonify({'error': 'User not found'}), 404

    except Exception as e:
        print(f"Error getting user limit info: {e}")
        return jsonify({'error': 'Failed to retrieve limit info'}), 500


# ----------------------------
# API Account Settings Endpoints
# ----------------------------
@app.route('/api/account/api-settings', methods=['GET'])
@auth_manager.require_auth
def get_api_account_settings():
    """Get user's API settings"""
    try:
        from api_settings_manager import api_settings_manager
        user_id = get_user_id_from_session()
        settings = api_settings_manager.get_user_settings(user_id)

        return jsonify({
            'success': True,
            'settings': settings
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to get API settings: {str(e)}'
        }), 500


@app.route('/api/account/api-settings', methods=['POST'])
@auth_manager.require_auth
def set_api_account_settings():
    """Set user's API settings"""
    try:
        from api_settings_manager import api_settings_manager
        user_id = get_user_id_from_session()

        settings_data = request.get_json()

        if not settings_data:
            return jsonify({
                'success': False,
                'error': 'No settings data provided'
            }), 400

        success = api_settings_manager.set_user_settings(user_id, settings_data)

        if success:
            result_settings = api_settings_manager.get_user_settings(user_id)
            return jsonify({
                'success': True,
                'message': 'API settings saved successfully',
                'settings': result_settings
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to save API settings'
            }), 500

    except ValueError as e:
        # Validation error
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to set API settings: {str(e)}'
        }), 500


@app.route('/api/account/api-settings/reset', methods=['POST'])
@auth_manager.require_auth
def reset_api_account_settings():
    """Reset user's API settings to defaults"""
    try:
        from api_settings_manager import api_settings_manager
        user_id = get_user_id_from_session()

        success = api_settings_manager.reset_user_settings(user_id)

        if success:
            default_settings = api_settings_manager.get_default_settings()
            return jsonify({
                'success': True,
                'message': 'API settings reset to defaults',
                'settings': default_settings
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to reset API settings'
            }), 500

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to reset API settings: {str(e)}'
        }), 500


# ----------------------------
# API Account Configuration Endpoints
# ----------------------------
@app.route('/api/account/api-config', methods=['GET'])
@auth_manager.require_auth
def get_api_account_config():
    """Get user's API configuration"""
    try:
        from api_config_manager import api_config_manager
        user_id = get_user_id_from_session()
        config = api_config_manager.get_user_config(user_id)

        return jsonify({
            'success': True,
            'config': config
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to get API configuration: {str(e)}'
        }), 500


@app.route('/api/account/api-config', methods=['POST'])
@auth_manager.require_auth
def set_api_account_config():
    """Set user's API configuration"""
    try:
        from api_config_manager import api_config_manager
        user_id = get_user_id_from_session()

        config_data = request.get_json()

        if not config_data:
            return jsonify({
                'success': False,
                'error': 'No configuration data provided'
            }), 400

        success = api_config_manager.set_user_config(user_id, config_data)

        if success:
            result_config = api_config_manager.get_user_config(user_id)
            return jsonify({
                'success': True,
                'message': 'API configuration saved successfully',
                'config': result_config
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to save API configuration'
            }), 500

    except ValueError as e:
        # Validation error
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to set API configuration: {str(e)}'
        }), 500


@app.route('/api/account/api-config/reset', methods=['POST'])
@auth_manager.require_auth
def reset_api_account_config():
    """Reset user's API configuration to defaults"""
    try:
        from api_config_manager import api_config_manager
        user_id = get_user_id_from_session()

        success = api_config_manager.reset_user_config(user_id)

        if success:
            default_config = api_config_manager.get_default_config()
            return jsonify({
                'success': True,
                'message': 'API configuration reset to defaults',
                'config': default_config
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to reset API configuration'
            }), 500

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to reset API configuration: {str(e)}'
        }), 500


# ----------------------------
# API Account Anomaly Parameters Endpoints
# ----------------------------
@app.route('/api/account/api-anomaly-parameters', methods=['GET'])
@auth_manager.require_auth
def get_api_account_anomaly_parameters():
    """Get user's API anomaly detection parameters"""
    try:
        from api_anomaly_config_manager import api_anomaly_config_manager
        user_id = get_user_id_from_session()
        parameters = api_anomaly_config_manager.get_user_parameters(user_id)

        return jsonify({
            'success': True,
            'parameters': parameters
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to get API anomaly parameters: {str(e)}'
        }), 500


@app.route('/api/account/api-anomaly-parameters', methods=['POST'])
@auth_manager.require_auth
def set_api_account_anomaly_parameters():
    """Set user's API anomaly detection parameters"""
    try:
        from api_anomaly_config_manager import api_anomaly_config_manager
        user_id = get_user_id_from_session()

        parameters_data = request.get_json()

        if not parameters_data:
            return jsonify({
                'success': False,
                'error': 'No parameters data provided'
            }), 400

        success = api_anomaly_config_manager.set_user_parameters(user_id, parameters_data)

        if success:
            result_params = api_anomaly_config_manager.get_user_parameters(user_id)
            return jsonify({
                'success': True,
                'message': 'API anomaly detection parameters saved successfully',
                'parameters': result_params
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to save API anomaly detection parameters'
            }), 500

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to set API anomaly parameters: {str(e)}'
        }), 500


@app.route('/api/account/api-anomaly-parameters/reset', methods=['POST'])
@auth_manager.require_auth
def reset_api_account_anomaly_parameters():
    """Reset user's API anomaly detection parameters to defaults"""
    try:
        from api_anomaly_config_manager import api_anomaly_config_manager
        user_id = get_user_id_from_session()

        success = api_anomaly_config_manager.reset_user_parameters(user_id)

        if success:
            default_parameters = api_anomaly_config_manager.get_default_parameters()
            return jsonify({
                'success': True,
                'message': 'API anomaly detection parameters reset to defaults',
                'parameters': default_parameters
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to reset API anomaly detection parameters'
            }), 500

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to reset API anomaly parameters: {str(e)}'
        }), 500


# ----------------------------
# Session Management Routes
# ----------------------------
@app.route('/session/<session_id>/name', methods=['PUT'])
@auth_manager.require_auth
def update_session_name(session_id):
    """Update the name/alias of a session"""
    try:
        user_id = (session.get('account_user_id') or session.get('user_id'))
        if not user_id:
            return jsonify({'error': 'Not authenticated'}), 401

        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400

        new_name = data.get('session_name', '').strip()
        if len(new_name) > 255:
            return jsonify({'error': 'Session name too long (max 255 characters)'}), 400

        with SessionLocal() as db:
            # Find the session history entry
            history_entry = db.query(UserProcessingHistory).filter_by(
                user_id=user_id,
                session_id=session_id
            ).first()

            if not history_entry:
                return jsonify({
                    'error': 'Session not found or you do not have access to it',
                    'session_id': session_id
                }), 404

            # Update the session name
            history_entry.session_name = new_name if new_name else None
            db.commit()

            # Also update the processing_request.json file on disk
            session_dir = os.path.join(app.config['RESULTS_FOLDER'], session_id)
            config_path = os.path.join(session_dir, 'processing_request.json')

            if os.path.exists(config_path):
                try:
                    with open(config_path, 'r') as f:
                        config_data = json.load(f)

                    if 'parameters' in config_data:
                        config_data['parameters']['session_name'] = new_name if new_name else None

                    with open(config_path, 'w') as f:
                        json.dump(config_data, f, indent=2)
                except Exception as e:
                    print(f"Warning: Failed to update processing_request.json: {e}")

            return jsonify({
                'success': True,
                'message': 'Session name updated successfully',
                'session_id': session_id,
                'session_name': new_name if new_name else None
            })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to update session name: {str(e)}'
        }), 500


@app.route('/session/<session_id>/retraining', methods=['PUT'])
@auth_manager.require_auth
def update_session_retraining(session_id):
    """Toggle the retraining_enabled flag for a session"""
    try:
        user_id = (session.get('account_user_id') or session.get('user_id'))
        if not user_id:
            return jsonify({'error': 'Not authenticated'}), 401

        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400

        retraining_enabled = data.get('retraining_enabled')
        if retraining_enabled is None:
            return jsonify({'error': 'retraining_enabled field is required'}), 400

        if not isinstance(retraining_enabled, bool):
            return jsonify({'error': 'retraining_enabled must be a boolean'}), 400

        with SessionLocal() as db:
            # Find the session history entry
            history_entry = db.query(UserProcessingHistory).filter_by(
                user_id=user_id,
                session_id=session_id
            ).first()

            if not history_entry:
                return jsonify({
                    'error': 'Session not found or you do not have access to it',
                    'session_id': session_id
                }), 404

            # Update the retraining_enabled flag
            history_entry.retraining_enabled = retraining_enabled
            db.commit()

            return jsonify({
                'success': True,
                'message': 'Retraining setting updated successfully',
                'session_id': session_id,
                'retraining_enabled': retraining_enabled
            })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to update retraining setting: {str(e)}'
        }), 500


@app.route('/session/<session_id>/details', methods=['GET'])
@auth_manager.require_auth
def get_session_details(session_id):
    """Get full session details including all processing parameters"""
    try:
        user_id = (session.get('account_user_id') or session.get('user_id'))
        if not user_id:
            return jsonify({'error': 'Not authenticated'}), 401

        with SessionLocal() as db:
            # Find the session history entry
            history_entry = db.query(UserProcessingHistory).filter_by(
                user_id=user_id,
                session_id=session_id
            ).first()

            if not history_entry:
                return jsonify({
                    'error': 'Session not found or you do not have access to it',
                    'session_id': session_id
                }), 404

            # Build response with all available data
            response_data = {
                'success': True,
                'session_id': session_id,
                'session_name': history_entry.session_name,
                'retraining_enabled': history_entry.retraining_enabled,
                'original_filename': history_entry.original_filename,
                'total_rows': history_entry.total_rows,
                'total_columns': history_entry.total_columns,
                'file_size_bytes': history_entry.file_size_bytes,
                'file_size_mb': round(history_entry.file_size_bytes / BYTES_PER_MB, 2) if history_entry.file_size_bytes else 0,  # Decimal MB
                'processing_date': history_entry.processing_date.isoformat() if history_entry.processing_date else None,
                'status': history_entry.status
            }

            # Include full processing parameters if retraining was enabled
            if history_entry.processing_parameters:
                try:
                    response_data['processing_parameters'] = json.loads(history_entry.processing_parameters)
                except:
                    response_data['processing_parameters'] = None
            else:
                # Try to load from disk if not in database
                session_dir = os.path.join(app.config['RESULTS_FOLDER'], session_id)
                config_path = os.path.join(session_dir, 'processing_request.json')

                if os.path.exists(config_path):
                    try:
                        with open(config_path, 'r') as f:
                            config_data = json.load(f)
                        response_data['processing_parameters'] = config_data.get('parameters', {})
                    except:
                        response_data['processing_parameters'] = None
                else:
                    response_data['processing_parameters'] = None

            return jsonify(response_data)

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to get session details: {str(e)}'
        }), 500


@app.route('/auth/user/history', methods=['GET'])
@auth_manager.require_auth
def get_user_history():
    """Get processing history for the current user (combines Dashboard & API sessions)"""
    try:
        user_id = (session.get('account_user_id') or session.get('user_id'))
        if not user_id:
            return jsonify({'error': 'Not authenticated'}), 401

        with SessionLocal() as db:
            # 1. Fetch UserProcessingHistory (Dashboard/Legacy)
            history_entries = db.query(UserProcessingHistory).filter_by(
                user_id=user_id
            ).all()

            # 2. Fetch SessionUsageTracking (API/New Dashboard)
            api_entries = db.query(SessionUsageTracking).filter_by(
                user_id=user_id
            ).all()
            
            # Merge logic - Use map to handle potential overlaps
            combined_map = {}
            
            # Add History Entries
            for entry in history_entries:
                combined_map[entry.session_id] = {
                    'id': str(entry.id),
                    'session_id': entry.session_id,
                    'session_name': entry.session_name,
                    'retraining_enabled': entry.retraining_enabled,
                    'original_filename': entry.original_filename,
                    'total_rows': entry.total_rows,
                    'total_columns': entry.total_columns,
                    'file_size_bytes': entry.file_size_bytes,
                    'file_size_mb': round(entry.file_size_bytes / BYTES_PER_MB, 2) if entry.file_size_bytes else 0,
                    'processing_date': entry.processing_date,
                    'status': entry.status,
                    'created_at': entry.created_at,
                    'source': 'dashboard'
                }
                
            # Add API Entries (Merge or Append)
            for entry in api_entries:
                if entry.session_id not in combined_map:
                     combined_map[entry.session_id] = {
                        'id': f"api_{entry.id}",
                        'session_id': entry.session_id,
                        'session_name': f"API Session ({entry.session_type})" if entry.session_type == 'api' else entry.session_id,
                        'retraining_enabled': False,
                        'original_filename': "API Upload",
                        'total_rows': entry.input_row_count,
                        'total_columns': None,
                        'file_size_bytes': entry.input_data_size_bytes,
                        'file_size_mb': round(entry.input_data_size_bytes / BYTES_PER_MB, 2) if entry.input_data_size_bytes else 0,
                        'processing_date': entry.processing_date,
                        'status': entry.status,
                        'created_at': entry.created_at,
                        'source': entry.session_type
                    }

            # Convert to list and sort
            history_list = list(combined_map.values())
            history_list.sort(key=lambda x: x['processing_date'] or datetime.min, reverse=True)
            
            # Format dates for JSON
            for item in history_list:
                if item['processing_date']:
                    item['processing_date'] = item['processing_date'].isoformat()
                if item['created_at']:
                    item['created_at'] = item['created_at'].isoformat()

            return jsonify({
                'success': True,
                'history': history_list,
                'total': len(history_list)
            })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to get processing history: {str(e)}'
        }), 500


# API route with /api prefix for consistency
@app.route('/api/auth/user/history', methods=['GET'])
@auth_manager.require_auth
def get_user_history_api():
    """Get processing history for the current user (API endpoint)"""
    return get_user_history()


@app.route('/api/session/<session_id>/details', methods=['GET'])
@auth_manager.require_auth
def get_session_details_api(session_id):
    """Get full session details including all processing parameters (API endpoint)"""
    return get_session_details(session_id)


# ----------------------------
# Admin Enhancement Routes
# ----------------------------
@app.route('/admin/users/<user_id>/history', methods=['GET'])
@auth_manager.require_admin_auth
def admin_get_user_history(user_id):
    return auth_manager.get_user_processing_history(user_id)


# ----------------------------
# API Rates Management Routes
# ----------------------------
@app.route('/admin/api-rates', methods=['GET'])
@auth_manager.require_admin_auth
def admin_get_api_rates():
    """Get current API pricing rates"""
    import api_rates_manager
    rates = api_rates_manager.get_api_rates()
    return jsonify(rates)


@app.route('/admin/api-rates', methods=['PUT'])
@auth_manager.require_admin_auth
def admin_update_api_rates():
    """Update API pricing rates"""
    import api_rates_manager

    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400

        # Get admin user name from session
        admin_name = session.get('user_name', 'admin')

        # Update rates
        success, message, rates = api_rates_manager.update_api_rates(data, admin_name)

        if success:
            return jsonify({
                'success': True,
                'message': message,
                'rates': rates
            })
        else:
            return jsonify({
                'success': False,
                'error': message
            }), 400

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Error updating API rates: {str(e)}'
        }), 500


@app.route('/admin/api-rates/reset', methods=['POST'])
@auth_manager.require_admin_auth
def admin_reset_api_rates():
    """Reset API rates to default values"""
    import api_rates_manager

    try:
        # Get admin user name from session
        admin_name = session.get('user_name', 'admin')

        # Reset to defaults
        success, message, rates = api_rates_manager.reset_to_defaults(admin_name)

        if success:
            return jsonify({
                'success': True,
                'message': message,
                'rates': rates
            })
        else:
            return jsonify({
                'success': False,
                'error': message
            }), 400

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Error resetting API rates: {str(e)}'
        }), 500


# ----------------------------
# Per-User API Rates Routes
# ----------------------------
@app.route('/admin/users/<user_id>/api-rates', methods=['GET'])
@auth_manager.require_admin_auth
def admin_get_user_api_rates(user_id):
    """Get API rates for a specific user"""
    import api_rates_manager

    try:
        user_rates = api_rates_manager.get_user_api_rates(user_id, include_metadata=True)

        if user_rates is None:
            return jsonify({
                'success': False,
                'error': 'User rates not found. User may need API rates initialized.'
            }), 404

        return jsonify({
            'success': True,
            'rates': user_rates
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Error getting user API rates: {str(e)}'
        }), 500


@app.route('/admin/users/<user_id>/api-rates', methods=['PUT'])
@auth_manager.require_admin_auth
def admin_update_user_api_rates(user_id):
    """Update API rates for a specific user"""
    import api_rates_manager

    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400

        # Get admin user name from session
        admin_name = session.get('user_name', 'admin')

        # Update user rates
        success, message, rates = api_rates_manager.update_user_api_rates(user_id, data, admin_name)

        if success:
            return jsonify({
                'success': True,
                'message': message,
                'rates': rates
            })
        else:
            return jsonify({
                'success': False,
                'error': message
            }), 400

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Error updating user API rates: {str(e)}'
        }), 500


@app.route('/admin/users/<user_id>/api-rates/reset', methods=['POST'])
@auth_manager.require_admin_auth
def admin_reset_user_api_rates(user_id):
    """Reset user's API rates to current global rates"""
    import api_rates_manager

    try:
        # Get admin user name from session
        admin_name = session.get('user_name', 'admin')

        # Reset user rates to current global
        success, message, rates = api_rates_manager.reset_user_api_rates_to_current_global(user_id, admin_name)

        if success:
            return jsonify({
                'success': True,
                'message': message,
                'rates': rates
            })
        else:
            return jsonify({
                'success': False,
                'error': message
            }), 400

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Error resetting user API rates: {str(e)}'
        }), 500


# ----------------------------
# Payment & Billing Routes
# ----------------------------
@app.route('/create-checkout-session', methods=['POST'])
def create_checkout_session():
    """Create a Stripe Checkout Session for purchasing credits"""
    try:
        # Check for authentication - Prioritize Account Login (Email/Password) over Dashboard (Passcode)
        user_id = session.get('account_user_id') or (session.get('account_user_id') or session.get('user_id'))
        
        if not user_id:
            return jsonify({'error': 'Authentication required'}), 401
        
        # Check user role
        with SessionLocal() as db:
            user = db.query(User).filter_by(id=user_id).first()
            if not user:
                return jsonify({'error': 'User not found'}), 404
            
            # Prevent payment for Admin (4) or Unrestricted (3) users
            if user.role_id in [3, 4]:
                return jsonify({
                    'error': 'You have an unrestricted account and do not need to purchase credits.',
                    'code': 'ALREADY_UNLIMITED'
                }), 403

        data = request.get_json()
        amount = data.get('amount')
        
        if not amount:
            return jsonify({'error': 'Amount is required'}), 400
            
        try:
            amount_float = float(amount)
            if amount_float <= 0:
                return jsonify({'error': 'Amount must be positive'}), 400
        except ValueError:
            return jsonify({'error': 'Invalid amount format'}), 400
            
        # URLs for redirect - frontend should handle these routes
        # Use request.headers.get('Origin') if available to support potential cross-origin dev setups,
        # otherwise fallback to request.host_url
        base_url = request.headers.get('Origin') or request.host_url.rstrip('/')
        success_url = f"{base_url}/billing?status=success&session_id={{CHECKOUT_SESSION_ID}}"
        cancel_url = f"{base_url}/billing?status=cancelled"
        
        checkout_url = stripe_manager.create_checkout_session(
            user_id=user_id,
            amount_dollars=amount_float,
            success_url=success_url,
            cancel_url=cancel_url
        )
        
        if not checkout_url:
            return jsonify({'error': 'Failed to create checkout session'}), 500
            
        return jsonify({'checkoutUrl': checkout_url})
        
    except Exception as e:
        print(f"Error creating checkout session: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/webhook/stripe', methods=['POST'])
def stripe_webhook():
    """Handle Stripe webhooks"""
    payload = request.get_data()
    sig_header = request.headers.get('Stripe-Signature')

    try:
        stripe_manager.handle_webhook(payload, sig_header)
        return jsonify({'status': 'success'}), 200
    except Exception as e:
        print(f"Webhook Error: {str(e)}")
        return jsonify({'error': str(e)}), 400

@app.route('/billing/history', methods=['GET'])
@auth_manager.require_auth
def billing_history():
    """Get payment transaction history"""
    try:
        user_id = (session.get('account_user_id') or session.get('user_id'))
        
        with SessionLocal() as db:
            transactions = db.query(PaymentTransaction)\
                .filter_by(user_id=user_id)\
                .order_by(PaymentTransaction.created_at.desc())\
                .limit(20)\
                .all()
            
            return jsonify({'history': [t.to_dict() for t in transactions]})
            
    except Exception as e:
        print(f"Error fetching billing history: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api')
def api_info():
    return jsonify({
        'name': 'AutoData Processing API, Updated',
        'version': '2.3.0',
        'status': 'running',
        'endpoints': {
            'health': '/health',
            'validate_csv': '/validate-csv',
            'process_data': '/process-data',
            'cancel': '/cancel/<session_id>',
            'heartbeat': '/heartbeat/<session_id>',
            'progress': '/progress/<session_id>',
            'result': '/result/<session_id>',
            'download': '/download/<session_id>/<filename>',
            'error_display': '/error-display',
            'error_stream': '/error-stream',
            'test_error': '/test-error',
            'webhooks': '/webhooks',
            'webhook_detail': '/webhooks/<webhook_id>',
            'webhook_test': '/webhooks/test/<webhook_id>',
            'auth_login': '/auth/login',
            'auth_admin_login': '/auth/admin-login',
            'auth_logout': '/auth/logout',
            'auth_status': '/auth/status',
            'admin_users': '/admin/users',
            'admin_statistics': '/admin/statistics',
            'output_config_get': '/api/output-config',
            'output_config_set': '/api/output-config',
            'output_config_reset': '/api/output-config/reset',
            'memory_outputs_list': '/api/memory-outputs/<session_id>',
            'memory_output_download': '/api/memory-outputs/<session_id>/<output_name>',
            'memory_outputs_clear': '/api/memory-outputs/<session_id>'
        },
        'idle_timeout_seconds': IDLE_TIMEOUT_SECONDS
    })


@app.route('/<path:path>')
def catch_all(path):
    """Serve Next.js static pages for client-side routing"""
    try:
        return app.send_static_file(path)
    except Exception:
        pass
    try:
        return app.send_static_file(f'{path}/index.html')
    except Exception:
        pass
    if path.endswith('/'):
        try:
            return app.send_static_file(f'{path}index.html')
        except Exception:
            pass
    return app.send_static_file('index.html')


if __name__ == '__main__':
    print("DataPreparation API Server, Updated, starting...")
    print(f"Upload folder, {UPLOAD_FOLDER}")
    print(f"Results folder, {RESULTS_FOLDER}")
    host = os.getenv('HOST', '0.0.0.0')
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('FLASK_ENV') != 'production'
    if os.getenv('FLASK_ENV') == 'production' and os.getenv('PORT') is None:
        port = 80
    if debug:
        print(f"Server will run on http://{host}:{port} (DEBUG MODE)")
    else:
        print(f"Server will run on http://{host}:{port} (PRODUCTION MODE)")
    app.run(debug=debug, host=host, port=5000)
