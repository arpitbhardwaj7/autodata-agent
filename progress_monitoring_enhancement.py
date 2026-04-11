
# Progress Monitoring Enhancement for interfaces/web/app.py
# Add this code to implement automatic progress monitoring

import threading
import time
from datetime import datetime, timedelta

# Global progress monitoring state
progress_monitors = {}  # session_id -> monitor_thread
monitor_lock = threading.Lock()

def start_progress_monitor(session_id):
    """Start progress monitoring for a session."""
    with monitor_lock:
        # Don't start multiple monitors for the same session
        if session_id in progress_monitors:
            logger.info(f"Progress monitor already running for session {session_id}")
            return
        
        # Create and start monitor thread
        monitor_thread = threading.Thread(
            target=monitor_session_progress,
            args=(session_id,),
            daemon=True,
            name=f"ProgressMonitor-{session_id}"
        )
        
        progress_monitors[session_id] = {
            'thread': monitor_thread,
            'started_at': datetime.now(),
            'last_update': datetime.now()
        }
        
        monitor_thread.start()
        logger.info(f"Started progress monitor for session {session_id}")

def monitor_session_progress(session_id):
    """Monitor progress for a specific session."""
    logger.info(f"🔄 Starting progress monitoring for session {session_id}")
    
    max_duration = timedelta(minutes=30)  # Maximum monitoring time
    check_interval = 30  # Check every 30 seconds
    consecutive_errors = 0
    max_errors = 5
    
    start_time = datetime.now()
    
    try:
        while True:
            # Check if we've exceeded maximum monitoring time
            if datetime.now() - start_time > max_duration:
                logger.warning(f"Progress monitoring timeout for session {session_id}")
                emit_progress_update(session_id, {
                    'status': 'timeout',
                    'message': 'Processing timeout - please check backend status'
                })
                break
            
            try:
                # Get progress from backend
                progress_result = backend_client.get_progress(session_id)
                consecutive_errors = 0  # Reset error counter
                
                # Update session data
                if session_id in processing_sessions:
                    processing_sessions[session_id]['last_progress'] = progress_result
                    processing_sessions[session_id]['last_update'] = datetime.now().isoformat()
                
                # Emit progress update to frontend
                emit_progress_update(session_id, progress_result)
                
                # Check if processing is complete
                status = progress_result.get('status', 'unknown')
                if status in ['completed', 'failed', 'cancelled']:
                    logger.info(f"Processing {status} for session {session_id}")
                    
                    if status == 'completed':
                        # Retrieve results
                        try:
                            result_data = backend_client.get_result(session_id)
                            processing_sessions[session_id]['result'] = result_data
                            processing_sessions[session_id]['status'] = 'completed'
                            
                            emit_completion_update(session_id, result_data)
                            
                        except Exception as result_error:
                            logger.error(f"Failed to retrieve results for {session_id}: {result_error}")
                            emit_progress_update(session_id, {
                                'status': 'error',
                                'message': f'Failed to retrieve results: {str(result_error)}'
                            })
                    
                    break  # Exit monitoring loop
                
                # Wait before next check
                time.sleep(check_interval)
                
            except Exception as e:
                consecutive_errors += 1
                logger.error(f"Progress check error for {session_id} (attempt {consecutive_errors}): {e}")
                
                if consecutive_errors >= max_errors:
                    logger.error(f"Too many consecutive errors for session {session_id}, stopping monitor")
                    emit_progress_update(session_id, {
                        'status': 'error',
                        'message': f'Progress monitoring failed: {str(e)}'
                    })
                    break
                
                # Wait before retry (exponential backoff)
                wait_time = min(check_interval * (2 ** consecutive_errors), 300)  # Max 5 minutes
                time.sleep(wait_time)
    
    finally:
        # Clean up monitor
        with monitor_lock:
            if session_id in progress_monitors:
                del progress_monitors[session_id]
        
        logger.info(f"Progress monitoring stopped for session {session_id}")

def emit_progress_update(session_id, progress_data):
    """Emit progress update to the frontend via SocketIO."""
    try:
        # Emit to all clients (you might want to emit only to specific session)
        socketio.emit('progress_update', {
            'session_id': session_id,
            'status': progress_data.get('status', 'unknown'),
            'progress': progress_data.get('progress', 0),
            'message': progress_data.get('message', ''),
            'timestamp': datetime.now().isoformat()
        })
        
        logger.info(f"Emitted progress update for {session_id}: {progress_data.get('status', 'unknown')}")
        
    except Exception as e:
        logger.error(f"Failed to emit progress update for {session_id}: {e}")

def emit_completion_update(session_id, result_data):
    """Emit completion update with results."""
    try:
        socketio.emit('processing_complete', {
            'session_id': session_id,
            'result': result_data,
            'timestamp': datetime.now().isoformat()
        })
        
        logger.info(f"Emitted completion update for {session_id}")
        
    except Exception as e:
        logger.error(f"Failed to emit completion update for {session_id}: {e}")

def stop_progress_monitor(session_id):
    """Stop progress monitoring for a session."""
    with monitor_lock:
        if session_id in progress_monitors:
            monitor_info = progress_monitors[session_id]
            # Note: We can't directly stop a thread, but we can remove it from tracking
            del progress_monitors[session_id]
            logger.info(f"Stopped progress monitor for session {session_id}")
            return True
    return False

# Add this to the handle_start_processing function after successful job submission:
# start_progress_monitor(session_id)

# Add these SocketIO event handlers:

@socketio.on('check_progress')
def handle_manual_progress_check(data=None):
    """Handle manual progress check request."""
    session_id = session.get('session_id')
    if not session_id:
        emit('error', {'message': 'No session ID available'})
        return
    
    try:
        progress_result = backend_client.get_progress(session_id)
        emit_progress_update(session_id, progress_result)
    except Exception as e:
        logger.error(f"Manual progress check failed for {session_id}: {e}")
        emit('error', {'message': f'Progress check failed: {str(e)}'})

@socketio.on('cancel_processing')
def handle_cancel_processing(data=None):
    """Handle processing cancellation request."""
    session_id = session.get('session_id')
    if not session_id:
        emit('error', {'message': 'No session ID available'})
        return
    
    try:
        # Cancel on backend
        cancel_result = backend_client.cancel_session(session_id)
        
        # Stop local monitoring
        stop_progress_monitor(session_id)
        
        # Update session status
        if session_id in processing_sessions:
            processing_sessions[session_id]['status'] = 'cancelled'
        
        emit('processing_cancelled', {
            'session_id': session_id,
            'message': 'Processing cancelled successfully'
        })
        
        logger.info(f"Processing cancelled for session {session_id}")
        
    except Exception as e:
        logger.error(f"Failed to cancel processing for {session_id}: {e}")
        emit('error', {'message': f'Cancellation failed: {str(e)}'})
