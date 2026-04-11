
// Frontend JavaScript Enhancement for Progress Monitoring
// Add this to the existing JavaScript in index.html

// Progress monitoring state
let progressMonitorInterval = null;
let currentSessionId = null;

// Enhanced Socket.IO event handlers
socket.on('progress_update', function(data) {
  console.log('Progress update received:', data);
  updateProgressDisplay(data);
  
  // Update wizard step if processing
  if (data.status === 'processing') {
    updateWizardStep('process', 'active');
    showProgressBar(data.progress || 0);
  }
});

socket.on('processing_complete', function(data) {
  console.log('Processing complete:', data);
  hideTypingIndicator();
  
  // Update wizard
  updateWizardStep('process', 'done');
  updateWizardStep('download', 'active');
  
  // Show completion message
  const completionMessage = `🎉 **Processing Complete!**

Your synthetic data has been generated successfully!

📊 **Results Summary:**
- **Session ID**: ${data.session_id}
- **Status**: Complete
- **Generated**: ${data.result?.output_count || 'Unknown'} synthetic samples

🎉 **Your synthetic dataset is ready for download!**

[Download Results] [View Report]`;

  addMessage('agent', completionMessage, data.timestamp);
  
  // Show download options
  showDownloadOptions(data.result);
  
  // Hide progress bar
  hideProgressBar();
});

socket.on('processing_cancelled', function(data) {
  console.log('Processing cancelled:', data);
  hideTypingIndicator();
  hideProgressBar();
  
  addMessage('system', `⚠️ Processing cancelled: ${data.message}`, new Date().toISOString());
  
  // Reset wizard
  updateWizardStep('process', 'pending');
});

// Progress display functions
function updateProgressDisplay(progressData) {
  const { status, progress, message, session_id } = progressData;
  
  // Update status in UI
  const statusElement = document.getElementById('processing-status');
  if (statusElement) {
    statusElement.textContent = `${status.toUpperCase()}: ${message || 'Processing...'}`;
  }
  
  // Show progress message in chat
  if (message) {
    const progressMessage = `🔄 **Progress Update**

**Status**: ${status.toUpperCase()}
**Progress**: ${progress || 0}%
**Message**: ${message}

Your synthetic data generation is in progress...`;

    // Only add message if it's a significant update
    if (progress && (progress % 25 === 0 || status === 'completed')) {
      addMessage('system', progressMessage, new Date().toISOString());
    }
  }
}

function showProgressBar(progress) {
  let progressBar = document.getElementById('progress-bar');
  
  if (!progressBar) {
    // Create progress bar if it doesn't exist
    const chatMessages = document.getElementById('chatMessages');
    const progressDiv = document.createElement('div');
    progressDiv.id = 'progress-container';
    progressDiv.className = 'progress-container';
    progressDiv.innerHTML = `
      <div class="progress-header">
        <span>Processing your data...</span>
        <span id="progress-percentage">0%</span>
      </div>
      <div class="progress-bar-bg">
        <div class="progress-bar-fill" id="progress-bar" style="width: 0%"></div>
      </div>
      <div class="progress-actions">
        <button class="btn btn-ghost btn-sm" onclick="checkProgress()">Check Status</button>
        <button class="btn btn-ghost btn-sm" onclick="cancelProcessing()">Cancel</button>
      </div>
    `;
    
    chatMessages.appendChild(progressDiv);
    progressBar = document.getElementById('progress-bar');
  }
  
  // Update progress
  if (progressBar) {
    progressBar.style.width = `${progress}%`;
    const percentageElement = document.getElementById('progress-percentage');
    if (percentageElement) {
      percentageElement.textContent = `${progress}%`;
    }
  }
}

function hideProgressBar() {
  const progressContainer = document.getElementById('progress-container');
  if (progressContainer) {
    progressContainer.remove();
  }
}

function showDownloadOptions(resultData) {
  const downloadDiv = document.createElement('div');
  downloadDiv.className = 'download-options';
  downloadDiv.innerHTML = `
    <div class="card" style="margin: 16px 0;">
      <div class="card-header">
        <div class="card-title">
          <svg fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
            <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4M7 10l5 5 5-5M12 15V3"/>
          </svg>
          Download Results
        </div>
      </div>
      <div class="card-body" style="padding: 16px;">
        <div style="display: flex; gap: 8px; flex-wrap: wrap;">
          <button class="btn btn-primary" onclick="downloadSyntheticData()">
            <svg fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
              <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4M7 10l5 5 5-5M12 15V3"/>
            </svg>
            Synthetic Dataset
          </button>
          <button class="btn btn-secondary" onclick="downloadReport()">
            <svg fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
              <path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/>
            </svg>
            Processing Report
          </button>
          <button class="btn btn-ghost" onclick="viewResults()">
            <svg fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
              <circle cx="11" cy="11" r="8"/><path d="M21 21l-4.35-4.35"/>
            </svg>
            Preview Data
          </button>
        </div>
      </div>
    </div>
  `;
  
  const chatMessages = document.getElementById('chatMessages');
  chatMessages.appendChild(downloadDiv);
  scrollToBottom();
}

// Action functions
function checkProgress() {
  if (currentSessionId) {
    socket.emit('check_progress', { session_id: currentSessionId });
  }
}

function cancelProcessing() {
  if (confirm('Are you sure you want to cancel the processing job?')) {
    socket.emit('cancel_processing', { session_id: currentSessionId });
  }
}

function downloadSyntheticData() {
  if (currentSessionId) {
    window.open(`/api/download/synthetic/${currentSessionId}`, '_blank');
  }
}

function downloadReport() {
  if (currentSessionId) {
    window.open(`/api/download/report/${currentSessionId}`, '_blank');
  }
}

function viewResults() {
  if (currentSessionId) {
    window.open(`/api/preview/${currentSessionId}`, '_blank');
  }
}

// CSS for progress bar (add to the existing styles)
const progressStyles = `
.progress-container {
  margin: 12px 0;
  padding: 16px;
  background: white;
  border: 1px solid var(--border);
  border-radius: var(--radius);
  box-shadow: var(--shadow-card);
}

.progress-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 8px;
  font-size: 13px;
  font-weight: 600;
}

.progress-bar-bg {
  height: 8px;
  background: var(--surface-3);
  border-radius: 4px;
  overflow: hidden;
  margin-bottom: 12px;
}

.progress-bar-fill {
  height: 100%;
  background: linear-gradient(90deg, var(--brand), var(--brand-dark));
  border-radius: 4px;
  transition: width 0.3s ease;
}

.progress-actions {
  display: flex;
  gap: 8px;
  justify-content: flex-end;
}

.btn-sm {
  padding: 4px 12px;
  font-size: 12px;
}

.download-options {
  margin: 12px 0;
}
`;

// Add styles to page
const styleSheet = document.createElement('style');
styleSheet.textContent = progressStyles;
document.head.appendChild(styleSheet);
