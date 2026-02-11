// Voice Recorder Module

let mediaRecorder;
let audioChunks = [];
let isRecording = false;
let audioContext;
let analyser;
let canvasCtx;
let animationId;

// DOM Elements
const startRecordBtn = document.getElementById('start-record');
const stopRecordBtn = document.getElementById('stop-record');
const bothStartRecordBtn = document.getElementById('both-start-record');
const bothStopRecordBtn = document.getElementById('both-stop-record');
const waveformCanvas = document.getElementById('waveform');

// Initialize Audio Context
function initAudioContext() {
    if (!audioContext) {
        audioContext = new (window.AudioContext || window.webkitAudioContext)();
        analyser = audioContext.createAnalyser();
        analyser.fftSize = 2048;
        
        canvasCtx = waveformCanvas.getContext('2d');
        waveformCanvas.width = waveformCanvas.offsetWidth;
        waveformCanvas.height = waveformCanvas.offsetHeight;
    }
}

// Start Recording
async function startRecording(isBoth = false) {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        mediaRecorder = new MediaRecorder(stream);
        
        // Initialize audio context for visualization
        initAudioContext();
        const source = audioContext.createMediaStreamSource(stream);
        source.connect(analyser);
        
        // Start visualization
        visualize();
        
        // Handle data
        mediaRecorder.ondataavailable = event => {
            audioChunks.push(event.data);
        };
        
        mediaRecorder.onstop = () => {
            const audioBlob = new Blob(audioChunks, { type: 'audio/wav' });
            
            if (isBoth) {
                window.bothAudioBlob = audioBlob;
                document.getElementById('both-audio-info').innerHTML = `
                    <strong>Recording saved:</strong> ${(audioBlob.size / 1024).toFixed(1)} KB
                `;
            } else {
                window.audioBlob = audioBlob;
                document.getElementById('audio-info').innerHTML = `
                    <strong>Recording saved:</strong> ${(audioBlob.size / 1024).toFixed(1)} KB<br>
                    <strong>Duration:</strong> ${(audioChunks.length * 1000 / 1000).toFixed(1)}s
                `;
                analyzeAudioBtn.disabled = false;
            }
            
            // Clean up
            audioChunks = [];
            cancelAnimationFrame(animationId);
            
            // Stop all tracks
            stream.getTracks().forEach(track => track.stop());
        };
        
        // Start recording
        mediaRecorder.start();
        isRecording = true;
        
        // Update UI
        if (isBoth) {
            bothStartRecordBtn.disabled = true;
            bothStopRecordBtn.disabled = false;
        } else {
            startRecordBtn.disabled = true;
            stopRecordBtn.disabled = false;
        }
        
    } catch (error) {
        console.error('Error starting recording:', error);
        alert('Could not access microphone. Please check permissions.');
    }
}

// Stop Recording
function stopRecording(isBoth = false) {
    if (mediaRecorder && isRecording) {
        mediaRecorder.stop();
        isRecording = false;
        
        // Update UI
        if (isBoth) {
            bothStartRecordBtn.disabled = false;
            bothStopRecordBtn.disabled = true;
        } else {
            startRecordBtn.disabled = false;
            stopRecordBtn.disabled = true;
        }
    }
}

// Visualize Audio Waveform
function visualize() {
    const bufferLength = analyser.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);
    
    function draw() {
        animationId = requestAnimationFrame(draw);
        
        analyser.getByteTimeDomainData(dataArray);
        
        canvasCtx.fillStyle = '#1a1a2e';
        canvasCtx.fillRect(0, 0, waveformCanvas.width, waveformCanvas.height);
        
        canvasCtx.lineWidth = 2;
        canvasCtx.strokeStyle = '#4f6df5';
        canvasCtx.beginPath();
        
        const sliceWidth = waveformCanvas.width * 1.0 / bufferLength;
        let x = 0;
        
        for (let i = 0; i < bufferLength; i++) {
            const v = dataArray[i] / 128.0;
            const y = v * waveformCanvas.height / 2;
            
            if (i === 0) {
                canvasCtx.moveTo(x, y);
            } else {
                canvasCtx.lineTo(x, y);
            }
            
            x += sliceWidth;
        }
        
        canvasCtx.lineTo(waveformCanvas.width, waveformCanvas.height / 2);
        canvasCtx.stroke();
    }
    
    draw();
}

// Event Listeners
startRecordBtn.addEventListener('click', () => startRecording(false));
stopRecordBtn.addEventListener('click', () => stopRecording(false));
bothStartRecordBtn.addEventListener('click', () => startRecording(true));
bothStopRecordBtn.addEventListener('click', () => stopRecording(true));

// Handle window resize
window.addEventListener('resize', () => {
    if (waveformCanvas) {
        waveformCanvas.width = waveformCanvas.offsetWidth;
        waveformCanvas.height = waveformCanvas.offsetHeight;
    }
});
