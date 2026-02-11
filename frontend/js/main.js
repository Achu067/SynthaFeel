// Main JavaScript for Emotion Detection System

const API_BASE_URL = 'http://localhost:5000';
let currentResults = null;
let emotionHierarchy = null;

// DOM Elements
const textInput = document.getElementById('text-input');
const analyzeTextBtn = document.getElementById('analyze-text');
const analyzeAudioBtn = document.getElementById('analyze-audio');
const analyzeBothBtn = document.getElementById('analyze-both');
const dominantEmotionBox = document.getElementById('dominant-emotion-box');
const emotionsTable = document.getElementById('emotions-table');
const hierarchyDisplay = document.getElementById('hierarchy-display');

// Tab Switching
const tabButtons = document.querySelectorAll('.tab-btn');
const tabContents = document.querySelectorAll('.tab-content');

tabButtons.forEach(button => {
    button.addEventListener('click', () => {
        const tabId = button.getAttribute('data-tab');
        
        // Update active tab button
        tabButtons.forEach(btn => btn.classList.remove('active'));
        button.classList.add('active');
        
        // Show active tab content
        tabContents.forEach(content => {
            content.classList.remove('active');
            if (content.id === tabId) {
                content.classList.add('active');
            }
        });
    });
});

// Fetch Emotion Hierarchy
async function fetchEmotionHierarchy() {
    try {
        const response = await fetch(`${API_BASE_URL}/emotions`);
        const data = await response.json();
        emotionHierarchy = data;
        displayEmotionHierarchy(data);
    } catch (error) {
        console.error('Error fetching emotion hierarchy:', error);
    }
}

// Display Emotion Hierarchy
function displayEmotionHierarchy(hierarchy) {
    let html = '';
    
    // Primary emotions
    html += 'Primary Emotions:\n';
    hierarchy.primary.forEach(emotion => {
        html += `├── ${emotion}\n`;
    });
    
    // Secondary emotions
    html += '\nSecondary Emotions:\n';
    for (const [primary, secondary] of Object.entries(hierarchy.secondary)) {
        html += `├── ${primary}:\n`;
        secondary.forEach((emotion, index) => {
            const prefix = index === secondary.length - 1 ? '└──' : '├──';
            html += `    ${prefix} ${emotion}\n`;
        });
    }
    
    hierarchyDisplay.textContent = html;
}

// Analyze Text
analyzeTextBtn.addEventListener('click', async () => {
    const text = textInput.value.trim();
    
    if (!text) {
        alert('Please enter some text to analyze');
        return;
    }
    
    analyzeTextBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Analyzing...';
    analyzeTextBtn.disabled = true;
    
    try {
        const response = await fetch(`${API_BASE_URL}/predict/text`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ text })
        });
        
        const data = await response.json();
        currentResults = data;
        displayResults(data);
        
    } catch (error) {
        console.error('Error analyzing text:', error);
        alert('Error analyzing text. Please try again.');
    } finally {
        analyzeTextBtn.innerHTML = '<i class="fas fa-brain"></i> Analyze Text';
        analyzeTextBtn.disabled = false;
    }
});

// Analyze Audio
analyzeAudioBtn.addEventListener('click', async () => {
    if (!window.audioBlob) {
        alert('Please record or upload audio first');
        return;
    }
    
    analyzeAudioBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Analyzing...';
    analyzeAudioBtn.disabled = true;
    
    try {
        const formData = new FormData();
        formData.append('audio', window.audioBlob, 'recording.wav');
        
        const response = await fetch(`${API_BASE_URL}/predict/audio`, {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        currentResults = data;
        displayResults(data);
        
    } catch (error) {
        console.error('Error analyzing audio:', error);
        alert('Error analyzing audio. Please try again.');
    } finally {
        analyzeAudioBtn.innerHTML = '<i class="fas fa-brain"></i> Analyze Audio';
        analyzeAudioBtn.disabled = false;
    }
});

// Analyze Both
analyzeBothBtn.addEventListener('click', async () => {
    const text = document.getElementById('combined-text').value.trim();
    const audioBlob = window.bothAudioBlob;
    
    if (!text && !audioBlob) {
        alert('Please enter text or provide audio');
        return;
    }
    
    analyzeBothBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Analyzing...';
    analyzeBothBtn.disabled = true;
    
    try {
        const formData = new FormData();
        if (text) formData.append('text', text);
        if (audioBlob) formData.append('audio', audioBlob, 'recording.wav');
        
        const response = await fetch(`${API_BASE_URL}/predict/both`, {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        currentResults = data;
        displayResults(data);
        
    } catch (error) {
        console.error('Error analyzing combined:', error);
        alert('Error analyzing. Please try again.');
    } finally {
        analyzeBothBtn.innerHTML = '<i class="fas fa-brain"></i> Analyze Combined';
        analyzeBothBtn.disabled = false;
    }
});

// Display Results
function displayResults(data) {
    // Update dominant emotion
    const dominantEmotion = data.dominant_emotion;
    const dominantScore = data.predictions[dominantEmotion];
    
    // Get emoji for emotion
    const emotionEmojis = {
        'happy': '😊', 'joyful': '😂', 'excited': '🤩', 'content': '😌',
        'hopeful': '🤞', 'proud': '😤', 'grateful': '🙏', 'love': '❤️',
        'sad': '😢', 'angry': '😠', 'fearful': '😨', 'anxious': '😰',
        'disgusted': '🤢', 'ashamed': '😳', 'lonely': '😔', 'guilty': '😞',
        'calm': '😌', 'surprised': '😲', 'curious': '🤔', 'bored': '😑'
    };
    
    const emoji = emotionEmojis[dominantEmotion] || '😊';
    
    dominantEmotionBox.innerHTML = `
        <div class="emotion-icon">${emoji}</div>
        <div class="emotion-name">${dominantEmotion.charAt(0).toUpperCase() + dominantEmotion.slice(1)}</div>
        <div class="emotion-score">${(dominantScore * 100).toFixed(1)}%</div>
    `;
    
    // Update emotions table
    updateEmotionsTable(data.predictions);
    
    // Update charts
    updatePrimaryChart(data.primary_emotions);
    updateDetailedChart(data.predictions);
}

// Update Emotions Table
function updateEmotionsTable(predictions) {
    emotionsTable.innerHTML = '';
    
    // Sort emotions by score (descending)
    const sortedEmotions = Object.entries(predictions)
        .sort((a, b) => b[1] - a[1]);
    
    sortedEmotions.forEach(([emotion, score]) => {
        const emotionElement = document.createElement('div');
        emotionElement.className = 'emotion-item';
        emotionElement.innerHTML = `
            <span class="emotion-item-name">${emotion.charAt(0).toUpperCase() + emotion.slice(1)}</span>
            <span class="emotion-item-score">${(score * 100).toFixed(1)}%</span>
        `;
        
        // Color code based on emotion type
        const positiveEmotions = ['happy', 'joyful', 'excited', 'content', 'hopeful', 'proud', 'grateful', 'love'];
        const negativeEmotions = ['sad', 'angry', 'fearful', 'anxious', 'disgusted', 'ashamed', 'lonely', 'guilty'];
        
        if (positiveEmotions.includes(emotion)) {
            emotionElement.style.borderLeftColor = '#28a745';
        } else if (negativeEmotions.includes(emotion)) {
            emotionElement.style.borderLeftColor = '#dc3545';
        } else {
            emotionElement.style.borderLeftColor = '#ffc107';
        }
        
        emotionsTable.appendChild(emotionElement);
    });
}

// Initialize on load
document.addEventListener('DOMContentLoaded', () => {
    fetchEmotionHierarchy();
    
    // Set up file upload listeners
    document.getElementById('upload-audio').addEventListener('click', () => {
        document.getElementById('audio-upload').click();
    });
    
    document.getElementById('both-browse-audio').addEventListener('click', () => {
        document.getElementById('both-upload-audio').click();
    });
    
    // File upload handlers
    document.getElementById('audio-upload').addEventListener('change', handleAudioUpload);
    document.getElementById('both-upload-audio').addEventListener('change', handleBothAudioUpload);
});

// Handle audio upload
function handleAudioUpload(event) {
    const file = event.target.files[0];
    if (file) {
        // Convert to blob for API
        window.audioBlob = new Blob([file], { type: file.type });
        
        // Update UI
        document.getElementById('audio-info').innerHTML = `
            <strong>File uploaded:</strong> ${file.name}<br>
            <strong>Size:</strong> ${(file.size / 1024).toFixed(1)} KB<br>
            <strong>Type:</strong> ${file.type}
        `;
        
        analyzeAudioBtn.disabled = false;
    }
}

function handleBothAudioUpload(event) {
    const file = event.target.files[0];
    if (file) {
        window.bothAudioBlob = new Blob([file], { type: file.type });
        
        document.getElementById('both-audio-info').innerHTML = `
            <strong>File uploaded:</strong> ${file.name}<br>
            <strong>Size:</strong> ${(file.size / 1024).toFixed(1)} KB
        `;
    }
}
