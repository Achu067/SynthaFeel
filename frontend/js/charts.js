// Charts Module

let primaryChart = null;
let detailedChart = null;

// Initialize Primary Emotion Chart (Pie Chart)
function updatePrimaryChart(primaryEmotions) {
    const ctx = document.getElementById('primary-chart').getContext('2d');
    
    // Colors for primary emotions
    const colors = {
        'positive': '#28a745',
        'negative': '#dc3545',
        'neutral': '#ffc107'
    };
    
    // Prepare data
    const labels = Object.keys(primaryEmotions).map(key => 
        key.charAt(0).toUpperCase() + key.slice(1)
    );
    const data = Object.values(primaryEmotions);
    const backgroundColors = Object.keys(primaryEmotions).map(key => colors[key]);
    
    if (primaryChart) {
        primaryChart.destroy();
    }
    
    primaryChart = new Chart(ctx, {
        type: 'pie',
        data: {
            labels: labels,
            datasets: [{
                data: data,
                backgroundColor: backgroundColors,
                borderColor: '#ffffff',
                borderWidth: 2,
                hoverOffset: 15
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        padding: 20,
                        font: {
                            size: 14,
                            weight: 'bold'
                        }
                    }
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            const label = context.label || '';
                            const value = context.raw || 0;
                            return `${label}: ${(value * 100).toFixed(1)}%`;
                        }
                    }
                }
            },
            animation: {
                animateScale: true,
                animateRotate: true
            }
        }
    });
}

// Initialize Detailed Emotion Chart (Bar Chart)
function updateDetailedChart(predictions) {
    const ctx = document.getElementById('detailed-chart').getContext('2d');
    
    // Sort predictions by value (descending)
    const sortedEntries = Object.entries(predictions)
        .sort((a, b) => b[1] - a[1]);
    
    const labels = sortedEntries.map(([emotion]) => 
        emotion.charAt(0).toUpperCase() + emotion.slice(1)
    );
    const data = sortedEntries.map(([, value]) => value * 100); // Convert to percentage
    
    // Color based on emotion type
    const backgroundColors = sortedEntries.map(([emotion]) => {
        const positiveEmotions = ['happy', 'joyful', 'excited', 'content', 'hopeful', 'proud', 'grateful', 'love'];
        const negativeEmotions = ['sad', 'angry', 'fearful', 'anxious', 'disgusted', 'ashamed', 'lonely', 'guilty'];
        
        if (positiveEmotions.includes(emotion)) return '#28a745';
        if (negativeEmotions.includes(emotion)) return '#dc3545';
        return '#ffc107';
    });
    
    if (detailedChart) {
        detailedChart.destroy();
    }
    
    detailedChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Emotion Score (%)',
                data: data,
                backgroundColor: backgroundColors,
                borderColor: '#ffffff',
                borderWidth: 1,
                borderRadius: 5,
                barPercentage: 0.8
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    ticks: {
                        callback: function(value) {
                            return value + '%';
                        },
                        font: {
                            size: 12,
                            weight: 'bold'
                        }
                    },
                    grid: {
                        display: true,
                        color: 'rgba(0, 0, 0, 0.05)'
                    }
                },
                x: {
                    ticks: {
                        font: {
                            size: 11
                        },
                        maxRotation: 45
                    },
                    grid: {
                        display: false
                    }
                }
            },
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            return `${context.label}: ${context.raw.toFixed(1)}%`;
                        }
                    }
                }
            },
            animation: {
                duration: 1000,
                easing: 'easeOutQuart'
            }
        }
    });
}

// Export Charts for Screenshot
function exportCharts() {
    const chartsContainer = document.querySelector('.results-container');
    
    html2canvas(chartsContainer).then(canvas => {
        const link = document.createElement('a');
        link.download = 'emotion-analysis-results.png';
        link.href = canvas.toDataURL('image/png');
        link.click();
    });
}
