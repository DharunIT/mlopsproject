// Main App Controller
document.addEventListener("DOMContentLoaded", () => {
    lucide.createIcons();
    loadDatasetInfo();
    startLogPolling();
});

let currentDatasetSummary = null;

function switchTab(tabId) {
    document.querySelectorAll('.nav-item').forEach(item => item.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach(panel => panel.classList.remove('active'));

    const activeItem = Array.from(document.querySelectorAll('.nav-item')).find(el => el.getAttribute('onclick').includes(tabId));
    if (activeItem) activeItem.classList.add('active');

    const panel = document.getElementById(`panel-${tabId}`);
    if (panel) panel.classList.add('active');

    const titles = {
        'dashboard': 'Software Defect Operations Platform',
        'preprocessing': 'Data Preprocessing Engine',
        'training': 'Machine Learning Model Training',
        'experiments': 'Automated 5-Stage Experiments',
        'visualizations': 'Performance Diagnostic Charts',
        'prediction': 'Real-Time Defect Prediction Panel',
        'reports': 'Executive Reports & Model Artifacts'
    };

    document.getElementById('tab-title').innerText = titles[tabId] || 'MLOps Platform';
}

async function loadDatasetInfo() {
    try {
        const res = await fetch('/api/dataset/info');
        const data = await res.json();
        currentDatasetSummary = data;

        document.getElementById('stat-rows').innerText = data.num_rows.toLocaleString();
        document.getElementById('stat-cols').innerText = data.num_cols;
        document.getElementById('stat-target').innerText = `Target: ${data.target_column}`;
        
        renderPredictionForm(data.feature_names, data.target_column);
    } catch (err) {
        console.error("Failed to load dataset info", err);
    }
}

function startLogPolling() {
    setInterval(async () => {
        try {
            const res = await fetch('/api/logs');
            const data = await res.json();
            const consoleEl = document.getElementById('log-console');
            consoleEl.innerHTML = data.logs.map(log => 
                `<div class="log-line ${log.level}">[${log.timestamp}] ${log.message}</div>`
            ).join('');
            consoleEl.scrollTop = consoleEl.scrollHeight;
        } catch (e) {}
    }, 2000);
}

async function runPreprocessing() {
    updateProgress(25);
    const scaling = document.getElementById('select-scaling').value;
    const outliers = document.getElementById('select-outliers').value;
    const k_features = document.getElementById('input-kfeatures').value ? parseInt(document.getElementById('input-kfeatures').value) : null;

    try {
        const res = await fetch('/api/preprocess', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({scaling, outliers, k_features})
        });
        const data = await res.json();
        updateProgress(100);

        const summaryHtml = `
            <div class="glass-card" style="margin-top: 16px;">
                <h4 style="color: var(--primary); margin-bottom: 12px;">Preprocessing Results Summary</h4>
                <div style="display: flex; gap: 32px; font-size: 14px;">
                    <div><b>Original Rows:</b> ${data.before.num_rows} → <b>Final Rows:</b> ${data.after.num_rows}</div>
                    <div><b>Outliers Removed:</b> ${data.after.outliers_removed || 0}</div>
                    <div><b>Duplicates Removed:</b> ${data.after.duplicates_removed || 0}</div>
                    <div><b>Features Kept:</b> ${data.after.num_cols - 1}</div>
                </div>
            </div>
        `;
        document.getElementById('div-prep-summary').innerHTML = summaryHtml;
    } catch (e) {
        updateProgress(0);
    }
}

async function runModelTraining() {
    updateProgress(30);
    try {
        const res = await fetch('/api/train', {method: 'POST'});
        const data = await res.json();
        updateProgress(100);

        document.getElementById('stat-best-model').innerText = data.best_model;
        const bestMetrics = data.results.find(r => r.model === data.best_model);
        if (bestMetrics) {
            document.getElementById('stat-best-score').innerText = `Accuracy: ${bestMetrics.accuracy}% | F1: ${bestMetrics.f1_score}%`;
        }

        renderModelComparisonTable(data.results, data.best_model);
        renderVisualizations(data.graphs);
    } catch (e) {
        updateProgress(0);
    }
}

function renderModelComparisonTable(results, bestModel) {
    const tbody = document.getElementById('tbody-models');
    tbody.innerHTML = results.map(r => `
        <tr ${r.model === bestModel ? 'style="background: rgba(56, 189, 248, 0.08); font-weight: 600;"' : ''}>
            <td>${r.model}</td>
            <td>${r.accuracy}%</td>
            <td>${r.precision}%</td>
            <td>${r.recall}%</td>
            <td>${r.f1_score}%</td>
            <td>${r.roc_auc}</td>
            <td>${r.model === bestModel ? '<span class="badge-highlight">BEST PERFORMER ★</span>' : 'Evaluated'}</td>
        </tr>
    `).join('');
}

async function runHyperparameterTuning() {
    updateProgress(50);
    try {
        const res = await fetch('/api/tune', {method: 'POST'});
        const data = await res.json();
        updateProgress(100);

        document.getElementById('div-tuning-output').style.display = 'block';
        document.getElementById('pre-tuning-json').innerText = JSON.stringify(data, null, 2);
    } catch (e) {
        updateProgress(0);
    }
}

async function runExperiments() {
    updateProgress(20);
    try {
        const res = await fetch('/api/experiments', {method: 'POST'});
        const data = await res.json();
        updateProgress(100);

        const tbody = document.getElementById('tbody-experiments');
        tbody.innerHTML = data.experiments.map(exp => `
            <tr>
                <td><b style="color: var(--primary);">${exp.experiment_id}</b></td>
                <td>${exp.name}</td>
                <td><span class="badge-highlight">${exp.best_model}</span></td>
                <td style="color: var(--text-muted);">${exp.description}</td>
            </tr>
        `).join('');
    } catch (e) {
        updateProgress(0);
    }
}

function renderVisualizations(graphs) {
    const container = document.getElementById('charts-container');
    if (!graphs) return;

    container.innerHTML = Object.entries(graphs).map(([key, base64]) => `
        <div class="glass-card chart-card">
            <h4 style="font-size: 14px; text-transform: capitalize; color: var(--primary);">${key.replace('_', ' ')}</h4>
            <img src="data:image/png;base64,${base64}" alt="${key}">
        </div>
    `).join('');
}

function renderPredictionForm(features, targetCol) {
    const container = document.getElementById('div-prediction-inputs');
    const filtered = features.filter(f => f !== targetCol);

    container.innerHTML = filtered.map(f => `
        <div>
            <label style="font-size: 11px; color: var(--text-muted); text-transform: uppercase;">${f.replace('_', ' ')}</label>
            <input type="number" step="any" id="input-pred-${f}" placeholder="Enter value..." style="width: 100%; padding: 8px 12px; border-radius: 8px; background: #0f172a; color: #fff; border: 1px solid var(--border-color); margin-top: 4px;">
        </div>
    `).join('');
}

async function runSinglePrediction() {
    if (!currentDatasetSummary) return;
    const features = currentDatasetSummary.feature_names.filter(f => f !== currentDatasetSummary.target_column);
    const inputs = {};
    features.forEach(f => {
        const val = document.getElementById(`input-pred-${f}`).value;
        inputs[f] = val ? parseFloat(val) : 0;
    });

    try {
        const res = await fetch('/api/predict', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({inputs})
        });
        const data = await res.json();
        
        const outcomeDiv = document.getElementById('div-prediction-result');
        outcomeDiv.style.display = 'block';

        const pred = data.predictions[0];
        const isDefect = pred.prediction === 1;

        document.getElementById('txt-pred-outcome').innerHTML = isDefect 
            ? `<span style="color: var(--accent-rose);">DEFECT DETECTED (High Risk)</span>` 
            : `<span style="color: var(--accent-emerald);">NO DEFECT DETECTED (Clean Code)</span>`;
            
        document.getElementById('txt-pred-confidence').innerText = pred.confidence_score 
            ? `Prediction Confidence Score: ${pred.confidence_score}%`
            : `Model: ${data.best_model}`;

        document.getElementById('btn-download-preds').style.display = 'inline-flex';
    } catch (e) {
        console.error(e);
    }
}

function updateProgress(percent) {
    document.getElementById('progress-bar').style.width = `${percent}%`;
}
