import React, { useState, useEffect } from 'react';
import DatasetUpload from './components/DatasetUpload';
import PreprocessingSummary from './components/PreprocessingSummary';
import ModelComparison from './components/ModelComparison';
import ExperimentMatrix from './components/ExperimentMatrix';
import VisualizationGallery from './components/VisualizationGallery';
import PredictionPanel from './components/PredictionPanel';
import ReportDownload from './components/ReportDownload';

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [datasetInfo, setDatasetInfo] = useState(null);
  const [modelResults, setModelResults] = useState(null);
  const [experiments, setExperiments] = useState([]);
  const [graphs, setGraphs] = useState({});

  useEffect(() => {
    fetch('/api/dataset/info')
      .then(res => res.json())
      .then(data => setDatasetInfo(data))
      .catch(console.error);
  }, []);

  return (
    <div className="app-container" style={{ display: 'flex', minHeight: '100vh', background: '#090d16', color: '#f8fafc' }}>
      <aside style={{ width: '280px', padding: '24px', background: 'rgba(15,23,42,0.9)', borderRight: '1px solid rgba(255,255,255,0.08)' }}>
        <h2 style={{ color: '#38bdf8', marginBottom: '24px' }}>MLOps Platform</h2>
        <nav style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
          {['dashboard', 'preprocessing', 'training', 'experiments', 'visualizations', 'prediction', 'reports'].map(tab => (
            <button key={tab} onClick={() => setActiveTab(tab)} style={{
              padding: '12px', borderRadius: '8px', border: 'none', textAlign: 'left',
              background: activeTab === tab ? 'rgba(56,189,248,0.15)' : 'transparent',
              color: activeTab === tab ? '#38bdf8' : '#94a3b8', cursor: 'pointer'
            }}>
              {tab.toUpperCase()}
            </button>
          ))}
        </nav>
      </aside>

      <main style={{ flex: 1, padding: '32px' }}>
        <header style={{ marginBottom: '32px' }}>
          <h1 style={{ fontSize: '28px', fontWeight: 'bold' }}>AI Operations Dashboard</h1>
          <p style={{ color: '#94a3b8' }}>Software Defect Prediction & Automated Machine Learning Engine</p>
        </header>

        {activeTab === 'dashboard' && <ModelComparison results={modelResults} />}
        {activeTab === 'preprocessing' && <PreprocessingSummary info={datasetInfo} />}
        {activeTab === 'training' && <DatasetUpload setModelResults={setModelResults} setGraphs={setGraphs} />}
        {activeTab === 'experiments' && <ExperimentMatrix experiments={experiments} setExperiments={setExperiments} />}
        {activeTab === 'visualizations' && <VisualizationGallery graphs={graphs} />}
        {activeTab === 'prediction' && <PredictionPanel datasetInfo={datasetInfo} />}
        {activeTab === 'reports' && <ReportDownload />}
      </main>
    </div>
  );
}
