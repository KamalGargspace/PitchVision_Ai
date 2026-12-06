import { useCallback, useEffect, useState } from 'react';
import { AlertTriangle, RefreshCw } from 'lucide-react';
import { api } from '@/services/api';
import type {
  HealthResponse,
  MetricsPayload,
  ModelsRegistryResponse,
  PageId,
  PredictionHistoryEntry,
} from '@/types/api';
import { AppShell } from '@/components/layout/AppShell';
import { Button, Card, ToastContainer, type ToastMessage } from '@/components/ui/Primitives';
import { DashboardPage } from '@/pages/DashboardPage';
import { AnalyzeMatchPage } from '@/pages/AnalyzeMatchPage';
import { ModelComparisonPage } from '@/pages/ModelComparisonPage';
import { TrainingAnalyticsPage } from '@/pages/TrainingAnalyticsPage';
import { PredictionHistoryPage } from '@/pages/PredictionHistoryPage';
import { AboutProjectPage } from '@/pages/AboutProjectPage';

export function App() {
  const [activePage, setActivePage] = useState<PageId>('dashboard');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [modelsRegistry, setModelsRegistry] = useState<ModelsRegistryResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsPayload | null>(null);
  const [metricsLoading, setMetricsLoading] = useState(true);
  const [historyEntries, setHistoryEntries] = useState<PredictionHistoryEntry[]>([]);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [toasts, setToasts] = useState<ToastMessage[]>([]);

  const notify = useCallback(
    (type: ToastMessage['type'], title: string, description?: string) => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      setToasts((prev) => [...prev, { id, type, title, description }]);
      setTimeout(() => {
        setToasts((prev) => prev.filter((t) => t.id !== id));
      }, 4500);
    },
    []
  );

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const loadHistory = useCallback(async () => {
    try {
      setHistoryLoading(true);
      const data = await api.getPredictions();
      setHistoryEntries(data.items);
    } catch {
      // handled by health status
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  const loadBootstrap = useCallback(async () => {
    setHealthLoading(true);
    setMetricsLoading(true);
    setBackendError(null);
    try {
      const [h, mReg, mData, pData] = await Promise.all([
        api.getHealth(),
        api.getModels(),
        api.getMetrics(),
        api.getPredictions(),
      ]);
      setHealth(h);
      setModelsRegistry(mReg);
      setMetrics(mData);
      setHistoryEntries(pData.items);
      setHistoryLoading(false);
    } catch (err: any) {
      setHealth(null);
      setBackendError(
        err?.message || 'Unable to connect to the FastAPI backend on port 8001.'
      );
    } finally {
      setHealthLoading(false);
      setMetricsLoading(false);
    }
  }, []);

  useEffect(() => {
    loadBootstrap();
  }, [loadBootstrap]);

  const handleDeletePrediction = async (id: string) => {
    try {
      await api.deletePrediction(id);
      setHistoryEntries((prev) => prev.filter((e) => e.id !== id));
      notify('info', 'Prediction Deleted', 'Removed entry from prediction history.');
    } catch (err: any) {
      notify('error', 'Delete Failed', err?.message || 'Could not remove prediction.');
    }
  };

  return (
    <AppShell
      activePage={activePage}
      onNavigate={setActivePage}
      health={health}
      healthLoading={healthLoading}
    >
      {backendError && (
        <Card className="mb-6 border-rose-500/35 bg-rose-950/20 p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-start gap-3">
              <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-400" />
              <div>
                <h3 className="text-sm font-semibold text-white">
                  Backend Connection Unavailable
                </h3>
                <p className="mt-0.5 text-xs text-rose-200/80">
                  {backendError} Start the FastAPI server (`uvicorn main:app --port 8001`) inside{' '}
                  <code className="font-mono">backend/</code> and retry.
                </p>
              </div>
            </div>
            <Button size="sm" variant="secondary" onClick={loadBootstrap}>
              <RefreshCw className="h-3.5 w-3.5" />
              Retry
            </Button>
          </div>
        </Card>
      )}

      {activePage === 'dashboard' && (
        <DashboardPage
          metrics={metrics}
          loading={metricsLoading}
          onNavigate={setActivePage}
        />
      )}
      {activePage === 'analyze' && (
        <AnalyzeMatchPage
          modelsRegistry={modelsRegistry}
          backendOnline={health?.status === 'ok'}
          onAnalysisComplete={loadHistory}
          notify={notify}
        />
      )}
      {activePage === 'comparison' && (
        <ModelComparisonPage metrics={metrics} loading={metricsLoading} />
      )}
      {activePage === 'analytics' && (
        <TrainingAnalyticsPage metrics={metrics} loading={metricsLoading} />
      )}
      {activePage === 'history' && (
        <PredictionHistoryPage
          entries={historyEntries}
          loading={historyLoading}
          onDelete={handleDeletePrediction}
          onNavigate={setActivePage}
        />
      )}
      {activePage === 'about' && (
        <AboutProjectPage metrics={metrics} onNavigate={setActivePage} />
      )}

      <ToastContainer toasts={toasts} onDismiss={dismissToast} />
    </AppShell>
  );
}

export default App;
