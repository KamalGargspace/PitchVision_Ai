import React, { useMemo } from 'react';
import { ArrowRight, Play } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { MetricsPayload, ModelAnalytics, PageId } from '@/types/api';
import { Badge, Button, Card, Skeleton, formatPercent } from '@/components/ui/Primitives';

interface DashboardPageProps {
  metrics: MetricsPayload | null;
  loading: boolean;
  onNavigate: (page: PageId) => void;
}

const MODEL_COLORS = [
  '#10B981',
  '#38BDF8',
  '#F59E0B',
  '#A78BFA',
  '#FB7185',
  '#2DD4BF',
  '#F97316',
  '#94A3B8',
];

const SimpleTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-lg border border-white/15 bg-[#121821] px-3 py-2 text-xs shadow-lg">
      <div className="mb-1 font-medium text-white">{label}</div>
      {payload.map((entry: any) => (
        <div key={entry.name} className="flex items-center justify-between gap-4 py-0.5 text-slate-300">
          <span>{entry.name}</span>
          <span className="font-mono font-medium text-white">
            {typeof entry.value === 'number'
              ? `${(entry.value * 100).toFixed(1)}%`
              : entry.value}
          </span>
        </div>
      ))}
    </div>
  );
};

const SimpleModelCard: React.FC<{
  model: ModelAnalytics;
  colorIndex: number;
}> = ({ model, colorIndex }) => {
  const tm = model.test_metrics;
  const variant = (['green', 'blue', 'yellow', 'default'] as const)[colorIndex % 4];

  return (
    <Card className="p-5">
      <div className="flex items-start justify-between gap-2">
        <div>
          <h3 className="text-base font-semibold text-white">{model.name}</h3>
          <p className="mt-0.5 text-xs text-slate-400">{model.architecture}</p>
        </div>
        <Badge variant={variant}>
          {model.runtime?.loaded ? 'Ready' : model.checkpoint_exists ? 'Trained' : 'Stats Only'}
        </Badge>
      </div>

      <div className="mt-4 grid grid-cols-2 gap-3 border-t border-white/10 pt-4 text-sm">
        <div>
          <div className="text-xs text-slate-400">Action Accuracy</div>
          <div className="mt-0.5 text-lg font-semibold text-white tabular-nums">
            {formatPercent(tm.action_accuracy, 1)}
          </div>
        </div>
        <div>
          <div className="text-xs text-slate-400">Severity Accuracy</div>
          <div className="mt-0.5 text-lg font-semibold text-white tabular-nums">
            {formatPercent(tm.severity_accuracy, 1)}
          </div>
        </div>
        <div>
          <div className="text-xs text-slate-400">Combined Balanced Acc</div>
          <div className="mt-0.5 font-medium text-emerald-400 tabular-nums">
            {formatPercent(model.combined_balanced_accuracy, 1)}
          </div>
        </div>
        <div>
          <div className="text-xs text-slate-400">Action Balanced Acc</div>
          <div className="mt-0.5 font-medium text-slate-200 tabular-nums">
            {formatPercent(tm.action_balanced_accuracy, 1)}
          </div>
        </div>
      </div>

      <div className="mt-4 border-t border-white/10 pt-3 text-xs text-slate-400">
        {model.training_summary.total_epochs} epochs trained &middot; Best checkpoint at epoch{' '}
        {model.runtime?.checkpoint_epoch ?? model.training_summary.best_epoch}
      </div>
    </Card>
  );
};

export const DashboardPage: React.FC<DashboardPageProps> = ({
  metrics,
  loading,
  onNavigate,
}) => {
  const modelList = useMemo(() => {
    if (!metrics) return [];
    return metrics.model_order.map((id) => metrics.models[id]).filter(Boolean);
  }, [metrics]);

  const barData = useMemo(() => {
    return modelList.map((m) => ({
      name: m.name,
      'Action Acc': m.test_metrics.action_accuracy ?? 0,
      'Severity Acc': m.test_metrics.severity_accuracy ?? 0,
      'Combined Bal': m.combined_balanced_accuracy ?? 0,
    }));
  }, [modelList]);

  const epochHistory = useMemo(() => {
    if (!modelList.length) return [];
    const maxEpochs = Math.max(...modelList.map((m) => m.history.length));
    return Array.from({ length: maxEpochs }, (_, idx) => {
      const point: Record<string, any> = { epoch: `E${idx + 1}` };
      modelList.forEach((m) => {
        const row = m.history[idx];
        const val = row?.valid_action_bal_acc ?? row?.valid_action_acc;
        if (val !== undefined) {
          point[m.name] = val;
        }
      });
      return point;
    });
  }, [modelList]);

  if (loading || !metrics || !modelList.length) {
    return (
      <div className="space-y-6">
        <Skeleton className="h-44" />
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-4">
          {Array.from({ length: 4 }).map((_, i) => (
            <Skeleton key={i} className="h-24" />
          ))}
        </div>
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <Skeleton className="h-64" />
          <Skeleton className="h-64" />
        </div>
      </div>
    );
  }

  const bestValAcc = Math.max(...modelList.map((m) => m.training_summary.best_valid_action_acc ?? 0));
  const bestTestAction = Math.max(...modelList.map((m) => m.test_metrics.action_accuracy ?? 0));
  const bestTestSeverity = Math.max(...modelList.map((m) => m.test_metrics.severity_accuracy ?? 0));

  return (
    <div className="space-y-6">
      {/* Simple Hero Banner with Football Pitch Visual */}
      <Card className="overflow-hidden bg-gradient-to-r from-[#10241B] via-[#101C19] to-[#121821] p-6 sm:p-8">
        <div className="flex flex-col items-start justify-between gap-6 md:flex-row md:items-center">
          <div className="max-w-xl">
            <h2 className="text-2xl font-bold text-white sm:text-3xl">
              AI-Powered Football Foul Detection
            </h2>
            <p className="mt-2 text-sm text-slate-300">
              Upload 2–3 camera angles of a football incident to classify foul type and referee card
              severity across {modelList.length} trained deep learning models.
            </p>
            <div className="mt-5 flex flex-wrap gap-3">
              <Button onClick={() => onNavigate('analyze')}>
                <Play className="h-4 w-4 fill-current" />
                Analyze a Match
              </Button>
              <Button variant="secondary" onClick={() => onNavigate('comparison')}>
                Explore Models
                <ArrowRight className="h-4 w-4" />
              </Button>
            </div>
          </div>

          <div className="hidden md:flex shrink-0 items-center justify-center rounded-xl border border-emerald-500/20 bg-[#0B1912] p-3">
            <svg viewBox="0 0 240 140" className="h-32 w-56" fill="none" aria-hidden="true">
              <rect x="4" y="4" width="232" height="132" rx="8" fill="#0E2419" stroke="#34D399" strokeOpacity="0.45" strokeWidth="1.5" />
              <rect x="40" y="5" width="38" height="130" fill="#122E20" fillOpacity="0.6" />
              <rect x="118" y="5" width="38" height="130" fill="#122E20" fillOpacity="0.6" />
              <rect x="196" y="5" width="38" height="130" fill="#122E20" fillOpacity="0.6" />
              <rect x="10" y="10" width="220" height="120" rx="3" stroke="#6EE7B7" strokeOpacity="0.55" strokeWidth="1.2" />
              <line x1="120" y1="10" x2="120" y2="130" stroke="#6EE7B7" strokeOpacity="0.55" strokeWidth="1.2" />
              <circle cx="120" cy="70" r="22" stroke="#6EE7B7" strokeOpacity="0.55" strokeWidth="1.2" />
              <circle cx="120" cy="70" r="2.2" fill="#34D399" />
              <rect x="10" y="36" width="34" height="68" stroke="#6EE7B7" strokeOpacity="0.55" strokeWidth="1.2" />
              <rect x="10" y="52" width="14" height="36" stroke="#6EE7B7" strokeOpacity="0.55" strokeWidth="1.2" />
              <rect x="196" y="36" width="34" height="68" stroke="#6EE7B7" strokeOpacity="0.55" strokeWidth="1.2" />
              <rect x="216" y="52" width="14" height="36" stroke="#6EE7B7" strokeOpacity="0.55" strokeWidth="1.2" />
              <circle cx="120" cy="70" r="8" fill="#0B1912" stroke="#F8FAFC" strokeWidth="1.3" />
              <polygon points="120,65.5 124,68.4 122.5,73 117.5,73 116,68.4" fill="#34D399" />
              <g transform="translate(180, 18)">
                <rect x="0" y="2" width="12" height="17" rx="2" fill="#FACC15" transform="rotate(-8 6 10)" />
                <rect x="9" y="0" width="12" height="17" rx="2" fill="#EF4444" transform="rotate(8 15 8)" />
              </g>
            </svg>
          </div>
        </div>
      </Card>

      {/* 4 Clean KPI Cards */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Card className="p-4">
          <div className="text-xs text-slate-400">Trained Models</div>
          <div className="mt-1 text-2xl font-bold text-white tabular-nums">{modelList.length}</div>
          <div className="mt-1 text-xs text-slate-500">Multi-view architectures</div>
        </Card>

        <Card className="p-4">
          <div className="text-xs text-slate-400">Best Val Action Acc</div>
          <div className="mt-1 text-2xl font-bold text-white tabular-nums">
            {formatPercent(bestValAcc, 1)}
          </div>
          <div className="mt-1 text-xs text-slate-500">Across 15 epochs</div>
        </Card>

        <Card className="p-4">
          <div className="text-xs text-slate-400">Best Test Action Acc</div>
          <div className="mt-1 text-2xl font-bold text-emerald-400 tabular-nums">
            {formatPercent(bestTestAction, 1)}
          </div>
          <div className="mt-1 text-xs text-slate-500">
            {metrics.dataset_info.test_samples ?? 251} test clips
          </div>
        </Card>

        <Card className="p-4">
          <div className="text-xs text-slate-400">Best Test Severity Acc</div>
          <div className="mt-1 text-2xl font-bold text-white tabular-nums">
            {formatPercent(bestTestSeverity, 1)}
          </div>
          <div className="mt-1 text-xs text-slate-500">4 card/offence classes</div>
        </Card>
      </div>

      {/* Model Overview Cards (2x2 Grid for 4 models) */}
      <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
        {modelList.map((model, idx) => (
          <SimpleModelCard key={model.id} model={model} colorIndex={idx} />
        ))}
      </div>

      {/* 2 Clean Charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card className="p-5">
          <h3 className="text-sm font-semibold text-white">Test Performance Across Models</h3>
          <p className="mb-4 text-xs text-slate-400">
            Action accuracy, severity accuracy, and combined balanced score
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={barData} margin={{ top: 5, right: 10, left: -15, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                <XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} />
                <YAxis
                  domain={[0, 0.75]}
                  tickFormatter={(v) => `${Math.round(v * 100)}%`}
                  tick={{ fill: '#94a3b8', fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip content={<SimpleTooltip />} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="Action Acc" fill="#10B981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Severity Acc" fill="#38BDF8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Combined Bal" fill="#F59E0B" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-5">
          <h3 className="text-sm font-semibold text-white">Validation Action Balanced Acc Over Epochs</h3>
          <p className="mb-4 text-xs text-slate-400">15-epoch learning trajectories across all {modelList.length} models</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={epochHistory} margin={{ top: 5, right: 10, left: -15, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                <XAxis dataKey="epoch" tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} />
                <YAxis
                  domain={[0.1, 0.5]}
                  tickFormatter={(v) => `${Math.round(v * 100)}%`}
                  tick={{ fill: '#94a3b8', fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip content={<SimpleTooltip />} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                {modelList.map((m, idx) => (
                  <Line
                    key={m.id}
                    type="monotone"
                    dataKey={m.name}
                    stroke={MODEL_COLORS[idx % MODEL_COLORS.length]}
                    strokeWidth={2}
                    dot={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>
    </div>
  );
};
