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
              ? entry.value <= 1.05 && !String(entry.name).toLowerCase().includes('loss')
                ? `${(entry.value * 100).toFixed(1)}%`
                : entry.value.toFixed(3)
              : entry.value}
          </span>
        </div>
      ))}
    </div>
  );
};

const SimpleModelCard: React.FC<{
  model: ModelAnalytics;
  badgeVariant: 'green' | 'blue';
}> = ({ model, badgeVariant }) => {
  const tm = model.test_metrics;
  const cs = model.classification_summary;

  return (
    <Card className="p-5">
      <div className="flex items-start justify-between gap-2">
        <div>
          <h3 className="text-base font-semibold text-white">{model.name}</h3>
          <p className="mt-0.5 text-xs text-slate-400">{model.architecture}</p>
        </div>
        <Badge variant={badgeVariant}>
          {model.runtime?.loaded ? 'Ready' : 'Trained'}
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
          <div className="text-xs text-slate-400">Action Macro F1</div>
          <div className="mt-0.5 font-medium text-slate-200 tabular-nums">
            {formatPercent(tm.action_f1_macro, 1)}
          </div>
        </div>
        <div>
          <div className="text-xs text-slate-400">Action Precision / Recall</div>
          <div className="mt-0.5 font-medium text-slate-200 tabular-nums">
            {formatPercent(cs.action_macro_precision, 0)} / {formatPercent(cs.action_macro_recall, 0)}
          </div>
        </div>
      </div>

      <div className="mt-4 border-t border-white/10 pt-3 text-xs text-slate-400">
        {model.training_summary.total_epochs} epochs trained &middot; Best checkpoint at epoch{' '}
        {model.training_summary.best_epoch}
      </div>
    </Card>
  );
};

export const DashboardPage: React.FC<DashboardPageProps> = ({
  metrics,
  loading,
  onNavigate,
}) => {
  const mvit = metrics?.models.mvit_v2_s;
  const unif = metrics?.models.uniformerv2_b16;

  const lossHistory = useMemo(() => {
    if (!mvit || !unif) return [];
    return mvit.history.map((row, idx) => ({
      epoch: `E${row.epoch}`,
      'MViT Val Loss': row.valid_loss,
      'UniFormerV2 Val Loss': unif.history[idx]?.valid_loss,
      'MViT Action Acc': row.valid_action_acc,
      'UniFormerV2 Action Acc': unif.history[idx]?.valid_action_acc,
    }));
  }, [mvit, unif]);

  const barData = useMemo(() => {
    if (!mvit || !unif) return [];
    return [
      {
        metric: 'Action Acc',
        'MViT-v2-S': mvit.test_metrics.action_accuracy,
        'UniFormerV2-B16': unif.test_metrics.action_accuracy,
      },
      {
        metric: 'Action F1',
        'MViT-v2-S': mvit.test_metrics.action_f1_macro,
        'UniFormerV2-B16': unif.test_metrics.action_f1_macro,
      },
      {
        metric: 'Severity Acc',
        'MViT-v2-S': mvit.test_metrics.severity_accuracy,
        'UniFormerV2-B16': unif.test_metrics.severity_accuracy,
      },
      {
        metric: 'Severity F1',
        'MViT-v2-S': mvit.test_metrics.severity_f1_macro,
        'UniFormerV2-B16': unif.test_metrics.severity_f1_macro,
      },
    ];
  }, [mvit, unif]);

  if (loading || !metrics || !mvit || !unif) {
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

  const bestValAcc = Math.max(
    mvit.training_summary.best_valid_action_acc,
    unif.training_summary.best_valid_action_acc
  );
  const bestTestAcc = Math.max(
    mvit.test_metrics.action_accuracy,
    unif.test_metrics.action_accuracy
  );

  return (
    <div className="space-y-6">
      {/* Simple Hero Banner with Clean Football Pitch Visual */}
      <Card className="overflow-hidden bg-gradient-to-r from-[#10241B] via-[#101C19] to-[#121821] p-6 sm:p-8">
        <div className="flex flex-col items-start justify-between gap-6 md:flex-row md:items-center">
          <div className="max-w-xl">
            <h2 className="text-2xl font-bold text-white sm:text-3xl">
              AI-Powered Football Foul Detection
            </h2>
            <p className="mt-2 text-sm text-slate-300">
              Upload a football match video to classify foul type and referee severity using our
              trained MViT-v2-S and UniFormerV2-B16 deep learning models.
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

          {/* Clean Football Pitch & Referee Cards Visual */}
          <div className="hidden md:flex shrink-0 items-center justify-center rounded-xl border border-emerald-500/20 bg-[#0B1912] p-3">
            <svg viewBox="0 0 240 140" className="h-32 w-56" fill="none" aria-hidden="true">
              {/* Turf stripes */}
              <rect x="4" y="4" width="232" height="132" rx="8" fill="#0E2419" stroke="#34D399" strokeOpacity="0.45" strokeWidth="1.5" />
              <rect x="40" y="5" width="38" height="130" fill="#122E20" fillOpacity="0.6" />
              <rect x="118" y="5" width="38" height="130" fill="#122E20" fillOpacity="0.6" />
              <rect x="196" y="5" width="38" height="130" fill="#122E20" fillOpacity="0.6" />
              {/* Pitch lines */}
              <rect x="10" y="10" width="220" height="120" rx="3" stroke="#6EE7B7" strokeOpacity="0.55" strokeWidth="1.2" />
              <line x1="120" y1="10" x2="120" y2="130" stroke="#6EE7B7" strokeOpacity="0.55" strokeWidth="1.2" />
              <circle cx="120" cy="70" r="22" stroke="#6EE7B7" strokeOpacity="0.55" strokeWidth="1.2" />
              <circle cx="120" cy="70" r="2.2" fill="#34D399" />
              {/* Penalty boxes */}
              <rect x="10" y="36" width="34" height="68" stroke="#6EE7B7" strokeOpacity="0.55" strokeWidth="1.2" />
              <rect x="10" y="52" width="14" height="36" stroke="#6EE7B7" strokeOpacity="0.55" strokeWidth="1.2" />
              <rect x="196" y="36" width="34" height="68" stroke="#6EE7B7" strokeOpacity="0.55" strokeWidth="1.2" />
              <rect x="216" y="52" width="14" height="36" stroke="#6EE7B7" strokeOpacity="0.55" strokeWidth="1.2" />
              {/* Football icon in center */}
              <circle cx="120" cy="70" r="8" fill="#0B1912" stroke="#F8FAFC" strokeWidth="1.3" />
              <polygon points="120,65.5 124,68.4 122.5,73 117.5,73 116,68.4" fill="#34D399" />
              {/* Subtle Yellow & Red VAR Card badge */}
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
          <div className="text-xs text-slate-400">Training Epochs</div>
          <div className="mt-1 text-2xl font-bold text-white tabular-nums">
            {mvit.training_summary.total_epochs}
          </div>
          <div className="mt-1 text-xs text-slate-500">Per model</div>
        </Card>

        <Card className="p-4">
          <div className="text-xs text-slate-400">Best Val Accuracy</div>
          <div className="mt-1 text-2xl font-bold text-white tabular-nums">
            {formatPercent(bestValAcc, 1)}
          </div>
          <div className="mt-1 text-xs text-slate-500">Action classification</div>
        </Card>

        <Card className="p-4">
          <div className="text-xs text-slate-400">Best Test Accuracy</div>
          <div className="mt-1 text-2xl font-bold text-emerald-400 tabular-nums">
            {formatPercent(bestTestAcc, 1)}
          </div>
          <div className="mt-1 text-xs text-slate-500">
            {metrics.dataset_info.test_samples ?? 251} test clips
          </div>
        </Card>

        <Card className="p-4">
          <div className="text-xs text-slate-400">Trained Models</div>
          <div className="mt-1 text-2xl font-bold text-white tabular-nums">2</div>
          <div className="mt-1 text-xs text-slate-500">MViT-v2-S &amp; UniFormerV2</div>
        </Card>
      </div>

      {/* 2 Clean Model Overview Cards */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <SimpleModelCard model={mvit} badgeVariant="green" />
        <SimpleModelCard model={unif} badgeVariant="blue" />
      </div>

      {/* 2 Clean Charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card className="p-5">
          <h3 className="text-sm font-semibold text-white">Test Performance Comparison</h3>
          <p className="mb-4 text-xs text-slate-400">Accuracy and Macro F1 on the test split</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={barData} margin={{ top: 5, right: 10, left: -15, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                <XAxis dataKey="metric" tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} />
                <YAxis
                  domain={[0, 0.7]}
                  tickFormatter={(v) => `${Math.round(v * 100)}%`}
                  tick={{ fill: '#94a3b8', fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip content={<SimpleTooltip />} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="MViT-v2-S" fill="#10B981" radius={[5, 5, 0, 0]} />
                <Bar dataKey="UniFormerV2-B16" fill="#38BDF8" radius={[5, 5, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-5">
          <h3 className="text-sm font-semibold text-white">Validation Loss Over Epochs</h3>
          <p className="mb-4 text-xs text-slate-400">15-epoch convergence from history.csv</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={lossHistory} margin={{ top: 5, right: 10, left: -10, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                <XAxis dataKey="epoch" tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} />
                <YAxis domain={['auto', 'auto']} tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} />
                <Tooltip content={<SimpleTooltip />} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line type="monotone" dataKey="MViT Val Loss" stroke="#10B981" strokeWidth={2} />
                <Line type="monotone" dataKey="UniFormerV2 Val Loss" stroke="#38BDF8" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>
    </div>
  );
};
