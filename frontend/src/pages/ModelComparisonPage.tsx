import React, { useMemo, useState } from 'react';
import { CheckCircle2, Trophy } from 'lucide-react';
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
import type { MetricsPayload } from '@/types/api';
import { Badge, Card, Skeleton, cn } from '@/components/ui/Primitives';

interface ModelComparisonPageProps {
  metrics: MetricsPayload | null;
  loading: boolean;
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

export const ModelComparisonPage: React.FC<ModelComparisonPageProps> = ({ metrics, loading }) => {
  const [cmTab, setCmTab] = useState<'action' | 'severity'>('action');

  const mvit = metrics?.models.mvit_v2_s;
  const unif = metrics?.models.uniformerv2_b16;
  const summary = metrics?.comparison_summary;

  const groupedBarData = useMemo(() => {
    if (!mvit || !unif) return [];
    return [
      {
        name: 'Action Acc',
        'MViT-v2-S': mvit.test_metrics.action_accuracy,
        'UniFormerV2-B16': unif.test_metrics.action_accuracy,
      },
      {
        name: 'Action Bal Acc',
        'MViT-v2-S': mvit.test_metrics.action_balanced_accuracy,
        'UniFormerV2-B16': unif.test_metrics.action_balanced_accuracy,
      },
      {
        name: 'Action F1',
        'MViT-v2-S': mvit.test_metrics.action_f1_macro,
        'UniFormerV2-B16': unif.test_metrics.action_f1_macro,
      },
      {
        name: 'Severity Acc',
        'MViT-v2-S': mvit.test_metrics.severity_accuracy,
        'UniFormerV2-B16': unif.test_metrics.severity_accuracy,
      },
      {
        name: 'Severity F1',
        'MViT-v2-S': mvit.test_metrics.severity_f1_macro,
        'UniFormerV2-B16': unif.test_metrics.severity_f1_macro,
      },
      {
        name: 'Combined Bal',
        'MViT-v2-S': mvit.combined_balanced_accuracy ?? 0,
        'UniFormerV2-B16': unif.combined_balanced_accuracy ?? 0,
      },
    ];
  }, [mvit, unif]);

  const epochSeries = useMemo(() => {
    if (!mvit || !unif) return [];
    return mvit.history.map((row, idx) => ({
      epoch: `E${row.epoch}`,
      'MViT Val Loss': row.valid_loss,
      'UniFormerV2 Val Loss': unif.history[idx]?.valid_loss,
      'MViT Action Acc': row.valid_action_acc,
      'UniFormerV2 Action Acc': unif.history[idx]?.valid_action_acc,
    }));
  }, [mvit, unif]);

  if (loading || !metrics || !mvit || !unif || !summary) {
    return (
      <div className="space-y-6">
        <Skeleton className="h-36" />
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <Skeleton className="h-72" />
          <Skeleton className="h-72" />
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Which Model Performs Better? */}
      <Card className="p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Trophy className="h-5 w-5 text-emerald-400" />
            <h2 className="text-lg font-semibold text-white">Which Model Performs Better?</h2>
          </div>
          <Badge variant="green">
            {summary.overall_winner_name} ({Math.max(summary.mvit_wins, summary.uniformer_wins)}/{summary.total_compared} metrics)
          </Badge>
        </div>

        <ul className="mt-4 space-y-2">
          {summary.insights.map((insight, i) => (
            <li key={i} className="flex items-start gap-2 text-sm text-slate-300">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
              <span>{insight}</span>
            </li>
          ))}
        </ul>
      </Card>

      {/* Charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card className="p-5">
          <h3 className="text-sm font-semibold text-white">Test Metrics Comparison</h3>
          <p className="mb-4 text-xs text-slate-400">Accuracy, Balanced Accuracy, and F1-Score</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={groupedBarData} margin={{ top: 5, right: 10, left: -15, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                <XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 10 }} axisLine={false} tickLine={false} />
                <YAxis
                  domain={[0, 0.7]}
                  tickFormatter={(v) => `${Math.round(v * 100)}%`}
                  tick={{ fill: '#94a3b8', fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip content={<SimpleTooltip />} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="MViT-v2-S" fill="#10B981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="UniFormerV2-B16" fill="#38BDF8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-5">
          <h3 className="text-sm font-semibold text-white">Validation Accuracy Over Epochs</h3>
          <p className="mb-4 text-xs text-slate-400">Action classification progress across 15 epochs</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={epochSeries} margin={{ top: 5, right: 10, left: -15, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                <XAxis dataKey="epoch" tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} />
                <YAxis
                  domain={[0.35, 0.6]}
                  tickFormatter={(v) => `${Math.round(v * 100)}%`}
                  tick={{ fill: '#94a3b8', fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip content={<SimpleTooltip />} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line type="monotone" dataKey="MViT Action Acc" stroke="#10B981" strokeWidth={2} />
                <Line type="monotone" dataKey="UniFormerV2 Action Acc" stroke="#38BDF8" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* Clean Comparison Table */}
      <Card className="overflow-hidden p-5">
        <h3 className="mb-4 text-sm font-semibold text-white">Metric Comparison Table</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-white/10 text-xs text-slate-400">
                <th className="py-2.5 pr-4 font-medium">Metric</th>
                <th className="py-2.5 px-4 font-medium">MViT-v2-S</th>
                <th className="py-2.5 px-4 font-medium">UniFormerV2-B16</th>
                <th className="py-2.5 pl-4 font-medium">Better Model</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/5">
              {summary.metric_breakdown.map((row) => {
                const isLoss = row.key.includes('loss');
                const fmt = (v: number) => (isLoss ? v.toFixed(4) : `${(v * 100).toFixed(2)}%`);
                return (
                  <tr key={row.key}>
                    <td className="py-2.5 pr-4 text-slate-200">{row.label}</td>
                    <td
                      className={cn(
                        'py-2.5 px-4 font-mono tabular-nums',
                        row.winner === 'mvit_v2_s' ? 'font-semibold text-emerald-400' : 'text-slate-300'
                      )}
                    >
                      {fmt(row.mvit_v2_s)}
                    </td>
                    <td
                      className={cn(
                        'py-2.5 px-4 font-mono tabular-nums',
                        row.winner === 'uniformerv2_b16' ? 'font-semibold text-sky-400' : 'text-slate-300'
                      )}
                    >
                      {fmt(row.uniformerv2_b16)}
                    </td>
                    <td className="py-2.5 pl-4">
                      {row.winner === 'mvit_v2_s' ? (
                        <Badge variant="green">MViT-v2-S</Badge>
                      ) : row.winner === 'uniformerv2_b16' ? (
                        <Badge variant="blue">UniFormerV2-B16</Badge>
                      ) : (
                        <Badge variant="muted">Tie</Badge>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Confusion Matrices */}
      <Card className="p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-white">Confusion Matrices (Test Split)</h3>
            <p className="text-xs text-slate-400">Normalized per-class predictions</p>
          </div>
          <div className="flex gap-1 rounded-lg bg-[#0B0F14] p-1 text-xs">
            <button
              type="button"
              onClick={() => setCmTab('action')}
              className={cn(
                'rounded-md px-3 py-1.5 font-medium',
                cmTab === 'action' ? 'bg-emerald-500 text-slate-950' : 'text-slate-400 hover:text-white'
              )}
            >
              Action (8)
            </button>
            <button
              type="button"
              onClick={() => setCmTab('severity')}
              className={cn(
                'rounded-md px-3 py-1.5 font-medium',
                cmTab === 'severity' ? 'bg-emerald-500 text-slate-950' : 'text-slate-400 hover:text-white'
              )}
            >
              Severity (4)
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div>
            <div className="mb-2 text-xs font-medium text-emerald-400">MViT-v2-S</div>
            <img
              src={
                cmTab === 'action'
                  ? metrics.comparison_graphs.cm_mvit_action ?? ''
                  : metrics.comparison_graphs.cm_mvit_severity ?? ''
              }
              alt={`MViT-v2-S ${cmTab} confusion matrix`}
              className="w-full rounded-lg bg-white object-contain"
            />
          </div>
          <div>
            <div className="mb-2 text-xs font-medium text-sky-400">UniFormerV2-B16</div>
            <img
              src={
                cmTab === 'action'
                  ? metrics.comparison_graphs.cm_uniformer_action ?? ''
                  : metrics.comparison_graphs.cm_uniformer_severity ?? ''
              }
              alt={`UniFormerV2-B16 ${cmTab} confusion matrix`}
              className="w-full rounded-lg bg-white object-contain"
            />
          </div>
        </div>
      </Card>
    </div>
  );
};
