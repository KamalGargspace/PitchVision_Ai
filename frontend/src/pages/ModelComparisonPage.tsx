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

const MODEL_COLORS = ['#10B981', '#38BDF8', '#F59E0B', '#A78BFA', '#FB7185', '#2DD4BF'];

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

  const modelList = useMemo(() => {
    if (!metrics) return [];
    return metrics.model_order.map((id) => metrics.models[id]).filter(Boolean);
  }, [metrics]);

  const groupedBarData = useMemo(() => {
    if (!modelList.length) return [];
    const specs = [
      { name: 'Action Acc', get: (m: any) => m.test_metrics.action_accuracy },
      { name: 'Action Bal', get: (m: any) => m.test_metrics.action_balanced_accuracy },
      { name: 'Severity Acc', get: (m: any) => m.test_metrics.severity_accuracy },
      { name: 'Severity Bal', get: (m: any) => m.test_metrics.severity_balanced_accuracy },
      { name: 'Combined Bal', get: (m: any) => m.combined_balanced_accuracy },
    ];
    return specs.map((spec) => {
      const row: Record<string, any> = { name: spec.name };
      modelList.forEach((m) => {
        const v = spec.get(m);
        if (v !== null && v !== undefined) row[m.name] = v;
      });
      return row;
    });
  }, [modelList]);

  const epochSeries = useMemo(() => {
    if (!modelList.length) return [];
    const maxLen = Math.max(...modelList.map((m) => m.history.length));
    return Array.from({ length: maxLen }, (_, idx) => {
      const row: Record<string, any> = { epoch: `E${idx + 1}` };
      modelList.forEach((m) => {
        const h = m.history[idx];
        const val = h?.valid_action_bal_acc ?? h?.valid_action_acc;
        if (val !== undefined) row[m.name] = val;
      });
      return row;
    });
  }, [modelList]);

  const summary = metrics?.comparison_summary;

  if (loading || !metrics || !modelList.length || !summary) {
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
          {summary.overall_winner && (
            <Badge variant="green">
              Overall Leader: {summary.overall_winner_name} (
              {summary.win_counts[summary.overall_winner] ?? 0}/{summary.total_compared} metrics)
            </Badge>
          )}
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
          <h3 className="text-sm font-semibold text-white">Test Metrics Comparison (All {modelList.length} Models)</h3>
          <p className="mb-4 text-xs text-slate-400">Accuracy &amp; Balanced Accuracy across 251 test clips</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={groupedBarData} margin={{ top: 5, right: 10, left: -15, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                <XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 10 }} axisLine={false} tickLine={false} />
                <YAxis
                  domain={[0, 0.75]}
                  tickFormatter={(v) => `${Math.round(v * 100)}%`}
                  tick={{ fill: '#94a3b8', fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip content={<SimpleTooltip />} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                {modelList.map((m, idx) => (
                  <Bar key={m.id} dataKey={m.name} fill={MODEL_COLORS[idx % MODEL_COLORS.length]} radius={[3, 3, 0, 0]} />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-5">
          <h3 className="text-sm font-semibold text-white">Validation Action Balanced Acc Over Epochs</h3>
          <p className="mb-4 text-xs text-slate-400">15-epoch progress across all {modelList.length} architectures</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={epochSeries} margin={{ top: 5, right: 10, left: -15, bottom: 5 }}>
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
                <Legend wrapperStyle={{ fontSize: 11 }} />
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

      {/* 4-Model Metric Comparison Table */}
      <Card className="overflow-hidden p-5">
        <h3 className="mb-4 text-sm font-semibold text-white">Metric Comparison Table</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-white/10 text-xs text-slate-400">
                <th className="py-2.5 pr-4 font-medium">Metric</th>
                {modelList.map((m) => (
                  <th key={m.id} className="py-2.5 px-3 font-medium">
                    {m.name}
                  </th>
                ))}
                <th className="py-2.5 pl-3 font-medium">Best Model</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/5 text-xs sm:text-sm">
              {summary.metric_breakdown.map((row) => {
                const isLoss = row.key.includes('loss');
                const fmt = (v: number | null | undefined) =>
                  v === null || v === undefined ? '—' : isLoss ? v.toFixed(4) : `${(v * 100).toFixed(2)}%`;
                return (
                  <tr key={row.key}>
                    <td className="py-2.5 pr-4 text-slate-200">{row.label}</td>
                    {modelList.map((m) => {
                      const val = row.values[m.id];
                      const isWinner = row.winner === m.id;
                      return (
                        <td
                          key={m.id}
                          className={cn(
                            'py-2.5 px-3 font-mono tabular-nums',
                            isWinner ? 'font-semibold text-emerald-400' : 'text-slate-300'
                          )}
                        >
                          {fmt(val)}
                        </td>
                      );
                    })}
                    <td className="py-2.5 pl-3">
                      <Badge variant="green">{row.winner_name}</Badge>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Confusion Matrices (when available) */}
      {(metrics.comparison_graphs.cm_mvit_action || metrics.comparison_graphs.cm_uniformer_action) && (
        <Card className="p-5">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-white">Confusion Matrices (Test Split)</h3>
              <p className="text-xs text-slate-400">Available normalized per-class confusion matrices</p>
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
      )}
    </div>
  );
};
