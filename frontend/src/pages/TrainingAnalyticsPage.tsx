import React, { useMemo, useState } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { MetricsPayload, ModelId } from '@/types/api';
import { Badge, Card, Skeleton, cn, formatPercent } from '@/components/ui/Primitives';

interface TrainingAnalyticsPageProps {
  metrics: MetricsPayload | null;
  loading: boolean;
}

const SimpleTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-lg border border-white/15 bg-[#121821] px-3 py-2 text-xs shadow-lg">
      <div className="mb-1 font-medium text-white">Epoch {label}</div>
      {payload.map((entry: any) => (
        <div key={entry.name} className="flex items-center justify-between gap-4 py-0.5 text-slate-300">
          <span>{entry.name}</span>
          <span className="font-mono font-medium text-white">
            {typeof entry.value === 'number'
              ? String(entry.name).toLowerCase().includes('loss')
                ? entry.value.toFixed(4)
                : `${(entry.value * 100).toFixed(1)}%`
              : entry.value}
          </span>
        </div>
      ))}
    </div>
  );
};

export const TrainingAnalyticsPage: React.FC<TrainingAnalyticsPageProps> = ({ metrics, loading }) => {
  const modelOrder = metrics?.model_order ?? [];
  const [activeModel, setActiveModel] = useState<ModelId>('mvit_v2_s');
  const [viewMode, setViewMode] = useState<'charts' | 'reports' | 'table'>('charts');

  const model = useMemo(() => {
    if (!metrics) return null;
    return metrics.models[activeModel] ?? metrics.models[modelOrder[0]] ?? null;
  }, [metrics, activeModel, modelOrder]);

  if (loading || !metrics || !model) {
    return (
      <div className="space-y-6">
        <Skeleton className="h-14" />
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <Skeleton className="h-24" />
          <Skeleton className="h-24" />
          <Skeleton className="h-24" />
        </div>
        <Skeleton className="h-72" />
      </div>
    );
  }

  const ts = model.training_summary;
  const actionReport = model.classification_report.action;
  const severityReport = model.classification_report.severity;
  const hasLoss = model.history.some((h) => h.train_loss !== undefined || h.valid_loss !== undefined);
  const hasTrainAcc = model.history.some((h) => h.train_action_acc !== undefined);
  const hasValAcc = model.history.some((h) => h.valid_action_acc !== undefined);
  const hasReport = Boolean(actionReport || severityReport);

  return (
    <div className="space-y-6">
      {/* Model Selector + View Toggle */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap gap-1 rounded-xl border border-white/10 bg-[#121821] p-1">
          {modelOrder.map((id) => {
            const m = metrics.models[id];
            if (!m) return null;
            return (
              <button
                key={id}
                type="button"
                onClick={() => {
                  setActiveModel(id);
                  if (viewMode === 'reports' && !m.classification_report.action) {
                    setViewMode('charts');
                  }
                }}
                className={cn(
                  'rounded-lg px-3.5 py-2 text-xs sm:text-sm font-medium transition-colors',
                  model.id === id
                    ? 'bg-emerald-500 text-slate-950 font-semibold'
                    : 'text-slate-400 hover:text-white'
                )}
              >
                {m.name}
              </button>
            );
          })}
        </div>

        <div className="flex gap-1 rounded-xl border border-white/10 bg-[#121821] p-1 text-xs">
          <button
            type="button"
            onClick={() => setViewMode('charts')}
            className={cn(
              'rounded-lg px-3 py-1.5 font-medium transition-colors',
              viewMode === 'charts' ? 'bg-white/15 text-white' : 'text-slate-400 hover:text-white'
            )}
          >
            Charts
          </button>
          {hasReport && (
            <button
              type="button"
              onClick={() => setViewMode('reports')}
              className={cn(
                'rounded-lg px-3 py-1.5 font-medium transition-colors',
                viewMode === 'reports' ? 'bg-white/15 text-white' : 'text-slate-400 hover:text-white'
              )}
            >
              Class Report
            </button>
          )}
          <button
            type="button"
            onClick={() => setViewMode('table')}
            className={cn(
              'rounded-lg px-3 py-1.5 font-medium transition-colors',
              viewMode === 'table' ? 'bg-white/15 text-white' : 'text-slate-400 hover:text-white'
            )}
          >
            Epoch History
          </button>
        </div>
      </div>

      {/* 3 Simple Summary Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <Card className="p-4">
          <div className="text-xs text-slate-400">Total Epochs</div>
          <div className="mt-1 text-2xl font-bold text-white tabular-nums">{ts.total_epochs}</div>
          <div className="mt-1 text-xs text-slate-500">
            {ts.initial_train_loss != null && ts.final_train_loss != null
              ? `Train Loss: ${ts.initial_train_loss.toFixed(2)} → ${ts.final_train_loss.toFixed(2)}`
              : `${model.frames} frames per angle`}
          </div>
        </Card>

        <Card className="p-4">
          <div className="text-xs text-slate-400">Best Checkpoint</div>
          <div className="mt-1 text-2xl font-bold text-emerald-400 tabular-nums">
            Epoch {model.runtime?.checkpoint_epoch ?? ts.best_epoch}
          </div>
          <div className="mt-1 text-xs text-slate-500">
            Combined Val Score: {formatPercent(ts.best_valid_score, 1)}
          </div>
        </Card>

        <Card className="p-4">
          <div className="text-xs text-slate-400">
            {ts.min_valid_loss != null ? 'Lowest Validation Loss' : 'Best Val Action Acc'}
          </div>
          <div className="mt-1 text-2xl font-bold text-white tabular-nums">
            {ts.min_valid_loss != null
              ? ts.min_valid_loss.toFixed(4)
              : formatPercent(ts.best_valid_action_acc, 1)}
          </div>
          <div className="mt-1 text-xs text-slate-500">
            {ts.min_valid_loss_epoch != null
              ? `Epoch ${ts.min_valid_loss_epoch} · ${model.checkpoint_size_mb ?? '—'} MB`
              : `Checkpoint: ${model.checkpoint_size_mb ?? '—'} MB`}
          </div>
        </Card>
      </div>

      {/* Charts Tab */}
      {viewMode === 'charts' && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          {hasLoss ? (
            <Card className="p-5">
              <h3 className="text-sm font-semibold text-white">Training &amp; Validation Loss</h3>
              <p className="mb-4 text-xs text-slate-400">Loss per epoch from history.csv</p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={model.history} margin={{ top: 5, right: 10, left: -10, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                    <XAxis dataKey="epoch" tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} />
                    <YAxis domain={['auto', 'auto']} tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} />
                    <Tooltip content={<SimpleTooltip />} />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#10B981" strokeWidth={2} />
                    <Line type="monotone" dataKey="valid_loss" name="Validation Loss" stroke="#38BDF8" strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Card>
          ) : (
            <Card className="p-5">
              <h3 className="text-sm font-semibold text-white">Train vs Validation Action Accuracy</h3>
              <p className="mb-4 text-xs text-slate-400">Recorded accuracy trajectory per epoch</p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={model.history} margin={{ top: 5, right: 10, left: -15, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                    <XAxis dataKey="epoch" tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} />
                    <YAxis
                      domain={[0.2, 1]}
                      tickFormatter={(v) => `${Math.round(v * 100)}%`}
                      tick={{ fill: '#94a3b8', fontSize: 11 }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip content={<SimpleTooltip />} />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    {hasTrainAcc && (
                      <Line type="monotone" dataKey="train_action_acc" name="Train Action Acc" stroke="#10B981" strokeWidth={2} />
                    )}
                    <Line type="monotone" dataKey="valid_action_acc" name="Val Action Acc" stroke="#38BDF8" strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Card>
          )}

          <Card className="p-5">
            <h3 className="text-sm font-semibold text-white">
              {hasValAcc ? 'Validation Accuracy & Balanced Score' : 'Validation Balanced Accuracy & Score'}
            </h3>
            <p className="mb-4 text-xs text-slate-400">
              {hasValAcc
                ? 'Validation action accuracy, severity accuracy, and combined score'
                : 'Validation action balanced accuracy, severity balanced accuracy, and combined score'}
            </p>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={model.history} margin={{ top: 5, right: 10, left: -15, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                  <XAxis dataKey="epoch" tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} />
                  <YAxis
                    domain={[0.1, 0.7]}
                    tickFormatter={(v) => `${Math.round(v * 100)}%`}
                    tick={{ fill: '#94a3b8', fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip content={<SimpleTooltip />} />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  {hasValAcc ? (
                    <>
                      <Line type="monotone" dataKey="valid_action_acc" name="Action Accuracy" stroke="#10B981" strokeWidth={2} />
                      <Line type="monotone" dataKey="valid_severity_acc" name="Severity Accuracy" stroke="#FACC15" strokeWidth={2} />
                    </>
                  ) : (
                    <>
                      <Line type="monotone" dataKey="valid_action_bal_acc" name="Action Bal Acc" stroke="#10B981" strokeWidth={2} />
                      <Line type="monotone" dataKey="valid_severity_bal_acc" name="Severity Bal Acc" stroke="#FACC15" strokeWidth={2} />
                    </>
                  )}
                  <Line type="monotone" dataKey="valid_score" name="Combined Score" stroke="#A78BFA" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </Card>
        </div>
      )}

      {/* Class Report Tab */}
      {viewMode === 'reports' && hasReport && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          {actionReport && (
            <Card className="overflow-hidden p-5">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-sm font-semibold text-white">Action Classes (Test)</h3>
                <Badge variant="green">Acc: {formatPercent(actionReport.accuracy, 0)}</Badge>
              </div>
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-white/10 text-slate-400">
                    <th className="py-2 pr-3">Class</th>
                    <th className="py-2 px-3">Precision</th>
                    <th className="py-2 px-3">Recall</th>
                    <th className="py-2 px-3">F1</th>
                    <th className="py-2 pl-3 text-right">Support</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5">
                  {actionReport.classes.map((c) => (
                    <tr key={c.label}>
                      <td className="py-2 pr-3 text-slate-200">{c.label}</td>
                      <td className="py-2 px-3 font-mono text-slate-300">{c.precision.toFixed(2)}</td>
                      <td className="py-2 px-3 font-mono text-slate-300">{c.recall.toFixed(2)}</td>
                      <td className="py-2 px-3 font-mono text-slate-300">{c.f1_score.toFixed(2)}</td>
                      <td className="py-2 pl-3 text-right font-mono text-slate-400">{c.support}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Card>
          )}

          {severityReport && (
            <Card className="overflow-hidden p-5">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-sm font-semibold text-white">Severity Classes (Test)</h3>
                <Badge variant="blue">Acc: {formatPercent(severityReport.accuracy, 0)}</Badge>
              </div>
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-white/10 text-slate-400">
                    <th className="py-2 pr-3">Class</th>
                    <th className="py-2 px-3">Precision</th>
                    <th className="py-2 px-3">Recall</th>
                    <th className="py-2 px-3">F1</th>
                    <th className="py-2 pl-3 text-right">Support</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5">
                  {severityReport.classes.map((c) => (
                    <tr key={c.label}>
                      <td className="py-2 pr-3 text-slate-200">{c.label}</td>
                      <td className="py-2 px-3 font-mono text-slate-300">{c.precision.toFixed(2)}</td>
                      <td className="py-2 px-3 font-mono text-slate-300">{c.recall.toFixed(2)}</td>
                      <td className="py-2 px-3 font-mono text-slate-300">{c.f1_score.toFixed(2)}</td>
                      <td className="py-2 pl-3 text-right font-mono text-slate-400">{c.support}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Card>
          )}
        </div>
      )}

      {/* Epoch Table Tab */}
      {viewMode === 'table' && (
        <Card className="overflow-hidden p-5">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-white/10 text-slate-400">
                  <th className="py-2.5 pr-3">Epoch</th>
                  {hasLoss && <th className="py-2.5 px-3">Train Loss</th>}
                  {hasLoss && <th className="py-2.5 px-3">Valid Loss</th>}
                  {hasTrainAcc && <th className="py-2.5 px-3">Train Action Acc</th>}
                  <th className="py-2.5 px-3">{hasValAcc ? 'Val Action Acc' : 'Val Action Bal Acc'}</th>
                  <th className="py-2.5 px-3">{hasValAcc ? 'Val Severity Acc' : 'Val Severity Bal Acc'}</th>
                  <th className="py-2.5 pl-3">Combined Score</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5 font-mono tabular-nums">
                {model.history.map((row) => (
                  <tr key={row.epoch} className={row.epoch === ts.best_epoch ? 'bg-emerald-500/10' : ''}>
                    <td className="py-2 pr-3 font-semibold text-white">{row.epoch}</td>
                    {hasLoss && <td className="py-2 px-3 text-slate-300">{row.train_loss?.toFixed(4) ?? '—'}</td>}
                    {hasLoss && <td className="py-2 px-3 text-slate-300">{row.valid_loss?.toFixed(4) ?? '—'}</td>}
                    {hasTrainAcc && (
                      <td className="py-2 px-3 text-slate-300">{formatPercent(row.train_action_acc, 1)}</td>
                    )}
                    <td className="py-2 px-3 text-slate-300">
                      {formatPercent(hasValAcc ? row.valid_action_acc : row.valid_action_bal_acc, 1)}
                    </td>
                    <td className="py-2 px-3 text-slate-300">
                      {formatPercent(hasValAcc ? row.valid_severity_acc : row.valid_severity_bal_acc, 1)}
                    </td>
                    <td className="py-2 pl-3 text-emerald-400">{formatPercent(row.valid_score, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
};
