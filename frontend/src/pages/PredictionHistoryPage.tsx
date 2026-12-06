import React, { useMemo, useState } from 'react';
import { Eye, History, Play, Search, Trash2, X } from 'lucide-react';
import type { PageId, PredictionHistoryEntry, SinglePredictionResult } from '@/types/api';
import { Badge, Button, Card, ProgressBar, Skeleton, formatPercent } from '@/components/ui/Primitives';

interface PredictionHistoryPageProps {
  entries: PredictionHistoryEntry[];
  loading: boolean;
  onDelete: (id: string) => Promise<void>;
  onNavigate: (page: PageId) => void;
}

const HistoryDetailModal: React.FC<{
  entry: PredictionHistoryEntry;
  onClose: () => void;
}> = ({ entry, onClose }) => {
  const isCompare = entry.mode === 'compare';
  const compareData = isCompare ? (entry.result as any) : null;
  const compareResults: SinglePredictionResult[] = compareData
    ? compareData.results
      ? Object.values(compareData.results)
      : [compareData.mvit_v2_s, compareData.uniformerv2_b16].filter(Boolean)
    : [];
  const singleData = !isCompare ? (entry.result as SinglePredictionResult) : null;

  const renderBlock = (res: SinglePredictionResult) => (
    <div key={res.model_id} className="rounded-xl border border-white/10 bg-[#0B0F14] p-4 space-y-3">
      <div className="flex items-center justify-between">
        <Badge variant="green">{res.model_name}</Badge>
        <span className="text-xs text-slate-400">{(res.inference_time_ms / 1000).toFixed(2)}s</span>
      </div>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div>
          <div className="text-xs text-slate-400">Foul / Action</div>
          <div className="mt-0.5 font-semibold text-white">{res.action.predicted_class}</div>
          <div className="mt-1 flex items-center gap-2 text-xs text-slate-400">
            <ProgressBar value={res.action.confidence * 100} className="h-1.5 flex-1" />
            <span>{formatPercent(res.action.confidence, 1)}</span>
          </div>
        </div>
        <div>
          <div className="text-xs text-slate-400">Severity Decision</div>
          <div className="mt-0.5 font-semibold text-white">{res.severity.predicted_class}</div>
          <div className="mt-1 flex items-center gap-2 text-xs text-slate-400">
            <ProgressBar value={res.severity.confidence * 100} colorClass="bg-sky-400" className="h-1.5 flex-1" />
            <span>{formatPercent(res.severity.confidence, 1)}</span>
          </div>
        </div>
      </div>
      <p className="text-xs text-slate-300">{res.summary}</p>
    </div>
  );

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
      <Card className="max-h-[85vh] w-full max-w-xl overflow-y-auto p-5">
        <div className="flex items-start justify-between border-b border-white/10 pb-3">
          <div>
            <h3 className="font-semibold text-white">{entry.filename}</h3>
            <p className="text-xs text-slate-400">
              {new Date(entry.created_at).toLocaleString()}
              {entry.views_used && entry.views_used > 1 ? ` · ${entry.views_used} angles` : ''}
            </p>
          </div>
          <button
            onClick={onClose}
            className="rounded p-1 text-slate-400 hover:bg-white/10 hover:text-white"
            aria-label="Close"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="mt-4 space-y-3">
          {singleData && renderBlock(singleData)}
          {compareData && (
            <>
              <p className="text-xs text-slate-300">{compareData.agreement?.summary}</p>
              {compareResults.map((res) => renderBlock(res))}
            </>
          )}
        </div>
      </Card>
    </div>
  );
};

export const PredictionHistoryPage: React.FC<PredictionHistoryPageProps> = ({
  entries,
  loading,
  onDelete,
  onNavigate,
}) => {
  const [modelFilter, setModelFilter] = useState<string>('all');
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [selectedEntry, setSelectedEntry] = useState<PredictionHistoryEntry | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const filtered = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return entries.filter((item) => {
      if (modelFilter !== 'all' && item.model_selection !== modelFilter) return false;
      if (!q) return true;
      return (
        item.filename.toLowerCase().includes(q) ||
        item.predicted_action.toLowerCase().includes(q) ||
        item.predicted_severity.toLowerCase().includes(q)
      );
    });
  }, [entries, modelFilter, searchQuery]);

  const handleDelete = async (id: string) => {
    setDeletingId(id);
    try {
      await onDelete(id);
      if (selectedEntry?.id === id) setSelectedEntry(null);
    } finally {
      setDeletingId(null);
    }
  };

  if (loading) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-14" />
        <Skeleton className="h-56" />
      </div>
    );
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="relative flex-1 max-w-sm">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search filename or foul..."
            className="h-10 w-full rounded-lg border border-white/10 bg-[#121821] pl-9 pr-3 text-sm text-white placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
          />
        </div>

        <select
          value={modelFilter}
          onChange={(e) => setModelFilter(e.target.value)}
          className="h-10 rounded-lg border border-white/10 bg-[#121821] px-3 text-sm text-slate-200 focus:border-emerald-500 focus:outline-none"
        >
          <option value="all">All Models</option>
          <option value="mvit_v2_s">MViT-v2-S</option>
          <option value="uniformerv2_b16">UniFormerV2-B16</option>
          <option value="vjepa2_base">V-JEPA 2.1 Base</option>
          <option value="videomae_base">VideoMAE Base</option>
          <option value="slowfast_r50">SlowFast-R50</option>
          <option value="tc_clip">TC-CLIP</option>
          <option value="compare">Compare All</option>
        </select>
      </div>

      {filtered.length === 0 ? (
        <Card className="flex flex-col items-center justify-center p-12 text-center">
          <History className="h-8 w-8 text-slate-500" />
          <p className="mt-3 text-sm font-medium text-white">
            {entries.length === 0 ? 'No predictions saved yet' : 'No matching entries'}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            Analyze a match clip to save results here automatically.
          </p>
          {entries.length === 0 && (
            <Button size="sm" className="mt-4" onClick={() => onNavigate('analyze')}>
              <Play className="h-3.5 w-3.5 fill-current" />
              Analyze Video
            </Button>
          )}
        </Card>
      ) : (
        <Card className="overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-white/10 text-xs text-slate-400">
                  <th className="py-3 pl-5 pr-3 font-medium">Video File</th>
                  <th className="py-3 px-3 font-medium">Date</th>
                  <th className="py-3 px-3 font-medium">Model</th>
                  <th className="py-3 px-3 font-medium">Prediction</th>
                  <th className="py-3 px-3 font-medium">Confidence</th>
                  <th className="py-3 pl-3 pr-5 text-right font-medium">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5 text-xs sm:text-sm">
                {filtered.map((item) => (
                  <tr key={item.id} className="hover:bg-white/[0.02]">
                    <td className="py-3 pl-5 pr-3">
                      <div className="font-medium text-white">{item.filename}</div>
                      {item.views_used && item.views_used > 1 && (
                        <div className="text-xs text-emerald-400">{item.views_used} angles fused</div>
                      )}
                    </td>
                    <td className="py-3 px-3 text-slate-400 whitespace-nowrap">
                      {new Date(item.created_at).toLocaleDateString()}
                    </td>
                    <td className="py-3 px-3">
                      <Badge variant={item.model_selection === 'compare' ? 'yellow' : 'green'}>
                        {item.model_label}
                      </Badge>
                    </td>
                    <td className="py-3 px-3 text-slate-200">
                      {item.predicted_action} &middot;{' '}
                      <span className="text-slate-400">{item.predicted_severity}</span>
                    </td>
                    <td className="py-3 px-3 font-mono text-slate-300">
                      {formatPercent(item.action_confidence, 1)}
                    </td>
                    <td className="py-3 pl-3 pr-5 text-right">
                      <div className="inline-flex gap-1.5">
                        <Button size="sm" variant="secondary" onClick={() => setSelectedEntry(item)}>
                          <Eye className="h-3.5 w-3.5" />
                          View
                        </Button>
                        <Button
                          size="sm"
                          variant="danger"
                          disabled={deletingId === item.id}
                          onClick={() => handleDelete(item.id)}
                          aria-label="Delete"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </Button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {selectedEntry && (
        <HistoryDetailModal entry={selectedEntry} onClose={() => setSelectedEntry(null)} />
      )}
    </div>
  );
};
