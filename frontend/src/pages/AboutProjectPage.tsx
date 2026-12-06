import React from 'react';
import { AlertTriangle, ArrowRight } from 'lucide-react';
import type { MetricsPayload, PageId } from '@/types/api';
import { Button, Card, formatPercent } from '@/components/ui/Primitives';

interface AboutProjectPageProps {
  metrics: MetricsPayload | null;
  onNavigate: (page: PageId) => void;
}

const STEPS = [
  'Multi-Angle Videos',
  'Frame Extraction',
  'Preprocessing',
  'Deep Learning Model',
  'Foul Classification',
  'Confidence Score',
];

export const AboutProjectPage: React.FC<AboutProjectPageProps> = ({ metrics, onNavigate }) => {
  const modelList = metrics ? metrics.model_order.map((id) => metrics.models[id]).filter(Boolean) : [];
  const runnableCount =
    modelList.filter((m) => m.checkpoint_exists || m.runtime?.loaded).length || 6;

  return (
    <div className="space-y-6">
      <Card className="p-6">
        <h2 className="text-xl font-bold text-white">
          Football Foul Detection Using Deep Learning
        </h2>
        <p className="mt-2 text-sm leading-relaxed text-slate-300">
          PITCHVISION AI is a Video Assistant Referee (VAR) decision-support prototype trained on
          the SoccerNet-MVFoul dataset. It benchmarks {modelList.length || 8} multi-view deep
          learning video architectures to classify both foul type (8 classes) and referee card
          severity (4 classes) from multi-angle match video clips.
        </p>

        <div className="mt-4 flex items-start gap-2.5 rounded-lg bg-amber-500/10 p-3.5 text-xs text-amber-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <span>
            This system is an AI-based decision-support prototype for academic demonstration and
            VAR research, not an official referee replacement.
          </span>
        </div>
      </Card>

      {/* Pipeline Flow + Referee Card Legend */}
      <Card className="p-6">
        <h3 className="mb-4 text-sm font-semibold text-white">System Workflow</h3>
        <div className="flex flex-wrap items-center gap-2">
          {STEPS.map((step, idx) => (
            <React.Fragment key={step}>
              <div className="rounded-lg border border-white/10 bg-[#0B0F14] px-3 py-2 text-xs font-medium text-slate-200">
                {step}
              </div>
              {idx < STEPS.length - 1 && <ArrowRight className="h-4 w-4 text-emerald-400" />}
            </React.Fragment>
          ))}
        </div>

        <div className="mt-5 grid grid-cols-2 gap-3 border-t border-white/10 pt-5 sm:grid-cols-4">
          <div className="flex items-center gap-2.5 rounded-lg bg-[#0B0F14] p-2.5 text-xs">
            <span className="inline-flex h-6 w-4 items-center justify-center rounded-[3px] border border-emerald-400/50 bg-emerald-500/20 text-[9px] font-bold text-emerald-300">
              OK
            </span>
            <span className="text-slate-200">No Offence</span>
          </div>
          <div className="flex items-center gap-2.5 rounded-lg bg-[#0B0F14] p-2.5 text-xs">
            <span className="inline-flex h-6 w-4 items-center justify-center rounded-[3px] border border-sky-400/50 bg-sky-500/20 text-[9px] font-bold text-sky-300">
              F
            </span>
            <span className="text-slate-200">Offence + No Card</span>
          </div>
          <div className="flex items-center gap-2.5 rounded-lg bg-[#0B0F14] p-2.5 text-xs">
            <span className="inline-block h-6 w-4 rounded-[3px] bg-amber-400" />
            <span className="text-slate-200">Yellow Card</span>
          </div>
          <div className="flex items-center gap-2.5 rounded-lg bg-[#0B0F14] p-2.5 text-xs">
            <span className="inline-block h-6 w-4 rounded-[3px] bg-rose-500" />
            <span className="text-slate-200">Red Card</span>
          </div>
        </div>
      </Card>

      {/* Dataset + Models Grid */}
      <Card className="p-5">
        <h3 className="text-sm font-semibold text-white">SoccerNet-MVFoul Dataset</h3>
        <p className="mt-1.5 text-xs leading-relaxed text-slate-300">
          Multi-view football foul clips annotated across 8 foul types (Tackling, Standing tackling,
          High leg, Holding, Pushing, Elbowing, Challenge, Dive) and 4 severity levels (No offence,
          Offence + No card, Yellow card, Red card). Test evaluation covers{' '}
          {metrics?.dataset_info.test_samples ?? 251} multi-view incidents.
        </p>
      </Card>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {modelList.map((m) => (
          <Card key={m.id} className="p-5">
            <h3 className="text-sm font-semibold text-white">{m.name}</h3>
            <p className="mt-1 text-xs text-slate-400">{m.architecture}</p>
            <div className="mt-3 flex flex-wrap gap-4 text-xs text-slate-300">
              <span>Action Acc: {formatPercent(m.test_metrics.action_accuracy, 1)}</span>
              <span>Severity Acc: {formatPercent(m.test_metrics.severity_accuracy, 1)}</span>
              <span>Combined Bal: {formatPercent(m.combined_balanced_accuracy, 1)}</span>
            </div>
          </Card>
        ))}
      </div>

      <Card className="flex flex-wrap items-center justify-between gap-4 p-5">
        <div>
          <h3 className="text-sm font-semibold text-white">Try Live Multi-View Foul Detection</h3>
          <p className="text-xs text-slate-400">
            Upload 2–3 camera angle clips to run any of the {runnableCount} live inference models.
          </p>
        </div>
        <Button size="sm" onClick={() => onNavigate('analyze')}>
          Go to Analyze Match
          <ArrowRight className="h-3.5 w-3.5" />
        </Button>
      </Card>
    </div>
  );
};
