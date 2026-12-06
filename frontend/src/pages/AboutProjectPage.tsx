import React from 'react';
import { AlertTriangle, ArrowRight } from 'lucide-react';
import type { MetricsPayload, PageId } from '@/types/api';
import { Button, Card, formatPercent } from '@/components/ui/Primitives';

interface AboutProjectPageProps {
  metrics: MetricsPayload | null;
  onNavigate: (page: PageId) => void;
}

const STEPS = [
  'Football Video',
  'Frame Extraction',
  'Preprocessing',
  'Deep Learning Model',
  'Foul Classification',
  'Confidence Score',
];

export const AboutProjectPage: React.FC<AboutProjectPageProps> = ({ metrics, onNavigate }) => {
  const mvit = metrics?.models.mvit_v2_s;
  const unif = metrics?.models.uniformerv2_b16;

  return (
    <div className="space-y-6">
      <Card className="p-6">
        <h2 className="text-xl font-bold text-white">
          Football Foul Detection Using Deep Learning
        </h2>
        <p className="mt-2 text-sm leading-relaxed text-slate-300">
          PITCHVISION AI is a Video Assistant Referee (VAR) decision-support prototype trained on
          the SoccerNet-MVFoul dataset. It connects two multi-task deep learning video models
          (MViT-v2-S and UniFormerV2-B16) to classify both the foul action (8 classes) and offence
          severity (4 classes) from match video clips.
        </p>

        <div className="mt-4 flex items-start gap-2.5 rounded-lg bg-amber-500/10 p-3.5 text-xs text-amber-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <span>
            This system is an AI-based decision-support prototype for academic demonstration and
            VAR research, not an official referee replacement.
          </span>
        </div>
      </Card>

      {/* Simple Pipeline Flow */}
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

        {/* Visual Football Referee Decisions Legend */}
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

      {/* Dataset & Models */}
      <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
        <Card className="p-5">
          <h3 className="text-sm font-semibold text-white">SoccerNet-MVFoul Dataset</h3>
          <p className="mt-2 text-xs leading-relaxed text-slate-300">
            Multi-view football foul clips annotated across 8 foul types (Tackling, Standing
            tackling, High leg, Holding, Pushing, Elbowing, Challenge, Dive) and 4 severity levels
            (No offence, Offence + No card, Yellow card, Red card). Test split:{' '}
            {metrics?.dataset_info.test_samples ?? 251} clips.
          </p>
        </Card>

        <Card className="p-5">
          <h3 className="text-sm font-semibold text-white">MViT-v2-S</h3>
          <p className="mt-2 text-xs leading-relaxed text-slate-300">
            Multiscale Vision Transformer sampling 16 frames per view at 224&times;224 resolution,
            combining view features via mean + max pooling.
            {mvit && (
              <>
                {' '}
                Test Action Accuracy: {formatPercent(mvit.test_metrics.action_accuracy, 1)}, Test
                Severity Accuracy: {formatPercent(mvit.test_metrics.severity_accuracy, 1)}.
              </>
            )}
          </p>
        </Card>

        <Card className="p-5">
          <h3 className="text-sm font-semibold text-white">UniFormerV2-B16</h3>
          <p className="mt-2 text-xs leading-relaxed text-slate-300">
            CLIP-pretrained Unified Transformer V2 sampling 8 frames per view with Local MHRA and
            Global UniFormer blocks.
            {unif && (
              <>
                {' '}
                Test Action Accuracy: {formatPercent(unif.test_metrics.action_accuracy, 1)}, Test
                Severity Accuracy: {formatPercent(unif.test_metrics.severity_accuracy, 1)}.
              </>
            )}
          </p>
        </Card>
      </div>

      <Card className="flex flex-wrap items-center justify-between gap-4 p-5">
        <div>
          <h3 className="text-sm font-semibold text-white">Try Live Foul Detection</h3>
          <p className="text-xs text-slate-400">
            Upload any match video clip to test both models.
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
