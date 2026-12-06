import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertCircle,
  Camera,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Pause,
  Play,
  Plus,
  RotateCcw,
  Trash2,
  Upload,
} from 'lucide-react';
import { runModelComparison, runPrediction } from '@/services/api';
import type {
  ComparePredictResponse,
  ModelsRegistryResponse,
  SinglePredictResponse,
  SinglePredictionResult,
} from '@/types/api';
import { Badge, Button, Card, ProgressBar, cn, formatPercent } from '@/components/ui/Primitives';

interface AngleSlot {
  file: File;
  url: string;
  duration: number | null;
}

interface AnalyzeMatchPageProps {
  modelsRegistry: ModelsRegistryResponse | null;
  backendOnline: boolean;
  onAnalysisComplete: () => void;
  notify: (type: 'success' | 'error' | 'info', title: string, description?: string) => void;
}

const ACCEPTED_EXTENSIONS = ['.mp4', '.mkv', '.avi', '.mov', '.webm'];
const ANGLE_LABELS = ['Angle 1 · Main View', 'Angle 2 · Side View', 'Angle 3 · Alternate View'];

function severityBadgeVariant(label: string): 'green' | 'yellow' | 'red' | 'blue' {
  if (label === 'No offence') return 'green';
  if (label.includes('Yellow')) return 'yellow';
  if (label.includes('Red')) return 'red';
  return 'blue';
}

function RefereeCardIcon({ label }: { label: string }) {
  if (label === 'No offence') {
    return (
      <span className="inline-flex h-7 w-5 items-center justify-center rounded-[4px] border border-emerald-400/50 bg-emerald-500/20 text-[10px] font-bold text-emerald-300">
        OK
      </span>
    );
  }
  if (label.includes('Yellow')) {
    return <span className="inline-block h-7 w-5 rounded-[4px] bg-amber-400 shadow-sm" title="Yellow Card" />;
  }
  if (label.includes('Red')) {
    return <span className="inline-block h-7 w-5 rounded-[4px] bg-rose-500 shadow-sm" title="Red Card" />;
  }
  return (
    <span className="inline-flex h-7 w-5 items-center justify-center rounded-[4px] border border-sky-400/50 bg-sky-500/20 text-[10px] font-bold text-sky-300">
      F
    </span>
  );
}

const ResultBlock: React.FC<{ result: SinglePredictionResult }> = ({ result }) => {
  const [showDetails, setShowDetails] = useState(false);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Badge variant="green">{result.model_name}</Badge>
          <Badge variant="muted">
            Fused {result.views_used} Angle{result.views_used > 1 ? 's' : ''}
          </Badge>
        </div>
        <span className="flex items-center gap-1 text-xs text-slate-400">
          <Clock className="h-3.5 w-3.5" />
          {(result.inference_time_ms / 1000).toFixed(2)}s
        </span>
      </div>

      <div className="rounded-xl bg-white/5 p-4">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <span>Final Foul / Action Decision</span>
          <span className="font-mono text-emerald-400">
            {formatPercent(result.action.confidence, 1)}
          </span>
        </div>
        <div className="mt-1 text-xl font-bold text-white">{result.action.predicted_class}</div>
        <ProgressBar value={result.action.confidence * 100} className="mt-2.5 h-2" />
      </div>

      <div className="rounded-xl bg-white/5 p-4">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <span>Final Offence &amp; Card Decision</span>
          <span className="font-mono text-sky-400">
            {formatPercent(result.severity.confidence, 1)}
          </span>
        </div>
        <div className="mt-1.5 flex items-center gap-2.5">
          <RefereeCardIcon label={result.severity.predicted_class} />
          <span className="text-lg font-bold text-white">{result.severity.predicted_class}</span>
          <Badge variant={severityBadgeVariant(result.severity.predicted_class)}>
            {result.severity.offence_status}
          </Badge>
        </div>
        <ProgressBar
          value={result.severity.confidence * 100}
          colorClass={
            result.severity.predicted_class.includes('Red')
              ? 'bg-rose-500'
              : result.severity.predicted_class.includes('Yellow')
              ? 'bg-amber-400'
              : 'bg-sky-400'
          }
          className="mt-2.5 h-2"
        />
      </div>

      <p className="text-xs leading-relaxed text-slate-300">{result.summary}</p>

      <div>
        <button
          type="button"
          onClick={() => setShowDetails((s) => !s)}
          className="inline-flex items-center gap-1 text-xs font-medium text-slate-400 hover:text-white"
        >
          {showDetails ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
          {showDetails ? 'Hide Top-2 & All Probabilities' : 'Show Top-2 & All Probabilities'}
        </button>

        {showDetails && (
          <div className="mt-3 grid grid-cols-1 gap-4 rounded-xl border border-white/10 bg-[#0B0F14] p-4 sm:grid-cols-2">
            <div className="space-y-1.5">
              <div className="text-xs font-medium text-slate-300">Action Probabilities</div>
              {result.action.probabilities.map((p) => (
                <div key={p.class_name} className="flex justify-between text-xs text-slate-400">
                  <span>{p.class_name}</span>
                  <span className="font-mono">{formatPercent(p.confidence, 1)}</span>
                </div>
              ))}
            </div>
            <div className="space-y-1.5">
              <div className="text-xs font-medium text-slate-300">Severity Probabilities</div>
              {result.severity.probabilities.map((p) => (
                <div key={p.class_name} className="flex justify-between text-xs text-slate-400">
                  <span>{p.class_name}</span>
                  <span className="font-mono">{formatPercent(p.confidence, 1)}</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export const AnalyzeMatchPage: React.FC<AnalyzeMatchPageProps> = ({
  modelsRegistry,
  backendOnline,
  onAnalysisComplete,
  notify,
}) => {
  const availableModels = useMemo(() => {
    if (!modelsRegistry?.models) {
      return [
        { id: 'mvit_v2_s', name: 'MViT-v2-S', architecture: 'Multiscale Vision Transformer', frames: 16, loaded: true },
        { id: 'uniformerv2_b16', name: 'UniFormerV2-B16', architecture: 'UniFormerV2-B/16', frames: 8, loaded: true },
        { id: 'vjepa2_base', name: 'V-JEPA 2.1 Base', architecture: 'V-JEPA 2.1 ViT-B/16', frames: 16, loaded: true },
        { id: 'videomae_base', name: 'VideoMAE Base', architecture: 'VideoMAE-B/16', frames: 16, loaded: true },
        { id: 'slowfast_r50', name: 'SlowFast-R50', architecture: 'SlowFast ResNet-50', frames: 32, loaded: true },
        { id: 'tc_clip', name: 'TC-CLIP', architecture: 'TC-CLIP ViT-B/16', frames: 16, loaded: true },
      ];
    }
    return Object.values(modelsRegistry.models);
  }, [modelsRegistry]);

  const [angles, setAngles] = useState<(AngleSlot | null)[]>([null, null, null]);
  const [dragActive, setDragActive] = useState(false);
  const [selection, setSelection] = useState<string>('videomae_base');
  const [analyzing, setAnalyzing] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [isSyncPlaying, setIsSyncPlaying] = useState(false);

  const [singleRes, setSingleRes] = useState<SinglePredictResponse | null>(null);
  const [compareRes, setCompareRes] = useState<ComparePredictResponse | null>(null);

  const multiInputRef = useRef<HTMLInputElement | null>(null);
  const slotInputRefs = [
    useRef<HTMLInputElement | null>(null),
    useRef<HTMLInputElement | null>(null),
    useRef<HTMLInputElement | null>(null),
  ];
  const videoRefs = useRef<(HTMLVideoElement | null)[]>([null, null, null]);
  const anglesRef = useRef(angles);
  anglesRef.current = angles;

  useEffect(() => {
    return () => {
      anglesRef.current.forEach((slot) => {
        if (slot?.url) URL.revokeObjectURL(slot.url);
      });
    };
  }, []);

  const validateFile = (file: File): boolean => {
    const ext = `.${file.name.split('.').pop()?.toLowerCase() ?? ''}`;
    if (!ACCEPTED_EXTENSIONS.includes(ext)) {
      const msg = `Unsupported format "${ext}". Accepted: ${ACCEPTED_EXTENSIONS.join(', ')}`;
      setErrorMsg(msg);
      notify('error', 'Unsupported video file', msg);
      return false;
    }
    return true;
  };

  const assignSlot = (index: number, file: File | null) => {
    if (!file || !validateFile(file)) return;
    setAngles((prev) => {
      const next = [...prev];
      if (next[index]?.url) URL.revokeObjectURL(next[index]!.url);
      next[index] = {
        file,
        url: URL.createObjectURL(file),
        duration: null,
      };
      return next;
    });
    setErrorMsg(null);
    setSingleRes(null);
    setCompareRes(null);
    setIsSyncPlaying(false);
  };

  const assignMultipleFiles = (fileList: FileList | File[]) => {
    const validFiles = Array.from(fileList).filter(validateFile).slice(0, 3);
    if (!validFiles.length) return;

    setAngles((prev) => {
      const next = [...prev];
      let fileIdx = 0;

      for (let i = 0; i < 3 && fileIdx < validFiles.length; i++) {
        if (!next[i]) {
          next[i] = {
            file: validFiles[fileIdx],
            url: URL.createObjectURL(validFiles[fileIdx]),
            duration: null,
          };
          fileIdx++;
        }
      }
      for (let i = 0; i < 3 && fileIdx < validFiles.length; i++) {
        if (next[i]?.url) URL.revokeObjectURL(next[i]!.url);
        next[i] = {
          file: validFiles[fileIdx],
          url: URL.createObjectURL(validFiles[fileIdx]),
          duration: null,
        };
        fileIdx++;
      }
      return next;
    });
    setErrorMsg(null);
    setSingleRes(null);
    setCompareRes(null);
    setIsSyncPlaying(false);
  };

  const removeSlot = (index: number) => {
    setAngles((prev) => {
      const next = [...prev];
      if (next[index]?.url) URL.revokeObjectURL(next[index]!.url);
      next[index] = null;
      return next;
    });
    setSingleRes(null);
    setCompareRes(null);
  };

  const togglePlayAll = () => {
    const activeVideos = videoRefs.current.filter((v): v is HTMLVideoElement => v !== null);
    if (!activeVideos.length) return;
    if (isSyncPlaying) {
      activeVideos.forEach((v) => v.pause());
      setIsSyncPlaying(false);
    } else {
      activeVideos.forEach((v) => v.play().catch(() => {}));
      setIsSyncPlaying(true);
    }
  };

  const restartAll = () => {
    videoRefs.current.forEach((v) => {
      if (v) v.currentTime = 0;
    });
  };

  const activeSlots = angles.filter((slot): slot is AngleSlot => slot !== null);
  const activeFiles = activeSlots.map((s) => s.file);

  const handleAnalyze = async () => {
    if (!activeFiles.length || !backendOnline) return;
    setAnalyzing(true);
    setUploadProgress(0);
    setErrorMsg(null);
    setSingleRes(null);
    setCompareRes(null);

    try {
      if (selection === 'compare') {
        const res = await runModelComparison(activeFiles, setUploadProgress);
        setCompareRes(res);
        notify('success', 'All-Model Comparison Complete', res.agreement.summary);
      } else {
        const res = await runPrediction(activeFiles, selection, setUploadProgress);
        setSingleRes(res);
        notify(
          'success',
          `Multi-View Decision (${activeFiles.length} Angle${activeFiles.length > 1 ? 's' : ''})`,
          `${res.prediction.action.predicted_class} · ${res.prediction.severity.predicted_class}`
        );
      }
      onAnalysisComplete();
    } catch (err: any) {
      const msg = err?.message || 'Inference failed.';
      setErrorMsg(msg);
      notify('error', 'Analysis Failed', msg);
    } finally {
      setAnalyzing(false);
    }
  };

  const selectedMeta = availableModels.find((m) => m.id === selection);

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* Left Column: Multi-Angle Upload (2-3 clips) & 4-Model Selector */}
      <Card className="lg:col-span-7 p-5 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-white">
              1. Upload Match Angles (2–3 Clips Recommended)
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Multi-view models fuse features across camera angles to make one final decision.
            </p>
          </div>
          <Badge variant={activeFiles.length >= 2 ? 'green' : 'muted'}>
            <Camera className="h-3 w-3" />
            {activeFiles.length}/3 Angles Ready
          </Badge>
        </div>

        {/* Multi-File Drop Banner */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            if (e.dataTransfer.files?.length) {
              assignMultipleFiles(e.dataTransfer.files);
            }
          }}
          className={cn(
            'flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-5 text-center transition-colors',
            dragActive
              ? 'border-emerald-400 bg-emerald-500/10'
              : 'border-white/15 bg-[#0B0F14] hover:border-white/25'
          )}
        >
          <Upload className="h-6 w-6 text-emerald-400" />
          <p className="mt-2 text-sm font-medium text-white">
            Drag &amp; drop 2–3 camera clips at once
          </p>
          <p className="mt-0.5 text-xs text-slate-400">
            or add angles individually below ({ACCEPTED_EXTENSIONS.join(', ')})
          </p>
          <input
            ref={multiInputRef}
            type="file"
            multiple
            accept={ACCEPTED_EXTENSIONS.join(',')}
            className="hidden"
            onChange={(e) => {
              if (e.target.files?.length) assignMultipleFiles(e.target.files);
            }}
          />
          <Button
            type="button"
            variant="secondary"
            size="sm"
            className="mt-3"
            onClick={() => multiInputRef.current?.click()}
          >
            Select 2–3 Video Clips
          </Button>
        </div>

        {/* 3 Angle Video Slots Grid */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          {angles.map((slot, idx) => (
            <div
              key={idx}
              className="flex flex-col justify-between rounded-xl border border-white/10 bg-[#0B0F14] p-3"
            >
              <div className="mb-2 flex items-center justify-between gap-1">
                <span className="text-xs font-medium text-slate-300">{ANGLE_LABELS[idx]}</span>
                {slot && (
                  <button
                    type="button"
                    onClick={() => removeSlot(idx)}
                    className="rounded p-1 text-slate-400 hover:bg-rose-500/15 hover:text-rose-300"
                    aria-label={`Remove Angle ${idx + 1}`}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>

              <input
                ref={slotInputRefs[idx]}
                type="file"
                accept={ACCEPTED_EXTENSIONS.join(',')}
                className="hidden"
                onChange={(e) => assignSlot(idx, e.target.files?.[0] ?? null)}
              />

              {slot ? (
                <div className="space-y-2">
                  <video
                    ref={(el) => {
                      videoRefs.current[idx] = el;
                    }}
                    src={slot.url}
                    controls
                    muted
                    playsInline
                    onLoadedMetadata={(e) => {
                      const d = e.currentTarget.duration;
                      setAngles((prev) =>
                        prev.map((item, i) => (i === idx && item ? { ...item, duration: d } : item))
                      );
                    }}
                    className="aspect-video w-full rounded-lg bg-black object-contain"
                  />
                  <div className="flex items-center justify-between gap-2 text-[11px] text-slate-400">
                    <span className="truncate text-slate-200">{slot.file.name}</span>
                    <span className="shrink-0 font-mono">
                      {slot.duration ? `${slot.duration.toFixed(1)}s` : ''}
                    </span>
                  </div>
                </div>
              ) : (
                <button
                  type="button"
                  onClick={() => slotInputRefs[idx].current?.click()}
                  className="flex aspect-video w-full flex-col items-center justify-center rounded-lg border border-dashed border-white/15 text-xs text-slate-400 hover:border-emerald-400/50 hover:text-emerald-300 transition-colors"
                >
                  <Plus className="h-5 w-5" />
                  <span className="mt-1">Add Angle {idx + 1}</span>
                </button>
              )}
            </div>
          ))}
        </div>

        {/* Sync Playback Bar */}
        {activeFiles.length >= 2 && (
          <div className="flex items-center justify-between rounded-xl bg-white/5 px-3.5 py-2 text-xs">
            <span className="text-slate-300">
              Synchronized Multi-Angle Playback ({activeFiles.length} views)
            </span>
            <div className="flex items-center gap-2">
              <Button type="button" size="sm" variant="secondary" onClick={togglePlayAll}>
                {isSyncPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                {isSyncPlaying ? 'Pause All' : 'Play All'}
              </Button>
              <Button type="button" size="sm" variant="ghost" onClick={restartAll} title="Restart all clips">
                <RotateCcw className="h-3.5 w-3.5" />
              </Button>
            </div>
          </div>
        )}

        {/* Step 2: Choose Model (4 models + Compare All) */}
        <div className="space-y-2.5 border-t border-white/10 pt-4">
          <div className="text-sm font-semibold text-white">2. Choose AI Model</div>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
            {availableModels.map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => setSelection(m.id)}
                className={cn(
                  'rounded-lg border px-3 py-2.5 text-left text-xs font-medium transition-colors',
                  selection === m.id
                    ? 'border-emerald-500 bg-emerald-500/15 text-emerald-300'
                    : 'border-white/10 bg-white/5 text-slate-300 hover:bg-white/10'
                )}
              >
                <div className="truncate font-semibold">{m.name}</div>
                <div className="mt-0.5 text-[11px] text-slate-400">{m.frames} frames</div>
              </button>
            ))}

            <button
              type="button"
              onClick={() => setSelection('compare')}
              className={cn(
                'rounded-lg border px-3 py-2.5 text-left text-xs font-medium transition-colors sm:col-span-2',
                selection === 'compare'
                  ? 'border-amber-400 bg-amber-500/15 text-amber-300'
                  : 'border-white/10 bg-white/5 text-slate-300 hover:bg-white/10'
              )}
            >
              <div className="font-semibold">Compare All {availableModels.length} Models</div>
              <div className="mt-0.5 text-[11px] text-slate-400">
                Run every model on the same camera angles
              </div>
            </button>
          </div>
          {selectedMeta && (
            <p className="text-xs text-slate-400">
              {selectedMeta.architecture} &middot; {selectedMeta.frames} frames per angle
            </p>
          )}
        </div>

        {errorMsg && (
          <div className="flex items-start gap-2 rounded-lg bg-rose-500/10 p-3 text-xs text-rose-300">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{errorMsg}</span>
          </div>
        )}

        {analyzing && (
          <div className="space-y-1.5">
            <div className="flex justify-between text-xs text-slate-400">
              <span>
                {uploadProgress < 100
                  ? `Uploading ${activeFiles.length} angle(s)...`
                  : selection === 'compare'
                  ? `Running all ${availableModels.length} models...`
                  : `Fusing ${activeFiles.length} angle(s) & running model...`}
              </span>
              <span>{uploadProgress}%</span>
            </div>
            <ProgressBar value={uploadProgress} />
          </div>
        )}

        <Button
          type="button"
          size="lg"
          className="w-full"
          disabled={!activeFiles.length || analyzing || !backendOnline}
          onClick={handleAnalyze}
        >
          {analyzing ? (
            <>
              <Activity className="h-4 w-4 animate-spin" />
              Analyzing {activeFiles.length} Camera Angle{activeFiles.length > 1 ? 's' : ''}...
            </>
          ) : (
            `Get Final Decision (${activeFiles.length} Angle${activeFiles.length === 1 ? '' : 's'})`
          )}
        </Button>
      </Card>

      {/* Right Column: Final Multi-View Decision */}
      <Card className="lg:col-span-5 flex flex-col p-5">
        <div className="mb-4 flex items-center justify-between border-b border-white/10 pb-3">
          <h2 className="text-base font-semibold text-white">3. Final Multi-View Decision</h2>
          {(singleRes || compareRes) && (
            <Badge variant="green">
              <CheckCircle2 className="h-3 w-3" />
              Completed
            </Badge>
          )}
        </div>

        {!analyzing && !singleRes && !compareRes && (
          <div className="flex flex-1 flex-col items-center justify-center py-14 text-center">
            <div className="flex h-14 w-14 items-center justify-center rounded-2xl border border-emerald-500/20 bg-emerald-500/10 text-emerald-400">
              <svg viewBox="0 0 24 24" className="h-7 w-7" fill="none" stroke="currentColor" strokeWidth="1.6">
                <circle cx="12" cy="12" r="9.5" />
                <polygon points="12,7.2 15.8,10 14.3,14.4 9.7,14.4 8.2,10" fill="currentColor" fillOpacity="0.2" />
                <line x1="12" y1="2.5" x2="12" y2="7.2" />
                <line x1="21" y1="9" x2="15.8" y2="10" />
                <line x1="17.6" y1="19.6" x2="14.3" y2="14.4" />
                <line x1="6.4" y1="19.6" x2="9.7" y2="14.4" />
                <line x1="3" y1="9" x2="8.2" y2="10" />
              </svg>
            </div>
            <p className="mt-3 text-sm font-medium text-slate-300">Ready for Multi-View Review</p>
            <p className="mt-1 max-w-xs text-xs text-slate-500">
              Upload 2–3 video clips from different angles of the foul, then click Get Final Decision
              to fuse all views into one VAR verdict.
            </p>
          </div>
        )}

        {analyzing && (
          <div className="flex flex-1 flex-col items-center justify-center py-14 text-center">
            <Activity className="h-8 w-8 animate-spin text-emerald-400" />
            <p className="mt-3 text-sm font-medium text-white">
              Fusing {activeFiles.length} camera angle{activeFiles.length > 1 ? 's' : ''}...
            </p>
            <p className="mt-1 text-xs text-slate-400">
              Extracting frames from each angle and pooling multi-view features
            </p>
          </div>
        )}

        {singleRes && !analyzing && <ResultBlock result={singleRes.prediction} />}

        {compareRes && !analyzing && (
          <div className="space-y-4">
            <div className="rounded-lg bg-white/5 p-3 text-xs text-slate-200">
              {compareRes.agreement.summary}
            </div>
            <div className="space-y-4 max-h-[680px] overflow-y-auto pr-1">
              {Object.values(compareRes.results).map((res) => (
                <div key={res.model_id} className="rounded-xl border border-white/10 p-4">
                  <ResultBlock result={res} />
                </div>
              ))}
            </div>
          </div>
        )}
      </Card>
    </div>
  );
};
