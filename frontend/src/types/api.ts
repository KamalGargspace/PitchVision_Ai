export type PageId =
  | 'dashboard'
  | 'analyze'
  | 'comparison'
  | 'analytics'
  | 'history'
  | 'about';

export type ModelId = string;

export interface HealthResponse {
  status: 'ok' | 'degraded';
  backend: string;
  device: string;
  models_loaded: number;
  total_models: number;
  models: Record<
    string,
    {
      name: string;
      loaded: boolean;
      error?: string | null;
    }
  >;
}

export interface ClassMetricRow {
  label: string;
  precision: number;
  recall: number;
  f1_score: number;
  support: number;
}

export interface ReportSection {
  classes: ClassMetricRow[];
  accuracy: number | null;
  total_support: number | null;
  macro_avg: ClassMetricRow | null;
  weighted_avg: ClassMetricRow | null;
}

export interface HistoryEpochRow {
  epoch: number;
  train_loss?: number;
  valid_loss?: number;
  train_action_acc?: number;
  train_severity_acc?: number;
  valid_action_acc?: number;
  valid_action_bal_acc?: number;
  valid_action_f1?: number;
  valid_severity_acc?: number;
  valid_severity_bal_acc?: number;
  valid_severity_f1?: number;
  valid_score?: number;
}

export interface ModelAnalytics {
  id: string;
  folder: string;
  name: string;
  architecture: string;
  frames: number;
  image_size: number;
  views: number;
  checkpoint_exists: boolean;
  checkpoint_size_mb: number | null;
  test_metrics: {
    action_accuracy?: number;
    action_balanced_accuracy?: number;
    action_f1_macro?: number;
    severity_accuracy?: number;
    severity_balanced_accuracy?: number;
    severity_f1_macro?: number;
    combined_balanced_accuracy?: number;
    best_checkpoint_epoch?: number;
  };
  combined_balanced_accuracy: number | null;
  classification_summary: {
    test_samples: number | null;
    action_macro_precision: number | null;
    action_macro_recall: number | null;
    action_macro_f1: number | null;
    severity_macro_precision: number | null;
    severity_macro_recall: number | null;
    severity_macro_f1: number | null;
  };
  classification_report: {
    action: ReportSection | null;
    severity: ReportSection | null;
    raw: string;
  };
  training_summary: {
    total_epochs: number;
    best_epoch: number;
    best_valid_score: number | null;
    best_valid_action_acc: number | null;
    best_valid_action_bal_acc: number | null;
    best_valid_severity_acc: number | null;
    best_valid_severity_bal_acc: number | null;
    min_valid_loss: number | null;
    min_valid_loss_epoch: number | null;
    initial_train_loss: number | null;
    final_train_loss: number | null;
    initial_valid_loss: number | null;
    final_valid_loss: number | null;
  };
  history: HistoryEpochRow[];
  graphs: {
    training_curves: string | null;
    cm_action: string | null;
    cm_severity: string | null;
  };
  runtime?: {
    loaded: boolean;
    device: string | null;
    parameters: number | null;
    checkpoint_epoch: number | null;
    checkpoint_score: number | null;
  };
}

export interface ComparisonMetricRow {
  key: string;
  label: string;
  values: Record<string, number | null>;
  higher_is_better: boolean;
  winner: string;
  winner_name: string;
  source: string;
}

export interface MetricsPayload {
  model_order: string[];
  models: Record<string, ModelAnalytics>;
  comparison_table: Array<{
    id: string;
    Model: string;
    Action_Acc: number | null;
    Action_Bal_Acc: number | null;
    Action_Macro_F1: number | null;
    Severity_Acc: number | null;
    Severity_Bal_Acc: number | null;
    Severity_Macro_F1: number | null;
    Combined_Bal_Acc: number | null;
  }>;
  comparison_summary: {
    overall_winner: string | null;
    overall_winner_name: string;
    win_counts: Record<string, number>;
    total_compared: number;
    metric_breakdown: ComparisonMetricRow[];
    insights: string[];
  };
  comparison_graphs: Record<string, string | null>;
  dataset_info: {
    name: string;
    test_samples: number | null;
    num_action_classes: number;
    num_severity_classes: number;
    views_per_sample: number;
  };
}

export interface ClassProbability {
  class_name: string;
  confidence: number;
}

export interface VideoMetadata {
  duration_seconds: number | null;
  fps: number | null;
  width: number | null;
  height: number | null;
  total_frames: number | null;
  sampled_frames: number;
}

export interface SinglePredictionResult {
  model_id: string;
  model_name: string;
  architecture: string;
  frames_sampled: number;
  views_used: number;
  preprocessing_time_ms: number;
  inference_time_ms: number;
  total_time_ms: number;
  video_metadata: VideoMetadata;
  secondary_video_metadata: VideoMetadata | null;
  view_metadata_list?: VideoMetadata[];
  action: {
    predicted_class: string;
    confidence: number;
    top2: ClassProbability[];
    probabilities: ClassProbability[];
  };
  severity: {
    predicted_class: string;
    confidence: number;
    offence_status: string;
    card_decision: string;
    top2: ClassProbability[];
    probabilities: ClassProbability[];
  };
  summary: string;
}

export interface SinglePredictResponse {
  history_id: string;
  created_at: string;
  filename: string;
  secondary_filename: string | null;
  filenames?: string[];
  views_used?: number;
  mode: 'single';
  prediction: SinglePredictionResult;
}

export interface ComparePredictResponse {
  history_id: string;
  created_at: string;
  filename: string;
  secondary_filename: string | null;
  filenames?: string[];
  views_used?: number;
  mode: 'compare';
  results: Record<string, SinglePredictionResult>;
  agreement: {
    action_match: boolean;
    severity_match: boolean;
    faster_model: string;
    summary: string;
  };
}

export interface PredictionHistoryEntry {
  id: string;
  created_at: string;
  filename: string;
  secondary_filename: string | null;
  filenames?: string[];
  views_used?: number;
  mode: 'single' | 'compare';
  model_selection: string;
  model_label: string;
  predicted_action: string;
  action_confidence: number;
  predicted_severity: string;
  severity_confidence: number;
  offence_status: string;
  card_decision: string;
  inference_time_ms: number;
  status: string;
  result:
    | SinglePredictionResult
    | {
        results?: Record<string, SinglePredictionResult>;
        mvit_v2_s?: SinglePredictionResult;
        uniformerv2_b16?: SinglePredictionResult;
        agreement: ComparePredictResponse['agreement'];
      };
}

export interface ModelsRegistryResponse {
  device: string;
  supported_extensions: string[];
  models: Record<
    string,
    {
      id: string;
      name: string;
      architecture: string;
      loaded: boolean;
      error?: string;
      frames: number;
      image_size: number;
      views: number;
      parameters?: number;
      checkpoint_path: string;
      checkpoint_epoch?: number;
      checkpoint_score?: number;
      checkpoint_best_score?: number;
      load_time_ms?: number;
      normalization?: string;
      action_classes: string[];
      severity_classes: string[];
    }
  >;
}
