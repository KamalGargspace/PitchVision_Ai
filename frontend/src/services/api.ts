import type {
  ComparePredictResponse,
  HealthResponse,
  MetricsPayload,
  ModelId,
  ModelsRegistryResponse,
  PredictionHistoryEntry,
  SinglePredictResponse,
} from '@/types/api';

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const data = await response.json();
      if (data?.detail) {
        message = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
      }
    } catch {
      // ignore json parse failure
    }
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}

export const api = {
  getHealth: () => fetchJson<HealthResponse>('/api/health'),
  getModels: () => fetchJson<ModelsRegistryResponse>('/api/models'),
  getMetrics: () => fetchJson<MetricsPayload>('/api/metrics'),
  getPredictions: (model?: string, search?: string) => {
    const params = new URLSearchParams();
    if (model && model !== 'all') params.set('model', model);
    if (search && search.trim()) params.set('search', search.trim());
    const qs = params.toString();
    return fetchJson<{ items: PredictionHistoryEntry[]; total: number }>(
      `/api/predictions${qs ? `?${qs}` : ''}`
    );
  },
  deletePrediction: (id: string) =>
    fetchJson<{ deleted: boolean; id: string }>(`/api/predictions/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),
};

function uploadWithProgress<T>(
  url: string,
  formData: FormData,
  onProgress?: (percent: number) => void
): Promise<T> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', url);

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) {
        onProgress(Math.round((event.loaded / event.total) * 100));
      }
    };

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as T);
        } catch {
          reject(new Error('Invalid JSON response from server.'));
        }
      } else {
        let message = `Inference failed (${xhr.status})`;
        try {
          const err = JSON.parse(xhr.responseText);
          if (err?.detail) message = err.detail;
        } catch {
          // ignore
        }
        reject(new Error(message));
      }
    };

    xhr.onerror = () => {
      reject(new Error('Network error while contacting backend inference API.'));
    };

    xhr.send(formData);
  });
}

export function runPrediction(
  videos: File[],
  model: ModelId,
  onUploadProgress?: (percent: number) => void
): Promise<SinglePredictResponse> {
  const form = new FormData();
  videos.forEach((file) => form.append('videos', file));
  form.append('model', model);
  return uploadWithProgress<SinglePredictResponse>('/api/predict', form, onUploadProgress);
}

export function runModelComparison(
  videos: File[],
  onUploadProgress?: (percent: number) => void,
  models?: string[]
): Promise<ComparePredictResponse> {
  const form = new FormData();
  videos.forEach((file) => form.append('videos', file));
  if (models?.length) {
    form.append('models', models.join(','));
  }
  return uploadWithProgress<ComparePredictResponse>('/api/compare', form, onUploadProgress);
}
