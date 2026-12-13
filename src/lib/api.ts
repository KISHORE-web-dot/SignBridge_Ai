import type {
  AuthStatus,
  LabelInventoryItem,
  ModelEvaluation,
  OnnxRuntimeStatus,
  PredictionResult,
  SampleRecord,
  Stage2ManifestRow,
  Stage2PredictionResult,
  TrainRequestConfig,
  ValidationReport,
} from '../types/signbridge';

// Keep admin session token strictly in memory (never localStorage/sessionStorage)
let adminToken: string | null = null;

export function setAdminToken(token: string | null): void {
  adminToken = token;
}

export function getAdminToken(): string | null {
  return adminToken;
}

function withAuthHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...(extra ?? {}) };
  if (adminToken) {
    headers.Authorization = `Bearer ${adminToken}`;
  }
  return headers;
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const body = (await res.json()) as { error?: string };
      if (body.error) message = body.error;
    } catch {
      // ignore non-json error body
    }
    throw new Error(message);
  }
  return (await res.json()) as T;
}

export function fetchAuthStatusApi(): Promise<AuthStatus> {
  return requestJson<AuthStatus>('/api/auth/status', {
    headers: withAuthHeaders(),
  });
}

export async function setupAdminApi(
  passcode: string
): Promise<{ authenticated: boolean; role: 'admin'; token: string }> {
  const res = await requestJson<{ authenticated: boolean; role: 'admin'; token: string }>(
    '/api/auth/setup',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ passcode }),
    }
  );
  setAdminToken(res.token);
  return res;
}

export async function loginAdminApi(
  passcode: string
): Promise<{ authenticated: boolean; role: 'admin'; token: string }> {
  const res = await requestJson<{ authenticated: boolean; role: 'admin'; token: string }>(
    '/api/auth/login',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ passcode }),
    }
  );
  setAdminToken(res.token);
  return res;
}

export async function logoutAdminApi(): Promise<void> {
  try {
    await requestJson('/api/auth/logout', {
      method: 'POST',
      headers: withAuthHeaders(),
    });
  } finally {
    setAdminToken(null);
  }
}

export function validateDatasetApi(dataset: 'real' | 'synthetic'): Promise<ValidationReport> {
  return requestJson<ValidationReport>(`/api/dataset/validate?dataset=${dataset}`);
}

export function fetchSamplesApi(params: {
  dataset?: 'real' | 'synthetic';
  label?: string;
  limit?: number;
  random?: boolean;
}): Promise<{
  datasetKey: string;
  totalMatching: number;
  totalDataset: number;
  samples: SampleRecord[];
}> {
  const qs = new URLSearchParams();
  if (params.dataset) qs.set('dataset', params.dataset);
  if (params.label) qs.set('label', params.label);
  if (params.limit) qs.set('limit', String(params.limit));
  if (params.random) qs.set('random', 'true');
  return requestJson(`/api/dataset/samples?${qs.toString()}`);
}

export function saveSampleApi(
  label: string,
  features: number[]
): Promise<{
  saved: boolean;
  timestamp: string;
  label: string;
  labelCount: number;
  totalSamples: number;
}> {
  return requestJson('/api/dataset/samples', {
    method: 'POST',
    headers: withAuthHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ label, features }),
  });
}

export function fetchModelStatusApi(): Promise<ModelEvaluation> {
  return requestJson<ModelEvaluation>('/api/model/status');
}

export function trainModelApi(config: TrainRequestConfig): Promise<ModelEvaluation> {
  return requestJson<ModelEvaluation>('/api/model/train', {
    method: 'POST',
    headers: withAuthHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(config),
  });
}

export function predictApi(
  features: number[],
  engine: 'rf' | 'onnx' = 'rf'
): Promise<PredictionResult> {
  return requestJson<PredictionResult>('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ features, engine }),
  });
}

export function fetchOnnxStatusApi(): Promise<OnnxRuntimeStatus> {
  return requestJson<OnnxRuntimeStatus>('/api/onnx/status');
}

export function predictOnnxStage2Api(frames: number[][]): Promise<Stage2PredictionResult> {
  return requestJson<Stage2PredictionResult>('/api/onnx/predict/stage2', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ frames }),
  });
}

export function fetchLabelsApi(): Promise<{ labels: LabelInventoryItem[] }> {
  return requestJson('/api/labels');
}

export function fetchStage2ManifestApi(): Promise<{ entries: Stage2ManifestRow[] }> {
  return requestJson('/api/stage2/manifest');
}

export function addStage2ManifestApi(
  row: Stage2ManifestRow
): Promise<{ entry: Stage2ManifestRow }> {
  return requestJson('/api/stage2/manifest', {
    method: 'POST',
    headers: withAuthHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(row),
  });
}

export async function downloadCsvApi(
  dataset: 'real' | 'synthetic' | 'manifest',
  filename: string
): Promise<void> {
  const res = await fetch(`/api/dataset/export?dataset=${dataset}`, {
    credentials: 'same-origin',
    headers: withAuthHeaders(),
  });
  if (!res.ok) {
    let message = `Export failed (${res.status})`;
    try {
      const body = (await res.json()) as { error?: string };
      if (body.error) message = body.error;
    } catch {
      // ignore non-json error body
    }
    throw new Error(message);
  }
  const contentType = res.headers.get('content-type') ?? '';
  const text = await res.text();
  if (contentType.includes('text/html') || text.trimStart().startsWith('<!doctype html')) {
    throw new Error('Download was intercepted by browser cookie check. Refresh the page and retry.');
  }

  const blob = new Blob([text], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

