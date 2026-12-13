export type Dataset = {
  id: string
  symbol: string
  source: string
  step: number
  rows: number
  start: number
  end: number
  missing: number
  gap_count: number
  duplicates: number
  size_bytes: number
  derived_sha256: string
  origin?: string
  gaps: { after: number; missing: number }[]
}
export type Metrics = {
  n: number
  mae_bps: number
  zero_mae_bps: number
  brier: number
  coverage: number
  balanced_accuracy: number
  macro_f1: number
  mae_difference_ci95: number[]
}
export type Config = {
  dataset: string
  model: string
  horizons: number[]
  seed: number
  window: number
  epochs: number
  fold: number
  run?: string
}
export type Run = {
  id: string
  kind: string
  created: number
  config: Config
  metrics: Record<string, Metrics>
  hardware?: { device: string; parameters: number; epochs: number }
  validation_mae?: number
}
export type Job = {
  id: string
  kind: string
  state: string
  created: number
  updated: number
  config: Record<string, unknown>
  result: { run?: string; dataset?: string } | null
  error: string | null
}
export type Log = {
  seq: number
  kind: string
  created: number
  body: Record<string, number | string>
}
export type System = {
  cpu_pct: number
  ram_used_gib: number
  ram_gib: number
  free_disk_gib: number
  worker: boolean
  gpu?: { gpu: string; cuda: boolean; torch: string }
}
export type Forecast = {
  origin: number
  horizon: number
  prediction: number
  actual: number
  outcome_at: number
  q: number[]
  prob: number[]
}
export type Trade = {
  origin: number
  fill: number
  close: number
  side: string
  net: string
  fees: string
  gross: string
  balance: string
  reason: string
}
export type PaperReport = {
  id: string
  kind: string
  metrics: {
    closed: number
    closed_pnl: string
    closed_fees: string
    max_drawdown: number
    rejects: number
    balance: string
  }
  ledger: Trade[]
  equity: { time: number; value: number }[]
  assumptions: string
}
export type TrainCard = Run & {
  preprocessing: { sizes: Record<string, number>; bounds: Record<string, number[]> }
  dataset: Dataset
  temperature: number[]
  inference_ms_per_window: number
}
export type Task = (url: string, body?: unknown) => Promise<string | undefined>
export const num = (n: number | undefined, d = 2) =>
  n == null ? '—' : n.toLocaleString('ru-RU', { maximumFractionDigits: d })
export const date = (t: number | undefined, full = false) =>
  t == null
    ? '—'
    : new Date(t * 1000).toLocaleString('ru-RU', {
        timeZone: localStorage.getItem('hall-zone') || 'UTC',
        day: '2-digit',
        month: '2-digit',
        ...(full ? { year: 'numeric' as const } : {}),
        hour: '2-digit',
        minute: '2-digit',
      })
export const source = (s: string) =>
  ({
    binance: 'Binance Spot',
    fixture: 'Синтетика',
    'fixture-file': 'Синтетика · файл',
    'fixture-trades': 'Синтетика · сделки',
    collector: 'Binance · сборщик',
    import: 'Локальный импорт',
    trades: 'Импорт сделок',
  })[s] || s
export const kind = (s: string) =>
  ({
    train: 'Обучение',
    fixture: 'Тестовая выборка',
    archive: 'Загрузка архива',
    backtest: 'Бэктест',
    paper: 'Paper-сессия',
    collector: 'Сбор котировок',
    storm: 'Проверка Storm',
    search: 'Optuna',
    campaign: 'Исследовательская кампания',
    'campaign-holdout': 'Финальная оценка кампании',
    'campaign-paper': 'Наблюдение замороженной модели',
    import: 'Импорт',
    live: 'Live paper',
    reproduce: 'Повтор записи',
    depth: 'Стакан L2',
    build: 'Сборка выборки',
    holdout: 'Итоговый holdout',
    stress: 'Сравнение сценариев',
  })[s] || s
export const state = (s: string) =>
  ({
    queued: 'В очереди',
    running: 'Выполняется',
    completed: 'Готово',
    interrupted: 'Прервано',
    paused: 'Пауза',
    pausing: 'Переход на паузу',
    cancelling: 'Остановка',
    cancelled: 'Отменено',
    failed: 'Ошибка',
  })[s] || s
export async function api<T>(url: string, body?: unknown): Promise<T> {
  const init: RequestInit =
    body === undefined
      ? {}
      : {
          method: 'POST',
          headers: {
            'X-Hall-Client': 'local',
            ...(body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
          },
          body: body instanceof FormData ? body : JSON.stringify(body),
        }
  const r = await fetch('/api' + url, init)
  if (!r.ok) {
    const e = await r.json().catch(() => ({ detail: r.statusText }))
    throw Error(typeof e.detail === 'string' ? e.detail : JSON.stringify(e.detail))
  }
  return r.json()
}
