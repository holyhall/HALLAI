import { useEffect, useState } from 'react'
import {
  Activity,
  Check,
  Clock3,
  Cpu,
  Database,
  Flag,
  FlaskConical,
  Pause,
  Play,
  Plus,
  Square,
  TriangleAlert,
} from 'lucide-react'
import { api, num, state as stateName } from './types'
import { Badge, Empty, Field, Panel } from './Shared'
import { AdaptiveView, adaptiveDetail } from './AdaptiveView'
import { CampaignCurves } from './TrialCurves'
import './campaigns.css'

const stages = [
  'download',
  'verify',
  'preprocess',
  'benchmark',
  'baseline',
  'screening',
  'walk-forward',
  'report',
]
const labels = [
  'Загрузка',
  'Проверка',
  'Признаки',
  'Бенчмарк',
  'Базовые модели',
  'Отбор',
  'Walk-forward',
  'Отчёт',
]
const models = ['HALL-TCN', 'HALL-GRU', 'HALL-Transformer']
type Config = {
  profile: string
  symbol: string
  start: string
  end: string
  compute_seconds: number
  total_seconds: number
  fee_bps: number
  spread_bps: number
  delay_s: number
  research_mode?: 'prediction' | 'profit' | 'balanced' | 'intelligence' | 'ensemble'
}
type Item = { id: string; state: string; config: Config; created: number }
type Stats = {
  trades: number
  gross: number
  net: number | null
  drawdown: number | null
  turnover: number
  fees: number
  funding: number | null
  execution_cost: number
  sharpe: number | null
  profit_factor: number | null
  buy_hold_gross_equal_exposure: number
  holds?: number
  rejects?: number
  net_ci?: number[] | null
}
type Row = {
  task: string
  candidate: string
  fold: number
  seed: number
  rows: number
  parameters?: number
  mae: number
  zero_mae: number
  delta: number
  finance: Stats
  stress_net: number | null
  spec?: { level: number }
}
type Detail = Item & {
  memory_summary?: { indexed: number; matched: number; reused: number }
  stage?: string
  stages?: Record<string, { status: string; error?: string }>
  results: Row[]
  active?: string
  snapshot?: string
  quality?: {
    rows: number
    first: number
    last: number
    missing_minutes: number
    archives: number
    unpublished_tail_minutes: number
  }
  reports: string[]
  error?: string
  errors?: { task: string; message: string }[]
  queue?: string[]
  tasks?: Record<string, { status: string }>
  progress?: { done?: number; total?: number }
  clock: { compute?: number; download?: number; limit?: number; reason?: string; pid?: number }
  live?: {
    epoch?: number
    epochs?: number
    train_loss?: number
    validation_loss?: number
    samples_s?: number
  }
  telemetry: {
    at?: number
    gpu_pct?: number
    gpu_temp_c?: number
    vram_mib?: number
    ram_gib?: number
  }
  benchmark?: {
    by_model?: Record<string, { samples_s: number }>
    batch: number
    epoch_s: number
    gpu?: string
    probes: { device: string; samples_s?: number }[]
  }
  ranking?: { candidate: string; folds: number; trials: number; delta: number }[]
  frozen?: { candidate: string }
  holdout_result?: { mae: number; rows: number }
  holdout_start?: number
  eta?: number[]
  verdict?: string
  ensemble_results?: Record<string, {
    category: string
    status: string
    horizon: number
    fold: number
    source?: { task: string; model: string }[]
    results?: { method: string; admitted: boolean; normal: Stats; stress: Stats }[]
  }>
  latest_diagnostic?: {
    task: string
    candidate: string
    shadow: {
      rows: number
      portfolios: { strategy: string; signaled_long: number; signaled_short: number; normal: Stats; stress: Stats }[]
      hold_vs_point: { known: number; avoided_losses: number; missed_gains: number; mean_regret_usdt: number | null }
    }
    decision?: { rule: { active: boolean }; calibration_rows: number }
    judge?: { predictive_candidate: boolean }
    meta?: { status: string }
  }
  financial_ranking?: {
    candidate: string
    level: number
    folds: number
    complete: boolean
    mean_net: number
    worst_stress_net: number
    max_drawdown: number
    min_trades: number
    positive_all: boolean
    positive_lower_ci_all: boolean
    confirmed_development?: boolean
  }[]
}
type List = {
  items: Item[]
  logon_shortcut: boolean
  disk_free_gib: number
  budget: { reserve_gib: number; storage_gib: number }
}
const fmt = (v: number | null | undefined, d = 2) => (v == null ? 'N/A' : num(v, d))
const duration = (v?: number) =>
  v == null
    ? '—'
    : v >= 3600
      ? (v / 3600).toFixed(2) + ' ч'
      : v >= 60
        ? Math.round(v / 60) + ' мин'
        : (v > 0 && v < 1 ? v.toFixed(2) : Math.round(v)) + ' с'
const day = (v?: number) => (v ? new Date(v * 1000).toISOString().slice(0, 10) : '—')

export function Campaigns() {
  const [list, setList] = useState<List>(),
    [detail, setDetail] = useState<Detail>(),
    [selected, select] = useState(() => new URLSearchParams(location.search).get('campaign') || '')
  const [wizard, setWizard] = useState(false),
    [profile, setProfile] = useState('Night Adaptive'),
    [symbol, setSymbol] = useState('BTCUSDT'),
    [start, setStart] = useState('2022-01-01'),
    [end, setEnd] = useState('')
  const [families, setFamilies] = useState(models),
    [hours, setHours] = useState(6),
    [repeat, setRepeat] = useState(false),
    [useMemory, setUseMemory] = useState(true),
    [exploration, setExploration] = useState(30),
    [developmentScope, setDevelopmentScope] = useState('auto'),
    [folds, setFolds] = useState(3),
    [limit, setLimit] = useState(80),
    [reserve, setReserve] = useState(9),
    [fee, setFee] = useState(4),
    [spread, setSpread] = useState(2),
    [delay, setDelay] = useState(1),
    [large, setLarge] = useState(false)
  const [error, setError] = useState(''),
    [busy, setBusy] = useState(false),
    [revision, refresh] = useState(0),
    [choice, setChoice] = useState(''),
    [confirm, setConfirm] = useState(false),
    [scope, setScope] = useState('all')
  const [mode, setMode] = useState<NonNullable<Config['research_mode']>>('prediction')
  const [horizons, setHorizons] = useState([300])
  const [autoThreshold, setAutoThreshold] = useState(true)
  const [balance, setBalance] = useState(200)
  const [position, setPosition] = useState(100)
  const [exposure, setExposure] = useState(100)
  const [drawdown, setDrawdown] = useState(10)
  const [loss, setLoss] = useState(0)
  const [plateau, setPlateau] = useState(3)
  const [slippage, setSlippage] = useState(0)
  const [threshold, setThreshold] = useState(1)
  const [funding, setFunding] = useState('')
  const [calibrationWindows, setCalibrationWindows] = useState(8192)
  const [shadowWindows, setShadowWindows] = useState(1024)
  const [predictiveBudget, setPredictiveBudget] = useState(40)
  const [shadow, setShadow] = useState(true)
  const [meta, setMeta] = useState(true)
  const [accumulator, setAccumulator] = useState(false)
  const [judge, setJudge] = useState(true)
  const [ensembleMode, setEnsembleMode] = useState('mixed')
  const [ensembleSize, setEnsembleSize] = useState(3)
  const [methods, setMethods] = useState(['mean', 'vote', 'quality', 'stack', 'regime'])
  const [budgetShares, setBudgetShares] = useState([30, 30, 20, 20])
  const [deepCandidates, setDeepCandidates] = useState(4)
  const [memory, setMemory] = useState([120, 600, 1800, -600])
  const financialMode = profile.includes('Adaptive') && mode !== 'prediction'
  useEffect(() => {
    let active = true
    const load = async () => {
      try {
        const data = await api<List>('/campaigns')
        const id = selected || data.items[0]?.id
        const current = id ? await api<Detail>('/campaigns/' + id) : undefined
        if (active) {
          setList(data)
          setDetail(current)
        }
      } catch (e) {
        if (active) setError(String(e))
      }
    }
    void load()
    const timer = setInterval(load, 3000)
    return () => {
      active = false
      clearInterval(timer)
    }
  }, [selected, revision])
  async function send(url: string, body: unknown = {}, launch = false) {
    setBusy(true)
    setError('')
    try {
      const r = await api<{ id?: string }>(url, body)
      if (launch && r.id) {
        select(r.id)
        history.replaceState(null, '', '?campaign=' + r.id)
        setWizard(false)
      }
      refresh((v) => v + 1)
    } catch (e) {
      setError(String(e))
    } finally {
      setBusy(false)
    }
  }
  const d = detail,
    base = '/campaigns/' + d?.id,
    running = d?.state === 'running',
    paused = d?.state === 'paused'
  function adaptivePreset(v4 = false) {
    setProfile('Continuous Adaptive')
    setMode(v4 ? 'ensemble' : 'intelligence')
    setHours(v4 ? 24 : 9)
    setHorizonDefaults()
    if (v4) {
      setAccumulator(true)
      setEnsembleMode('mixed')
      setEnsembleSize(3)
      setMethods(['mean', 'vote', 'quality', 'stack', 'regime'])
      setBudgetShares([30, 30, 20, 20])
      setDeepCandidates(4)
      setMemory([120, 600, 1800, -600])
    }
    setWizard(true)
  }
  function setHorizonDefaults() {
    setHorizons([300, 900, 1800, 3600])
    setFamilies(models)
    setDevelopmentScope('full')
    setRepeat(false)
    setUseMemory(true)
    setExploration(30)
    setFolds(3)
    setLimit(300)
    setReserve(10)
    setPlateau(10)
    setBalance(200)
    setPosition(100)
    setExposure(100)
    setDrawdown(10)
    setLoss(20)
    setFee(4)
    setSpread(2)
    setSlippage(1)
    setDelay(1)
    setThreshold(1)
    setAutoThreshold(true)
    setFunding('')
    setCalibrationWindows(8192)
    setShadowWindows(1024)
    setPredictiveBudget(40)
    setShadow(true)
    setMeta(true)
    setAccumulator(false)
    setJudge(true)
  }
  const launch = () =>
    send(
      '/campaigns',
      {
        symbol: profile.includes('Adaptive') ? 'BTCUSDT' : symbol,
        profile,
        start: profile.includes('Adaptive') ? '2022-01-01' : start,
        end: profile.includes('Adaptive') ? '2026-12-12' : end || null,
        models: families,
        ...(profile.includes('Adaptive')
          ? {
              repeat_until_stopped: profile === 'Continuous Adaptive' && repeat,
              use_memory: useMemory,
              exploration: exploration / 100,
              fold_count: folds,
              max_trials: limit,
              reserve_fraction: reserve / 100,
            }
          : {}),
        compute_seconds: Math.round(hours * 3600),
        ...(profile === 'Adaptive Custom' || profile === 'Continuous Adaptive'
          ? { development_scope: developmentScope }
          : {}),
        fee_bps: fee,
        ...(financialMode && (mode === 'intelligence' || mode === 'ensemble') ? {
          calibration_windows: calibrationWindows,
          shadow_windows: shadowWindows,
          predictive_budget: predictiveBudget / 100,
          shadow, meta, accumulator, judge,
        } : {}),
        ...(financialMode && mode === 'ensemble' ? {
          ensemble_mode: ensembleMode, ensemble_size: ensembleSize, ensemble_methods: methods,
          research_budget: budgetShares, deep_candidates: deepCandidates, accumulator_memory: memory,
        } : {}),
        spread_bps: spread,
        delay_s: delay,
        ...(financialMode
          ? {
              research_mode: mode,
              horizons,
              auto_thresholds: autoThreshold,
              virtual_balance: balance,
              position_size: position,
              max_exposure: exposure,
              max_drawdown: drawdown / 100,
              max_loss: loss || null,
              plateau_trials: plateau,
              slippage_bps: slippage,
              threshold_bps: threshold,
              funding_bps_day: funding === '' ? null : +funding,
            }
          : {}),
        large: !profile.includes('Adaptive') && large,
      },
      true,
    )
  const rows = (d?.results || []).filter(
    (r) => scope === 'all' || (scope === 'screening' ? r.fold === 0 : r.fold > 0),
  )
  const stageIndex = stages.indexOf(d?.stage || ''),
    pending = d?.queue?.filter(
      (k) => !['completed', 'failed'].includes(d.tasks?.[k]?.status || 'queued'),
    )
  const errorList = d?.errors || []
  return (
    <div className="campaign">
      <div className="campaign-tools">
        <select
          aria-label="Исследовательская кампания"
          value={d?.id || ''}
          onChange={(e) => {
            select(e.target.value)
            history.replaceState(null, '', '?campaign=' + e.target.value)
            setChoice('')
            setConfirm(false)
          }}
        >
          {!list?.items.length && <option>Кампаний пока нет</option>}
          {list?.items.map((c) => (
            <option key={c.id} value={c.id}>
              {c.config.symbol} · {c.config.profile} · {c.id} · {stateName(c.state)}
            </option>
          ))}
        </select>
        <button
          className="primary"
          disabled={busy}
          onClick={() => send('/campaigns', { profile: 'Night Adaptive' }, true)}
        >
          <Play size={16} />
          Night Adaptive — 6 часов
        </button>
        <button onClick={() => adaptivePreset()}>
          HALLAI 3.0 — 9 часов
        </button>
        <button onClick={() => adaptivePreset(true)}>HALLAI 4.0 — 24 часа</button>
        <button onClick={() => setWizard((v) => !v)}>
          <Plus size={16} />
          Новая кампания
        </button>
      </div>
      {(wizard || list?.items.length === 0) && (
        <Panel title="Параметры кампании" extra={<FlaskConical size={17} />}>
          <form
            className="inside"
            onSubmit={(e) => {
              e.preventDefault()
              void launch()
            }}
          >
            <div className="fields">
              <Field label="Профиль">
                <select
                  value={profile}
                  onChange={(e) => {
                    setProfile(e.target.value)
                    setLimit(e.target.value === 'Continuous Adaptive' ? 10000 : 80)
                    setEnd('')
                  }}
                >
                  {[
                    'Continuous Adaptive',
                    'Night Adaptive',
                    'Adaptive Smoke',
                    'Adaptive 12h',
                    'Adaptive 24h',
                    'Adaptive Custom',
                    'Smoke',
                    'Night',
                    'Autonomous 24h',
                    'Custom',
                  ].map((p) => (
                    <option key={p} value={p}>
                      {p === 'Continuous Adaptive' ? 'Непрерывное адаптивное исследование' : p}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="Контракт USD-M">
                <select
                  disabled={profile.includes('Adaptive')}
                  value={profile.includes('Adaptive') ? 'BTCUSDT' : symbol}
                  onChange={(e) => setSymbol(e.target.value)}
                >
                  <option>BTCUSDT</option>
                  <option>ETHUSDT</option>
                </select>
              </Field>
              <Field label="Начало UTC">
                <input
                  type="date"
                  required
                  disabled={profile.includes('Adaptive')}
                  value={profile.includes('Adaptive') ? '2022-01-01' : start}
                  onChange={(e) => setStart(e.target.value)}
                />
              </Field>
              <Field label="Конец UTC · пусто для авто">
                <input
                  type="date"
                  disabled={profile.includes('Adaptive')}
                  value={profile.includes('Adaptive') ? '2026-12-12' : end}
                  onChange={(e) => setEnd(e.target.value)}
                />
              </Field>
              {(profile === 'Adaptive Custom' || profile === 'Continuous Adaptive') && (
                <Field label="История development">
                  <select
                    value={developmentScope}
                    onChange={(e) => setDevelopmentScope(e.target.value)}
                  >
                    <option value="auto">По бюджету</option>
                    <option value="month">Первые 30 дней</option>
                    <option value="full">Весь открытый development</option>
                  </select>
                </Field>
              )}
              {(profile.endsWith('Custom') || profile === 'Continuous Adaptive') && (
                <Field label="Бюджет, часы">
                  <input
                    required
                    type="number"
                    step=".01"
                    min=".01"
                    max={profile.includes('Adaptive') ? 168 : 48}
                    value={hours}
                    onChange={(e) => setHours(+e.target.value)}
                  />
                </Field>
              )}
              {profile.includes('Adaptive') && (
                <>
                  <Field label="Исследовательская цель">
                    <select
                      value={mode}
                      onChange={(e) => setMode(e.target.value as NonNullable<Config['research_mode']>)}
                    >
                      <option value="prediction">Prediction First</option>
                      <option value="profit">Profit First</option>
                      <option value="balanced">Balanced</option>
                      <option value="intelligence">Adaptive Intelligence</option>
                      <option value="ensemble">Ensemble &amp; Adaptive Decision</option>
                    </select>
                  </Field>
                  {financialMode && (
                    <>
                      <Field label="Горизонты, мин">
                        <div className="family-check">
                          {[300, 900, 1800, 3600].map((h) => (
                            <label key={h}>
                              <input type="checkbox" checked={horizons.includes(h)}
                                disabled={horizons.length === 1 && horizons.includes(h)}
                                onChange={(e) => setHorizons((prev) => e.target.checked
                                  ? [...prev, h].sort((a, b) => a - b) : prev.filter((x) => x !== h))}
                              /> {h / 60}
                            </label>
                          ))}
                        </div>
                      </Field>
                      {([
                        ['Депозит, USDT', balance, setBalance, 1, 1e8, 1],
                        ['Размер позиции, USDT', position, setPosition, 1, 1e7, 1],
                        ['Лимит экспозиции, USDT', exposure, setExposure, 1, 1e8, 1],
                        ['Лимит просадки, %', drawdown, setDrawdown, 0.1, 100, 0.1],
                        ['Лимит суммарной потери, USDT · 0 выключает', loss, setLoss, 0, 1e8, 1],
                        ['Испытаний без улучшения', plateau, setPlateau, 1, 12, 1],
                        ['Проскальзывание за сторону, б.п.', slippage, setSlippage, 0, 50, 0.1],
                        ['Минимальный порог, б.п.', threshold, setThreshold, 0, 100, 0.1],
                      ] as const).map(([label, value, setValue, min, max, step]) => (
                        <Field key={label} label={label}>
                          <input type="number" required value={value} min={min} max={max} step={step}
                            onChange={(e) => setValue(+e.target.value)} />
                        </Field>
                      ))}
                      <label>
                        <input type="checkbox" checked={autoThreshold}
                          onChange={(e) => setAutoThreshold(e.target.checked)} />
                        {' '}Автоматический поиск порога и фильтров
                      </label>
                      <Field label="Сценарный funding, б.п./сутки">
                        <input type="number" min="-100" max="100" step="0.1" value={funding}
                          placeholder="По архиву" onChange={(e) => setFunding(e.target.value)} />
                      </Field>
                    </>
                  )}
                  {(mode === 'intelligence' || mode === 'ensemble') && (
                    <details>
                      <summary>Параметры Adaptive Intelligence</summary>
                      <p>Все исследования и позиции виртуальные.</p>
                      {([
                        ['Калибровочные окна', calibrationWindows, setCalibrationWindows, 256, 32768],
                        ['Окна Shadow', shadowWindows, setShadowWindows, 256, 4096],
                        ['Доля прогнозного продвижения, %', predictiveBudget, setPredictiveBudget, 0, 100],
                      ] as const).map(([name, value, update, min, max]) => (
                        <Field key={name} label={name}>
                          <input type="number" required min={min} max={max} step="1" value={value}
                            onChange={(e) => update(+e.target.value)} />
                        </Field>
                      ))}
                      {([
                        ['Shadow', shadow, setShadow], ['Meta', meta, setMeta],
                        ['Accumulator', accumulator, setAccumulator], ['Judge', judge, setJudge],
                      ] as const).map(([name, value, update]) => (
                        <label key={name}>
                          <input type="checkbox" checked={value} onChange={(e) => update(e.target.checked)} /> {name}{' '}
                        </label>
                      ))}
                    </details>
                  )}
                  {mode === 'ensemble' && (
                    <details>
                      <summary>Ансамбли и бюджет</summary>
                      <Field label="Состав исследования">
                        <select value={ensembleMode} onChange={(e) => setEnsembleMode(e.target.value)}>
                          <option value="mixed">Смешанный</option><option value="single">Одиночные модели</option><option value="ensemble">Ансамбли с базовыми моделями</option>
                        </select>
                      </Field>
                      <Field label="Семейств в ансамбле"><input type="number" min={2} max={4} value={ensembleSize} onChange={(e) => setEnsembleSize(+e.target.value)} /></Field>
                      <Field label="Кандидатов на углубление"><input type="number" min={1} max={12} value={deepCandidates} onChange={(e) => setDeepCandidates(+e.target.value)} /></Field>
                      {['Одиночные, %', 'Ансамбли, %', 'Аккумулятор, %', 'Подтверждение, %'].map((name, i) => (
                        <Field key={name} label={name}><input type="number" min={0} max={100} value={budgetShares[i]} onChange={(e) => setBudgetShares((old) => old.map((v, j) => i === j ? +e.target.value : v))} /></Field>
                      ))}
                      {([['mean','Среднее'],['vote','Голосование'],['quality','По качеству'],['stack','Ridge stacking'],['regime','По режиму']] as const).map(([key, name]) => (
                        <label key={key}><input type="checkbox" checked={methods.includes(key)} disabled={methods.length === 1 && methods.includes(key)} onChange={(e) => setMethods((p) => e.target.checked ? [...p, key] : p.filter((x) => x !== key))} /> {name}{' '}</label>
                      ))}
                      <p>Память аккумулятора</p>
                      {([120, 600, 1800, -600]).map((n) => (
                        <label key={n}><input type="checkbox" checked={memory.includes(n)} disabled={memory.length === 1 && memory.includes(n)} onChange={(e) => setMemory((p) => e.target.checked ? [...p, n] : p.filter((x) => x !== n))} /> {n > 0 ? n / 60 + ' мин' : 'Адаптивная'}{' '}</label>
                      ))}
                    </details>
                  )}
                  {profile === 'Continuous Adaptive' && (
                    <label>
                      <input
                        type="checkbox"
                        checked={repeat}
                        onChange={(e) => setRepeat(e.target.checked)}
                      />{' '}
                      Повторять циклы до ручной остановки
                    </label>
                  )}
                  <Field label="Исследовательская память">
                    <select
                      value={useMemory ? 'continue' : 'new'}
                      onChange={(e) => setUseMemory(e.target.value === 'continue')}
                    >
                      <option value="continue">Продолжить накопленное исследование</option>
                      <option value="new">Новое исследование без памяти</option>
                    </select>
                  </Field>
                  {(profile === 'Continuous Adaptive' || financialMode) && (
                    <Field label="Доля поиска альтернатив, %">
                      <input
                        type="number"
                        min="0"
                        max="100"
                        required
                        value={exploration}
                        onChange={(e) => setExploration(+e.target.value)}
                      />
                    </Field>
                  )}
                  <Field label="Фолды подтверждения">
                    <input
                      type="number"
                      min="3"
                      max="5"
                      required
                      value={folds}
                      onChange={(e) => setFolds(+e.target.value)}
                    />
                  </Field>
                  <Field label="Лимит испытаний">
                    <input
                      type="number"
                      min="4"
                      max="100000"
                      required
                      value={limit}
                      onChange={(e) => setLimit(+e.target.value)}
                    />
                  </Field>
                  <Field label="Резерв времени, %">
                    <input
                      type="number"
                      min="0"
                      max="10"
                      required
                      value={reserve}
                      onChange={(e) => setReserve(+e.target.value)}
                    />
                  </Field>
                </>
              )}
              <Field label="Комиссия за сторону, б.п.">
                <input
                  type="number"
                  min="0"
                  max="50"
                  step=".1"
                  value={fee}
                  onChange={(e) => setFee(+e.target.value)}
                />
              </Field>
              <Field label="Полный спред, б.п.">
                <input
                  type="number"
                  min="0"
                  max="50"
                  step=".1"
                  value={spread}
                  onChange={(e) => setSpread(+e.target.value)}
                />
              </Field>
              <Field label="Задержка, с">
                <input
                  type="number"
                  min="1"
                  max="120"
                  value={delay}
                  onChange={(e) => setDelay(+e.target.value)}
                />
              </Field>
            </div>
            <div className="family-check">
              {models.map((m) => (
                <label key={m}>
                  <input
                    type="checkbox"
                    checked={families.includes(m)}
                    onChange={() =>
                      setFamilies((v) => (v.includes(m) ? v.filter((x) => x !== m) : [...v, m]))
                    }
                  />
                  {m}
                </label>
              ))}
              <label>
                <input
                  type="checkbox"
                  disabled={profile.includes('Adaptive')}
                  checked={!profile.includes('Adaptive') && large}
                  onChange={(e) => setLarge(e.target.checked)}
                />
                5M / 10M при остатке бюджета
              </label>
            </div>
            <p>
              {profile.includes('Adaptive')
                ? 'Горизонт 300 с · wall time от постановки в очередь. Smoke 30 мин. Новый запуск начинает отдельное исследование. Лимиты GPU, RAM и диска задаются в «Настройки» → «Бюджет ресурсов».'
                : 'Горизонт 300 с · Night 6 ч · Autonomous 24h · Smoke 10 мин. К вычислительному бюджету добавлено 6 ч общего времени.'}{' '}
              Свободно {fmt(list?.disk_free_gib, 1)} ГиБ, квота {list?.budget.storage_gib} ГиБ,
              резерв {list?.budget.reserve_gib} ГиБ.
            </p>
            <button className="primary" disabled={busy || !families.length}>
              <Play size={15} />
              Запустить кампанию
            </button>
          </form>
        </Panel>
      )}
      {error && (
        <div role="alert" className="notice">
          {error}
        </div>
      )}
      {d && (
        <>
          <section className="campaign-hero">
            <div>
              <div className="campaign-meta">
                <Badge tone="purple">{d.config.profile}</Badge>
                {d.memory_summary && (
                  <span>
                    Память при старте · {d.memory_summary.indexed} записей ·{' '}
                    {d.memory_summary.matched} сопоставимых · {d.memory_summary.reused} повторов
                    учтено
                  </span>
                )}
                <Badge>{stateName(d.state)}</Badge>
              </div>
              <h2>
                {d.config.symbol} <span>USD-M perpetual</span>
              </h2>
              <p>
                {d.config.start} — {d.config.end} UTC · 1 мин · горизонт 300 с
              </p>
              <code>{d.id}</code>
            </div>
            <div className="campaign-phase">
              <small>Текущий этап</small>
              <strong>{labels[stageIndex] || 'В очереди'}</strong>
              <span>
                {d.progress?.total
                  ? d.progress.done + ' / ' + d.progress.total + ' архивов'
                  : d.active || 'Последовательный worker'}
              </span>
            </div>
          </section>
          <div className="campaign-tools control">
            <button disabled={busy || !running} onClick={() => send('/jobs/' + d.id + '/pause')}>
              <Pause size={14} />
              Пауза
            </button>
            <button disabled={busy || !paused} onClick={() => send('/jobs/' + d.id + '/resume')}>
              <Play size={14} />
              Продолжить
            </button>
            <button
              disabled={busy || !['running', 'queued', 'pausing', 'paused'].includes(d.state)}
              onClick={() => send('/jobs/' + d.id + '/cancel')}
            >
              <Square size={14} />
              Остановить после checkpoint
            </button>
            <button
              disabled={busy || !['running', 'queued', 'pausing'].includes(d.state)}
              onClick={() => send(base + '/emergency')}
            >
              <TriangleAlert size={14} />
              Аварийный стоп
            </button>
            {(paused ||
              (adaptiveDetail(d) &&
                d.state === 'completed' &&
                ['budget_exhausted', 'deadline'].includes(d.stop_reason || ''))) && (
              <button disabled={busy} onClick={() => send(base + '/extend', { seconds: 21600 })}>
                Продлить на 6 ч
              </button>
            )}
          </div>
          {(d.error || d.clock.reason) && <div className="notice">{d.error || d.clock.reason}</div>}
          {adaptiveDetail(d) && <AdaptiveView d={d} />}
          {!!Object.keys(d.ensemble_results ?? {}).length && (
            <Panel title="Ансамбли и аккумулятор · диагностические результаты">
              <div className="tablewrap"><table>
                <thead><tr><th>Семейства и метод</th><th>Фолд / мин</th><th>Сделки</th><th>Net / Stress, USDT</th><th>Profit Factor</th><th>Просадка, %</th><th>Внутренний допуск</th></tr></thead>
                <tbody>{Object.entries(d.ensemble_results ?? {}).flatMap(([id, run]) => (run.results ?? []).map((r) => (
                  <tr key={id + r.method}><td>{run.source?.map((s) => s.model).join(' + ')} · {r.method}</td>
                    <td>{run.fold} / {run.horizon / 60}</td><td>{r.normal.trades}</td>
                    <td>{fmt(r.normal.net, 4)} / {fmt(r.stress.net, 4)}</td><td>{fmt(r.normal.profit_factor)}</td>
                    <td>{fmt(r.normal.drawdown == null ? null : 100 * r.normal.drawdown)}</td><td>{r.admitted ? 'Есть' : 'Нет'}</td></tr>
                )))}</tbody>
              </table></div>
            </Panel>
          )}
          {d.latest_diagnostic && (
            <Panel title="Исследовательские стратегии Shadow">
              <div className="inside">
                <p>{d.latest_diagnostic.candidate} · {d.latest_diagnostic.shadow.rows} оценочных окон · диагностический результат</p>
                {d.latest_diagnostic.decision && (
                  <p>{d.latest_diagnostic.decision.rule.active ? 'Выбрано правило входа' : 'HOLD · торговое правило не допущено'}
                    {' · '}калибровка {d.latest_diagnostic.decision.calibration_rows} окон.</p>
                )}
                <p>При сравнении HOLD с направлением прогноза предотвращено убытков {d.latest_diagnostic.shadow.hold_vs_point.avoided_losses}
                  {' · '}упущено прибыльных возможностей {d.latest_diagnostic.shadow.hold_vs_point.missed_gains}
                  {' · '}известных исходов {d.latest_diagnostic.shadow.hold_vs_point.known}.</p>
              </div>
              <div className="tablewrap">
                <table>
                  <thead><tr><th>Диагностика</th><th>Сигналы LONG / SHORT</th><th>Сделки</th><th>Net, USDT</th><th>Стресс, USDT</th><th>Просадка, %</th></tr></thead>
                  <tbody>{d.latest_diagnostic.shadow.portfolios.map((x) => (
                    <tr key={x.strategy}>
                      <td>{x.strategy}</td><td>{x.signaled_long} / {x.signaled_short}</td>
                      <td>{x.normal.trades}</td><td>{fmt(x.normal.net, 4)}</td><td>{fmt(x.stress.net, 4)}</td>
                      <td>{fmt(x.normal.drawdown == null ? null : 100 * x.normal.drawdown)}</td>
                    </tr>
                  ))}</tbody>
                </table>
              </div>
            </Panel>
          )}
          {!!d.financial_ranking?.length && (
            <Panel title="Торговые стратегии · проверка на development">
              <div className="tablewrap">
                <table>
                  <thead><tr>
                    {['Кандидат', 'Fidelity', 'Фолды', 'Средний Net, USDT',
                      'Худший Stress Net, USDT', 'Макс. просадка', 'Мин. сделок',
                      'Статус проверки'].map((header) => <th key={header}>{header}</th>)}
                  </tr></thead>
                  <tbody>
                    {d.financial_ranking.map((row) => (
                      <tr key={row.candidate + '/' + row.level}>
                        <td>{row.candidate}</td><td>{row.level}</td><td>{row.folds}</td>
                        <td>{fmt(row.mean_net, 4)}</td><td>{fmt(row.worst_stress_net, 4)}</td>
                        <td>{fmt(row.max_drawdown * 100, 2)}%</td><td>{row.min_trades}</td>
                        <td>{!row.complete ? 'Частично' : row.positive_all
                          ? row.confirmed_development === true ? 'Положительный development с поправкой'
                            : row.confirmed_development === false ? 'Ожидается подтверждение с поправкой'
                            : row.positive_lower_ci_all ? 'Положительный development' : 'Интервал включает ноль или недоступен'
                          : 'Критерий устойчивости не пройден'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          )}
          <CampaignCurves key={d.id} job={d.id} active={d.active} />
          <Panel title="Ход исследования" extra={<Activity size={17} />}>
            <div className="inside">
              <div className="campaign-stages">
                {stages.map((s, i) => (
                  <div key={s} className={d.stages?.[s]?.status || ''}>
                    {d.stages?.[s]?.status === 'completed' ? <Check size={14} /> : <i />}
                    {labels[i]}
                  </div>
                ))}
              </div>
              <div className="campaign-meters">
                {[
                  [
                    'Вычисления',
                    duration(d.clock.compute) +
                      ' / ' +
                      duration(d.clock.limit ?? d.config.compute_seconds),
                  ],
                  ['Загрузка', duration(d.clock.download)],
                  [
                    'ETA обучения по бенчмарку',
                    d.state === 'completed'
                      ? 'Завершено'
                      : d.eta?.map((v) => duration(v)).join(' – ') || 'Сбор измерений',
                  ],
                  [
                    'GPU',
                    fmt(d.telemetry.gpu_pct, 0) + ' % · ' + fmt(d.telemetry.gpu_temp_c, 0) + ' °C',
                  ],
                  [
                    'VRAM / RAM',
                    fmt(d.telemetry.vram_mib == null ? null : d.telemetry.vram_mib / 1024, 1) +
                      ' / ' +
                      fmt(d.telemetry.ram_gib, 1) +
                      ' ГиБ',
                  ],
                  ['Эпоха', d.live?.epoch == null ? '—' : d.live.epoch + ' / ' + d.live.epochs],
                  [
                    'Loss train / validation',
                    fmt(d.live?.train_loss, 4) + ' / ' + fmt(d.live?.validation_loss, 4),
                  ],
                  [
                    'Скорость',
                    fmt(
                      d.live?.samples_s ??
                        d.benchmark?.by_model?.['HALL-TCN-64']?.samples_s ??
                        d.benchmark?.probes.find((p) => p.device === 'cuda')?.samples_s,
                      0,
                    ) + ' прим./с',
                  ],
                ].map(([k, v]) => (
                  <div key={k}>
                    <small>{k}</small>
                    <strong>{v}</strong>
                  </div>
                ))}
              </div>
              {!!pending?.length && (
                <details>
                  <summary>Очередь этапа · {pending.length}</summary>
                  <p>{pending.join(' · ')}</p>
                </details>
              )}
            </div>
          </Panel>
          <div className="campaign-pair">
            <Panel title="Снимок данных" extra={<Database size={16} />}>
              <div className="inside">
                <b>
                  Binance Vision · USD-M{adaptiveDetail(d) ? ' · доступные development-данные' : ''}
                </b>
                <p>
                  {day(d.quality?.first)} — {day(d.quality?.last)} UTC
                </p>
                <p>
                  {fmt(d.quality?.rows, 0)} минут · {fmt(d.quality?.missing_minutes, 0)} пропущено ·{' '}
                  {fmt(d.quality?.archives, 0)} архивов.
                </p>
                <code>{d.snapshot || 'Идёт подготовка'}</code>
              </div>
            </Panel>
            <Panel title="Протокол исследования" extra={<Cpu size={16} />}>
              <div className="inside">
                <b>{d.benchmark?.gpu || 'Проверка оборудования'}</b>
                <p>
                  Бенчмарк TCN · batch {d.benchmark?.batch ?? '—'} · эпоха{' '}
                  {duration(d.benchmark?.epoch_s)}.
                </p>
                <p>
                  Holdout с {day(d.holdout_start)} UTC ·{' '}
                  {d.holdout_result ? 'раскрыт по запросу' : 'закрыт'}. Использованы сценарные
                  издержки.
                </p>
              </div>
            </Panel>
          </div>
          <Panel
            title="Результаты development"
            extra={
              <select
                aria-label="Область оценки"
                value={scope}
                onChange={(e) => setScope(e.target.value)}
              >
                <option value="all">Все прогоны</option>
                <option value="screening">Ранний блок</option>
                <option value="walk">Walk-forward</option>
              </select>
            }
          >
            {rows.length ? (
              <div className="tablewrap">
                <table>
                  <thead>
                    <tr>
                      {[
                        'Кандидат',
                        'Фолд / seed',
                        'Параметры',
                        'MAE / Δ к нулю, б.п.',
                        'Сделки / HOLD / отказы',
                        'Gross / Net, USDT',
                        '95% интервал Net, USDT',
                        'Fidelity',
                        'DD, %',
                        'Оборот',
                        'Комиссия / funding',
                        'Исполнение',
                        'PF / Sharpe',
                        'Net ×2 затрат',
                        'B&H gross¹',
                      ].map((v) => (
                        <th key={v}>{v}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r) => (
                      <tr key={r.task}>
                        <td>{r.candidate}</td>
                        <td>
                          {r.fold === 0 ? 'Отбор' : r.fold} / {r.seed}
                        </td>
                        <td>{fmt(r.parameters, 0)}</td>
                        <td>
                          {fmt(r.mae, 3)} / {fmt(r.delta, 3)}
                        </td>
                        <td>{r.finance.trades} / {fmt(r.finance.holds, 0)} / {fmt(r.finance.rejects, 0)}</td>
                        <td>
                          {fmt(r.finance.gross)} / {fmt(r.finance.net)}
                        </td>
                        <td>{r.finance.net_ci?.map((x) => fmt(x)).join(' … ') || 'N/A'}</td>
                        <td>{r.spec?.level ?? '—'}</td>
                        <td>{fmt(r.finance.drawdown == null ? null : r.finance.drawdown * 100)}</td>
                        <td>{fmt(r.finance.turnover, 0)}</td>
                        <td>
                          {fmt(r.finance.fees)} / {fmt(r.finance.funding)}
                        </td>
                        <td>{fmt(r.finance.execution_cost)}</td>
                        <td>
                          {fmt(r.finance.profit_factor)} / {fmt(r.finance.sharpe)}
                        </td>
                        <td>{fmt(r.stress_net)}</td>
                        <td>{fmt(r.finance.buy_hold_gross_equal_exposure)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <Empty>Показатели появятся после первого завершённого прогона.</Empty>
            )}
            <div className="inside">
              <small>
                ¹ Buy-and-hold с той же средней экспозицией. No-trade = 0 USDT. Sharpe по дневным
                доходностям equity, √365, минимум 20 полных суток.
              </small>
              {d.verdict && (
                <p>
                  <b>{d.verdict}</b>
                </p>
              )}
            </div>
          </Panel>
          {!adaptiveDetail(d) && !!d.ranking?.length && (
            <Panel title="Сравнение на внешних фолдах">
              <div className="tablewrap">
                <table>
                  <thead>
                    <tr>
                      <th>Кандидат</th>
                      <th>Фолды</th>
                      <th>Прогоны</th>
                      <th>Средняя Δ MAE к нулю, б.п.</th>
                    </tr>
                  </thead>
                  <tbody>
                    {d.ranking.map((r) => (
                      <tr key={r.candidate}>
                        <td>{r.candidate}</td>
                        <td>{r.folds} / 3</td>
                        <td>{r.trials}</td>
                        <td>{fmt(r.delta, 4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          )}
          <Panel title="Отчёты и финальная оценка" extra={<Flag size={16} />}>
            <div className="inside">
              {d.results.length > 0 ? (
                <div className="campaign-report">
                  <a className="campaign-zip" href={'/api' + base + '/ai-context'} download>Скачать полный отчёт (ZIP)</a>
                  <a href={'/api' + base + '/ai-context?compact=true'} download>Компактный ZIP</a>
                  {running && <small>Снимок завершённых испытаний на момент скачивания</small>}
                </div>
              ) : <p>Полный ZIP будет доступен после первого завершённого испытания.</p>}
              <div className="campaign-report">
                <b>Аудит предыдущей Night</b>
                {['md', 'json', 'csv'].map((f) => (
                  <a key={f} href={'/api/campaigns/5d0e57ad0a044426/analysis/' + f}>
                    {f.toUpperCase()}
                  </a>
                ))}
              </div>
              {d.reports.map((s) => (
                <div className="campaign-report" key={s}>
                  <b>{labels[stages.indexOf(s)]}</b>
                  {['html', 'md', 'csv', 'json'].map((f) => (
                    <a key={f} href={'/api' + base + '/reports/' + s + '/' + f}>
                      {f.toUpperCase()}
                    </a>
                  ))}
                </div>
              ))}
              {errorList.length > 0 && (
                <details>
                  <summary>Ошибки прогонов · {errorList.length}</summary>
                  {errorList.map((e, i) => (
                    <p key={i}>
                      {e.task} · {e.message}
                    </p>
                  ))}
                </details>
              )}
              {!adaptiveDetail(d) && !!d.ranking?.length && !d.frozen && (
                <div className="campaign-tools">
                  <select
                    aria-label="Кандидат для заморозки"
                    value={choice}
                    onChange={(e) => setChoice(e.target.value)}
                  >
                    <option value="">Выберите кандидата</option>
                    {d.ranking
                      .filter((r) => r.folds === 3)
                      .map((r) => (
                        <option key={r.candidate}>{r.candidate}</option>
                      ))}
                  </select>
                  <button
                    disabled={busy || !choice}
                    onClick={() => send(base + '/freeze', { candidate: choice })}
                  >
                    Заморозить модель
                  </button>
                </div>
              )}
              {d.holdout_result && (
                <button disabled={busy} onClick={() => send(base + '/paper', { seconds: 600 })}>
                  Запустить отдельную paper-сессию · 10 мин
                </button>
              )}
              {d.frozen && (
                <p>
                  Зафиксирована {d.frozen.candidate}.{' '}
                  {d.holdout_result ? (
                    'Holdout MAE ' + fmt(d.holdout_result.mae, 3) + ' б.п.'
                  ) : (
                    <button
                      disabled={busy}
                      onClick={() =>
                        confirm ? send(base + '/holdout', { confirm: 'HOLDOUT' }) : setConfirm(true)
                      }
                    >
                      {confirm
                        ? 'Подтвердить однократное раскрытие'
                        : 'Оценить на финальном holdout'}
                    </button>
                  )}
                </p>
              )}
            </div>
          </Panel>
          <p className="campaign-foot">
            <Clock3 size={15} />
            Закрытие вкладки сохраняет работу. Сон и выключение ПК приостанавливают вычисления.
            Автозапуск при входе: {list?.logon_shortcut ? 'установлен ярлык' : 'выключен'}.
          </p>
        </>
      )}
    </div>
  )
}
