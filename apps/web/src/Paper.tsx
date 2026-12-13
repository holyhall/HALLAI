import { useEffect, useState } from 'react'
import { Play, ChevronLeft, ChevronRight } from 'lucide-react'
import { Panel, Field, Badge, Exports, Empty } from './Shared'
import { Lines } from './Chart'
import { api, num, date, kind, type Run, type PaperReport, type Task } from './types'
export function Paper({
  runs,
  task,
  mode,
  dataset,
}: {
  dataset?: string
  runs: Run[]
  task: Task
  mode: 'backtest' | 'paper'
}) {
  const models = runs.filter((r) => r.kind === 'train')
  const [id, setSelectedId] = useState(''),
    [h, setHorizon] = useState(300),
    [speed, setSpeed] = useState(600),
    [live, setLive] = useState(false),
    [duration, setDuration] = useState(60)
  const [p, setScenario] = useState({
    balance: 10000,
    collateral: 100,
    fee_bps: 4,
    spread_bps: 2,
    delay_s: 1,
    leverage: 1,
    funding_bps_day: 0,
    gas_quote: 0.01,
    threshold_bps: 1,
    inference_ms: 0,
    borrow_bps_day: 0,
  })
  const [reference, setReference] = useState('')
  useEffect(() => {
    let ok = true
    api<Record<string, { run: string }[]>>('/registry')
      .then((v) => {
        if (ok) setReference(v['reference:' + dataset]?.at(-1)?.run || '')
      })
      .catch(() => {
        if (ok) setReference('')
      })
    return () => {
      ok = false
    }
  }, [dataset])
  const chosen =
    models.find((r) => r.id === id) ||
    models.find((r) => r.id === reference) ||
    models.find((r) => r.config.dataset === dataset) ||
    models[0]
  const horizon = chosen?.config.horizons.includes(h) ? h : chosen?.config.horizons[0]
  const sims = runs.filter((r) =>
    mode === 'backtest' ? r.kind === 'backtest' : ['paper', 'live'].includes(r.kind),
  )
  const [reportId, setReportId] = useState(''),
    [report, setReport] = useState<PaperReport>(),
    [err, setError] = useState(''),
    [cursor, setCursor] = useState(0)
  const rid = sims.find((r) => r.id === reportId)?.id || sims[0]?.id
  useEffect(() => {
    let ok = true
    if (rid)
      api<PaperReport>('/runs/' + rid)
        .then((x) => {
          if (ok) {
            setReport(x)
            setCursor(x.equity.length)
            setError('')
          }
        })
        .catch((e) => {
          if (ok) setError(String(e))
        })
    else setReport(undefined)
    return () => {
      ok = false
    }
  }, [rid])
  const fields: Record<keyof typeof p, string> = {
    balance: 'Баланс в валюте котировки',
    collateral: 'Залог в валюте котировки',
    leverage: 'Виртуальное плечо',
    fee_bps: 'Комиссия за сторону, б.п.',
    spread_bps: 'Полный спред, б.п.',
    funding_bps_day: 'Funding за сутки, б.п.',
    gas_quote: 'Сеть за сторону, USDT',
    delay_s: 'Задержка, с',
    threshold_bps: 'Порог |прогноза|, б.п.',
    inference_ms: 'Инференс сценария, мс',
    borrow_bps_day: 'Borrowing за сутки, б.п.',
  }
  return (
    <>
      <Panel title="Сценарий исполнения" extra={<Badge tone="purple">PAPER</Badge>}>
        <form
          className="form"
          onSubmit={async (e) => {
            e.preventDefault()
            if (!chosen) return
            await task(mode === 'paper' ? '/paper' : '/backtests', {
              run: chosen.id,
              horizon,
              ...p,
              ...(mode === 'paper' ? { speed, live_seconds: live ? duration : 0 } : {}),
            })
          }}
        >
          <div className="fields">
            <Field label="Модель и запуск">
              <select value={chosen?.id || ''} onChange={(e) => setSelectedId(e.target.value)}>
                {models.map((r) => (
                  <option value={r.id} key={r.id}>
                    {r.config.model} · {r.id}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Горизонт">
              <select value={horizon || ''} onChange={(e) => setHorizon(+e.target.value)}>
                {chosen?.config.horizons.map((n) => (
                  <option key={n} value={n}>
                    {n} с
                  </option>
                ))}
              </select>
            </Field>
            {mode === 'paper' && (
              <>
                <Field label="Источник сессии">
                  <select
                    value={live ? 'live' : 'replay'}
                    onChange={(e) => setLive(e.target.value === 'live')}
                  >
                    <option value="replay">Исторический replay</option>
                    <option value="live">Публичный поток Binance</option>
                  </select>
                </Field>
                {live ? (
                  <Field label="Длительность, с">
                    <input
                      type="number"
                      min="10"
                      max="3600"
                      value={duration}
                      onChange={(e) => setDuration(+e.target.value)}
                    />
                  </Field>
                ) : (
                  <Field label="Скорость">
                    <select value={speed} onChange={(e) => setSpeed(+e.target.value)}>
                      {[1, 10, 60, 600].map((n) => (
                        <option key={n} value={n}>
                          {n}×
                        </option>
                      ))}
                    </select>
                  </Field>
                )}
              </>
            )}
          </div>
          <details open>
            <summary>Предположения · линейный контракт</summary>
            <div className="fields">
              {(Object.keys(fields) as (keyof typeof p)[]).map((k) => (
                <Field key={k} label={fields[k]}>
                  <input
                    type="number"
                    required
                    step={k === 'delay_s' ? 1 : 'any'}
                    value={p[k]}
                    onChange={(e) => setScenario({ ...p, [k]: +e.target.value })}
                  />
                </Field>
              ))}
            </div>
          </details>
          <p>
            Исполнение по закрытиям reference-свечей. Исторические тарифы, oracle и правила
            ликвидации Storm неизвестны.
          </p>
          <div className="actionrow">
            <button className="primary" disabled={!chosen}>
              <Play />
              {mode === 'backtest' ? 'Запустить бэктест' : 'Запустить сессию'}
            </button>
            {horizon && p.delay_s >= horizon && (
              <span className="warn">Задержка достигает горизонта</span>
            )}
          </div>
        </form>
      </Panel>
      {err && <p role="alert">{err}</p>}
      <Panel title="Виртуальный журнал" extra={report && <Exports id={report.id} />}>
        <div className="inside">
          {!report ? (
            <Empty>Завершите сценарный запуск, чтобы открыть журнал</Empty>
          ) : (
            <>
              {report.kind === 'live' && (
                <button onClick={() => task('/paper/reproduce', { session: report.id })}>
                  Повторить записанный поток
                </button>
              )}
              <Field label="Сохранённый результат">
                <select value={rid} onChange={(e) => setReportId(e.target.value)}>
                  {sims.map((r) => (
                    <option key={r.id} value={r.id}>
                      {kind(r.kind)} · {date(r.created)} · {r.id}
                    </option>
                  ))}
                </select>
              </Field>
              <div className="measures">
                {[
                  ['Закрытия', report.metrics.closed],
                  ['Чистый PnL', num(+report.metrics.closed_pnl, 5)],
                  ['Расходы', num(+report.metrics.closed_fees, 5)],
                  ['Макс. просадка', num(100 * report.metrics.max_drawdown, 3) + '%'],
                ].map(([k, v]) => (
                  <div key={k}>
                    <small>{k}</small>
                    <strong>{v}</strong>
                  </div>
                ))}
              </div>
              {report.equity.length > 0 && (
                <>
                  <Lines
                    sets={[
                      { name: 'Equity', color: '#b3a5ff', points: report.equity.slice(0, cursor) },
                    ]}
                  />
                  <div className="scrubber">
                    <button
                      aria-label="Шаг назад"
                      disabled={cursor <= 1}
                      onClick={() => setCursor(cursor - 1)}
                    >
                      <ChevronLeft />
                    </button>
                    <input
                      aria-label="Время журнала"
                      type="range"
                      min="1"
                      max={report.equity.length}
                      value={cursor}
                      onChange={(e) => setCursor(+e.target.value)}
                    />
                    <button
                      aria-label="Шаг вперёд"
                      disabled={cursor >= report.equity.length}
                      onClick={() => setCursor(cursor + 1)}
                    >
                      <ChevronRight />
                    </button>
                    <small>{date(report.equity[cursor - 1]?.time)}</small>
                  </div>
                </>
              )}
              <div className="tablewrap">
                <table>
                  <thead>
                    <tr>
                      {[
                        'Наблюдение',
                        'Открытие',
                        'Закрытие',
                        'Сторона',
                        'PnL, USDT',
                        'Расходы',
                        'Остаток',
                      ].map((x) => (
                        <th key={x}>{x}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {report.ledger
                      .filter((v) => v.close <= (report.equity[cursor - 1]?.time || 0))
                      .slice(-100)
                      .reverse()
                      .map((v) => (
                        <tr key={v.fill}>
                          <td>{date(v.origin)}</td>
                          <td>{date(v.fill)}</td>
                          <td>{date(v.close)}</td>
                          <td>{v.side}</td>
                          <td className={+v.net >= 0 ? 'up' : 'down'}>{num(+v.net, 5)}</td>
                          <td>{num(+v.fees, 5)}</td>
                          <td>{num(+v.balance, 4)}</td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      </Panel>
    </>
  )
}
type Storm = {
  status: string
  checked?: number
  stale: boolean
  error?: string
  markets: { name: string; time: string; index_raw: string; fee_raw: string; settlement: string }[]
}
export function Risk({ task }: { task: Task }) {
  const [v, setSnapshot] = useState<Storm>(),
    [err, setError] = useState(''),
    [filter, setFilter] = useState('BTC'),
    [fee, setFee] = useState(4),
    [spread, setSpread] = useState(2),
    [gas, setGas] = useState(0.01),
    [notional, setNotional] = useState(100)
  useEffect(() => {
    let ok = true
    const get = () =>
      api<Storm>('/sources/storm')
        .then((x) => {
          if (ok) {
            setSnapshot(x)
            setError('')
          }
        })
        .catch((e) => {
          if (ok) setError(String(e))
        })
    get()
    const t = setInterval(get, 5000)
    return () => {
      ok = false
      clearInterval(t)
    }
  }, [])
  return (
    <>
      <Panel
        title="Публичные условия Storm"
        extra={<button onClick={() => task('/sources/storm', {})}>Проверить API</button>}
      >
        <div className="inside">
          <div className="actionrow">
            <Badge>{v?.status || '…'}</Badge>
            {v?.checked && (
              <small>
                Проверено {date(v.checked, true)} · {v.stale ? 'снимок устарел' : 'свежий снимок'}
              </small>
            )}
          </div>
          {(err || v?.error) && <p role="alert">{err || v?.error}</p>}
          <Field label="Фильтр рынка">
            <input value={filter} onChange={(e) => setFilter(e.target.value)} />
          </Field>
          <div className="tablewrap">
            <table>
              <thead>
                <tr>
                  {['Рынок', 'Collateral', 'Время блока', 'Index price · raw', 'Fee · raw'].map(
                    (x) => (
                      <th key={x}>{x}</th>
                    ),
                  )}
                </tr>
              </thead>
              <tbody>
                {v?.markets
                  .filter((m) => m.name?.includes(filter.toUpperCase()))
                  .slice(0, 40)
                  .map((m, i) => (
                    <tr key={i}>
                      <td>{m.name}</td>
                      <td>{m.settlement}</td>
                      <td>{m.time}</td>
                      <td>{m.index_raw}</td>
                      <td>{m.fee_raw}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
          <p>
            Целочисленные поля API показаны в исходных единицах. Доступность текущего снимка не
            подтверждает исторический тариф.
          </p>
        </div>
      </Panel>
      <Panel title="Порог безубыточности · сценарий">
        <div className="form">
          <div className="fields">
            {[
              ['Номинал, USDT', notional, setNotional],
              ['Комиссия, б.п.', fee, setFee],
              ['Полный спред, б.п.', spread, setSpread],
              ['Сеть за сторону, USDT', gas, setGas],
            ].map(([k, v, fn]) => (
              <Field key={String(k)} label={String(k)}>
                <input
                  type="number"
                  step="any"
                  min="0"
                  value={Number(v)}
                  onChange={(e) => (fn as (v: number) => void)(+e.target.value)}
                />
              </Field>
            ))}
          </div>
          <strong>
            {notional > 0 ? num(2 * fee + spread + ((2 * gas) / notional) * 10000, 3) : '—'} б.п.
          </strong>
          <small>
            Линейная оценка для малого движения, до funding. Две комиссии, полный спред и две
            сетевые операции.
          </small>
        </div>
      </Panel>
    </>
  )
}
