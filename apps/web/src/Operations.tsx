import { useEffect, useState } from 'react'
import { api, num, date, type Run, type Task, type TrainCard } from './types'
import { Panel, Field, Exports } from './Shared'
import { Lines } from './Chart'
import { Sensitivity } from './Compare'
type Limits = {
  cpu_threads: number
  worker_ram_gib: number
  vram_fraction: number
  gpu_temp_c: number
  reserve_gib: number
  storage_gib: number
}
type Point = {
  at: number
  cpu: number
  gpu_pct: number | null
  gpu_temp_c: number | null
  vram_mib: number | null
  ram_gib: number
}
const labels: Record<keyof Limits, string> = {
  cpu_threads: 'CPU-потоки PyTorch',
  worker_ram_gib: 'RAM процесса, ГиБ',
  vram_fraction: 'Доля VRAM',
  gpu_temp_c: 'Пауза при °C',
  reserve_gib: 'Резерв диска, ГиБ',
  storage_gib: 'Квота данных и запусков, ГиБ',
}
export function Resources() {
  const [limits, setLimits] = useState<Limits>(),
    [series, setSeries] = useState<Point[]>([]),
    [msg, setMessage] = useState('')
  useEffect(() => {
    let ok = true
    const fetchData = async () => {
      try {
        const x = await api<{ budget: Limits; series: Point[] }>('/resources')
        if (ok) {
          setLimits((old) => old || x.budget)
          setSeries(x.series)
        }
      } catch (e) {
        if (ok) setMessage(String(e))
      }
    }
    fetchData()
    const t = setInterval(fetchData, 5200)
    return () => {
      ok = false
      clearInterval(t)
    }
  }, [])
  const b = series.at(-1)
  return (
    <>
      <Panel title="Телеметрия станции">
        <div className="inside">
          <div className="measures">
            {[
              ['CPU', num(b?.cpu) + '%'],
              ['GPU', b?.gpu_pct != null ? num(b.gpu_pct) + '%' : '—'],
              ['VRAM', b?.vram_mib != null ? num(b.vram_mib, 0) + ' МиБ' : '—'],
              ['Температура', b?.gpu_temp_c != null ? num(b.gpu_temp_c) + ' °C' : '—'],
            ].map(([k, v]) => (
              <div key={k}>
                <small>{k}</small>
                <strong>{v}</strong>
              </div>
            ))}
          </div>
          {series.length > 1 && (
            <Lines
              sets={[
                {
                  name: 'CPU %',
                  color: '#b09cf5',
                  points: series.map((s) => ({ time: s.at, value: s.cpu })),
                },
                {
                  name: 'GPU %',
                  color: '#62c1a6',
                  points: series.flatMap((s) =>
                    s.gpu_pct == null ? [] : [{ time: s.at, value: s.gpu_pct }],
                  ),
                },
              ]}
            />
          )}
        </div>
      </Panel>
      <Panel title="Бюджет ресурсов">
        {limits && (
          <form
            className="form"
            onSubmit={async (e) => {
              e.preventDefault()
              try {
                await api('/resources', limits)
                setMessage('Настройки сохранены для следующих задач')
              } catch (e) {
                setMessage(String(e))
              }
            }}
          >
            <div className="fields">
              {(Object.keys(labels) as (keyof Limits)[]).map((k) => (
                <Field label={labels[k]} key={k}>
                  <input
                    type="number"
                    step="any"
                    value={limits[k]}
                    onChange={(e) => setLimits({ ...limits, [k]: +e.target.value })}
                  />
                </Field>
              ))}
            </div>
            <button>Сохранить бюджет</button>
          </form>
        )}
        {msg && <p role="status">{msg}</p>}
      </Panel>
    </>
  )
}
type RegItem = { status: string; tags: string[]; notes: string; source?: string; updated?: number }
export function ModelActions({ run, task }: { run: TrainCard; task: Task }) {
  const [status, setStatus] = useState('candidate'),
    [entry, setEntry] = useState<RegItem>(),
    [notes, setNotes] = useState(''),
    [tags, setTags] = useState(''),
    [refs, setRefs] = useState<{ run: string; at: number }[]>([]),
    [msg, setMessage] = useState(''),
    [confirm, setConfirm] = useState('')
  const load = async () => {
    const v = await api<Record<string, RegItem | { run: string; at: number }[]>>('/registry')
    const item = v['model:' + run.id] as RegItem | undefined
    setEntry(item)
    setStatus(item?.status || 'candidate')
    setNotes(item?.notes || '')
    setTags(item?.tags.join(', ') || '')
    setRefs((v['reference:' + run.config.dataset] as { run: string; at: number }[]) || [])
  }
  useEffect(() => {
    load().catch((e) => setMessage(String(e)))
  }, [run.id])
  const reference = async (id: string) => {
    try {
      await api('/reference/' + id, {})
      await load()
      setMessage('Референсная модель сохранена')
    } catch (e) {
      setMessage(String(e))
    }
  }
  return (
    <Panel title="Карточка модели и допуск">
      <div className="form">
        <div className="fields">
          <p>
            Снимок {run.config.dataset} · горизонт {run.config.horizons.join(' / ')} с ·{' '}
            {new Date((entry?.updated ?? run.created) * 1000).toLocaleString('ru-RU')} · источник
            метрик {entry?.source ?? 'development/' + run.id}
          </p>
          <Field label="Статус исследования">
            <select value={status} onChange={(e) => setStatus(e.target.value)}>
              {[
                'experimental',
                'candidate',
                'rejected',
                'baseline',
                'frozen',
                'validated',
                'archived',
              ].map((v) => (
                <option key={v}>{v}</option>
              ))}
            </select>
          </Field>
          <Field label="Теги через запятую">
            <input value={tags} onChange={(e) => setTags(e.target.value)} />
          </Field>
          <Field label="Заметка">
            <input maxLength={2000} value={notes} onChange={(e) => setNotes(e.target.value)} />
          </Field>
        </div>
        <div className="actionrow">
          <button
            onClick={async () => {
              try {
                await api('/registry/' + run.id, {
                  status,
                  tags: tags
                    .split(',')
                    .map((s) => s.trim())
                    .filter(Boolean),
                  notes,
                })
                await load()
                setMessage('Карточка сохранена')
              } catch (e) {
                setMessage(String(e))
              }
            }}
          >
            Сохранить карточку
          </button>
          <button onClick={() => reference(run.id)}>Назначить референсной</button>
          {refs.length > 1 && (
            <button onClick={() => reference(refs[refs.length - 2].run)}>Вернуть предыдущую</button>
          )}
        </div>
        <small>Референс для снимка · {refs.at(-1)?.run || 'не выбран'}</small>
        <details>
          <summary>Независимый итоговый holdout</summary>
          <p>
            Первые 90% истории образуют исследовательскую часть. Открытие последних 10% фиксируется
            один раз на источник, инструмент и конечную дату. Для повторной оценки другой модели
            понадобится новый период.
          </p>
          <Field label="Для открытия введите HOLDOUT">
            <input value={confirm} onChange={(e) => setConfirm(e.target.value)} />
          </Field>
          <button
            disabled={confirm !== 'HOLDOUT'}
            onClick={() => task('/holdout/' + run.id, { confirm })}
          >
            Открыть итоговый тест
          </button>
        </details>
        {msg && <small role="status">{msg}</small>}
      </div>
    </Panel>
  )
}
export function TrialReport({ runs }: { runs: Run[] }) {
  const searches = runs.filter((r) => r.kind === 'search')
  const [id, setSelectedId] = useState(''),
    [result, setResult] = useState<{
      trials: { n: number; state: string; mae: number; params: { alpha: number } }[]
    }>(),
    [msg, setMessage] = useState('')
  const selected = searches.find((r) => r.id === id) || searches[0]
  useEffect(() => {
    if (selected)
      api<{ trials: { n: number; state: string; mae: number; params: { alpha: number } }[] }>(
        '/runs/' + selected.id,
      )
        .then(setResult)
        .catch((e) => setMessage(String(e)))
  }, [selected?.id])
  return selected ? (
    <Panel title="Результаты Optuna" extra={<Exports id={selected.id} csv={false} />}>
      <div className="inside">
        <Field label="Исследование">
          <select value={selected.id} onChange={(e) => setSelectedId(e.target.value)}>
            {searches.map((r) => (
              <option value={r.id} key={r.id}>
                {r.id} · {date(r.created)}
              </option>
            ))}
          </select>
        </Field>
        <table>
          <thead>
            <tr>
              <th>Trial</th>
              <th>Статус</th>
              <th>Alpha</th>
              <th>Validation MAE, б.п.</th>
            </tr>
          </thead>
          <tbody>
            {result?.trials.map((v) => (
              <tr key={v.n}>
                <td>{v.n}</td>
                <td>{v.state}</td>
                <td>{num(v.params.alpha, 4)}</td>
                <td>{num(v.mae, 4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {msg}
      </div>
    </Panel>
  ) : null
}
export function Stress({ runs, task }: { runs: Run[]; task: Task }) {
  const models = runs.filter((r) => r.kind === 'train')
  const [id, setSelectedId] = useState(''),
    [fees, setFees] = useState('2,4,8'),
    [delays, setDelays] = useState('1,60'),
    [lev, setLeverages] = useState('1,2'),
    [msg, setMessage] = useState('')
  const chosen = models.find((v) => v.id === id) || models[0]
  const last = runs.find((r) => r.kind === 'stress')
  const [cases, setCases] = useState<
    {
      fee_bps: number
      delay_s: number
      leverage: number
      closed_pnl: string
      max_drawdown: number
      stress_exits: number
    }[]
  >([])
  useEffect(() => {
    if (last)
      api<{ cases: typeof cases }>('/runs/' + last.id)
        .then((v) => setCases(v.cases))
        .catch((e) => setMessage(String(e)))
  }, [last?.id])
  return (
    <Panel title="Сравнить сценарии на одной траектории">
      <form
        className="form"
        onSubmit={(e) => {
          e.preventDefault()
          if (!chosen) return
          task('/stress', {
            base: { run: chosen.id, horizon: chosen.config.horizons.at(-1) },
            fees: fees.split(',').map(Number),
            delays: delays.split(',').map(Number),
            leverages: lev.split(',').map(Number),
          })
        }}
      >
        <div className="fields">
          <Field label="Запуск модели">
            <select value={chosen?.id || ''} onChange={(e) => setSelectedId(e.target.value)}>
              {models.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.config.model} · {r.id}
                </option>
              ))}
            </select>
          </Field>
          {[
            ['Комиссии, б.п.', fees, setFees],
            ['Задержки, с', delays, setDelays],
            ['Плечи', lev, setLeverages],
          ].map(([k, v, fn]) => (
            <Field key={String(k)} label={String(k)}>
              <input
                value={String(v)}
                onChange={(e) => (fn as (s: string) => void)(e.target.value)}
              />
            </Field>
          ))}
        </div>
        <button disabled={!chosen}>Рассчитать сетку</button>
      </form>
      {last && (
        <div className="inside">
          <Exports id={last.id} csv={false} />
          <Sensitivity cases={cases} />
          <table>
            <thead>
              <tr>
                <th>Fee</th>
                <th>Delay</th>
                <th>Плечо</th>
                <th>Net PnL</th>
                <th>Просадка</th>
                <th>Стресс-выходы</th>
              </tr>
            </thead>
            <tbody>
              {cases.map((v, i) => (
                <tr key={i}>
                  <td>{v.fee_bps}</td>
                  <td>{v.delay_s} с</td>
                  <td>{v.leverage}×</td>
                  <td>{num(+v.closed_pnl, 4)}</td>
                  <td>{num(v.max_drawdown * 100, 3)}%</td>
                  <td>{v.stress_exits}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {msg}
    </Panel>
  )
}
