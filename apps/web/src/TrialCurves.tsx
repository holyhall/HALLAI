import { useState, useEffect } from 'react'
import { Lines } from './Chart'
import { api, num, type Log } from './types'
import { Panel } from './Shared'

export function CampaignCurves({ job, active }: { job: string; active?: string }) {
  const [rows, setRows] = useState<Log[]>([])
  useEffect(() => {
    let live = true,
      busy = false,
      cursor = 0
    setRows([])
    const poll = async () => {
      if (busy) return
      busy = true
      try {
        const batch = await api<Log[]>('/jobs/' + job + '/events?after=' + cursor)
        if (live && batch.length) {
          cursor = batch[batch.length - 1].seq
          const epochs = batch.filter((r) => r.kind === 'epoch')
          if (epochs.length) setRows((v) => [...v, ...epochs])
        }
      } catch {
        /* The next poll resumes from the last successful cursor. */
      } finally {
        busy = false
      }
    }
    void poll()
    const timer = setInterval(poll, 2600)
    return () => {
      live = false
      clearInterval(timer)
    }
  }, [job])
  return (
    <Panel title="Кривые обучения">
      <div className="inside">
        <TrialCurves logs={rows} active={active} />
      </div>
    </Panel>
  )
}

export function TrialCurves({ logs, active }: { logs: Log[]; active?: string }) {
  const [choice, setChoice] = useState(''),
    [compare, setCompare] = useState(''),
    [axis, setAxis] = useState('epoch')
  const groups = new Map<string, Log[]>()
  for (const row of logs.filter((r) => r.kind === 'epoch')) {
    const key = String(row.body.trial_id || 'Обучение')
    if (!groups.has(key)) groups.set(key, [])
    groups.get(key)!.push(row)
  }
  const ids = [...groups.keys()],
    automatic = active || ids.at(-1),
    selected = groups.has(choice) ? choice : automatic
  const chosen = (selected && groups.get(selected)) || [],
    other = (compare && compare !== selected && groups.get(compare)) || []
  const label = (id: string) => {
    const b = groups.get(id)?.[0].body
    return [
      b?.architecture,
      b?.fold_id != null ? 'фолд ' + b.fold_id : '',
      b?.seed != null ? 'seed ' + b.seed : '',
      id === active ? 'активный' : '',
      id,
    ]
      .filter(Boolean)
      .join(' · ')
  }
  const series = (rows: Log[], k: string) => {
    const points = new Map<number, number>()
    for (const { body: b } of rows) {
      const t = Number(b[axis] ?? b.step)
      if (Number.isFinite(t) && Number.isFinite(Number(b[k]))) points.set(t, Number(b[k]))
    }
    return [...points].sort((a, b) => a[0] - b[0]).map(([time, value]) => ({ time, value }))
  }
  const sets = [
    { name: 'Train', color: '#b09df8', points: series(chosen, 'train_loss') },
    { name: 'Validation', color: '#68cbaa', points: series(chosen, 'validation_loss') },
    ...(other.length
      ? [
          {
            name: 'Validation · сравнение',
            color: '#e4ae74',
            points: series(other, 'validation_loss'),
          },
        ]
      : []),
  ]
  const a = chosen.at(-1)?.body,
    b = other.at(-1)?.body
  const components = a?.loss_components as unknown as Record<string, number> | undefined
  const incompatible =
    b &&
    (!a?.bounds ||
      a.dataset_hash !== b.dataset_hash ||
      JSON.stringify(a.bounds) !== JSON.stringify(b.bounds) ||
      a.objective_version !== b.objective_version ||
      a.horizon !== b.horizon)
  return (
    <>
      <div className="campaign-tools">
        <select
          aria-label="График trial, fold и seed"
          value={choice}
          onChange={(e) => setChoice(e.target.value)}
        >
          <option value="">Авто · {automatic ? label(automatic) : 'ожидаются эпохи'}</option>
          {ids.map((id) => (
            <option key={id} value={id}>
              {label(id)}
            </option>
          ))}
        </select>
        <select
          aria-label="Сравнить trial"
          value={compare}
          onChange={(e) => setCompare(e.target.value)}
        >
          <option value="">Без сравнения</option>
          {ids
            .filter((id) => id !== selected)
            .map((id) => (
              <option key={id} value={id}>
                {label(id)}
              </option>
            ))}
        </select>
        <select aria-label="Ось обучения" value={axis} onChange={(e) => setAxis(e.target.value)}>
          <option value="epoch">Эпоха</option>
          <option value="global_step">Шаг оптимизатора</option>
        </select>
      </div>
      {incompatible && (
        <p className="notice">
          Различаются окно оценки, горизонт или функция потерь. Высоту линий нельзя использовать для
          ранжирования этих прогонов.
        </p>
      )}
      {chosen.length ? (
        <Lines axis={axis === 'epoch' ? 'Эпоха' : 'Шаг'} sets={sets} />
      ) : (
        <p>Ожидание первой завершённой эпохи этого trial.</p>
      )}
      <small>
        Train loss измеряется на обучающих окнах, validation loss — на фиксированном внутреннем
        окне. Сумма Huber для доходности в единицах 10 б.п., 0,5 × cross entropy и pinball для
        квантилей 0,1 / 0,5 / 0,9.
      </small>
      {components && (
        <p>
          Validation · Huber {num(components.huber, 4)} · 0,5 × CE{' '}
          {num(components.classification_weighted, 4)} · pinball {num(components.quantile, 4)}
        </p>
      )}
    </>
  )
}
