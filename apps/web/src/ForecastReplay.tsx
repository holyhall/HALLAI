import { useEffect, useState } from 'react'
import { api, num, date, type Run, type Forecast } from './types'
import { Lines, type Bar } from './Chart'
import { Field, Panel } from './Shared'

export function ForecastReplay({ model, step }: { model: Run; step: number }) {
  const [hs, setHorizonsText] = useState(model.config.horizons.at(-1)!),
    [rows, setRows] = useState<Forecast[]>([]),
    [origin, setOrigin] = useState(0),
    [advance, setAdvance] = useState(0),
    [bars, setBars] = useState<Bar[]>([]),
    [err, setError] = useState('')
  const h = model.config.horizons.includes(hs) ? hs : model.config.horizons.at(-1)!
  const f = rows[Math.min(origin, rows.length - 1)]
  useEffect(() => {
    let ok = true
    setRows([])
    setOrigin(0)
    setAdvance(0)
    api<Forecast[]>('/runs/' + model.id + '/forecasts?horizon=' + h + '&limit=100')
      .then((x) => {
        if (ok) setRows(x)
      })
      .catch((e) => {
        if (ok) setError(String(e))
      })
    return () => {
      ok = false
    }
  }, [model.id, h])
  useEffect(() => {
    let ok = true
    setBars([])
    if (f)
      api<Bar[]>(
        '/bars/' + model.config.dataset + '?end=' + f.outcome_at + '&limit=' + (60 + h / step),
      )
        .then((x) => {
          if (ok) {
            setBars(x)
            setError('')
          }
        })
        .catch((e) => {
          if (ok) setError(String(e))
        })
    return () => {
      ok = false
    }
  }, [f?.origin, f?.outcome_at, model.config.dataset, h, step])
  const entry = bars.find((b) => b.time + step === f?.origin)?.close
  const asof = f ? f.origin + advance * step : 0
  const sets = [
    {
      name: 'Reference',
      color: '#69c7aa',
      points: bars
        .filter((b) => b.time + step <= asof)
        .map((b) => ({ time: b.time + step, value: b.close })),
    },
  ]
  if (f && entry)
    for (let j = 0; j < 3; j++)
      sets.push({
        name: ['Q10', 'Q50', 'Q90'][j],
        color: j === 1 ? '#c5b2ff' : '#8c78ad',
        points: [
          { time: f.origin, value: entry },
          { time: f.outcome_at, value: entry * Math.exp(f.q[j] / 10000) },
        ],
      })
  return (
    <Panel title="Replay прогноза">
      <div className="inside">
        <div className="fields">
          <Field label="Горизонт replay">
            <select value={h} onChange={(e) => setHorizonsText(+e.target.value)}>
              {model.config.horizons.map((v) => (
                <option key={v} value={v}>
                  {v} с
                </option>
              ))}
            </select>
          </Field>
          <Field label="Момент прогноза">
            <select
              value={origin}
              onChange={(e) => {
                setOrigin(+e.target.value)
                setAdvance(0)
              }}
            >
              {rows.map((x, i) => (
                <option value={i} key={x.origin}>
                  {date(x.origin, true)}
                </option>
              ))}
            </select>
          </Field>
        </div>
        {err && <p role="alert">{err}</p>}
        {f && (
          <>
            <Lines sets={sets} />
            <Field label={'Время наблюдения · ' + date(asof, true)}>
              <input
                type="range"
                min="0"
                max={h / step}
                value={advance}
                onChange={(e) => setAdvance(+e.target.value)}
              />
            </Field>
            <p>
              Прогноз {num(f.prediction, 3)} б.п. ·{' '}
              {asof >= f.outcome_at
                ? 'Реализованный исход ' + num(f.actual, 3) + ' б.п.'
                : 'Ожидается исход'}
            </p>
          </>
        )}
      </div>
    </Panel>
  )
}
