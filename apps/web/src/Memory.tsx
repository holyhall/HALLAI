import { useState } from 'react'
import { Panel, Field, Badge, Empty } from './Shared'
import { api, num, date, type Dataset } from './types'
type Matches = {
  query: number[]
  matches: {
    start: number
    end: number
    outcome_at: number
    distance: number
    return_bps: number
    series: number[]
  }[]
  median: number
  baseline_median: number
  small_sample: boolean
}
function Patterns({ sets, cut }: { sets: number[][]; cut: number }) {
  const values = sets.flat(),
    lo = Math.min(...values),
    hi = Math.max(...values),
    length = Math.max(...sets.map((s) => s.length))
  const x = (i: number) => 20 + (660 * i) / Math.max(1, length - 1)
  return (
    <svg viewBox="0 0 700 190" role="img" aria-label="Исторические траектории в базисных пунктах">
      <line x1={x(cut)} x2={x(cut)} y1={8} y2={172} stroke="#797983" strokeDasharray="4 4" />
      {sets.map((s, k) => (
        <polyline
          key={k}
          fill="none"
          stroke={k === 0 ? '#b6a4ff' : ['#69bdac', '#b1926e', '#6d91c4'][k % 3]}
          strokeWidth={k === 0 ? 2.5 : 1}
          points={s
            .map((v, i) => x(i) + ',' + (165 - (150 * (v - lo)) / Math.max(hi - lo, 0.001)))
            .join(' ')}
        />
      ))}
      <text x={x(cut) - 30} y="187" fill="#bcbcc9" fontSize="11">
        cutoff
      </text>
    </svg>
  )
}
export function Memory({ m }: { m?: Dataset }) {
  const [cut, setCut] = useState(''),
    [w, setWindowLength] = useState(32),
    [h, setHorizon] = useState(5),
    [k, setMatchCount] = useState(5),
    [res, setResult] = useState<Matches>(),
    [msg, setMessage] = useState(''),
    [file, setFile] = useState<File | null>(null),
    [category, setCategory] = useState('CPI'),
    [study, setStudy] = useState<{ n: number; mean: number[]; control: number[] }>()
  return (
    <>
      <Panel title="Похожие исторические окна" extra={<Badge>{m?.symbol || '—'}</Badge>}>
        <form
          className="form"
          onSubmit={async (e) => {
            e.preventDefault()
            try {
              if (!m) return
              setResult(
                await api<Matches>('/matches', {
                  dataset: m.id,
                  cutoff: cut ? Math.round(Date.parse(cut + 'Z') / 1000) : m.end,
                  window: w,
                  horizon: h,
                  k,
                }),
              )
              setMessage('')
            } catch (e) {
              setMessage(String(e))
            }
          }}
        >
          <div className="fields">
            <Field label="Cutoff UTC · по умолчанию конец снимка">
              <input type="datetime-local" value={cut} onChange={(e) => setCut(e.target.value)} />
            </Field>
            {[
              ['Контекст, свечи', w, setWindowLength],
              ['Горизонт, свечи', h, setHorizon],
              ['Число аналогов', k, setMatchCount],
            ].map(([v, n, fn]) => (
              <Field key={String(v)} label={String(v)}>
                <input
                  type="number"
                  value={Number(n)}
                  onChange={(e) => (fn as (n: number) => void)(+e.target.value)}
                />
              </Field>
            ))}
          </div>
          <button className="primary" disabled={!m}>
            Найти аналоги
          </button>
        </form>
        {res && (
          <div className="inside">
            <Patterns
              sets={[res.query, ...res.matches.map((x) => x.series)]}
              cut={res.query.length - 1}
            />
            <p>
              {res.matches.length} независимых окон · медиана {num(res.median)} б.п. · безусловная
              медиана {num(res.baseline_median)} б.п.
            </p>
            {res.small_sample && <p className="warn">Малая выборка для выводов о распределении.</p>}
            <table>
              <thead>
                <tr>
                  <th>Конец окна</th>
                  <th>Исход известен</th>
                  <th>Расстояние</th>
                  <th>Return, б.п.</th>
                </tr>
              </thead>
              <tbody>
                {res.matches.map((x) => (
                  <tr key={x.end}>
                    <td>{date(x.end)}</td>
                    <td>{date(x.outcome_at)}</td>
                    <td>{num(x.distance, 4)}</td>
                    <td>{num(x.return_bps, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
      {msg && <p role="status">{msg}</p>}
      <Panel title="Исследование событий">
        <div className="form">
          <div className="fields">
            <Field label="Файл событий · JSON или CSV">
              <input
                type="file"
                accept=".json,.csv"
                onChange={(e) => setFile(e.target.files?.[0] || null)}
              />
            </Field>
            <button
              disabled={!file}
              onClick={async () => {
                try {
                  if (!file) return
                  const fd = new FormData()
                  fd.append('file', file)
                  const x = await api<{ added: number }>('/events/file', fd)
                  setMessage('Импортировано версий: ' + x.added)
                } catch (e) {
                  setMessage(String(e))
                }
              }}
            >
              Импортировать события
            </button>
          </div>
          <div className="formrow">
            <Field label="Категория">
              <input value={category} onChange={(e) => setCategory(e.target.value)} />
            </Field>
            <button
              disabled={!m}
              onClick={async () => {
                try {
                  if (m)
                    setStudy(
                      await api(
                        '/event-study/' + m.id + '?category=' + encodeURIComponent(category),
                      ),
                    )
                } catch (e) {
                  setMessage(String(e))
                }
              }}
            >
              Рассчитать окна
            </button>
          </div>
          {study &&
            (study.n ? (
              <>
                <Patterns sets={[study.mean, study.control]} cut={10} />
                <p>{study.n} пар · событие и контроль по волатильности</p>
              </>
            ) : (
              <Empty>Нет неперекрывающихся пар в покрытии снимка</Empty>
            ))}
        </div>
      </Panel>
    </>
  )
}
