import { useEffect, useState } from 'react'
import { api, num, date, type Dataset } from './types'
import { Panel, Field } from './Shared'
import type { Bar } from './Chart'
export function Inspector({ m }: { m: Dataset }) {
  const [rows, setRows] = useState<Bar[]>([]),
    [coverage, setCoverage] = useState<{ day: string; rows: number; expected: number }[]>([]),
    [error, setError] = useState('')
  useEffect(() => {
    let ok = true
    Promise.all([
      api<Bar[]>('/bars/' + m.id + '?limit=8'),
      api<typeof coverage>('/datasets/' + m.id + '/coverage'),
    ])
      .then(([bars, days]) => {
        if (ok) {
          setRows(bars)
          setCoverage(days)
          setError('')
        }
      })
      .catch((e) => {
        if (ok) setError(String(e))
      })
    return () => {
      ok = false
    }
  }, [m.id])
  return (
    <Panel title="Покрытие и последние свечи">
      <div className="inside">
        <div className="coverage">
          {coverage.map((d) => (
            <span key={d.day} title={d.rows + ' из ' + d.expected + ' интервалов'}>
              <b>{d.day}</b>
              <progress value={d.rows} max={d.expected} />
              <small>{num((d.rows / d.expected) * 100, 1)}%</small>
            </span>
          ))}
        </div>
        {error && <p role="alert">{error}</p>}
        <div className="tablewrap">
          <table>
            <thead>
              <tr>
                {['Начало', 'Open', 'High', 'Low', 'Close', 'Volume'].map((k) => (
                  <th key={k}>{k}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((b) => (
                <tr key={b.time}>
                  <td>{date(b.time, true)}</td>
                  {[b.open, b.high, b.low, b.close, b.volume].map((v, i) => (
                    <td key={i}>{num(v, 8)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </Panel>
  )
}
export function Cache() {
  const [items, setItems] = useState<{ id: string; size: number }[]>([]),
    [msg, setMessage] = useState('')
  const load = () =>
    api<typeof items>('/cache')
      .then(setItems)
      .catch((e) => setMessage(String(e)))
  useEffect(() => {
    load()
  }, [])
  return (
    <Panel title="Кеш завершённых импортов">
      <div className="inside">
        {items.length ? (
          items.map((v) => (
            <div className="actionrow" key={v.id}>
              <code>{v.id.slice(0, 20)}</code>
              <small>{num(v.size / 1024, 1)} КиБ</small>
              <button
                onClick={async () => {
                  if (
                    !window.confirm(
                      'Удалить дублирующую копию загрузки? Исходный снимок сохранён в data.',
                    )
                  )
                    return
                  try {
                    await api('/cache/' + v.id, { confirm: true })
                    await load()
                    setMessage('Копия удалена')
                  } catch (e) {
                    setMessage(String(e))
                  }
                }}
              >
                Очистить копию
              </button>
            </div>
          ))
        ) : (
          <small>Нет дублирующих загрузок для очистки</small>
        )}
        {msg && <p>{msg}</p>}
      </div>
    </Panel>
  )
}
export function Calendar() {
  const [rows, setRows] = useState<
      {
        event_id: string
        category: string
        scheduled_at?: string
        published_at?: string
        first_seen_at: string
        actual?: string
        source_url: string
      }[]
    >([]),
    [category, setCategory] = useState(''),
    [cut, setCut] = useState(''),
    [msg, setMessage] = useState('')
  const load = () =>
    api<typeof rows>('/events' + (cut ? '?cutoff=' + Math.floor(Date.parse(cut + 'Z') / 1000) : ''))
      .then(setRows)
      .catch((e) => setMessage(String(e)))
  useEffect(() => {
    load()
  }, [cut])
  return (
    <Panel title="Календарь наблюдаемых событий">
      <div className="inside">
        <div className="fields">
          <Field label="Категория календаря">
            <input value={category} onChange={(e) => setCategory(e.target.value)} />
          </Field>
          <Field label="Известно к моменту UTC">
            <input type="datetime-local" value={cut} onChange={(e) => setCut(e.target.value)} />
          </Field>
          <button onClick={load}>Обновить календарь</button>
        </div>
        {rows.length ? (
          <div className="tablewrap">
            <table>
              <thead>
                <tr>
                  <th>Событие</th>
                  <th>План</th>
                  <th>Публикация</th>
                  <th>Факт</th>
                  <th>Источник</th>
                </tr>
              </thead>
              <tbody>
                {rows
                  .filter((x) => x.category.toLowerCase().includes(category.toLowerCase()))
                  .map((x) => (
                    <tr key={x.event_id}>
                      <td>
                        {x.category} · {x.event_id}
                      </td>
                      <td>{x.scheduled_at || '—'}</td>
                      <td>{x.published_at || '—'}</td>
                      <td>{x.actual ?? '—'}</td>
                      <td>
                        <a href={x.source_url} target="_blank" rel="noreferrer">
                          Источник ↗
                        </a>
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p>Для выбранного момента события ещё не импортированы.</p>
        )}
        {msg}
      </div>
    </Panel>
  )
}
