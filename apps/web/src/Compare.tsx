import { useEffect, useState } from 'react'
import { api, num, type Run, type Log } from './types'
export function Compare({ left, right }: { left: Run; right: Run }) {
  const [curves, setCurves] = useState<number[][]>([]),
    [error, setError] = useState('')
  useEffect(() => {
    let mounted = true
    Promise.all(
      [left.id, right.id].map((id) =>
        api<Log[]>('/jobs/' + id + '/events').then((events) =>
          events.filter((e) => e.kind === 'epoch').map((e) => Number(e.body.validation_loss)),
        ),
      ),
    )
      .then((result) => {
        if (mounted) setCurves(result)
      })
      .catch((e) => {
        if (mounted) setError(String(e))
      })
    return () => {
      mounted = false
    }
  }, [left.id, right.id])
  const configs = [left.config, right.config].map((c) =>
    Object.fromEntries(Object.entries(c).map(([k, v]) => [k, JSON.stringify(v)])),
  )
  const keys = Array.from(new Set([...Object.keys(configs[0]), ...Object.keys(configs[1])])).filter(
    (k) => configs[0][k] !== configs[1][k],
  )
  const values = curves.flat(),
    low = Math.min(...values),
    high = Math.max(...values),
    epochs = Math.max(2, ...curves.map((c) => c.length))
  return (
    <details open>
      <summary>Различия конфигураций и validation loss</summary>
      <table>
        <thead>
          <tr>
            <th>Параметр</th>
            <th>{left.id}</th>
            <th>{right.id}</th>
          </tr>
        </thead>
        <tbody>
          {keys.map((k) => (
            <tr key={k}>
              <td>{k}</td>
              <td>{configs[0][k] ?? '—'}</td>
              <td>{configs[1][k] ?? '—'}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {!keys.length && <p>Конфигурации совпадают.</p>}
      {error && <p role="alert">{error}</p>}
      {values.length > 0 && (
        <figure>
          <figcaption>
            Validation loss по эпохам · {num(low, 4)} – {num(high, 4)}
          </figcaption>
          <svg viewBox="0 0 640 160" aria-label="Сравнение validation loss" role="img">
            {curves.map((curve, i) => (
              <polyline
                key={i}
                fill="none"
                stroke={i ? '#68cbaa' : '#b8a5ff'}
                strokeWidth="2"
                points={curve
                  .map(
                    (v, e) =>
                      10 +
                      (620 * e) / (epochs - 1) +
                      ',' +
                      (145 - (130 * (v - low)) / Math.max(1e-8, high - low)),
                  )
                  .join(' ')}
              />
            ))}
          </svg>
          <div className="legend">
            <i />
            {left.id}
            <i />
            {right.id}
          </div>
        </figure>
      )}
    </details>
  )
}
type Case = { fee_bps: number; leverage: number; delay_s: number; closed_pnl: string }
export function Sensitivity({ cases }: { cases: Case[] }) {
  const levels = Array.from(new Set(cases.map((c) => c.leverage))).sort((a, b) => a - b)
  const delays = Array.from(new Set(cases.map((c) => c.delay_s))).sort((a, b) => a - b)
  const fees = Array.from(new Set(cases.map((c) => c.fee_bps))).sort((a, b) => a - b)
  const max = Math.max(1e-9, ...cases.map((c) => Math.abs(+c.closed_pnl)))
  return (
    <>
      {levels.map((l) => (
        <details key={l} open={levels.length === 1 || undefined}>
          <summary>Карта чистого PnL · плечо {l}×</summary>
          <table>
            <thead>
              <tr>
                <th>Fee / delay</th>
                {delays.map((d) => (
                  <th key={d}>{d} с</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {fees.map((f) => (
                <tr key={f}>
                  <th>{f} б.п.</th>
                  {delays.map((d) => {
                    const c = cases.find(
                      (v) => v.leverage === l && v.fee_bps === f && v.delay_s === d,
                    )
                    if (!c) return <td key={d}>—</td>
                    const v = +c.closed_pnl
                    return (
                      <td
                        key={d}
                        style={{
                          background:
                            'rgba(' +
                            (v >= 0 ? '69,150,119,' : '183,91,100,') +
                            (0.08 + (0.45 * Math.abs(v)) / max) +
                            ')',
                        }}
                      >
                        {num(v, 4)}
                      </td>
                    )
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      ))}
    </>
  )
}
