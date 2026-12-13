import { useEffect, useState, type ReactNode } from 'react'
import { api, num, date } from './types'
import { Candles, type Bar } from './Chart'
import { Field, Panel, Badge, Empty } from './Shared'
type Quote = { bars: Bar[]; received: number; lag: number; symbol: string; step: number }
export function LiveMarket({ historical }: { historical: ReactNode }) {
  const [live, setLive] = useState(false),
    [symbol, setSymbol] = useState('BTCUSDT'),
    [step, setStep] = useState(60),
    [result, setResult] = useState<Quote>(),
    [error, setError] = useState(''),
    [revision, setRevision] = useState(0)
  useEffect(() => {
    if (!live) return
    let active = true
    let timer: number | undefined
    setResult(undefined)
    setError('')
    const tick = async () => {
      try {
        const x = await api<Quote>('/market/live?symbol=' + symbol + '&step=' + step)
        if (active) {
          setResult(x)
          timer = window.setTimeout(tick, step === 1 ? 1500 : 7000)
        }
      } catch (e) {
        if (active) {
          setResult(undefined)
          setError(String(e))
        }
      }
    }
    tick()
    return () => {
      active = false
      clearTimeout(timer)
    }
  }, [live, symbol, step, revision])
  return (
    <>
      <div className="actionrow">
        <button onClick={() => setLive(false)} aria-pressed={!live}>
          Исторический снимок
        </button>
        <button onClick={() => setLive(true)} aria-pressed={live}>
          Live Binance
        </button>
      </div>
      {!live ? (
        historical
      ) : (
        <Panel title="Публичные котировки" extra={<Badge>{error ? 'OFFLINE' : 'LIVE'}</Badge>}>
          <div className="formrow">
            <Field label="Live-инструмент">
              <select value={symbol} onChange={(e) => setSymbol(e.target.value)}>
                <option>BTCUSDT</option>
                <option>ETHUSDT</option>
              </select>
            </Field>
            <Field label="Live-интервал">
              <select value={step} onChange={(e) => setStep(+e.target.value)}>
                {[1, 60, 300].map((s) => (
                  <option key={s} value={s}>
                    {s} с
                  </option>
                ))}
              </select>
            </Field>
          </div>
          {error ? (
            <div className="inside">
              <p role="alert">{error}</p>
              <button onClick={() => setRevision(revision + 1)}>Повторить подключение</button>
            </div>
          ) : result ? (
            <>
              <Candles bars={result.bars} step={step} />
              <div className="chartfoot">
                Получено {date(result.received, true)} · возраст последней закрытой свечи{' '}
                {num(result.lag, 2)} с
              </div>
            </>
          ) : (
            <Empty>Ожидание закрытых свечей Binance</Empty>
          )}
        </Panel>
      )}
    </>
  )
}
