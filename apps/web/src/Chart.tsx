import { useEffect, useRef } from 'react'
import {
  createChart,
  CandlestickSeries,
  HistogramSeries,
  LineSeries,
  ColorType,
  LineStyle,
} from 'lightweight-charts'
import type { Time, UTCTimestamp } from 'lightweight-charts'
export type Bar = {
  time: number
  open: number
  high: number
  low: number
  close: number
  volume: number
}
export function Candles({ bars, step = 60 }: { bars: Bar[]; step?: number }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!ref.current || !bars.length) return
    const chart = createChart(ref.current, {
      autoSize: true,
      layout: {
        background: { type: ColorType.Solid, color: '#17181e' },
        textColor: '#a5a6b1',
        fontSize: 11,
        attributionLogo: true,
      },
      grid: { vertLines: { color: '#22232b' }, horzLines: { color: '#282930' } },
      rightPriceScale: { borderVisible: false },
      timeScale: { borderColor: '#34353c', timeVisible: true, secondsVisible: step < 60 },
      crosshair: { vertLine: { style: LineStyle.Dashed }, horzLine: { style: LineStyle.Dashed } },
    })
    chart.applyOptions({
      localization: {
        locale: 'ru-RU',
        timeFormatter: (v: Time) =>
          new Date(Number(v) * 1000).toISOString().slice(0, 19).replace('T', ' ') + ' UTC',
      },
    })
    const candles = chart.addSeries(CandlestickSeries, {
      upColor: '#5ac4a1',
      downColor: '#eb8493',
      wickUpColor: '#5ac4a1',
      wickDownColor: '#eb8493',
      borderVisible: false,
      priceLineVisible: false,
    })
    candles.priceScale().applyOptions({ scaleMargins: { top: 0.08, bottom: 0.24 } })
    candles.setData(bars.map((b) => ({ ...b, time: b.time as UTCTimestamp })))
    const vols = chart.addSeries(HistogramSeries, {
      priceScaleId: 'volume',
      priceFormat: { type: 'volume' },
      lastValueVisible: false,
      priceLineVisible: false,
    })
    vols.priceScale().applyOptions({ scaleMargins: { top: 0.84, bottom: 0 } })
    vols.setData(
      bars.map((b) => ({
        time: b.time as UTCTimestamp,
        value: b.volume,
        color: b.close >= b.open ? '#33574d' : '#623f48',
      })),
    )
    chart
      .timeScale()
      .setVisibleLogicalRange({ from: Math.max(0, bars.length - 90), to: bars.length + 3 })
    return () => chart.remove()
  }, [bars, step])
  return (
    <div
      ref={ref}
      className="candles"
      style={{ height: 320, position: 'relative' }}
      aria-label="Свечи и объём в UTC"
    />
  )
}
export function Lines({
  sets,
  axis,
}: {
  axis?: string
  sets: { name: string; color: string; points: { time: number; value: number }[] }[]
}) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!ref.current || !sets.some((s) => s.points.length)) return
    const chart = createChart(ref.current, {
      autoSize: true,
      layout: {
        background: { type: ColorType.Solid, color: '#17181e' },
        textColor: '#a5a6b1',
        attributionLogo: true,
      },
      grid: { vertLines: { color: '#22232b' }, horzLines: { color: '#282930' } },
      timeScale: {
        timeVisible: !axis,
        secondsVisible: !axis,
        ...(axis ? { tickMarkFormatter: (v: Time) => String(Number(v)) } : {}),
      },
      localization: axis ? { timeFormatter: (v: Time) => axis + ' ' + String(Number(v)) } : {},
    })
    for (const s of sets) {
      const series = chart.addSeries(LineSeries, {
        color: s.color,
        lineWidth: 2,
        title: s.name,
        priceLineVisible: false,
      })
      series.setData(s.points.map((p) => ({ time: p.time as UTCTimestamp, value: p.value })))
    }
    chart.timeScale().fitContent()
    return () => chart.remove()
  }, [sets, axis])
  return <div style={{ height: 225, position: 'relative' }} ref={ref} />
}
