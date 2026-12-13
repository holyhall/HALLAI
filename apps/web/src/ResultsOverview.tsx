import { useEffect, useState } from 'react'
import { ArrowUpRight } from 'lucide-react'
import { Badge, Empty, Panel } from './Shared'
import { api, num, state as stateName } from './types'
import './results.css'

type CampaignItem = { id: string; state: string; config: { profile: string; symbol: string } }
type Result = {
  task: string
  model: string
  candidate: string
  seed: number
  fold: number
  start: number
  end: number
  rows: number
  mae: number
  zero_mae: number
  finance: { net: number | null; trades: number; complete: boolean }
  spec?: { family: string; variant: string; parent?: string }
  context?: { evaluation_protocol: string; horizon: number }
}
type CampaignDetail = CampaignItem & { results: Result[] }

const variants: Record<string, string> = {
  base: 'исходная настройка',
  volume: 'больше данных',
  recent: 'свежая история',
  lookback: 'длинное окно',
  regularization: 'регуляризация',
  'learning-rate': 'меньший шаг',
  'no-price': 'без ценовых признаков',
  'no-volatility': 'без волатильности',
  'no-multiframe': 'без старших интервалов',
  'no-derivatives': 'без данных деривативов',
  longer: 'дольше обучения',
}
const modelName = (r: Result) =>
  r.spec && variants[r.spec.variant]
    ? r.spec.family + ' · ' + variants[r.spec.variant]
    : r.candidate

const net = (r: Result) =>
  r.finance.complete && r.finance.net !== null && Number.isFinite(r.finance.net)
    ? r.finance.net
    : null
const accuracyGain = (r: Result) =>
  Number.isFinite(r.mae) && Number.isFinite(r.zero_mae) && r.zero_mae > 0
    ? 100 * (1 - r.mae / r.zero_mae)
    : null
const protocol = (r: Result) =>
  r.context?.evaluation_protocol ?? [r.fold, r.start, r.end, r.rows].join('/')
const tone = (v: number | null) => (v == null || v === 0 ? 'flat' : v > 0 ? 'gain' : 'loss')
function magnitudeLabel(v: number, digits: number) {
  const magnitude = Math.abs(v)
  return magnitude < 10 ** -digits
    ? magnitude.toLocaleString('ru-RU', { maximumSignificantDigits: 2 })
    : num(magnitude, digits)
}
function signed(v: number | null, digits: number) {
  if (v == null) return 'Нет данных'
  if (v === 0) return '0'
  return (v > 0 ? '+' : '−') + magnitudeLabel(v, digits)
}
const utcDay = (t: number) =>
  new Date(t * 1000).toLocaleDateString('ru-RU', {
    timeZone: 'UTC',
    day: 'numeric',
    month: 'short',
    year: 'numeric',
  })

function Bars({
  rows,
  value,
  unit,
  digits,
}: {
  rows: Result[]
  value: (r: Result) => number | null
  unit: string
  digits: number
}) {
  const max = Math.max(0, ...rows.map((r) => Math.abs(value(r) ?? 0)))
  return (
    <ul className="outcome-bars" aria-label={'Сравнение прогонов, ' + unit}>
      {rows.map((r) => {
        const v = value(r)
        const width = v !== null && max > 0 ? (50 * Math.abs(v)) / max : 0
        return (
          <li key={r.task} title={r.candidate + ' · seed ' + r.seed}>
            <span className="outcome-name">{modelName(r)}</span>
            <span className="outcome-track" aria-hidden="true">
              <i
                className={tone(v)}
                style={{ width: width + '%', left: (v !== null && v < 0 ? 50 - width : 50) + '%' }}
              />
            </span>
            <span className={'outcome-value ' + tone(v)}>
              {signed(v, digits)}
              {v !== null && ' ' + unit}
            </span>
          </li>
        )
      })}
    </ul>
  )
}

function Snapshot({ campaign }: { campaign: CampaignDetail }) {
  // Only fitted models answer how training is progressing. Zero is the paired reference.
  const trained = campaign.results.filter((r) => r.model !== 'Zero' && r.model !== 'Momentum')
  const latest = trained.at(-1)
  if (!latest)
    return <Empty>Итоги появятся после первой завершённой проверки обученной модели.</Empty>
  const matched = trained.filter((r) => protocol(r) === protocol(latest))
  const chartRows = matched.slice(-5)
  const pnl = net(latest),
    gain = accuracyGain(latest)
  const measured = matched.map(net).filter((v): v is number => v !== null)
  const parent = matched.find((r) => r.task === latest.spec?.parent && r.seed === latest.seed)
  const previous =
    parent ??
    matched
      .slice(0, -1)
      .reverse()
      .find(
        (r) =>
          (r.spec?.family ?? r.model) === (latest.spec?.family ?? latest.model) &&
          r.seed === latest.seed,
      )
  const before = previous && accuracyGain(previous)
  const delta = gain != null && before != null ? gain - before : null
  return (
    <>
      <div className="outcome-context">
        <strong>Последняя проверенная модель · {modelName(latest)}</strong>
        <span>
          {utcDay(latest.start)} — {utcDay(latest.end)} UTC · прогноз на{' '}
          {(latest.context?.horizon ?? 300) / 60} мин
        </span>
      </div>
      <div className="outcome-grid">
        <Panel title="Результат после расходов">
          <div className="outcome-card">
            <strong className={'outcome-number ' + tone(pnl)}>
              {signed(pnl, 2)}
              {pnl !== null && <small> USDT</small>}
            </strong>
            <p>
              {pnl == null
                ? 'Денежный результат недоступен.'
                : pnl > 0
                  ? 'Модель вышла в плюс.'
                  : pnl < 0
                    ? 'Модель закончила период в минусе.'
                    : latest.finance.trades === 0
                      ? 'За этот период сделок не было.'
                      : 'Модель вышла в ноль.'}{' '}
              Закрытых сделок: {num(latest.finance.trades, 0)}.
            </p>
            <h3>Последние прогоны на этих датах</h3>
            <Bars rows={chartRows} value={net} unit="USDT" digits={2} />
            <small>
              В плюсе {measured.filter((v) => v > 0).length} из {measured.length} прогонов с
              денежной оценкой. Без сделок результат равен 0 USDT.
            </small>
          </div>
        </Panel>
        <Panel title="Качество прогноза">
          <div className="outcome-card">
            <strong className={'outcome-number ' + tone(gain)}>
              {signed(gain, 3)}
              {gain !== null && <small> %</small>}
            </strong>
            <p>
              {gain == null
                ? 'Сравнение недоступно.'
                : gain > 0
                  ? 'Средняя ошибка ниже, чем у прогноза «цена без изменений».'
                  : gain < 0
                    ? 'Средняя ошибка выше, чем у прогноза «цена без изменений».'
                    : 'Средняя ошибка совпала с прогнозом «цена без изменений».'}
            </p>
            <h3>Преимущество перед базовым прогнозом</h3>
            <Bars rows={chartRows} value={accuracyGain} unit="%" digits={3} />
            <small>
              {delta !== null && previous
                ? 'Качество ' +
                  (delta > 0
                    ? 'выросло на ' + magnitudeLabel(delta, 3) + ' п.п.'
                    : delta < 0
                      ? 'снизилось на ' + magnitudeLabel(delta, 3) + ' п.п.'
                      : 'сохранилось') +
                  ' по сравнению с ' +
                  modelName(previous) +
                  ' на тех же датах.'
                : 'Динамика появится после повторной проверки этого семейства моделей на тех же датах.'}
            </small>
          </div>
        </Panel>
      </div>
    </>
  )
}

export function ResultsOverview() {
  const [picked, setPicked] = useState(
    () => new URLSearchParams(location.search).get('campaign') || '',
  )
  const [items, setItems] = useState<CampaignItem[]>([])
  const [detail, setDetail] = useState<CampaignDetail>()
  const [error, setError] = useState('')
  const [loaded, setLoaded] = useState(false)
  useEffect(() => {
    let active = true
    let timer: ReturnType<typeof setTimeout>
    async function refresh() {
      try {
        const { items: list } = await api<{ items: CampaignItem[] }>('/campaigns')
        const id = picked || list.find((c) => c.state === 'running')?.id || list[0]?.id
        const next = id
          ? await api<CampaignDetail>('/campaigns/' + encodeURIComponent(id))
          : undefined
        if (active) {
          setItems(list)
          setDetail(next)
          setLoaded(true)
          setError('')
        }
      } catch (e) {
        if (active) setError(String(e))
      } finally {
        if (active) timer = setTimeout(refresh, 5000)
      }
    }
    void refresh()
    return () => {
      active = false
      clearTimeout(timer)
    }
  }, [picked])
  function choose(id: string) {
    const url = new URL(location.href)
    if (id) url.searchParams.set('campaign', id)
    else url.searchParams.delete('campaign')
    url.searchParams.set('view', 'results')
    history.replaceState(null, '', url)
    setDetail(undefined)
    setLoaded(false)
    setError('')
    setPicked(id)
  }
  return (
    <div className="outcome">
      <div className="outcome-toolbar">
        <select
          aria-label="Кампания для итогов"
          value={picked}
          onChange={(e) => choose(e.target.value)}
        >
          <option value="">Автовыбор кампании</option>
          {items.map((c) => (
            <option key={c.id} value={c.id}>
              {c.config.profile} · {c.config.symbol} · {c.id}
            </option>
          ))}
        </select>
        {detail && (
          <>
            <b>
              {detail.config.symbol} · {detail.config.profile}
            </b>
            <Badge>{stateName(detail.state)}</Badge>
            <a href={'/?campaign=' + detail.id}>
              Открыть кампанию <ArrowUpRight size={14} />
            </a>
          </>
        )}
      </div>
      {error && (
        <div role="alert" className="notice">
          Не удалось обновить итоги · {error}
        </div>
      )}
      {detail ? (
        <Snapshot campaign={detail} />
      ) : (
        !error && <Empty>{loaded ? 'Кампаний пока нет.' : 'Загружаем результаты…'}</Empty>
      )}
    </div>
  )
}
