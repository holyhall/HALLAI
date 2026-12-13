import { ActiveResearch } from './AdaptiveView'
import { useCallback, useEffect, useState } from 'react'
import {
  Activity,
  ArrowRight,
  ArrowUpRight,
  Boxes,
  ChartCandlestick,
  ChartNoAxesCombined,
  CircleDot,
  Cpu,
  Database,
  FileChartColumnIncreasing,
  FlaskConical,
  FolderOpen,
  Layers3,
  LayoutDashboard,
  Menu,
  MemoryStick,
  Network,
  PanelLeftClose,
  Plus,
  Radio,
  Settings2,
  ShieldCheck,
  SlidersHorizontal,
  Timer,
  Workflow,
  X,
} from 'lucide-react'
import {
  api,
  num,
  date,
  kind,
  source,
  type Dataset,
  type Job,
  type Run,
  type System,
  type Forecast,
  type Task,
} from './types'
import { Candles, type Bar } from './Chart'
import { Panel, Empty, Badge, Exports, Jobs, Field } from './Shared'
import { DataCenter } from './DataCenter'
import { Studio, Registry, Monitor } from './Studio'
import { Paper, Risk } from './Paper'
import { Memory } from './Memory'
import { Inspector, Cache, Calendar } from './Inspector'
import { ForecastReplay } from './ForecastReplay'
import { LiveMarket } from './LiveMarket'
import { Resources, TrialReport, Stress } from './Operations'
import { Campaigns } from './Campaigns'
import { ResultsOverview } from './ResultsOverview'
import './style.css'

const sections = [
  [
    'Рабочая область',
    [
      ['Обзор', LayoutDashboard],
      ['Итоги', ChartNoAxesCombined],
      ['Рыночный терминал', ChartCandlestick],
      ['Центр данных', Database],
    ],
  ],
  [
    'Исследования',
    [
      ['Автономное исследование', Cpu],
      ['Студия обучения', Workflow],
      ['Эксперименты', FlaskConical],
      ['Историческая память', Layers3],
    ],
  ],
  [
    'Симуляция',
    [
      ['Бэктест', ChartNoAxesCombined],
      ['Условия Storm', SlidersHorizontal],
      ['Paper-сессии', Radio],
    ],
  ],
  [
    'Система',
    [
      ['Отчёты', FileChartColumnIncreasing],
      ['Настройки', Settings2],
    ],
  ],
] as const
const pages = sections.flatMap((s) => s[1].map((n) => n[0]))
function Star() {
  return (
    <svg viewBox="0 0 36 36" width="32" height="32" aria-hidden="true">
      <path
        fill="#c2afff"
        d="M18 0c1.8 11.6 6.4 16.3 18 18-11.6 1.7-16.2 6.4-18 18C16.2 24.4 11.6 19.7 0 18 11.6 16.3 16.2 11.6 18 0Z"
      />
      <path fill="#31273c" d="M18 12l2 6-2 6-2-6z" />
    </svg>
  )
}
function Clock() {
  const [t, setClock] = useState(Date.now())
  useEffect(() => {
    const id = setInterval(() => setClock(Date.now()), 1000)
    return () => clearInterval(id)
  }, [])
  return (
    <time>
      {new Date(t).toLocaleTimeString('ru-RU', {
        timeZone: localStorage.getItem('hall-zone') || 'UTC',
      })}{' '}
      <small>{localStorage.getItem('hall-zone') || 'UTC'}</small>
    </time>
  )
}
function App() {
  const [page, setPage] = useState<string>(() =>
      new URLSearchParams(location.search).get('view') === 'results'
        ? 'Итоги'
        : new URLSearchParams(location.search).has('campaign')
          ? 'Автономное исследование'
          : localStorage.getItem('hall-page') || 'Обзор',
    ),
    [collapsed, setCollapsed] = useState(false)
  const [sets, setSets] = useState<Dataset[]>([]),
    [runs, setRuns] = useState<Run[]>([]),
    [jobs, setJobs] = useState<Job[]>([]),
    [sys, setSystem] = useState<System>()
  const [chosen, setChosen] = useState(localStorage.getItem('hall-dataset') || ''),
    [focused, setFocused] = useState(''),
    [msg, setMessage] = useState(''),
    [error, setError] = useState(''),
    [busy, setBusy] = useState(false)
  const [newModelId, setNewModelId] = useState('')
  const m =
    sets.find((x) => x.id === chosen) ||
    sets.find((x) => x.source === 'binance' && x.symbol === 'BTCUSDT' && x.step === 60) ||
    sets.find((x) => x.source === 'binance') ||
    sets[0]
  const navigate = (p: string) => {
    const url = new URL(location.href)
    if (p === 'Итоги') {
      url.searchParams.set('view', 'results')
      history.replaceState(null, '', url)
    } else if (url.searchParams.get('view') === 'results') {
      url.searchParams.delete('view')
      if (p !== 'Автономное исследование') url.searchParams.delete('campaign')
      history.replaceState(null, '', url)
    }
    setPage(p)
    localStorage.setItem('hall-page', p)
    if (window.innerWidth < 900) setCollapsed(false)
    window.scrollTo(0, 0)
  }
  const select = (id: string) => {
    setChosen(id)
    localStorage.setItem('hall-dataset', id)
  }
  const refresh = useCallback(async () => {
    try {
      const [d, r, j, s] = await Promise.all([
        api<Dataset[]>('/datasets'),
        api<Run[]>('/runs'),
        api<Job[]>('/jobs'),
        api<System>('/system'),
      ])
      setSets(d)
      setRuns(r)
      setJobs(j)
      setSystem(s)
      setError('')
    } catch (e) {
      setError(String(e))
    }
  }, [])
  useEffect(() => {
    refresh()
    const id = setInterval(refresh, 2600)
    return () => clearInterval(id)
  }, [refresh])
  useEffect(() => {
    if (!msg) return
    const t = setTimeout(() => setMessage(''), 9000)
    return () => clearTimeout(t)
  }, [msg])
  const task: Task = async (url, body = {}) => {
    if (busy) return
    setBusy(true)
    try {
      const v = await api<{ id: string; state: string }>(url, body)
      setFocused(v.id)
      setMessage(
        'Задача ' +
          v.id +
          ' · ' +
          ({
            queued: 'в очереди',
            paused: 'пауза',
            pausing: 'запрошена пауза',
            cancelled: 'отменена',
            cancelling: 'останавливается',
          }[v.state] || v.state),
      )
      await refresh()
      return v.id
    } catch (e) {
      setMessage(String(e))
    } finally {
      setBusy(false)
    }
  }
  const trained = runs.filter((r) => r.kind === 'train' && r.config.dataset === m?.id)
  const model = trained.find((t) => t.id === newModelId) || trained[0]
  const [tf, setTimeframe] = useState(0),
    [bars, setBars] = useState<Bar[]>([]),
    [marketErr, setMarketErr] = useState(''),
    [loading, setLoading] = useState(false)
  const timeframe = tf && m && tf >= m.step && tf % m.step === 0 ? tf : m?.step || 60
  useEffect(() => {
    let ok = true
    setBars([])
    setMarketErr('')
    if (!m) return
    setLoading(true)
    api<Bar[]>('/bars/' + m.id + '?limit=600&step=' + timeframe)
      .then((a) => {
        if (ok) setBars(a)
      })
      .catch((e) => {
        if (ok) setMarketErr(String(e))
      })
      .finally(() => {
        if (ok) setLoading(false)
      })
    return () => {
      ok = false
    }
  }, [m?.id, timeframe])
  const focus = (id: string) => {
    setFocused(id)
    navigate('Студия обучения')
  }
  const last = bars.at(-1),
    first = bars.at(-2),
    delta = last && first ? (last.close / first.close - 1) * 100 : undefined
  const benchmark = model?.metrics[String(model.config.horizons[0])]
  const chart = (
    <Panel
      title="Рыночная динамика"
      extra={
        <span className="minor">
          <CircleDot size={13} />
          {m?.source.startsWith('fixture') ? 'Тестовый снимок' : 'Исторический снимок'}
        </span>
      }
    >
      {m ? (
        <>
          <div className="chartbar">
            <div className="asset">
              <span className="coin">
                {m.symbol.startsWith('BTC') ? '₿' : m.symbol.startsWith('ETH') ? 'Ξ' : '◇'}
              </span>
              <div>
                <b>{m.symbol.replace(/USDT$/, ' / USDT')}</b>
                <small>
                  {source(m.source)}· {date(m.start, true)} UTC
                </small>
              </div>
            </div>
            <div className="tabs timeframes">
              {[...new Set([m.step, 60, 300, 900])]
                .filter((t) => t >= m.step && t % m.step === 0)
                .map((t) => (
                  <button
                    key={t}
                    className={t === timeframe ? 'sel' : ''}
                    onClick={() => setTimeframe(t)}
                  >
                    {t < 60 ? t + 'с' : t / 60 + 'м'}
                  </button>
                ))}
            </div>
          </div>
          <div className="price">
            {num(last?.close, 6)}{' '}
            <span className="unit">{m.symbol.endsWith('USDT') ? 'USDT' : 'ед.'}</span>
            {delta != null && (
              <span className={delta >= 0 ? 'up' : 'down'}>
                {delta >= 0 ? '+' : ''}
                {num(delta, 3)}%
              </span>
            )}
          </div>
          {marketErr ? (
            <p role="alert">{marketErr}</p>
          ) : bars.length ? (
            <Candles bars={bars} step={timeframe} />
          ) : (
            <Empty>{loading ? 'Загрузка свечей…' : 'Нет полных свечей для интервала'}</Empty>
          )}
          <div className="chartfoot">
            <span>
              <i className="dot teal" /> OHLC
            </span>
            <span>
              <i className="dot gray" /> Объём
            </span>
            <small>
              {date(bars[0]?.time, true)} — {date(last?.time, true)}
            </small>
          </div>
        </>
      ) : (
        <Empty>Выберите снимок в центре данных</Empty>
      )}
    </Panel>
  )
  const navTitle = page === 'Обзор' ? 'Обзор лаборатории' : page
  return (
    <div className={'shell ' + (collapsed ? 'compact' : '')}>
      <aside>
        <div className="brand">
          <Star />
          <div>
            HALL <b>QUANT LAB</b>
          </div>
        </div>
        <div className="workspace">
          <span className="wsicon">
            <Boxes size={17} />
          </span>
          <div>
            <small>Рабочее пространство</small>
            <b>Локальная лаборатория</b>
          </div>
        </div>
        <nav>
          {sections.map(([g, items]) => (
            <div className="navgroup" key={g}>
              <label>{g}</label>
              {items.map(([t, Icon]) => (
                <button
                  title={t}
                  onClick={() => navigate(t)}
                  className={page === t ? 'active' : ''}
                  key={t}
                >
                  <Icon size={17} />
                  <span>{t}</span>
                  {page === t && <i />}
                </button>
              ))}
            </div>
          ))}
        </nav>
        <div className="sidefoot">
          <span className="dot teal" />
          <div>
            <b>Локальная станция</b>
            <small>127.0.0.1 · v1.0</small>
          </div>
        </div>
      </aside>
      <div className="body">
        <header>
          <button
            className="iconbtn"
            aria-label="Свернуть или открыть меню"
            onClick={() => setCollapsed(!collapsed)}
          >
            {collapsed ? <Menu /> : <PanelLeftClose />}
          </button>
          <div className="crumb">
            Лаборатория <span>/</span> <b>{page}</b>
          </div>
          <div className="statusbar">
            <Badge tone="purple">
              <ShieldCheck size={12} />
              PAPER
            </Badge>
            <span className="health">
              <i className={'dot ' + (error || !sys?.worker ? 'gray' : 'teal')} />
              {error ? 'Offline' : sys?.worker ? 'Worker online' : 'Worker offline'}
            </span>
            <Clock />
          </div>
        </header>
        <main>
          <div className="pagehead">
            <div>
              <h1>{navTitle}</h1>
              <p>
                {page === 'Обзор'
                  ? 'Рынок, эксперименты и состояние вычислительной станции.'
                  : {
                      'Рыночный терминал':
                        'Котировки reference market и прогнозы обученных моделей.',
                      'Центр данных':
                        'Источники, покрытие и происхождение исследовательских данных.',
                      'Автономное исследование':
                        'Кампании, вычислительные бюджеты и проверка моделей на истории USD-M.',
                      Итоги:
                        'Результаты моделей на исторических данных. Показатели обновляются после каждого завершённого прогона.',
                      'Студия обучения': 'Конфигурация эксперимента, обучение и журнал выполнения.',
                      Эксперименты: 'Сопоставление моделей на хронологических выборках.',
                      Бэктест: 'Оценка прогнозов с задержкой и сценарными издержками.',
                      'Paper-сессии': 'Воспроизводимый replay и наблюдение за публичным потоком.',
                      'Историческая память':
                        'Причинный поиск аналогов и окна опубликованных событий.',
                      'Условия Storm': 'Доступные рыночные параметры и сценарные расчёты.',
                      Настройки: 'Параметры отображения и диагностика локального процесса.',
                      Отчёты: 'Артефакты расчётов, прогнозы и виртуальные журналы.',
                    }[page]}
              </p>
            </div>
            {page === 'Обзор' && (
              <button className="primary" onClick={() => navigate('Студия обучения')}>
                <Plus size={17} />
                Новый эксперимент
              </button>
            )}
          </div>
          {page === 'Автономное исследование' && <Campaigns />}
          {page === 'Итоги' && <ResultsOverview />}
          {page === 'Обзор' &&
            jobs.some(
              (j) => j.kind === 'campaign' && ['running', 'queued', 'paused'].includes(j.state),
            ) && (
              <button className="notice" onClick={() => navigate('Автономное исследование')}>
                <Activity size={16} />
                Открыть текущую исследовательскую кампанию
              </button>
            )}
          {error && (
            <div role="alert" className="notice">
              API недоступен · {error}
            </div>
          )}
          {msg && (
            <div role="status" className="notice">
              <Activity size={15} />
              <span>{msg}</span>
              <button
                aria-label="Закрыть уведомление"
                className="iconbtn"
                onClick={() => setMessage('')}
              >
                <X size={14} />
              </button>
            </div>
          )}
          {(page === 'Обзор' || page === 'Рыночный терминал' || page === 'Историческая память') && (
            <div className="scope">
              <FolderOpen size={15} />
              <label htmlFor="activeData">Выбранный исторический снимок</label>
              <select id="activeData" value={m?.id || ''} onChange={(e) => select(e.target.value)}>
                {!sets.length && <option>Нет данных</option>}
                {sets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.symbol} · {source(d.source)} · {date(d.start, true)} · {d.step} с
                  </option>
                ))}
              </select>
            </div>
          )}
          {page === 'Обзор' && (
            <>
              <div className="kpis">
                {[
                  [
                    Database,
                    'Снимки в каталоге',
                    sets.length,
                    num(
                      sets.reduce((n, d) => n + d.rows, 0),
                      0,
                    ) + ' свечей',
                  ],
                  [
                    FlaskConical,
                    'Эксперименты',
                    runs.filter((r) => r.kind === 'train').length,
                    'Завершённые обучения',
                  ],
                  [
                    Workflow,
                    'Задачи в работе',
                    jobs.filter((j) => ['running', 'pausing', 'queued'].includes(j.state)).length,
                    'Включая очередь',
                  ],
                  [
                    Timer,
                    'MAE модели выбранного снимка',
                    num(benchmark?.mae_bps, 3),
                    'MAE · ' + (model?.config.horizons[0] || '—') + ' с · б.п.',
                  ],
                ].map(([Ic, label, val, sub]) => {
                  const Icon = Ic as typeof Database
                  return (
                    <div className="kpi" key={String(label)}>
                      <div>
                        <span>{String(label)}</span>
                        <Icon size={16} />
                      </div>
                      <strong>{String(val)}</strong>
                      <small>{String(sub)}</small>
                    </div>
                  )
                })}
              </div>
              <div className="overviewgrid">
                {chart}
                <div className="stack">
                  <ActiveResearch model={model?.id} />
                  <Panel
                    title="Модель выбранного исторического снимка"
                    extra={<Network size={16} />}
                  >
                    <div className="inside">
                      {model ? (
                        <>
                          <Badge tone="purple">Development</Badge>
                          <h3>{model.config.model}</h3>
                          <div className="modelid">{model.id}</div>
                          <dl className="compactdl">
                            <dt>Инструмент</dt>
                            <dd>{m?.symbol}</dd>
                            <dt>Горизонты</dt>
                            <dd>{model.config.horizons.join(' / ')} с</dd>
                            <dt>Устройство</dt>
                            <dd>{model.hardware?.device.toUpperCase()}</dd>
                          </dl>
                          <button className="textbtn" onClick={() => navigate('Эксперименты')}>
                            К реестру моделей <ArrowRight size={14} />
                          </button>
                        </>
                      ) : (
                        <Empty>Для снимка ещё нет модели</Empty>
                      )}
                    </div>
                  </Panel>
                  <Panel title="Ресурсы станции" extra={<Cpu size={16} />}>
                    <div className="inside resources">
                      <div>
                        <span>
                          <Cpu /> CPU
                        </span>
                        <b>{num(sys?.cpu_pct, 1)}%</b>
                      </div>
                      <progress value={sys?.cpu_pct || 0} max="100" />
                      <div>
                        <span>
                          <MemoryStick /> RAM
                        </span>
                        <b>
                          {num(sys?.ram_used_gib, 1)} / {num(sys?.ram_gib, 1)} ГиБ
                        </b>
                      </div>
                      <progress value={sys?.ram_used_gib || 0} max={sys?.ram_gib || 1} />
                      <small>{sys?.gpu?.gpu || 'GPU не определён'}</small>
                    </div>
                  </Panel>
                </div>
              </div>
              <div className="twocol">
                <Panel
                  title="Последние эксперименты"
                  extra={
                    <button className="textbtn" onClick={() => navigate('Эксперименты')}>
                      Все <ArrowUpRight size={14} />
                    </button>
                  }
                >
                  {runs.filter((r) => r.kind === 'train').length ? (
                    <div className="tablewrap">
                      <table>
                        <thead>
                          <tr>
                            <th>Архитектура</th>
                            <th>Устройство</th>
                            <th>Время</th>
                          </tr>
                        </thead>
                        <tbody>
                          {runs
                            .filter((r) => r.kind === 'train')
                            .slice(0, 4)
                            .map((r) => (
                              <tr key={r.id}>
                                <td>
                                  <b>{r.config.model}</b>
                                  <small>{r.id}</small>
                                </td>
                                <td>{r.hardware?.device}</td>
                                <td>{date(r.created)}</td>
                              </tr>
                            ))}
                        </tbody>
                      </table>
                    </div>
                  ) : (
                    <Empty>Обучите первую модель</Empty>
                  )}
                </Panel>
                <Panel title="Последние задачи">
                  <Jobs jobs={jobs.slice(0, 4)} select={focus} />
                </Panel>
              </div>
            </>
          )}
          {page === 'Рыночный терминал' && (
            <>
              <LiveMarket historical={chart} />
              {model && m && <ForecastReplay key={model.id} model={model} step={m.step} />}
              <Panel title="Прогнозы · окно evaluation">
                <div className="inside">
                  <Field label="Обученная модель">
                    <select value={model?.id || ''} onChange={(e) => setNewModelId(e.target.value)}>
                      {trained.map((r) => (
                        <option key={r.id} value={r.id}>
                          {r.config.model} · {r.id}
                        </option>
                      ))}
                    </select>
                  </Field>
                  {model ? (
                    <ForecastTable model={model} />
                  ) : (
                    <Empty>Для выбранного снимка нет прогнозов</Empty>
                  )}
                </div>
              </Panel>
            </>
          )}
          {page === 'Центр данных' && (
            <>
              <DataCenter sets={sets} m={m} select={select} task={task} />
              {m && <Inspector m={m} />}
              <Cache />
            </>
          )}
          {page === 'Студия обучения' && (
            <Studio
              sets={sets}
              m={m}
              select={select}
              task={task}
              jobs={jobs}
              focused={focused}
              focus={setFocused}
            />
          )}
          {page === 'Эксперименты' && (
            <>
              <Registry task={task} runs={runs} />
              <TrialReport runs={runs} />
            </>
          )}
          {page === 'Бэктест' && <Paper mode="backtest" task={task} runs={runs} dataset={m?.id} />}
          {page === 'Paper-сессии' && (
            <>
              <Paper mode="paper" task={task} runs={runs} dataset={m?.id} />
              <Monitor
                jobs={jobs.filter((j) => j.kind === 'paper')}
                focused={focused}
                focus={setFocused}
                task={task}
              />
            </>
          )}
          {page === 'Условия Storm' && (
            <>
              <Risk task={task} />
              <Stress runs={runs} task={task} />
            </>
          )}
          {page === 'Историческая память' && (
            <>
              <Memory key={m?.id} m={m} />
              <Calendar />
            </>
          )}
          {page === 'Отчёты' && (
            <Panel title="Сохранённые результаты">
              {runs.length ? (
                <div className="tablewrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Расчёт</th>
                        <th>Идентификатор</th>
                        <th>Создан</th>
                        <th>Экспорт</th>
                      </tr>
                    </thead>
                    <tbody>
                      {runs.map((r) => (
                        <tr key={r.id}>
                          <td>
                            {kind(r.kind)} {r.config.model || ''}
                          </td>
                          <td className="mono">{r.id}</td>
                          <td>{date(r.created, true)}</td>
                          <td>
                            <Exports
                              id={r.id}
                              csv={['train', 'backtest', 'paper', 'live'].includes(r.kind)}
                            />
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <Empty>Отчёты появятся после расчётов</Empty>
              )}
            </Panel>
          )}
          {page === 'Настройки' && (
            <>
              <Resources />
              <Panel title="Локальная станция">
                <div className="inside">
                  <Field label="Часовой пояс таблиц">
                    <select
                      defaultValue={localStorage.getItem('hall-zone') || 'UTC'}
                      onChange={(e) => {
                        localStorage.setItem('hall-zone', e.target.value)
                        setMessage('Часовой пояс сохранён')
                      }}
                    >
                      {['UTC', 'Europe/Moscow', 'Europe/Berlin', 'America/New_York'].map((z) => (
                        <option key={z}>{z}</option>
                      ))}
                    </select>
                  </Field>
                  <dl>
                    <dt>Свободное место</dt>
                    <dd>{num(sys?.free_disk_gib)} ГиБ</dd>
                    <dt>Вычислитель</dt>
                    <dd>{sys?.gpu?.gpu || 'CPU'}</dd>
                    <dt>PyTorch</dt>
                    <dd>{sys?.gpu?.torch || '—'}</dd>
                    <dt>Исполнение</dt>
                    <dd>Виртуальный локальный журнал</dd>
                  </dl>
                  <div className="actionrow">
                    <button onClick={() => task('/system/verify', {})}>
                      Проверить хеши снимков
                    </button>
                    <a href="/api/system/bundle">Скачать диагностику</a>
                  </div>
                  <p>
                    TradingView Lightweight Charts™ · Copyright (с) 2025 TradingView, Inc.{' '}
                    <a href="https://www.tradingview.com/" target="_blank" rel="noreferrer">
                      TradingView
                    </a>
                  </p>
                  <a href="/api/system" target="_blank">
                    Диагностика JSON ↗
                  </a>
                </div>
              </Panel>
            </>
          )}
          {!pages.some((p) => p === page) && (
            <button onClick={() => navigate('Обзор')}>Вернуться к обзору</button>
          )}
        </main>
        <footer>
          <span>
            <ShieldCheck size={13} />
            Виртуальная исследовательская среда
          </span>
          <span>HALL QUANT LAB · 1.0</span>
        </footer>
      </div>
    </div>
  )
}
function ForecastTable({ model }: { model: Run }) {
  const [rows, setRows] = useState<Forecast[]>([]),
    [h, setHorizon] = useState(model.config.horizons[0]),
    [err, setError] = useState('')
  const horizon = model.config.horizons.includes(h) ? h : model.config.horizons[0]
  useEffect(() => {
    let ok = true
    api<Forecast[]>('/runs/' + model.id + '/forecasts?horizon=' + horizon + '&limit=20')
      .then((r) => {
        if (ok) {
          setRows(r)
          setError('')
        }
      })
      .catch((e) => {
        if (ok) setError(String(e))
      })
    return () => {
      ok = false
    }
  }, [model.id, horizon])
  return (
    <>
      <Field label="Горизонт">
        <select value={horizon} onChange={(e) => setHorizon(+e.target.value)}>
          {model.config.horizons.map((v) => (
            <option key={v} value={v}>
              {v} с
            </option>
          ))}
        </select>
      </Field>
      {err && <p role="alert">{err}</p>}
      <div className="tablewrap">
        <table>
          <thead>
            <tr>
              {[
                'Наблюдение',
                'Прогноз, б.п.',
                'Q10 / Q50 / Q90',
                '↓ / ≈ / ↑, %',
                'Время исхода',
                'Факт, б.п.',
              ].map((x) => (
                <th key={x}>{x}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows
              .slice()
              .reverse()
              .map((v) => (
                <tr key={v.origin}>
                  <td>{date(v.origin)}</td>
                  <td>{num(v.prediction, 3)}</td>
                  <td>{v.q.map((x) => num(x, 2)).join(' / ')}</td>
                  <td>{v.prob.map((x) => num(x * 100, 1)).join(' / ')}</td>
                  <td>{date(v.outcome_at)}</td>
                  <td>{num(v.actual, 3)}</td>
                </tr>
              ))}
          </tbody>
        </table>
      </div>
    </>
  )
}
export default App
