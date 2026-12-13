import { useEffect, useState } from 'react'
import { Play, SlidersHorizontal } from 'lucide-react'
import { Panel, Field, Badge, Empty, Exports, Jobs } from './Shared'
import { Lines } from './Chart'
import { ModelActions } from './Operations'
import {
  api,
  num,
  date,
  state,
  type Dataset,
  type Job,
  type Log,
  type Task,
  type Run,
  type TrainCard,
} from './types'
export function Studio({
  sets,
  m,
  select,
  task,
  jobs,
  focused,
  focus,
}: {
  sets: Dataset[]
  m?: Dataset
  select: (v: string) => void
  task: Task
  jobs: Job[]
  focused: string
  focus: (v: string) => void
}) {
  const [model, M] = useState('HALL-TCN'),
    [epochs, E] = useState(4),
    [seed, S] = useState(42),
    [device, D] = useState('auto'),
    [w, W] = useState(32),
    [budget, B] = useState(600),
    [hs, H] = useState('60,300'),
    [lr, L] = useState(0.001),
    [batch, A] = useState(64),
    [trials, T] = useState(3),
    [alpha, Alpha] = useState(10),
    [fold, Fold] = useState(0),
    [peer, Peer] = useState('')
  const bounds = m?.step || 60
  const horizons = hs
    .split(',')
    .map(Number)
    .filter((x) => x >= bounds && x % bounds === 0)
  const preset = (profile: string) => {
    if (profile === 'smoke') {
      D('cpu')
      W(32)
      E(2)
      B(180)
    } else if (profile === 'balanced') {
      D('cuda')
      W(64)
      E(12)
      B(1800)
    } else {
      D('cuda')
      W(64)
      E(250)
      B(21600)
    }
    A(64)
    M('HALL-TCN')
  }
  return (
    <>
      <Panel title="Новый эксперимент" extra={<Badge>PyTorch / CPU / CUDA</Badge>}>
        <form
          className="form"
          onSubmit={async (e) => {
            e.preventDefault()
            if (!m) return
            const id = await task('/train', {
              dataset: m.id,
              model,
              companion: peer || null,
              epochs,
              seed,
              device,
              window: w,
              horizons,
              lr,
              batch,
              alpha,
              fold,
              max_seconds: budget,
            })
            if (id) focus(id)
          }}
        >
          <div className="fields">
            <Field label="Профиль эксперимента">
              <select defaultValue="" onChange={(e) => preset(e.target.value)}>
                <option value="" disabled>
                  Ручная настройка
                </option>
                <option value="smoke">Короткий CPU</option>
                <option value="balanced">RTX 3060 · balanced</option>
                <option value="overnight">До шести часов · CUDA</option>
              </select>
            </Field>
            <Field label="Снимок данных">
              <select required value={m?.id || ''} onChange={(e) => select(e.target.value)}>
                {sets.map((v) => (
                  <option value={v.id} key={v.id}>
                    {v.symbol} · {v.step} с · {v.rows} свечей
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Контекстный рынок">
              <select value={peer} onChange={(e) => Peer(e.target.value)}>
                <option value="">Один инструмент</option>
                {sets
                  .filter(
                    (x) => x.source === m?.source && x.step === m?.step && x.symbol !== m?.symbol,
                  )
                  .map((x) => (
                    <option key={x.id} value={x.id}>
                      {x.symbol} · {x.id}
                    </option>
                  ))}
              </select>
            </Field>
            <Field label="Архитектура">
              <select value={model} onChange={(e) => M(e.target.value)}>
                {['Zero', 'Ridge', 'LightGBM', 'HALL-TCN', 'HALL-GRU', 'HALL-Transformer'].map(
                  (a) => (
                    <option key={a}>{a}</option>
                  ),
                )}
              </select>
            </Field>
            <Field label="Горизонты, секунды">
              <input value={hs} required onChange={(e) => H(e.target.value)} />
            </Field>
            <Field label="Вычислитель">
              <select value={device} onChange={(e) => D(e.target.value)}>
                <option value="auto">Автоматически</option>
                <option>cpu</option>
                <option>cuda</option>
              </select>
            </Field>
          </div>
          <details>
            <summary>
              <SlidersHorizontal size={14} /> Параметры обучения
            </summary>
            <div className="fields">
              {[
                ['Эпохи', epochs, E, 1, 500],
                ['Контекст', w, W, 8, 256],
                ['Seed', seed, S, 0, 100000],
                ['Бюджет, с', budget, B, 10, 28800],
                ['Batch', batch, A, 4, 512],
                ['Ridge α', alpha, Alpha, 0.001, 10000],
                ['Fold (0 свежий)', fold, Fold, 0, 2],
                ['Learning rate', lr, L, 0.00001, 0.02],
              ].map(([label, v, fn, min, max]) => (
                <Field label={String(label)} key={String(label)}>
                  <input
                    type="number"
                    step={label === 'Learning rate' || label === 'Ridge α' ? 'any' : 1}
                    min={Number(min)}
                    max={Number(max)}
                    value={Number(v)}
                    onChange={(e) => (fn as (v: number) => void)(+e.target.value)}
                  />
                </Field>
              ))}
            </div>
          </details>
          <button className="primary" disabled={!m || !horizons.length}>
            <Play />
            Запустить обучение
          </button>
        </form>
      </Panel>
      <Monitor jobs={jobs} focused={focused} focus={focus} task={task} />
      <Panel title="Поиск гиперпараметра Ridge">
        <div className="formrow">
          <Field label="Число испытаний">
            <input
              type="number"
              min="1"
              max="40"
              value={trials}
              onChange={(e) => T(+e.target.value)}
            />
          </Field>
          <button
            disabled={!m}
            onClick={() =>
              m &&
              task('/search', {
                dataset: m.id,
                horizons,
                window: w,
                seed,
                trials,
                max_seconds: budget,
              })
            }
          >
            Запустить Optuna
          </button>
          <small>Три expanding folds · критерий validation MAE</small>
        </div>
      </Panel>
    </>
  )
}
export function Monitor({
  jobs,
  focused,
  focus,
  task,
}: {
  jobs: Job[]
  focused: string
  focus: (s: string) => void
  task: Task
}) {
  const j = jobs.find((j) => j.id === focused) || jobs[0]
  const [logs, Q] = useState<Log[]>([]),
    [err, E] = useState(''),
    [query, Filter] = useState(''),
    [level, Level] = useState('all')
  useEffect(() => {
    if (!j) {
      Q([])
      return
    }
    let ok = true,
      cursor = 0
    let all: Log[] = []
    let busy = false
    Q([])
    E('')
    async function tick() {
      if (busy) return
      busy = true
      try {
        const a = await api<Log[]>('/jobs/' + j.id + '/events?after=' + cursor)
        if (ok && a.length) {
          cursor = a[a.length - 1].seq
          all = [...all, ...a].slice(-1500)
          Q(all)
        }
      } catch (e) {
        if (ok) E(String(e))
      } finally {
        busy = false
      }
    }
    tick()
    const id = setInterval(tick, 1200)
    return () => {
      ok = false
      clearInterval(id)
    }
  }, [j?.id])
  const epochs = logs.filter((l) => l.kind === 'epoch')
  return (
    <div className="twocol">
      <Panel title="Монитор задачи" extra={j && <Badge>{state(j.state)}</Badge>}>
        {!j ? (
          <Empty>Монитор появится после запуска</Empty>
        ) : (
          <div className="inside">
            <code>{j.id}</code>
            {j.error && <p role="alert">{j.error}</p>}
            {err && <p role="alert">{err}</p>}
            {epochs.length > 0 && (
              <>
                <div className="legend">
                  <i />
                  Train loss <i />
                  Validation loss
                </div>
                <Lines
                  sets={['train_loss', 'validation_loss'].map((k, i) => ({
                    name: i ? 'Val' : 'Train',
                    color: i ? '#68cbaa' : '#a79af5',
                    points: epochs.map((l) => ({
                      time: Math.round(l.created * 1000) / 1000,
                      value: Number(l.body[k]),
                    })),
                  }))}
                />
              </>
            )}
            <div className="actionrow">
              {(j.state === 'running' || j.state === 'queued') && (
                <button onClick={() => task('/jobs/' + j.id + '/pause', {})}>Пауза</button>
              )}
              {['paused', 'interrupted'].includes(j.state) && (
                <button onClick={() => task('/jobs/' + j.id + '/resume', {})}>Продолжить</button>
              )}
              {['failed', 'cancelled'].includes(j.state) && (
                <button onClick={() => task('/jobs/' + j.id + '/retry', {})}>Повторить</button>
              )}
              {['queued', 'running', 'pausing', 'paused'].includes(j.state) && (
                <button onClick={() => task('/jobs/' + j.id + '/cancel', {})}>Отменить</button>
              )}
              {j.kind !== 'holdout' && (
                <button onClick={() => task('/jobs/' + j.id + '/duplicate', {})}>
                  Дублировать
                </button>
              )}
              {j.result?.run && (
                <Exports
                  id={j.result.run}
                  csv={['train', 'backtest', 'paper', 'live'].includes(j.kind)}
                />
              )}
            </div>
            <details>
              <summary>Конфигурация задачи</summary>
              <pre>{JSON.stringify(j.config, null, 2)}</pre>
            </details>
            <div className="actionrow">
              <input
                aria-label="Поиск в журнале"
                placeholder="Поиск в журнале"
                value={query}
                onChange={(e) => Filter(e.target.value)}
              />
              <select
                aria-label="Уровень журнала"
                value={level}
                onChange={(e) => Level(e.target.value)}
              >
                <option value="all">Все уровни</option>
                <option value="error">Ошибки</option>
                <option value="warn">Предупреждения</option>
              </select>
              <a href={'/api/jobs/' + j.id + '/events'} target="_blank">
                JSON ↗
              </a>
            </div>
            <div className="logs">
              {logs
                .filter(
                  (l) =>
                    (level === 'all' ||
                      (level === 'warn'
                        ? ['retry', 'oom', 'reconnect', 'resource_pause'].includes(l.kind)
                        : l.kind === 'error')) &&
                    JSON.stringify(l).toLowerCase().includes(query.toLowerCase()),
                )
                .slice(-30)
                .reverse()
                .map((l) => (
                  <div key={l.seq}>
                    <time>{date(l.created)}</time> <b>{l.kind}</b>{' '}
                    {JSON.stringify(l.body).slice(0, 280)}
                  </div>
                ))}
            </div>
          </div>
        )}
      </Panel>
      <Panel title="Очередь задач">
        <Jobs jobs={jobs.slice(0, 8)} select={focus} />
      </Panel>
    </div>
  )
}
export function Registry({ runs, task }: { runs: Run[]; task: Task }) {
  const trained = runs.filter((r) => r.kind === 'train')
  const [id, I] = useState(''),
    [compare, C] = useState(''),
    [card, K] = useState<TrainCard>(),
    [err, E] = useState('')
  const selected = trained.find((t) => t.id === id) || trained[0],
    other = trained.find((t) => t.id === compare)
  useEffect(() => {
    let ok = true
    if (selected)
      api<TrainCard>('/runs/' + selected.id)
        .then((r) => {
          if (ok) {
            K(r)
            E('')
          }
        })
        .catch((e) => {
          if (ok) E(String(e))
        })
    return () => {
      ok = false
    }
  }, [selected?.id])
  return (
    <>
      <Panel title="Реестр моделей">
        {trained.length ? (
          <div className="tablewrap">
            <table>
              <thead>
                <tr>
                  {['Модель', 'Дата', 'Seed', 'Вычислитель', 'Выборка', ''].map((x) => (
                    <th key={x}>{x}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {trained.map((r) => (
                  <tr key={r.id}>
                    <td>
                      <b>{r.config.model}</b>
                      <small>{r.id}</small>
                    </td>
                    <td>{date(r.created)}</td>
                    <td>{r.config.seed}</td>
                    <td>{r.hardware?.device}</td>
                    <td>{r.config.dataset}</td>
                    <td>
                      <button className="small" onClick={() => I(r.id)}>
                        Открыть
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <Empty>Обучите первую модель</Empty>
        )}
      </Panel>
      {err && <p role="alert">{err}</p>}
      {selected && card && card.id === selected.id && (
        <Panel title={selected.config.model + ' · оценка'} extra={<Exports id={selected.id} />}>
          <div className="inside">
            <Field label="Сравнить с запуском">
              <select value={compare} onChange={(e) => C(e.target.value)}>
                <option value="">Без сравнения</option>
                {trained
                  .filter((t) => t.id !== selected.id)
                  .map((t) => (
                    <option value={t.id} key={t.id}>
                      {t.config.model} · {t.id}
                    </option>
                  ))}
              </select>
            </Field>
            {other &&
              (other.config.dataset !== selected.config.dataset ||
                other.config.fold !== selected.config.fold ||
                other.config.window !== selected.config.window ||
                String(other.config.horizons) !== String(selected.config.horizons)) && (
                <p className="warn">Различаются данные или границы оцениваемых окон.</p>
              )}
            <table>
              <thead>
                <tr>
                  {[
                    'Горизонт',
                    'Окна',
                    'MAE, б.п.',
                    'Нулевой MAE',
                    'Brier',
                    'Покрытие',
                    'MAE сравнения',
                  ].map((h) => (
                    <th key={h}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {Object.entries(card.metrics).map(([h, v]) => (
                  <tr key={h}>
                    <td>{h} с</td>
                    <td>{v.n}</td>
                    <td>{num(v.mae_bps, 4)}</td>
                    <td>{num(v.zero_mae_bps, 4)}</td>
                    <td>{num(v.brier, 4)}</td>
                    <td>{num(v.coverage * 100)}%</td>
                    <td>{num(other?.metrics[h]?.mae_bps, 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p>Окно evaluation следует за калибровкой. Итоговый holdout закрыт.</p>
            <details>
              <summary>Конфигурация и воспроизводимость</summary>
              <pre>
                {JSON.stringify(
                  {
                    config: card.config,
                    preprocessing: card.preprocessing,
                    hardware: card.hardware,
                    temperature: card.temperature,
                  },
                  null,
                  2,
                )}
              </pre>
            </details>
          </div>
        </Panel>
      )}
      {card && card.id === selected?.id && <ModelActions key={card.id} run={card} task={task} />}
    </>
  )
}
