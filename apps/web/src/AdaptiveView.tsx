import { useEffect, useState } from 'react'
import { Panel } from './Shared'
import { Lines } from './Chart'
import { api, num } from './types'

type Spec = {
  id: string
  candidate: string
  phase: string
  family: string
  level: number
  fold: number
  seed: number
  lr: number
  cap: number
  epochs: number
  hypothesis: string
  parent?: string
}
type Decision = {
  number: number
  spec: Spec
  reason: string
  evidence_skill: number | null
  estimate: number[]
  remaining: number
}
type ResearchRow = {
  task: string
  candidate: string
  spec: Spec
  context: { evaluation_protocol: string; train_windows: number }
  skill: number | null
  skill_ci: number[] | null
  mae: number
  seconds: number
  registry_status: string
  scope: string
  fold: number
  seed: number
}
export type AdaptiveFields = {
  decisions?: Decision[]
  pending?: Decision | null
  pruned?: { task: string; reason: string; skill: number }[]
  accesses?: unknown[]
  stopped_at?: number
  stop_reason?: string
  folds?: {
    fold: number
    counts: Record<string, number>
    times: Record<string, number[]>
    target_abs_bps: number
  }[]
  plan?: {
    reserve_fraction: number
    max_trials: number
    primary_baseline: string
    policy: string
    confirm_folds: number[]
  }
}
type View = AdaptiveFields & {
  id: string
  state: string
  created: number
  active?: string
  config: { total_seconds: number }
  clock: {
    limit?: number
    started?: number
    deadline?: number
    compute?: number
    peak_rss_gib?: number
  }
  live?: {
    parameters?: number
    architecture?: string
    fold_id?: number
    seed?: number
    epoch?: number
    global_step?: number
    lr?: number
    train_windows?: number
    optimizer_steps_s?: number
    best_validation_loss?: number
    eta_seconds?: number
    batch?: number
  }
  telemetry: { cpu?: number; disk_free_gib?: number; at?: number }
  results: ResearchRow[]
  tasks?: Record<string, { status: string }>
}
const pct = (v: number | null | undefined) => (v == null ? 'N/A' : num(v * 100, 3) + ' %')
const sec = (v?: number) =>
  v == null
    ? '—'
    : Math.floor(Math.max(0, v) / 3600) +
      ' ч ' +
      Math.floor((Math.max(0, v) % 3600) / 60) +
      ' мин ' +
      Math.floor(Math.max(0, v) % 60) +
      ' с'
const reasons: Record<string, string> = {
  budget_exhausted: 'Недостаточно времени для следующего полного эксперимента',
  exhausted_search_space: 'Допустимые научные гипотезы исчерпаны',
  trial_limit: 'Достигнут лимит проверок',
  deadline: 'Истёк абсолютный срок',
  failed: 'Ошибка',
  safety_stop: 'Ограничение ресурсов',
  cancelled: 'Остановлена',
  paused: 'Пауза',
  interrupted: 'Ожидает восстановления',
}
const phases: Record<string, string> = {
  screening: 'Скрининг',
  refinement: 'Уточнение',
  scale: 'Масштабирование',
  'scale-final': 'Расширенная выборка',
  'predictive-scale': 'Прогнозное продвижение',
  confirmation: 'Подтверждение',
}
export function adaptiveDetail(d: {
  config: { profile: string }
}): d is View & { config: { profile: string } } {
  return d.config.profile.includes('Adaptive')
}
export function AdaptiveView({ d }: { d: View }) {
  const [filter, setFilter] = useState(''),
    [curveId, setCurveId] = useState(''),
    [equity, setEquity] = useState<[number, number][]>([]),
    [mode, setMode] = useState('best')
  const deadline = d.clock.deadline ?? d.created + d.config.total_seconds,
    now =
      d.stopped_at && ['completed', 'cancelled', 'failed'].includes(d.state)
        ? d.stopped_at
        : Date.now() / 1000
  const ds = d.decisions || [],
    cur = d.pending,
    ts = Object.values(d.tasks || {}),
    rows = d.results || [],
    p = d.plan
  const protocol = (r: ResearchRow) => r.context.evaluation_protocol + ' · L' + r.spec.level
  const groups = [...new Set(rows.map(protocol))],
    group = groups.includes(filter) ? filter : groups.at(-1),
    matched = rows.filter((r) => protocol(r) === group)
  const shown = matched.filter(
    (r) => r.skill != null && r.spec.family !== 'Zero' && r.spec.family !== 'Momentum',
  )
  let best = -Infinity,
    elapsed = 0
  const points = shown.map((r, i) => {
    best = Math.max(best, r.skill!)
    elapsed += r.seconds
    return {
      time: mode === 'cost' ? Math.max(i + 1, Math.round(elapsed * 1000) + i) : i + 1,
      value: (mode === 'best' ? best : r.skill!) * 100,
    }
  })
  const curve = matched.find((r) => r.task === curveId) || matched.at(-1)
  useEffect(() => {
    let on = true
    setEquity([])
    if (curve?.task) {
      api<{ finance: { curve: [number, number][] } }>(
        '/campaigns/' + d.id + '/trials/' + curve.task + '/result.json',
      )
        .then((r) => {
          if (on) setEquity(r.finance.curve)
        })
        .catch(() => {})
    }
    return () => {
      on = false
    }
  }, [curve?.task, d.id])
  const etas = rows
    .map((r) => r.seconds)
    .filter((s) => s > 0)
    .sort((a, b) => a - b)
  const numVal = (v: number | undefined) => (v == null ? '—' : num(v, 2))
  const remainder = Math.max(0, deadline - now),
    runTime = now - (d.clock.started ?? d.created),
    estimate = cur?.estimate
  return (
    <>
      <Panel title="Время и решение планировщика">
        <div className="inside">
          <div className="campaign-meters">
            {[
              ['Прошло / осталось', sec(runTime) + ' / ' + sec(remainder)],
              [
                'Абсолютный срок',
                new Date(deadline * 1000).toLocaleString('ru-RU') +
                  ' · ' +
                  new Date(deadline * 1000).toISOString(),
              ],
              ['Вычисления worker', sec(d.clock.compute)],
              [
                'Резерв подтверждения и отчёта',
                sec((d.clock.limit ?? d.config.total_seconds) * (p?.reserve_fraction ?? 0.09)),
              ],
              ['Текущий trial', cur?.spec.candidate ?? '—'],
              [
                'Фолд / seed / fidelity',
                cur ? cur.spec.fold + ' / ' + cur.spec.seed + ' / L' + cur.spec.level : '—',
              ],
              [
                'Параметры / train-окна',
                (d.live?.parameters?.toLocaleString('ru-RU') ?? '—') +
                  ' / ' +
                  (d.live?.train_windows?.toLocaleString('ru-RU') ?? '—'),
              ],
              [
                'Шаг / batch / LR',
                [d.live?.global_step, d.live?.batch, d.live?.lr].map((v) => v ?? '—').join(' / '),
              ],
              ['Лучший inner loss', numVal(d.live?.best_validation_loss)],
              [
                'Шагов/с · ETA эпох',
                '' + numVal(d.live?.optimizer_steps_s) + ' · ' + sec(d.live?.eta_seconds),
              ],
              [
                'CPU / свободный диск',
                numVal(d.telemetry.cpu) + ' % / ' + numVal(d.telemetry.disk_free_gib) + ' ГиБ',
              ],
              ['Пик RAM дерева worker', numVal(d.clock.peak_rss_gib) + ' ГиБ'],
            ].map(([k, v]) => (
              <div key={k}>
                <small>{k}</small>
                <strong>{v}</strong>
              </div>
            ))}
          </div>
          <p>
            Завершено {rows.length} · выполняется {ts.filter((t) => t.status === 'running').length}{' '}
            · ожидает {ts.filter((t) => t.status === 'queued').length} · отсечено ветвей{' '}
            {d.pruned?.length ?? 0} · ошибок {ts.filter((t) => t.status === 'failed').length}.
            Верхняя граница {p?.max_trials ?? '—'} уникальных испытаний.
          </p>
          {cur && (
            <p>
              <b>{cur.spec.hypothesis}</b> · {cur.reason}. Оценка полного прогона{' '}
              {estimate?.map((v) => sec(v)).join(' — ')}. Родитель{' '}
              {cur.spec.parent ?? 'исходный эксперимент'}.
            </p>
          )}
          <p>
            {d.stop_reason
              ? reasons[d.stop_reason] || d.stop_reason
              : 'Следующий эксперимент выбирается после измерения результата.'}{' '}
            Пауза, сон и закрытие вкладки сохраняют абсолютный срок. Продление добавляет время к
            этой кампании и сохраняет историю отбора.
          </p>
          {etas.length > 2 && p && d.state === 'running' && (
            <p>
              Если следующие прогоны займут столько же, сколько завершённые, за оставшееся время
              поместится примерно{' '}
              {Math.min(
                p.max_trials - ts.length,
                Math.floor(remainder / etas[Math.floor(etas.length * 0.9)]),
              )}
              –
              {Math.min(
                p.max_trials - ts.length,
                Math.floor(remainder / etas[Math.floor(etas.length * 0.1)]),
              )}{' '}
              прогонов. Повышение fidelity меняет прогноз.
            </p>
          )}
          <details>
            <summary>Хронологические фолды и покрытие</summary>
            {d.folds?.map((f) => (
              <div key={f.fold}>
                <b>
                  Фолд {f.fold} · средняя |доходность| {num(f.target_abs_bps, 2)} б.п.
                </b>
                {Object.entries(f.times).map(([k, t]) => (
                  <p key={k}>
                    {k} · {f.counts[k]} окон исходного уровня ·{' '}
                    {t.map((v) => new Date(v * 1000).toISOString()).join(' — ')}
                  </p>
                ))}
              </div>
            ))}
            <p>
              В начале каждого оценочного интервала зарезервированы 64 минуты lookback и 16 минут
              разогрева, в конце — 7 минут для таргета и исполнения.
            </p>
          </details>
          <details>
            <summary>Протокол и история решений · {ds.length}</summary>
            <p>{p?.policy}</p>
            {ds
              .slice()
              .reverse()
              .map((t) => (
                <p key={t.number}>
                  <b>
                    #{t.number} {t.spec.candidate}
                  </b>{' '}
                  · {phases[t.spec.phase]} · {t.reason} · исходный skill {pct(t.evidence_skill)} ·
                  остаток {sec(t.remaining)} · {t.spec.id}
                </p>
              ))}
            {d.pruned?.map((r) => (
              <p key={r.task}>
                Отсечено {r.task} · {pct(r.skill)} · {r.reason}
              </p>
            ))}
          </details>
        </div>
      </Panel>
      <Panel title="Научный прогресс">
        <div className="inside">
          <p>
            MAE — средняя абсолютная ошибка прогноза в б.п. Skill = 1 − MAE модели / MAE Zero на тех
            же минутах. Положительное значение соответствует улучшению. Внешние development-фолды
            разведочные.
          </p>
          <div className="campaign-tools">
            <select
              aria-label="Протокол оценки"
              value={group || ''}
              onChange={(e) => setFilter(e.target.value)}
            >
              {groups.map((g) => (
                <option key={g} value={g}>
                  {g}
                </option>
              ))}
            </select>
            <select
              aria-label="Вид научного графика"
              value={mode}
              onChange={(e) => setMode(e.target.value)}
            >
              <option value="best">Лучший skill по испытаниям</option>
              <option value="cost">Skill и накопленное время прогонов, мс</option>
            </select>
          </div>
          {points.length ? (
            <Lines
              axis={mode === 'best' ? 'Испытание' : 'Вычисления, мс'}
              sets={[
                {
                  name: mode === 'best' ? 'Лучший skill, %' : 'Skill, %',
                  color: '#68cbaa',
                  points,
                },
              ]}
            />
          ) : (
            <p>Ожидание сопоставимых прогнозов кандидатов.</p>
          )}
          {['screening', 'confirmation'].map((section) => (
            <details open key={section}>
              <summary>
                {section === 'screening' ? 'Скрининг и уточнение' : 'Проверка по фолдам и seeds'} ·{' '}
                {
                  matched.filter(
                    (r) => (r.scope === 'confirmation') === (section === 'confirmation'),
                  ).length
                }
              </summary>
              <div className="tablewrap">
                <table>
                  <thead>
                    <tr>
                      {[
                        'Конфигурация',
                        'Фолд / seed',
                        'Train-окна',
                        'MAE, б.п.',
                        'Skill / 95% CI',
                        'Время',
                        'Статус',
                        'Артефакты',
                      ].map((v) => (
                        <th key={v}>{v}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {matched
                      .filter((r) => (r.scope === 'confirmation') === (section === 'confirmation'))
                      .sort((a, b) => (b.skill ?? -Infinity) - (a.skill ?? -Infinity))
                      .map((r) => (
                        <tr key={r.task}>
                          <td>{r.candidate}</td>
                          <td>
                            {r.fold} / {r.seed}
                          </td>
                          <td>{r.context.train_windows}</td>
                          <td>{num(r.mae, 4)}</td>
                          <td>
                            {pct(r.skill)} · {r.skill_ci?.map((v) => pct(v)).join(' … ') || 'N/A'}
                          </td>
                          <td>{sec(r.seconds)}</td>
                          <td>{r.registry_status}</td>
                          <td>
                            <a
                              href={'/api/campaigns/' + d.id + '/trials/' + r.task + '/result.json'}
                            >
                              JSON
                            </a>
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            </details>
          ))}
          <details>
            <summary>Кривые по объёму train и абляции</summary>
            {matched.length > 0 && (
              <Lines
                axis="Train-окна"
                sets={[...new Set(matched.map((r) => r.spec.family))].map((family, i) => {
                  const data = rows.filter(
                    (r) =>
                      r.spec.family === family &&
                      r.context.evaluation_protocol === matched[0].context.evaluation_protocol &&
                      ['base', 'volume'].includes(r.spec.candidate.split('/')[1]) &&
                      r.seed === 42 &&
                      r.skill != null,
                  )
                  const points = [
                    ...new Map(
                      data.map((r) => [r.context.train_windows, r.skill! * 100]),
                    ).entries(),
                  ]
                    .sort((a, b) => a[0] - b[0])
                    .map(([time, value]) => ({ time, value }))
                  return {
                    name: family,
                    color: ['#68cbaa', '#b09df8', '#e4ae74', '#eb8493'][i % 4],
                    points,
                  }
                })}
              />
            )}
            {rows
              .filter((r) => r.spec.parent)
              .map((r) => {
                const parent = rows.find((v) => v.task === r.spec.parent)
                if (!parent || parent.context.evaluation_protocol !== r.context.evaluation_protocol)
                  return null
                return (
                  <p key={r.task}>
                    {r.candidate} · {parent.context.train_windows} → {r.context.train_windows} окон
                    · {pct(parent.skill)} → {pct(r.skill)} · {sec(parent.seconds)} →{' '}
                    {sec(r.seconds)}
                  </p>
                )
              })}
          </details>
          <details>
            <summary>Исторический replay и стоимость исполнения</summary>
            <select
              aria-label="Прогон для кривой капитала"
              value={curve?.task || ''}
              onChange={(e) => setCurveId(e.target.value)}
            >
              {matched.map((r) => (
                <option key={r.task} value={r.task}>
                  {r.candidate} · seed {r.seed}
                </option>
              ))}
            </select>
            {equity.length ? (
              <Lines
                sets={[
                  {
                    name: 'Виртуальный капитал, USDT',
                    color: '#68cbaa',
                    points: equity.map(([time, value]) => ({ time, value })),
                  },
                ]}
              />
            ) : (
              <p>Кривая капитала недоступна.</p>
            )}
            <p>
              Комиссии, funding, проскальзывание и стресс ×2 приведены в таблице результатов
              development.
            </p>
          </details>
        </div>
      </Panel>
    </>
  )
}

export function ActiveResearch({ model }: { model?: string }) {
  const [running, setRunning] = useState<{
    id: string
    config: { symbol: string; profile: string }
    live?: { architecture?: string; fold_id?: number }
    active?: string
    snapshot?: string
  }>()
  const [reg, setReg] = useState(''),
    [loaded, setLoaded] = useState(false)
  useEffect(() => {
    let on = true
    async function refresh() {
      try {
        const list = await api<{ items: { state: string; id: string }[] }>('/campaigns')
        const item = list.items.find((i) => ['running', 'pausing', 'queued'].includes(i.state))
        const detail = item
          ? await api<NonNullable<typeof running>>('/campaigns/' + item.id)
          : undefined
        const registry = await api<Record<string, { status: string }>>('/registry')
        if (on) {
          setRunning(detail)
          setReg(model ? registry['model:' + model]?.status || 'нет записи' : 'нет записи')
          setLoaded(true)
        }
      } catch {
        if (on) setLoaded(false)
      }
    }
    void refresh()
    const t = setInterval(refresh, 3400)
    return () => {
      on = false
      clearInterval(t)
    }
  }, [model])
  return (
    <Panel title="Активная кампания">
      <div className="inside">
        {loaded ? (
          running ? (
            <>
              <a href={'/?campaign=' + running.id}>
                {running.config.symbol} USD-M · {running.config.profile}
              </a>
              <p>
                Текущий обучаемый trial ·{' '}
                {running.live?.architecture || running.active || 'подготовка'} · фолд{' '}
                {running.live?.fold_id ?? '—'}
              </p>
              <small>Снимок кампании · {running.snapshot ?? 'подготовка'}</small>
            </>
          ) : (
            <p>Очередь кампаний свободна.</p>
          )
        ) : (
          <p>Получение статуса станции…</p>
        )}
        <p>
          Зарегистрированная модель выбранного снимка · {reg || '—'} {reg !== 'нет записи' && model}
        </p>
      </div>
    </Panel>
  )
}
