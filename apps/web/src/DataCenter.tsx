import { useState } from 'react'
import { Download, Upload, Radio, Database } from 'lucide-react'
import { Panel, Field, Empty, Badge } from './Shared'
import { source, num, date, type Dataset, type Task } from './types'
export function DataCenter({
  sets,
  m,
  select,
  task,
}: {
  sets: Dataset[]
  m?: Dataset
  select: (id: string) => void
  task: Task
}) {
  const [symbol, setSymbol] = useState('BTCUSDT'),
    [day, setDay] = useState('2024-06-01'),
    [step, setStep] = useState(60),
    [file, setFile] = useState<File | null>(null),
    [mapping, setMapping] = useState('{}'),
    [custom, setCustom] = useState('BTCUSDT')
  const [tab, setTab] = useState('Архив'),
    [err, setError] = useState(''),
    [end, setEnd] = useState(''),
    [layout, setLayout] = useState('bars'),
    [ids, setIds] = useState<string[]>([]),
    [resample, setResample] = useState(60),
    [depth, setDepth] = useState(false),
    [synthetic, setSynthetic] = useState(false),
    [from, setFrom] = useState(''),
    [to, setTo] = useState('')
  return (
    <>
      <Panel title="Добавить данные" extra={<Badge>UTC</Badge>}>
        <div className="tabs">
          {['Архив', 'Файл', 'Сборщик', 'Тестовая выборка'].map((t) => (
            <button
              className={t === tab ? 'sel' : ''}
              onClick={() => {
                setTab(t)
                setError('')
              }}
              key={t}
            >
              {t}
            </button>
          ))}
        </div>
        <form
          className="formrow"
          onSubmit={async (e) => {
            e.preventDefault()
            setError('')
            if (tab === 'Файл') {
              if (!file) return setError('Выберите файл')
              const fd = new FormData()
              fd.append('file', file)
              fd.append('symbol', custom)
              fd.append('step', String(step))
              fd.append('mapping', mapping)
              fd.append('layout', layout)
              fd.append('synthetic', String(synthetic))
              await task('/datasets/import', fd)
            } else if (tab === 'Архив')
              await task('/sources/archive', { symbol, day, step, end_day: end || null })
            else if (tab === 'Сборщик')
              await task(depth ? '/sources/depth' : '/sources/collector', { symbol, seconds: 60 })
            else await task('/sources/fixture', {})
          }}
        >
          {tab !== 'Тестовая выборка' && (
            <Field label="Инструмент">
              {tab === 'Файл' ? (
                <input
                  value={custom}
                  required
                  pattern="[A-Z0-9_-]{1,24}"
                  onChange={(e) => setCustom(e.target.value)}
                />
              ) : (
                <select value={symbol} onChange={(e) => setSymbol(e.target.value)}>
                  <option>BTCUSDT</option>
                  <option>ETHUSDT</option>
                </select>
              )}
            </Field>
          )}
          {tab === 'Архив' && (
            <Field label="Дата архива UTC">
              <input type="date" required value={day} onChange={(e) => setDay(e.target.value)} />
            </Field>
          )}
          {tab === 'Архив' && (
            <Field label="По дату UTC включительно">
              <input type="date" min={day} value={end} onChange={(e) => setEnd(e.target.value)} />
            </Field>
          )}
          {tab === 'Файл' && (
            <Field label="Схема файла">
              <select value={layout} onChange={(e) => setLayout(e.target.value)}>
                <option value="bars">Закрытые свечи OHLCV</option>
                <option value="trades">Сделки · time, trade_id, price, quantity</option>
              </select>
            </Field>
          )}
          {(tab === 'Архив' || tab === 'Файл') && (
            <Field label="Интервал">
              <select value={step} onChange={(e) => setStep(+e.target.value)}>
                {(tab === 'Файл' ? [1, 5, 15, 30, 60, 300] : [1, 60, 300]).map((v) => (
                  <option key={v} value={v}>
                    {v} с
                  </option>
                ))}
              </select>
            </Field>
          )}
          {tab === 'Файл' && (
            <>
              <Field label="Файл CSV или Parquet · до 16 МиБ">
                <input
                  required
                  type="file"
                  accept=".csv,.parquet"
                  onChange={(e) => setFile(e.target.files?.[0] || null)}
                />
              </Field>
              <Field label="Происхождение файла">
                <select
                  value={synthetic ? 'synthetic' : 'import'}
                  onChange={(e) => setSynthetic(e.target.value === 'synthetic')}
                >
                  <option value="import">Пользовательские данные</option>
                  <option value="synthetic">Синтетическая выборка</option>
                </select>
              </Field>
              <Field label="Соответствие столбцов · JSON">
                <input
                  value={mapping}
                  onChange={(e) => setMapping(e.target.value)}
                  placeholder='{"time":"open_time"}'
                />
              </Field>
            </>
          )}
          {tab === 'Сборщик' && (
            <Field label="Публичный поток">
              <select
                value={depth ? 'depth' : 'bars'}
                onChange={(e) => setDepth(e.target.value === 'depth')}
              >
                <option value="bars">Секундные свечи</option>
                <option value="depth">L2 · snapshot + delta</option>
              </select>
            </Field>
          )}
          {tab === 'Тестовая выборка' && (
            <p>
              1 800 синтетических минутных свечей, фиксированный seed. Для проверки работы
              лаборатории.
            </p>
          )}
          <button className="primary">
            {tab === 'Архив' ? (
              <Download />
            ) : tab === 'Файл' ? (
              <Upload />
            ) : tab === 'Сборщик' ? (
              <Radio />
            ) : (
              <Database />
            )}
            {tab === 'Архив'
              ? 'Загрузить день'
              : tab === 'Файл'
                ? 'Импортировать'
                : tab === 'Сборщик'
                  ? 'Собирать 60 секунд'
                  : 'Создать выборку'}
          </button>
          {err && <span role="alert">{err}</span>}
        </form>
      </Panel>
      <Panel title="Библиотека данных" extra={<Badge>{sets.length} снимков</Badge>}>
        {sets.length ? (
          <div className="tablewrap">
            <table>
              <thead>
                <tr>
                  {['Инструмент', 'Источник', 'Начало', 'Интервал', 'Свечи', 'Пропуски', ''].map(
                    (h, i) => (
                      <th key={i}>{h}</th>
                    ),
                  )}
                </tr>
              </thead>
              <tbody>
                {sets.map((d) => (
                  <tr key={d.id}>
                    <td>
                      <b>{d.symbol}</b>
                    </td>
                    <td>{source(d.source)}</td>
                    <td>{date(d.start, true)}</td>
                    <td>{d.step} с</td>
                    <td>{num(d.rows, 0)}</td>
                    <td>{num(d.missing, 0)}</td>
                    <td>
                      <button className="small" onClick={() => select(d.id)}>
                        {m?.id === d.id ? 'Выбран' : 'Выбрать'}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <Empty>Загрузите первый снимок</Empty>
        )}
      </Panel>
      <Panel title="Конструктор выборки">
        <div className="form">
          <Field label="Исходные снимки · выбор Ctrl / Shift">
            <select
              multiple
              value={ids}
              onChange={(e) => setIds(Array.from(e.target.selectedOptions, (x) => x.value))}
            >
              {sets.map((x) => (
                <option key={x.id} value={x.id}>
                  {x.symbol} · {source(x.source)} · {date(x.start, true)} · {x.step} с
                </option>
              ))}
            </select>
          </Field>
          <div className="formrow">
            <Field label="Интервал результата">
              <select value={resample} onChange={(e) => setResample(+e.target.value)}>
                {[1, 5, 15, 30, 60, 300].map((n) => (
                  <option key={n} value={n}>
                    {n} с
                  </option>
                ))}
              </select>
            </Field>
            <Field label="От UTC">
              <input type="datetime-local" value={from} onChange={(e) => setFrom(e.target.value)} />
            </Field>
            <Field label="До UTC">
              <input type="datetime-local" value={to} onChange={(e) => setTo(e.target.value)} />
            </Field>
            <button
              disabled={!ids.length}
              onClick={() =>
                task('/datasets/build', {
                  ids,
                  step: resample,
                  start: from ? Date.parse(from + 'Z') / 1000 : null,
                  end: to ? Date.parse(to + 'Z') / 1000 : null,
                })
              }
            >
              Собрать снимок
            </button>
          </div>
          <small>
            {num(
              sets.filter((v) => ids.includes(v.id)).reduce((a, v) => a + v.rows, 0),
              0,
            )}{' '}
            исходных строк. Учитываются полные интервалы одного инструмента и источника.
          </small>
        </div>
      </Panel>
      {m && (
        <Panel
          title="Паспорт снимка"
          extra={
            <a href={'/api/datasets/' + m.id} target="_blank">
              JSON ↗
            </a>
          }
        >
          <dl>
            <dt>Источник</dt>
            <dd>{m.origin || source(m.source)}</dd>
            <dt>SHA-256 · Parquet</dt>
            <dd className="mono">{m.derived_sha256}</dd>
            <dt>Покрытие</dt>
            <dd>
              {date(m.start, true)} — {date(m.end, true)}
            </dd>
            <dt>Качество</dt>
            <dd>
              {m.duplicates} дубликатов · {m.gap_count} разрывов · {m.missing} пропущено
            </dd>
          </dl>
          {m.gaps.length > 0 && <pre>{JSON.stringify(m.gaps.slice(0, 20), null, 2)}</pre>}
        </Panel>
      )}
    </>
  )
}
