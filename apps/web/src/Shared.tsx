import { cloneElement, isValidElement, useId, type ReactElement, type ReactNode } from 'react'
import { ArrowDownToLine, Database, ChevronRight, Activity } from 'lucide-react'
import { date, kind, state, type Job } from './types'
export function Panel({
  title,
  extra,
  children,
}: {
  title: string
  extra?: ReactNode
  children: ReactNode
}) {
  return (
    <section className="panel">
      <div className="panelhead">
        <h2>{title}</h2>
        {extra}
      </div>
      {children}
    </section>
  )
}
export function Empty({ children }: { children: ReactNode }) {
  return (
    <div className="empty">
      <Database size={22} />
      <span>{children}</span>
    </div>
  )
}
export function Badge({ children, tone = '' }: { children: ReactNode; tone?: string }) {
  return <span className={'badge ' + tone}>{children}</span>
}
export function Field({ label, children }: { label: string; children: ReactNode }) {
  const id = useId()
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      {isValidElement(children)
        ? cloneElement(children as ReactElement<{ id: string }>, { id })
        : children}
    </div>
  )
}
export function Exports({ id, csv = true }: { id: string; csv?: boolean }) {
  return (
    <div className="exports">
      <ArrowDownToLine size={14} />
      {(csv ? ['html', 'json', 'csv'] : ['html', 'json']).map((s) => (
        <a key={s} href={'/api/runs/' + id + '/export/' + s}>
          {s.toUpperCase()}
        </a>
      ))}
    </div>
  )
}
export function Jobs({ jobs, select }: { jobs: Job[]; select: (s: string) => void }) {
  return jobs.length ? (
    <div className="joblist">
      {jobs.map((j) => (
        <button key={j.id} onClick={() => select(j.id)}>
          <Activity size={17} />
          <span>
            <b>{kind(j.kind)}</b>
            <small>{date(j.created)}</small>
          </span>
          <i className={'state ' + j.state}>{state(j.state)}</i>
          <ChevronRight size={14} />
        </button>
      ))}
    </div>
  ) : (
    <Empty>Очередь пуста</Empty>
  )
}
