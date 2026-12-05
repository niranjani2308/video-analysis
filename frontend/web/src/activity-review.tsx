import {useEffect, useState, type FormEvent, type RefObject} from 'react'
import {createPortal} from 'react-dom'
import {Button} from './button'

const labels = ['Walking', 'Sitting', 'Standing', 'Sitting Down', 'Standing Up', 'Unknown'] as const
type Label = typeof labels[number]
type Run = {run_id: string; status: string; error?: string}
type Interval = {interval_id: string; track_id: string; label: Label; start_us: number; end_us: number; revision_id: string | null; review_status?: string}
type Coverage = {start_us: number; end_us: number; state: string}
type IntervalPage = {intervals: Interval[]; coverage: Coverage[]; next_cursor?: string}
type Sample = {track_id: string; timestamp_us: number; bbox_xyxy: [number, number, number, number]; visibility: string}
type Props = {
  videoId: string; duration: number; api: string; playbackFailed: boolean
  player: RefObject<HTMLVideoElement | null>; container: RefObject<HTMLDivElement | null>
}

const microseconds = 1_000_000
const windowSize = 5 * microseconds
const overlayTolerance = 250_000
const seconds = (value: number) => value / microseconds
const range = (item: {start_us: number; end_us: number}) => `${seconds(item.start_us).toFixed(2)}–${seconds(item.end_us).toFixed(2)} s`
const encode = encodeURIComponent

class RequestError extends Error {
  constructor(readonly status: number, detail: string) { super(detail) }
}

async function request<T>(api: string, path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(api + path, options)
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new RequestError(response.status, typeof body?.detail === 'string' ? body.detail : `Request failed (${response.status}).`)
  }
  return response.json()
}

function describe(error: unknown) {
  return error instanceof Error ? error.message : 'The activity request failed.'
}

export function ActivityReview({videoId, duration, api, player, container, playbackFailed}: Props) {
  const [run, setRun] = useState<Run | null>(null)
  const [intervals, setIntervals] = useState<Interval[]>([])
  const [coverage, setCoverage] = useState<Coverage[]>([])
  const [selected, setSelected] = useState<string | null>(null)
  const [filter, setFilter] = useState('')
  const [overlays, setOverlays] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [reload, setReload] = useState(0)
  const [loaded, setLoaded] = useState(false)
  const active = intervals.find(item => item.interval_id === selected)
  const runPath = run ? `/activity-runs/${encode(run.run_id)}` : ''
  const pending = !!run && ['queued', 'processing'].includes(run.status)
  const completed = run?.status === 'completed'
  const visible = intervals.filter(item => !filter || item.label === filter)
  const tracks = [...new Set(visible.map(item => item.track_id))]

  useEffect(() => {
    if (!pending) return
    const controller = new AbortController()
    let timer: number
    async function poll() {
      try {
        const next = await request<Run>(api, runPath, {signal: controller.signal})
        if (!controller.signal.aborted) {
          setRun(next)
          setError('')
          if (['queued', 'processing'].includes(next.status)) timer = window.setTimeout(poll, 1800)
        }
      } catch (failure) {
        if (!controller.signal.aborted) {
          setError(describe(failure))
          timer = window.setTimeout(poll, 1800)
        }
      }
    }
    timer = window.setTimeout(poll, 1800)
    return () => {window.clearTimeout(timer); controller.abort()}
  }, [api, pending, runPath])

  useEffect(() => {
    if (!completed) return
    const controller = new AbortController()
    async function load() {
      try {
        const items: Interval[] = []
        const regions: Coverage[] = []
        const seen = new Set<string>()
        let cursor: string | null = null
        do {
          const suffix: string = cursor ? `?cursor=${encode(cursor)}` : ''
          const page: IntervalPage = await request<IntervalPage>(api, `${runPath}/intervals${suffix}`, {signal: controller.signal})
          items.push(...page.intervals)
          regions.push(...page.coverage)
          cursor = page.next_cursor ?? null
          if (cursor && seen.has(cursor)) throw Error('The activity API returned a repeated page.')
          if (cursor) seen.add(cursor)
        } while (cursor)
        if (!controller.signal.aborted) {
          setIntervals(items)
          setCoverage(regions)
          setLoaded(true)
        }
      } catch (failure) {
        if (!controller.signal.aborted) setError(describe(failure))
      }
    }
    void load()
    return () => controller.abort()
  }, [api, completed, reload, runPath])

  async function start() {
    setBusy(true)
    setError('')
    try {
      const next = await request<Run>(api, `/videos/${encode(videoId)}/activity-runs`, {method: 'POST'})
      setIntervals([])
      setCoverage([])
      setLoaded(false)
      setSelected(null)
      setRun(next)
    } catch (failure) {
      setError(failure instanceof RequestError && [404, 405, 501].includes(failure.status)
        ? 'Activity analysis is unavailable on this server.' : describe(failure))
    } finally {setBusy(false)}
  }

  return <section className="mt-6 rounded-xl border border-stone-200 bg-white p-5" aria-labelledby="activity-heading">
    <div className="flex flex-wrap items-center justify-between gap-3">
      <h2 id="activity-heading" className="text-xl font-semibold">Activities</h2>
      <Button variant="outline" onClick={start} disabled={busy || pending}>{run ? 'Run activity analysis again' : 'Run activity analysis'}</Button>
    </div>
    {pending && <p className="mt-3" role="status">Activity analysis {run.status}.</p>}
    {run?.error && <p className="mt-3 text-red-800" role="alert">{run.error}</p>}
    {run && ['failed', 'interrupted'].includes(run.status) && !run.error && <p className="mt-3" role="status">Activity analysis {run.status}.</p>}
    {error && <p className="mt-3 text-red-800" role="alert">{error} {completed && <Button variant="outline" onClick={() => {setError(''); setReload(value => value + 1)}}>Reload results</Button>}</p>}
    {completed && <>
      <div className="my-4 flex flex-wrap items-center gap-4 text-sm">
        <label>Activity <select className="rounded border border-stone-300 p-1" value={filter} onChange={event => setFilter(event.target.value)}><option value="">All activities</option>{labels.map(label => <option key={label}>{label}</option>)}</select></label>
        <label><input type="checkbox" checked={overlays} disabled={playbackFailed} onChange={event => setOverlays(event.target.checked)}/> Show person boxes</label>
      </div>
      {coverage.length > 0 && <details className="my-3 text-sm"><summary>Coverage</summary><ul>{coverage.map((item, index) => <li key={index}>{range(item)} · {item.state.replaceAll('_', ' ')}</li>)}</ul></details>}
      {!visible.length && !error && <p role="status">{!loaded ? 'Loading activity intervals…' : intervals.length ? 'No intervals match this filter.' : 'No activity intervals to display.'}</p>}
      {tracks.map(track => <div key={track} className="mb-3">
        <h3 className="text-sm font-medium">Track {track}</h3>
        <div className="relative mt-1 h-6 rounded bg-stone-100" aria-hidden="true">
          {duration > 0 && visible.filter(item => item.track_id === track).map(item => <span key={item.interval_id} className={`absolute inset-y-1 rounded ${item.label === 'Unknown' ? 'bg-stone-400' : 'bg-teal-700'}`} style={{left: `${100 * seconds(item.start_us) / duration}%`, width: `${100 * seconds(item.end_us - item.start_us) / duration}%`}}/>)}
        </div>
        <div className="mt-1 flex flex-wrap gap-1">
          {visible.filter(item => item.track_id === track).map(item => <Button key={item.interval_id} variant={selected === item.interval_id ? 'outline' : 'ghost'} aria-pressed={selected === item.interval_id} onClick={() => {
            setSelected(item.interval_id)
            if (player.current) player.current.currentTime = seconds(item.start_us)
          }}>{item.label} · {range(item)}</Button>)}
        </div>
      </div>)}
      {overlays && !playbackFailed && <PersonOverlay {...{api, runPath, player, container, duration}} selectedTrack={active?.track_id}/>}
      {active && <IntervalReview key={`${active.interval_id}:${active.revision_id}`} item={active} api={api} duration={duration} onSaved={() => setReload(value => value + 1)}/>}
    </>}
  </section>
}

function IntervalReview({item, api, duration, onSaved}: {item: Interval; api: string; duration: number; onSaved: () => void}) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [saved, setSaved] = useState(false)
  const path = `/activity-intervals/${encode(item.interval_id)}`

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const fields = new FormData(event.currentTarget)
    const decision = String(fields.get('decision'))
    const start = Math.round(Number(fields.get('start')) * microseconds)
    const end = Math.round(Number(fields.get('end')) * microseconds)
    if (decision === 'corrected' && (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start || end > Math.round(duration * microseconds))) {
      setError('Enter an interval within the recording, with the end after the start.')
      return
    }
    setBusy(true)
    setError('')
    try {
      const correction = decision === 'corrected' ? {label: fields.get('label'), start_us: start, end_us: end} : {}
      await request(api, `${path}/reviews`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({decision, previous_revision_id: item.revision_id, reason: fields.get('reason'), ...correction})})
      setSaved(true)
      onSaved()
    } catch (failure) {
      if (failure instanceof RequestError && [409, 412].includes(failure.status)) {
        setError('Another review changed this interval. Reload the latest revision before saving.')
      } else setError(describe(failure))
    } finally {setBusy(false)}
  }

  return <article className="mt-4 border-t border-stone-200 pt-4">
    <h3 className="font-semibold">{item.label} · {range(item)}</h3>
    <p className="mt-1 text-sm">{(item.review_status ?? 'Pending review').replaceAll('_', ' ')}</p>
    <p className="my-3 flex gap-4 text-sm"><a className="underline" href={`${api}${path}/media/frame`} target="_blank" rel="noreferrer">Open evidence frame</a><a className="underline" href={`${api}${path}/media/clip`} target="_blank" rel="noreferrer">Play evidence clip</a></p>
    <form className="flex flex-wrap items-end gap-3 text-sm" onSubmit={submit}>
      <label>Decision <select name="decision" className="block rounded border border-stone-300 p-1"><option value="confirmed">Confirm</option><option value="corrected">Correct</option><option value="rejected">Reject</option><option value="uncertain">Mark uncertain</option></select></label>
      <label>Corrected activity <select name="label" defaultValue={item.label} className="block rounded border border-stone-300 p-1">{labels.map(label => <option key={label}>{label}</option>)}</select></label>
      <label>Start (s) <input className="block w-24 rounded border border-stone-300 p-1" name="start" type="number" min="0" step="any" required defaultValue={seconds(item.start_us)}/></label>
      <label>End (s) <input className="block w-24 rounded border border-stone-300 p-1" name="end" type="number" min="0" step="any" required defaultValue={seconds(item.end_us)}/></label>
      <label>Review note <input className="block rounded border border-stone-300 p-1" name="reason"/></label>
      <Button type="submit" disabled={busy || saved}>Save review</Button>
    </form>
    {saved && <p className="mt-2 text-sm" role="status">Review saved.</p>}
    {error && <p className="mt-2 text-sm text-red-800" role="alert">{error} <Button variant="outline" onClick={() => {setError(''); onSaved()}}>Reload interval</Button></p>}
  </article>
}

function PersonOverlay({api, runPath, player, container, duration, selectedTrack}: Pick<Props, 'api' | 'player' | 'container' | 'duration'> & {runPath: string; selectedTrack?: string}) {
  const [samples, setSamples] = useState<Sample[]>([])
  const [position, setPosition] = useState(0)
  const [error, setError] = useState('')
  const [size, setSize] = useState({width: 0, height: 0, left: 0, top: 0, sourceWidth: 0, sourceHeight: 0})
  const bucket = Math.floor(position / windowSize)

  useEffect(() => {
    const video = player.current
    if (!video) return
    let frame: number | undefined
    function sync() {if (video) setPosition(Math.round(video.currentTime * microseconds))}
    function resize() {
      if (!video?.videoWidth || !video.videoHeight) return
      const scale = Math.min(video.clientWidth / video.videoWidth, video.clientHeight / video.videoHeight)
      const width = video.videoWidth * scale
      const height = video.videoHeight * scale
      setSize({width, height, left: (video.clientWidth - width) / 2, top: (video.clientHeight - height) / 2, sourceWidth: video.videoWidth, sourceHeight: video.videoHeight})
    }
    function displayFrame(_: number, metadata: VideoFrameCallbackMetadata) {
      if (!video) return
      setPosition(Math.round(metadata.mediaTime * microseconds))
      frame = video.requestVideoFrameCallback(displayFrame)
    }
    const observer = new ResizeObserver(resize)
    observer.observe(video)
    video.addEventListener('loadedmetadata', resize)
    video.addEventListener('seeked', sync)
    if (video.requestVideoFrameCallback) frame = video.requestVideoFrameCallback(displayFrame)
    else video.addEventListener('timeupdate', sync)
    sync()
    resize()
    return () => {
      observer.disconnect()
      if (frame !== undefined) video.cancelVideoFrameCallback(frame)
      video.removeEventListener('loadedmetadata', resize)
      video.removeEventListener('seeked', sync)
      video.removeEventListener('timeupdate', sync)
    }
  }, [player])

  useEffect(() => {
    const controller = new AbortController()
    const start = Math.max(0, bucket * windowSize - overlayTolerance)
    const end = Math.min(Math.round(duration * microseconds), (bucket + 1) * windowSize + overlayTolerance)
    if (end <= start) return
    request<{samples: Sample[]}>(api, `${runPath}/track-samples?start_us=${start}&end_us=${end}`, {signal: controller.signal})
      .then(data => {if (!controller.signal.aborted) {setSamples(data.samples); setError('')}})
      .catch(failure => {if (!controller.signal.aborted) {setSamples([]); setError(describe(failure))}})
    return () => controller.abort()
  }, [api, bucket, duration, runPath])

  const nearest = new Map<string, Sample>()
  for (const sample of samples) {
    const delta = Math.abs(sample.timestamp_us - position)
    const current = nearest.get(sample.track_id)
    if (delta <= overlayTolerance && (!current || delta < Math.abs(current.timestamp_us - position))) nearest.set(sample.track_id, sample)
  }
  return <>{container.current && size.sourceWidth > 0 && size.sourceHeight > 0 && createPortal(
    <div aria-hidden="true" className="pointer-events-none absolute overflow-hidden" style={{width: size.width, height: size.height, left: size.left, top: size.top}}>
      {[...nearest.values()].filter(sample => sample.visibility === 'visible').map(sample => {
        const [left, top, right, bottom] = sample.bbox_xyxy
        return <div key={sample.track_id} className={`absolute border-2 ${sample.track_id === selectedTrack ? 'border-amber-300' : 'border-teal-300'}`} style={{left: `${100 * left / size.sourceWidth}%`, top: `${100 * top / size.sourceHeight}%`, width: `${100 * (right - left) / size.sourceWidth}%`, height: `${100 * (bottom - top) / size.sourceHeight}%`}}><span className="bg-stone-900 px-1 text-xs text-white">{sample.track_id}</span></div>
      })}
    </div>, container.current)}{error && <p className="text-sm text-red-800" role="status">Person boxes unavailable. {error}</p>}</>
}
