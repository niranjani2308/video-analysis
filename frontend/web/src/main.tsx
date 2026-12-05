import {StrictMode, useEffect, useRef, useState} from 'react'
import {createRoot} from 'react-dom/client'
import {Activity, ArrowDownToLine, ArrowRight, CheckCircle2, Clock3, Film, Play, UploadCloud} from 'lucide-react'
import {Button} from './button'
import {ActivityReview} from './activity-review'
import './styles.css'

const api = import.meta.env.DEV ? '/api' : ''
const tabs = ['Video Analysis', 'Analysis History', 'Model Evaluation', 'Advanced Testing'] as const
type Page = typeof tabs[number]
type Video = {id: string; file_name: string; status: string; duration_sec: number; created_at: string}
type Status = {file_name: string; status: string; duration_sec: number; error_message?: string; media_available: boolean}
type Event = {id: string; start_sec: number; end_sec: number; duration_sec: number; review_status: string; review_note: string; peak_score: number}
type Result = {model_type: string; threshold_used: number; timeline: {timestamp_sec: number; score: number; is_anomaly: boolean}[]; events: Event[]; activity_observations?: {times_sec: number[]; activity: string; description: string}[]}
const pending = (status: string) => status === 'queued' || status === 'processing'
const time = (seconds: number) => {
  const tenths = Math.round(seconds * 10)
  return `${String(Math.floor(tenths / 600)).padStart(2, '0')}:${((tenths % 600) / 10).toFixed(1).padStart(4, '0')}`
}
async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(api + path, options)
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw Error(typeof body?.detail === 'string' ? body.detail : `Request failed (${response.status}).`)
  }
  return response.json()
}
const message = (error: unknown) => error instanceof Error ? error.message : 'Something went wrong.'
const json = (body: unknown, method = 'POST'): RequestInit => ({method, headers: {'Content-Type':'application/json'}, body: JSON.stringify(body)})
const newRun = (id: string, model?: string) => request<{video_id: string}>(`/videos/${id}/runs`, model ? json({model}) : {method: 'POST'})

function App() {
  const [page, setPage] = useState<Page>('Video Analysis')
  const [active, setActive] = useState<string | null>(null)
  function navigate(next: Page) {setPage(next); setActive(null)}
  return <>
    <header className="border-b border-stone-200 bg-white">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-x-12 gap-y-4 px-5 py-4">
        <div className="flex items-center gap-3 font-semibold"><Film size={22} className="text-teal-800"/>Office Video Review</div>
        <nav aria-label="Workspace" className="flex flex-wrap gap-1">
          {tabs.map(tab => <Button key={tab} variant={page === tab ? 'outline' : 'ghost'} aria-current={page === tab ? 'page' : undefined} onClick={() => navigate(tab)}>{tab}</Button>)}
        </nav>
      </div>
    </header>
    <main className="mx-auto max-w-6xl px-5 pb-16 pt-9">
      {active ? <Results key={active} id={active} advanced={page === 'Advanced Testing'} onBack={() => setActive(null)} onOpen={setActive}/>
        : page === 'Video Analysis' ? <Upload onOpen={setActive}/>
        : page === 'Analysis History' ? <History onOpen={setActive}/>
        : <Research key={page} advanced={page === 'Advanced Testing'} onOpen={setActive}/>}
    </main>
  </>
}

function Upload({onOpen}: {onOpen: (id: string) => void}) {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState('')
  const [previewFailed, setPreviewFailed] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [uploadedId, setUploadedId] = useState<string | null>(null)
  useEffect(() => {
    if (!file) return
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])
  async function analyze() {
    if (!file || busy) return
    setBusy(true); setError('')
    try {
      let id = uploadedId
      if (!id) {
        const body = new FormData(); body.append('file', file)
        id = (await request<{video_id: string}>('/videos', {method:'POST', body})).video_id
        setUploadedId(id)
      }
      await request(`/videos/${id}/analyze`, {method:'POST'})
      onOpen(id)
    } catch (e) {setError(message(e))}
    finally {setBusy(false)}
  }
  return <section>
    <h1 className="text-4xl font-semibold tracking-tight">Analyze a recording</h1>
    <p className="mt-2 text-stone-600">Upload an office recording to review unusual moments and their evidence.</p>
    <div className="mt-8 grid gap-6 lg:grid-cols-[minmax(0,1.65fr)_minmax(0,1fr)]">
      <div className="flex aspect-video items-center justify-center overflow-hidden rounded-xl bg-[#192b29] text-stone-300">
        {file && preview ? <video key={preview} src={preview} controls className="h-full w-full" aria-label="Upload preview" onError={() => setPreviewFailed(true)}/> : <Film size={42} aria-hidden="true"/>}
      </div>
      <div className="self-start rounded-xl border border-stone-200 bg-white p-5">
        <label htmlFor="recording" className="flex items-center gap-2 font-semibold"><UploadCloud size={18}/>Recording</label>
        <input id="recording" type="file" accept=".mp4,.avi,.mov" disabled={busy} className="my-4 block w-full text-sm file:mr-3 file:rounded-md file:border-0 file:bg-teal-50 file:px-3 file:py-2 file:text-teal-900" onChange={event => {setFile(event.target.files?.[0] ?? null); setUploadedId(null); setPreview(''); setPreviewFailed(false); setError('')}}/>
        <p className="text-sm text-stone-600">MP4, AVI or MOV. MP4 is recommended for browser playback.</p>
        {previewFailed && <p role="status" className="mt-2 text-sm">The browser cannot preview this format. You can still submit it for analysis.</p>}
        <Button className="mt-5 w-full" disabled={!file || busy} onClick={analyze}>{busy ? 'Submitting recording…' : 'Analyze Video'}<ArrowRight size={16}/></Button>
        {error && <p role="alert" className="mt-3 text-sm text-red-800">{error}</p>}
      </div>
    </div>
  </section>
}

function Results({id, advanced, onBack, onOpen}: {id: string; advanced: boolean; onBack: () => void; onOpen: (id: string) => void}) {
  const [status, setStatus] = useState<Status | null>(null)
  const [result, setResult] = useState<Result | null>(null)
  const [selected, setSelected] = useState(0)
  const [error, setError] = useState('')
  const [clip, setClip] = useState(false)
  const [imageFailed, setImageFailed] = useState(false)
  const [clipFailed, setClipFailed] = useState(false)
  const [compatiblePlayback, setCompatiblePlayback] = useState(false)
  const [playbackFailed, setPlaybackFailed] = useState(false)
  const [busy, setBusy] = useState(false)
  const player = useRef<HTMLVideoElement>(null)
  const playerContainer = useRef<HTMLDivElement>(null)
  useEffect(() => {
    let cancelled = false
    let timer: ReturnType<typeof setTimeout>
    async function update() {
      try {
        const next = await request<Status>(`/videos/${id}/status`)
        if (cancelled) return
        setStatus(next)
        if (pending(next.status)) timer = setTimeout(update, 1500)
        if (next.status === 'completed') {
          const saved = await request<Result>(`/videos/${id}/result`)
          if (!cancelled) setResult(saved)
        }
      } catch (e) {if (!cancelled) setError(message(e))}
    }
    void update()
    return () => {cancelled = true; clearTimeout(timer)}
  }, [id])
  const events = result?.events ?? []
  const event = events[selected]
  const rate = result?.timeline.length ? result.timeline.filter(point => point.score >= result.threshold_used).length / result.timeline.length : 0
  const inconclusive = Boolean(result && (!result.timeline.length || rate >= 0.95))
  const reason = result?.model_type.startsWith('FrameDifference')
    ? 'Changes between sampled frames exceeded the motion threshold.'
    : 'The visual pattern differs from the learned normal patterns. The specific activity could not be reliably identified.'
  function choose(index: number) {
    setSelected(index); setClip(false); setImageFailed(false); setClipFailed(false)
    if (player.current) player.current.currentTime = events[index].start_sec
  }
  async function review(review_status: string) {
    if (!event) return
    setBusy(true); setError('')
    try {
      const updated = await request<Event>(`/events/${event.id}/review`, json({review_status}, 'PATCH'))
      setResult(current => current && {...current, events: current.events.map(item => item.id === updated.id ? updated : item)})
    } catch(e) {setError(message(e))}
    finally {setBusy(false)}
  }
  async function rerun() {
    setBusy(true); setError('')
    try {onOpen((await newRun(id)).video_id)}
    catch (e) {setError(message(e)); setBusy(false)}
  }
  const media = event ? `${api}/events/${event.id}/media` : ''
  return <section>
    <Button variant="ghost" onClick={onBack} className="mb-4 pl-0">Back</Button>
    <div className="flex flex-wrap items-start justify-between gap-4">
      <div><h1 className="break-all text-3xl font-semibold tracking-tight">{status?.file_name ?? 'Analysis results'}</h1>
      {status && <p className="mt-2 text-sm text-stone-600">{time(status.duration_sec)} duration · {status.status.replaceAll('_', ' ')}{result && ` · ${events.length} flagged segment${events.length === 1 ? '' : 's'}`}</p>}</div>
      {status && !pending(status.status) && status.media_available && <Button variant="outline" onClick={rerun} disabled={busy}>Analyze again</Button>}
    </div>
    {error && <p role="alert" className="mt-4 rounded-lg bg-red-50 p-4 text-red-900">{error}</p>}
    {(!status || pending(status.status) || (status.status === 'completed' && !result && !error)) && <p role="status" className="mt-5 flex gap-2 rounded-lg border border-stone-200 bg-white p-4"><Clock3 size={20}/>{status?.status === 'processing' ? 'Analyzing the recording…' : 'Waiting for analysis results…'}</p>}
    {status && ['failed','interrupted'].includes(status.status) && <p role="alert" className="mt-5 rounded-lg bg-red-50 p-4 text-red-900">{status.error_message || 'Analysis did not finish.'}</p>}
    {result && <div className={`mt-5 flex gap-3 rounded-lg p-4 ${inconclusive || events.length ? 'bg-amber-50 text-amber-950' : 'bg-teal-50 text-teal-950'}`}>
      {inconclusive || events.length ? <Activity size={20}/> : <CheckCircle2 size={20}/>}
      <div>{inconclusive ? 'Inconclusive. The analysis could not isolate a specific incident.' : events.length ? 'Unusual segments flagged for review.' : 'No segments were flagged for review.'}</div>
    </div>}
    {status?.media_available && (playbackFailed
      ? <p role="status" className="mt-4">Browser playback is unavailable. <a className="underline" href={`${api}/videos/${id}/media`}>Open original file</a></p>
      : <div ref={playerContainer} className="relative mt-6">
        <video ref={player} controls preload="metadata" className="block aspect-video w-full rounded-xl bg-[#192b29]" src={`${api}/videos/${id}/${compatiblePlayback ? 'playback' : 'media'}`} aria-label="Original recording" onError={() => compatiblePlayback ? setPlaybackFailed(true) : setCompatiblePlayback(true)}/>
      </div>)}
    {status?.media_available && <ActivityReview videoId={id} duration={status.duration_sec} api={api} player={player} container={playerContainer} playbackFailed={playbackFailed}/>}
    {!advanced && !!result?.activity_observations?.length && <section className="mt-6">
      <h2 className="text-xl font-semibold">Observed in sampled frames</h2>
      <p className="my-2 text-sm text-stone-600">AI-assisted review of this recording. These observations are separate from the model alerts.</p>
      <ul className="divide-y divide-stone-200 rounded-lg border border-stone-200 bg-white">{result.activity_observations.map(item =>
        <li className="p-3" key={item.activity}><strong>{item.activity}</strong> · {item.times_sec.map(time).join(', ')}<p className="text-sm text-stone-600">{item.description}</p></li>)}</ul>
    </section>}
    {events.length > 0 && event && status && <>
      <div className="relative mt-5 h-6 rounded bg-stone-200" aria-label="Flagged segments timeline">
        {events.map((item,index) => <button type="button" key={item.id} aria-label={`Seek to segment ${index+1}, ${time(item.start_sec)}`} onClick={() => choose(index)} className={`absolute inset-y-0 min-w-1 rounded focus-visible:outline-2 ${index === selected ? 'bg-teal-800' : 'bg-amber-600'}`} style={{left:`${100 * item.start_sec / status.duration_sec}%`, width:`${100 * item.duration_sec / status.duration_sec}%`}}/>)}
      </div>
      <div className="mt-6 grid gap-5 lg:grid-cols-[1fr_2fr]">
        <aside className="rounded-xl border border-stone-200 bg-white p-4"><h2 className="mb-3 text-lg font-semibold">Flagged moments</h2>
        {events.map((item,index) => <Button key={item.id} variant={index === selected ? 'outline' : 'ghost'} className="mb-1 w-full justify-start" onClick={() => choose(index)} aria-pressed={index === selected}>{time(item.start_sec)} – {time(item.end_sec)}</Button>)}</aside>
        <article className="rounded-xl border border-stone-200 bg-white p-5">
          <h2 className="text-xl font-semibold">{inconclusive ? 'Unresolved visual flag' : 'Unidentified unusual activity'}</h2>
          <p className="mt-1 text-sm text-stone-600">{time(event.start_sec)} – {time(event.end_sec)} · {event.duration_sec.toFixed(1)} seconds · {event.review_status.replaceAll('_', ' ')}</p>
          <p className="my-3 text-sm">{reason}</p>
          {clip ? clipFailed ? <p role="status">This video segment is unavailable. You can review the original recording above.</p> : <video key={event.id} src={media + '/clip'} controls autoPlay className="max-h-80 w-full rounded-lg bg-black" onError={() => setClipFailed(true)}/>
            : imageFailed ? <p role="status">The evidence frame is unavailable.</p> : <a href={media + '/frame'} target="_blank" rel="noreferrer" title="Open full evidence image"><img key={event.id} className="max-h-80 w-full rounded-lg bg-black object-contain" src={media + '/frame'} alt="Original frame from the flagged segment" onError={() => setImageFailed(true)}/></a>}
          <div className="mt-4 flex flex-wrap gap-2">
            <Button onClick={() => {setClipFailed(false); setClip(true)}}><Play size={16}/>Play segment</Button>
            <a className="inline-flex items-center gap-2 rounded-lg border border-stone-300 px-4 py-2.5 text-sm font-semibold" href={media + '/clip?download=true'} target="_blank" rel="noreferrer"><ArrowDownToLine size={16}/>Download clip</a>
          </div>
          <div className="mt-4 flex flex-wrap gap-2 border-t border-stone-200 pt-4" aria-label="Review decision">
            {[['confirmed','Confirm'], ['false_alert','Dismiss'], ['uncertain','Mark uncertain']].map(([key,label]) => <Button key={key} variant="outline" onClick={() => review(key)} disabled={busy} aria-pressed={event.review_status === key}>{label}</Button>)}
          </div>
        </article>
      </div>
    </>}
    {advanced && result && <details className="mt-6 rounded-lg border border-stone-300 p-4"><summary>Raw inference · {result.model_type} · threshold {result.threshold_used}</summary>
      {result.timeline.length > 0 && <ScorePlot result={result}/>}
      <pre className="mt-3 max-h-96 overflow-auto text-xs">{JSON.stringify(result, null, 2)}</pre></details>}
  </section>
}

function History({onOpen}: {onOpen: (id: string) => void}) {
  const [videos,setVideos] = useState<Video[] | null>(null)
  const [error,setError] = useState('')
  const [query,setQuery] = useState('')
  const [filter,setFilter] = useState('')
  useEffect(() => {request<Video[]>('/videos').then(setVideos).catch(e => setError(message(e)))}, [])
  const visible = videos?.filter(video => video.file_name.toLowerCase().includes(query.toLowerCase()) && (!filter || video.status === filter))
  return <section><h1 className="text-3xl font-semibold">Analysis History</h1>
    <div className="my-5 flex flex-wrap gap-3">
      <input aria-label="Search recordings" placeholder="Search recordings" value={query} onChange={e => setQuery(e.target.value)} className="rounded-lg border border-stone-300 bg-white p-2.5"/>
      <select aria-label="Analysis status" value={filter} onChange={e => setFilter(e.target.value)} className="rounded-lg border border-stone-300 bg-white p-2.5"><option value="">All statuses</option>{[...new Set(videos?.map(item => item.status))].map(s => <option key={s}>{s}</option>)}</select>
    </div>
    {error ? <p role="alert">{error}</p> : !visible ? <p role="status">Loading recordings…</p> : !visible.length ? <p>No matching recordings.</p> :
      <ul className="divide-y divide-stone-200 rounded-xl border border-stone-200 bg-white">{visible.map(video => <li className="flex flex-wrap items-center justify-between gap-3 p-4" key={video.id}><div><p className="break-all font-semibold">{video.file_name}</p><p className="text-sm text-stone-600">{video.status} · {new Date(video.created_at).toLocaleString()}</p></div><Button variant="outline" onClick={() => onOpen(video.id)}>Open result</Button></li>)}</ul>}
  </section>
}

function ScorePlot({result}: {result: Result}) {
  const duration = Math.max(1, result.timeline.at(-1)?.timestamp_sec ?? 0)
  const maximum = Math.max(result.threshold_used, ...result.timeline.map(point => point.score), 0.000001)
  const coordinates = result.timeline.map(point =>
    `${(point.timestamp_sec / duration * 960).toFixed(1)},${(180 - 175 * point.score / maximum).toFixed(1)}`).join(' ')
  const thresholdY = 180 - 175 * result.threshold_used / maximum
  return <figure className="mt-4">
    <svg viewBox="0 0 960 185" role="img" aria-label="Anomaly scores in time order, with the threshold shown as a dashed orange line" className="w-full bg-white">
      <line x1="0" x2="960" y1={thresholdY} y2={thresholdY} stroke="#b45309" strokeDasharray="8 5"/>
      <polyline fill="none" stroke="#115e59" strokeWidth="2" points={coordinates}/>
    </svg>
    <figcaption className="text-sm text-stone-600">Elapsed time 00:00 to {time(duration)}</figcaption>
  </figure>
}

const metricNames: Record<string, string> = {
  roc_auc: 'ROC-AUC', pr_auc: 'PR-AUC', precision: 'Precision', recall: 'Recall',
  f1: 'F1', f1_score: 'F1', latency_ms_per_frame: 'Latency (ms/frame)',
  false_alarms_per_hour: 'False alarms/hour', false_events: 'False events',
  false_alerts: 'False alerts', missed_falls: 'Missed falls',
}

function EvaluationMetrics({data}: {data: unknown}) {
  const rows: {section: string; name: string; value: number}[] = []
  function visit(value: unknown, path: string[]) {
    if (!value || typeof value !== 'object' || Array.isArray(value)) return
    for (const [key, metric] of Object.entries(value)) {
      if (typeof metric === 'number' && metricNames[key]) {
        rows.push({section: path.join(' / ') || 'Overall', name: metricNames[key], value: metric})
      } else if (!['timeline','by_clip','clips'].includes(key)) visit(metric, [...path, key])
    }
  }
  visit(data, [])
  return <>
    {rows.length ? <div className="max-h-96 overflow-auto rounded-lg border border-stone-200 bg-white">
      <table className="w-full text-left text-sm"><thead className="sticky top-0 bg-stone-100"><tr>{['Report section', 'Metric', 'Value'].map(title => <th className="px-4 py-2" key={title}>{title}</th>)}</tr></thead>
        <tbody className="divide-y divide-stone-200">{rows.map((row, index) => <tr key={index}>
          <td className="px-4 py-2">{row.section}</td><td className="px-4 py-2">{row.name}</td><td className="px-4 py-2 tabular-nums">{row.value.toLocaleString(undefined, {maximumFractionDigits: 5})}</td>
        </tr>)}</tbody></table>
    </div> : <p className="text-sm text-stone-600">This report contains no recognized evaluation metrics.</p>}
    <details className="mt-3"><summary>Full evaluation report</summary>
      <pre className="max-h-96 overflow-auto rounded-lg border border-stone-200 bg-white p-4 text-sm">{JSON.stringify(data,null,2)}</pre>
    </details>
  </>
}

function Research({advanced,onOpen}: {advanced:boolean;onOpen:(id:string)=>void}) {
  const [files,setFiles] = useState<string[]>([])
  const [models,setModels] = useState<string[]>([])
  const [reports,setReports] = useState<string[]>([])
  const [videos,setVideos] = useState<Video[]>([])
  const [file,setFile] = useState('')
  const [model,setModel] = useState('')
  const [threshold,setThreshold] = useState('')
  const [report,setReport] = useState('')
  const [data,setData] = useState<unknown>(null)
  const [error,setError] = useState('')
  const [busy,setBusy] = useState(false)
  useEffect(() => {
    request<string[]>('/evaluation/samples').then(setFiles).catch(e=>setError(message(e)))
    request<string[]>('/models').then(setModels).catch(e=>setError(message(e)))
    if (!advanced) request<string[]>('/evaluation/reports').then(setReports).catch(e=>setError(message(e)))
    if (advanced) request<Video[]>('/videos').then(setVideos).catch(e=>setError(message(e)))
  }, [advanced])
  async function run() {
    setBusy(true); setError('')
    try {
      const sample = await fetch(api + '/evaluation/samples/' + encodeURIComponent(file))
      if (!sample.ok) throw Error('Sample unavailable.')
      const body = new FormData(); body.append('file', await sample.blob(), file)
      const {video_id} = await request<{video_id:string}>('/videos',{method:'POST',body})
      const settings = model || threshold ? json({model: model || 'spatial', ...(threshold ? {threshold: Number(threshold)} : {})}) : {method:'POST'}
      await request(`/videos/${video_id}/analyze`, settings)
      onOpen(video_id)
    } catch(e) {setError(message(e))}
    finally {setBusy(false)}
  }
  return <section><h1 className="text-3xl font-semibold">{advanced ? 'Advanced Testing' : 'Model Evaluation'}</h1>
    {error && <p role="alert" className="mt-4 text-red-800">{error}</p>}
    {!advanced && <div className="my-5">
      <label className="block font-medium" htmlFor="report">Saved evaluation report</label>
      <select id="report" className="my-2 max-w-full rounded-lg border border-stone-300 bg-white p-3" value={report} onChange={e => {
        const value=e.target.value; setReport(value); setData(null)
        if(value) request('/evaluation/reports/'+encodeURIComponent(value)).then(setData).catch(e=>setError(message(e)))
      }}><option value="">Select report</option>{reports.map(n=><option key={n}>{n}</option>)}</select>
      {data !== null && <EvaluationMetrics data={data}/>}
    </div>}
    <div className="mt-5 flex flex-wrap items-end gap-3">
      <label className="flex flex-col gap-2">{advanced ? 'Synthetic recording' : 'UCSD benchmark recording'}
        <select className="rounded-lg border border-stone-300 bg-white p-3" value={file} onChange={e=>setFile(e.target.value)}><option value="">Select clip</option>{files.filter(f=>f.startsWith(advanced?'benchmark_test-':'ucsd_')).map(f=><option key={f}>{f}</option>)}</select>
      </label>
      {advanced && <label className="flex flex-col gap-2">Inference model<select className="rounded-lg border border-stone-300 bg-white p-3" value={model} onChange={e=>setModel(e.target.value)}><option value="">Automatic</option>{models.map(m=><option key={m}>{m}</option>)}</select></label>}
      {advanced && <label className="flex flex-col gap-2">Threshold override<input className="rounded-lg border border-stone-300 bg-white p-3" type="number" step="any" min="0" placeholder="Model default" value={threshold} onChange={e=>setThreshold(e.target.value)}/></label>}
      <Button onClick={run} disabled={busy || !file || (threshold !== '' && !(Number(threshold) > 0))}>{busy?'Submitting…':'Analyze sample'}</Button>
    </div>
    {advanced && <div className="mt-5">
      <label className="flex max-w-xl flex-col gap-2">Inspect a saved run
        <select className="rounded-lg border border-stone-300 bg-white p-3" value="" onChange={e => e.target.value && onOpen(e.target.value)}><option value="">Select recording</option>{videos.map(v=><option value={v.id} key={v.id}>{v.file_name} · {v.status}</option>)}</select>
      </label>
    </div>}
  </section>
}

createRoot(document.getElementById('root')!).render(<StrictMode><App/></StrictMode>)
