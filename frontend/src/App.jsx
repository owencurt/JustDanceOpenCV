import { useCallback, useEffect, useRef, useState } from 'react'
import { Check, Maximize, Minimize, Pause, Play, Upload, RotateCcw, Settings, Star, X } from 'lucide-react'
import { SongLibrary } from './SongLibrary'
import { Pose } from './Poses'
import { Camera, CameraButton, IconButton, Results, Runway, Score, SongInfo, Volume } from './Hud'
import { formatTime, guideAt, useChart } from './charts'
import { useCamera, useScoring } from './useScoring'
import { usePlayback } from './usePlayback'
import { useAnalysis, useCoverFrame } from './useAnalysis'

export default function App() {
  const [catalog, setCatalog] = useState(null)
  const [selection, setSelection] = useState(null)
  const [upload, setUpload] = useState(null)
  const [mode, setMode] = useState('manual')
  const [coach, setCoach] = useState(false)
  const [countIn, setCountIn] = useState(true)
  const [fullscreen, setFullscreen] = useState(false)
  const file = useRef(null)
  const dialog = useRef(null)
  const camera = useCamera()
  const [songs, setSongs] = useState([])
  const onSaved = useCallback(saved => {
    setSongs(previous => [saved, ...previous.filter(item => item.key !== saved.key)])
    setUpload(saved)
  }, [])
  const analysis = useAnalysis(upload, mode === 'auto', onSaved)
  const scoring = selection?.scoring ?? catalog?.default_scoring
  const display = selection?.display ?? catalog?.default_choreo
  const meta = catalog?.chart_meta[display]
  const song = catalog?.chart_meta[scoring]?.media_url === meta?.media_url
    ? catalog?.chart_meta[scoring] : meta
  const key = mode === 'auto' ? upload?.key : mode === 'manual' ? scoring : null
  const displayKey = mode === 'manual' ? display : key
  const chart = useChart(key)
  const guide = useChart(displayKey !== key && displayKey)
  const groups = chart?.groups || []
  const poses = guide?.moves || chart?.moves || []
  const generating = mode === 'auto' && !upload?.key && !analysis.error
  const chartLength = Math.max(poses.at(-1)?.start_ms ?? 0, groups.at(-1)?.end_ms ?? 0)
  const src = upload?.url || meta?.media_url
  const player = usePlayback(src, poses.length ? chartLength / 1000 + 1 : 0, upload, countIn)
  const { phase, time, length, hasVideo } = player
  const tracking = useScoring(camera, groups.length ? key : null, displayKey, player.getTime, phase, player.round)
  const sampledFrame = useCoverFrame(upload?.cover ? null : upload, length)
  const coverFrame = upload?.cover || sampledFrame
  const title = upload ? upload.title.replace(/_+/g, ' ') : song?.title || 'Groove'
  const idle = phase === 'idle'
  const playing = phase === 'playing'
  const finished = phase === 'finished'
  const paused = phase === 'paused'
  const showCoach = poses.length > 0 && (coach || !hasVideo)
  const aspect = guide?.aspect || chart?.aspect
  const current = showCoach && guideAt(poses, time * 1000, aspect)
  const ready = length > 0 && !generating && (!key || !!chart) && !(upload && player.failed)
  const scored = groups.length > 0 && tracking.connection === 'online'
  const error = upload && player.failed ? 'Can’t play this file. Try an H.264 MP4 with AAC audio.'
    : mode === 'auto' && analysis.error ? analysis.error
    : chart?.error ? 'No moves found. Try a video with one dancer in view.'
    : camera.status === 'blocked' ? 'Allow camera access in your browser to get scored.'
    : !upload && catalog && !hasVideo ? poses.length ? 'Video unavailable. Practice the poses silently or upload a video.' : 'Upload a video to start.'
    : null

  function openSettings() {
    if (playing || phase === 'countdown') player.toggle()
    dialog.current.showModal()
  }

  function expand() {
    setFullscreen(!fullscreen)
    if (document.fullscreenElement) document.exitFullscreen()
    else if (!fullscreen && document.fullscreenEnabled) {
      document.documentElement.requestFullscreen().catch(() => {
        // Keep the expanded layout in embedded browsers that deny native fullscreen.
      })
    }
  }

  useEffect(() => {
    const controller = new AbortController()
    fetch('/api/charts', { signal: controller.signal })
      .then(response => response.json())
      .then(data => {
        const { charts, default_scoring, default_choreo } = data
        setSongs(previous => [...previous, ...(data.songs || []).filter(item =>
          !previous.some(existing => existing.key === item.key))])
        setCatalog({ ...data,
          default_scoring: charts.includes(default_scoring) ? default_scoring : charts[0],
          default_choreo: charts.includes(default_choreo) ? default_choreo : charts[0] })
      })
      .catch(error => {
        if (error.name !== 'AbortError') setCatalog({ charts: [], chart_meta: {} })
      })
    return () => controller.abort()
  }, [])

  const localUrl = upload?.file && upload.url
  useEffect(() => () => { if (localUrl) URL.revokeObjectURL(localUrl) }, [localUrl])

  function selectSong(item) {
    player.reset()
    setUpload(item)
    setMode(item ? 'auto' : 'manual')
    setCoach(false)
  }

  useEffect(() => {
    const listener = () => setFullscreen(!!document.fullscreenElement)
    document.addEventListener('fullscreenchange', listener)
    return () => document.removeEventListener('fullscreenchange', listener)
  }, [])

  useEffect(() => {
    function keyboard(e) {
      if (dialog.current.open || e.altKey || e.ctrlKey || e.metaKey || e.repeat) return
      if (e.target.matches('input,select') && e.code !== 'Space') return
      if (e.code === 'Space' && !e.target.matches('button') && ready) player.toggle()
      else if (e.code === 'KeyM') player.toggleMute()
      else if (e.code === 'KeyR') player.reset()
      else if (e.code === 'KeyF') expand()
      else if (e.code === 'Escape' && fullscreen && !document.fullscreenElement) setFullscreen(false)
      else return
      e.preventDefault()
    }
    document.addEventListener('keydown', keyboard)
    return () => document.removeEventListener('keydown', keyboard)
  })

  const start = <button className="start" onClick={player.toggle} disabled={!ready}>
    <Play fill="currentColor" />{finished ? 'Dance again' : paused ? 'Resume' :
      mode === 'practice' || (upload && (analysis.error || chart?.error)) ? 'Practice' : 'Start dancing'}
  </button>
  return <main className={phase + (upload ? ' uploaded' : '') + (fullscreen ? ' expanded' : '')}>
    <section className="stage" aria-label="Dance stage">
      <video key={src} {...player.videoProps}
        className={hasVideo && (idle ? upload : !showCoach) ? 'visible' : ''} />
      {idle && upload && coverFrame && <img className="still" src={coverFrame} alt="" />}
      {!idle && showCoach && <div className="guide">
        {current ? <Pose move={current} aspect={aspect} /> : 'Get ready'}
      </div>}
    </section>

    <header>
      {idle && <div className="brand">Groove<Star fill="currentColor" strokeWidth={0} /></div>}
      {playing && scored && <Score frame={tracking.frame} time={time} />}
      <div className="tools">
        <input type="file" accept="video/*" ref={file} hidden onChange={e => {
          const blob = e.target.files[0]
          if (blob) selectSong({ url: URL.createObjectURL(blob), file: blob, title: blob.name.replace(/\.[^.]+$/, '') })
          e.target.value = ''
        }} />
        {idle && <button className="outline upload" onClick={() => file.current.click()}><Upload />Upload video</button>}
        {playing && <IconButton label="Pause" onClick={player.toggle}><Pause fill="currentColor" /></IconButton>}
        {(playing || phase === 'countdown') && <IconButton label="Back to song" onClick={player.reset}><X /></IconButton>}
        <IconButton label="Settings" onClick={openSettings}><Settings /></IconButton>
        <IconButton label={fullscreen ? 'Exit fullscreen' : 'Fullscreen'} onClick={expand}>
          {fullscreen ? <Minimize /> : <Maximize />}
        </IconButton>
      </div>
    </header>

    {idle && <section className="song">
      <h1 title={title} className={title.length > 4 ? 'long' : ''}>{title}</h1>
      <SongInfo bpm={mode === 'manual' ? song?.bpm : null} length={length} groups={groups} />
      {generating && !player.failed ? <div className="analysis" role="status">
        <strong>Mapping your moves <span>{analysis.progress ?? 0}%</span></strong>
        <progress max="100" value={analysis.progress ?? 0} />
        <button onClick={() => setMode('practice')}>Skip and practice</button>
      </div> : start}
      <CameraButton camera={camera} />
      {error && <div className="notice" role="status">{error}
        {mode === 'auto' && analysis.error && !player.failed &&
          <button onClick={() => setUpload({ ...upload })}>Retry</button>}
      </div>}
    </section>}

    {idle && <SongLibrary chartTitle={song?.title} songs={songs} selected={upload}
      onSelect={selectSong} onUpload={() => file.current.click()} />}
    {playing && <Runway groups={groups} poses={poses} aspect={aspect} time={time} />}
    <Camera camera={camera} tracking={tracking} />
    {phase === 'countdown' && <div className="overlay countdown"><strong key={player.count}>{player.count}</strong>
      <button className="outline" onClick={player.reset}>Cancel</button>
    </div>}
    {(paused || finished) && <section className="overlay">
      {finished ? <Results groups={groups} frame={tracking.frame} scored={scored} /> :
        <h2>{player.blocked ? 'Resume to play' : 'Paused'}</h2>}
      {start}
      <button className="outline" onClick={player.reset}><RotateCcw />Back to song</button>
      {paused && <CameraButton camera={camera} />}
    </section>}

    <footer>
      {(playing || paused) && <div className="timeline">
        <span>{formatTime(time)}</span>
        <input type="range" aria-label="Video position" title="Seek and reset score" min="0"
          max={length} step="0.01" value={time}
          style={{ '--fill': (length ? 100 * time / length : 0) + '%' }}
          onChange={event => player.seek(+event.target.value)} />
        <span>{formatTime(length)}</span>
      </div>}
      <Volume player={player} />
    </footer>

    <dialog ref={dialog} aria-labelledby="settings-heading">
      <div className="dialog-heading"><h2 id="settings-heading">Settings</h2>
        <IconButton label="Close settings" onClick={() => dialog.current.close()}><X /></IconButton></div>
      {upload && <>
        <div className="source"><strong>{upload.title}</strong>
          <button onClick={() => selectSong(null)}>Use chart video</button></div>
        <label className="select">Choreography
          <select value={mode} onChange={e => { player.reset(); setMode(e.target.value) }}>
            <option value="auto">Automatic</option>
            <option value="manual" disabled={!scoring}>Saved charts</option>
            <option value="practice">Practice only</option>
          </select>
        </label>
        {mode === 'auto' && groups.length > 0 &&
          <a href={'/api/routine/' + key} download={upload.title + '.json'}>Download choreography chart</a>}
        <p>Automatic mode tracks one dancer on your local server. Completed videos and charts stay in My songs on this server.</p>
      </>}
      {mode === 'manual' && catalog?.charts.length > 0 && ['display','scoring'].map(k => <label className="select" key={k}>
        {k === 'display' ? 'Display chart' : 'Scoring chart'}
        <select value={k === 'display' ? display : scoring} onChange={e => {
          player.reset()
          setSelection({ scoring, display, [k]: e.target.value })
        }}>{catalog.charts.map(name => <option key={name}>{name}</option>)}</select>
      </label>)}
      {mode !== 'practice' && <label><input type="checkbox" checked={coach}
        onChange={e => setCoach(e.target.checked)} /> Show pose guide in place of video</label>}
      <label><input type="checkbox" checked={countIn} onChange={e => setCountIn(e.target.checked)} /> Three-second countdown</label>
      <p>Mirror the dancer. The cyan bar shows how closely your pose matches. Each full move earns a rating, and gold moves count double. Seeking resets your score.</p>
      <p>Space to play or pause · M to mute · R to reset · F for fullscreen</p>
      <button className="start" onClick={() => dialog.current.close()}><Check /> Done</button>
    </dialog>
  </main>
}
