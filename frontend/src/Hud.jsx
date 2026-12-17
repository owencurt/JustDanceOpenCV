import { AudioLines, Clock3, Footprints, Star, Video, VideoOff, Volume2, VolumeX } from 'lucide-react'
import { formatTime, guideAt, nextIndex } from './charts'
import { Pose, Skeleton } from './Poses'

export function IconButton({ label, children, ...props }) {
  return <button type="button" className="icon" aria-label={label} title={label} {...props}>{children}</button>
}

export function CameraButton({ camera }) {
  const live = camera.status === 'on'
  const Icon = live ? VideoOff : Video
  return <button className="outline camera-button" disabled={camera.status === 'asking'}
    onClick={live ? camera.disable : camera.enable}>
    <Icon />{live ? 'Turn off camera' : camera.status === 'asking' ? 'Waiting for access…' :
      camera.status === 'blocked' ? 'Retry camera' : 'Enable camera'}
  </button>
}

export function Camera({ camera, tracking }) {
  return <section aria-label="Your camera" className="camera" hidden={camera.status !== 'on'}
    style={{ aspectRatio: camera.ratio }}>
    <video ref={camera.video} muted playsInline />
    <Skeleton landmarks={tracking.frame.pose_landmarks} />
    {tracking.connection === 'failed'
      ? <button className="tracking" onClick={tracking.reconnect}>Retry tracking</button>
      : <span className="tracking">
        {tracking.connection === 'offline' ? 'Preview' : tracking.connection === 'connecting' ? 'Connecting…' :
          tracking.frame.pose_landmarks ? 'Tracking' : 'Step into view'}
      </span>}
  </section>
}

export function Volume({ player }) {
  return <div className="volume">
    <IconButton label={player.volume ? 'Mute' : 'Unmute'} onClick={player.toggleMute} disabled={!player.hasVideo}>
      {player.volume ? <Volume2 /> : <VolumeX />}
    </IconButton>
    <input type="range" aria-label="Volume" min="0" max="1" step="0.01" value={player.volume}
      style={{ '--fill': player.volume * 100 + '%' }} disabled={!player.hasVideo}
      onChange={event => player.changeVolume(+event.target.value)} />
  </div>
}

export function SongInfo({ bpm, length, groups }) {
  return <div className="info">
    <span><Clock3 />{formatTime(length)}</span>
    {bpm > 0 && <span><AudioLines />{bpm} BPM</span>}
    {groups.length > 0 && <span><Footprints fill="currentColor" />{groups.length} {groups.length === 1 ? 'move' : 'moves'}</span>}
  </div>
}

export function Runway({ groups, poses, aspect, time }) {
  const ms = time * 1000
  const index = nextIndex(groups, ms)
  const previous = groups[index - 1]
  const current = previous && ms < previous.end_ms ? previous : null
  const next = groups[index]
  if (!current && !next) return null

  // Demonstrate each upcoming phrase over the current beat cycle. During an
  // intro or a break, loop at the next move's own tempo until it arrives.
  const cycle = current || next
  const duration = cycle.end_ms - cycle.start_ms
  const progress = ((ms - cycle.start_ms) % duration + duration) % duration / duration
  const distance = next ? next.start_ms - ms : Infinity
  const slide = Math.max(0, 1 - distance / 260)
  const steps = current ? [current] : []
  if (distance < 5500) steps.push(...groups.slice(index, index + 2))

  return <div className="runway" aria-label="Dance moves">
    <div className="track">
      <div className={'hit-zone' + (current ? ' active' : '')} aria-hidden="true">
        {current && <i key={current.start_ms} />}
        <span>{current ? 'NOW' : 'READY'}</span>
      </div>
      {next && distance < 5500 && <span className="up-next">Up next</span>}
      {steps.map((move, i) => {
        const active = move === current
        const slot = active ? 0 : i + (current ? 0 : 1)
        const position = active ? 15 : 15 + (slot - slide) * 33
        const preview = move.start_ms + progress * (move.end_ms - move.start_ms)
        const pose = guideAt(poses, active ? ms : preview, aspect)
        const label = active ? 'Current move' : 'Upcoming move'
        return <div key={move.start_ms}
          className={['step', move.bonus && 'bonus', active && 'current-step'].filter(Boolean).join(' ')}
          style={{ left: position + '%', opacity: active ? 1 - slide : undefined }}
          aria-label={move.bonus ? label + ', double points' : label}>
          {pose && <Pose move={pose} aspect={aspect} />}
          {move.bonus && <b>×2</b>}
        </div>
      })}
    </div>
  </div>
}

function Stars({ points }) {
  const stars = Math.min(5, Math.floor(points / 2000))
  return <div className="stars" aria-label={stars + ' of 5 stars'}>
    {[1, 2, 3, 4, 5].map(n => <Star key={n} className={n <= stars ? 'lit' : ''} />)}
  </div>
}

export function Score({ frame, time }) {
  const { feedback, total_points: points, streak } = frame
  return <div className="score">
    <Stars points={points} />
    <strong>{points.toLocaleString()} <small>pts</small></strong>
    {frame.form != null && <div className="form-meter" role="meter" aria-label="Live pose match"
      aria-valuemin={0} aria-valuemax={100} aria-valuenow={frame.form}>
      <i style={{ width: frame.form + '%' }} />
    </div>}
    {streak >= 3 && <span>{streak} in a row</span>}
    {feedback && feedback.show_until_ms >= time * 1000 &&
      <div key={feedback.show_until_ms} className={'verdict ' + feedback.tier}>
        {feedback.tier === 'miss' ? 'Miss' : feedback.tier + '!'}
        {feedback.move_score > 0 && <small>+{feedback.move_score} {feedback.bonus && '★'}</small>}
      </div>}
  </div>
}

export function Results({ frame, groups, scored }) {
  return <div className="results">
    <h2>{scored ? 'Your score' : 'Dance complete!'}</h2>
    {scored && <>
      <Stars points={frame.total_points} />
      <strong>{frame.total_points.toLocaleString()} pts</strong>
      <p>{frame.hits || 0}/{groups.length} moves · {frame.perfect || 0} perfect · Best streak {frame.best_streak || 0}</p>
    </>}
  </div>
}
