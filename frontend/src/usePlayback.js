import { useCallback, useEffect, useRef, useState } from 'react'

// A file's own playback clock includes buffering, OS interruptions and seeks.
// Only charts without playable media need an elapsed-time fallback.
export function usePlayback(src, chartLength, upload, countIn) {
  const video = useRef(null)
  const silent = useRef({ offset: 0, started: null })
  const [phase, setPhase] = useState('idle')
  const [round, setRound] = useState(0)
  const [time, setTime] = useState(0)
  const [duration, setDuration] = useState(0)
  const [count, setCount] = useState(0)
  const [failed, setFailed] = useState(false)
  const [blocked, setBlocked] = useState(false)
  const [volume, setVolume] = useState(0.8)
  const [muted, setMuted] = useState(false)
  const hasVideo = !!src && !failed
  const length = hasVideo ? duration : upload ? 0 : chartLength
  const getTime = useCallback(() => {
    if (hasVideo) return video.current?.currentTime || 0
    const { started, offset } = silent.current
    return offset + (started == null ? 0 : (performance.now() - started) / 1000)
  }, [hasVideo])

  useEffect(() => {
    video.current.volume = volume
  }, [volume, src])

  function reset() {
    video.current.pause()
    if (video.current.readyState) video.current.currentTime = 0
    silent.current = { offset: 0, started: null }
    setTime(0)
    setBlocked(false)
    setPhase('idle')
    setRound(n => n + 1)
  }

  useEffect(() => {
    setDuration(0)
    setFailed(false)
    reset()
  }, [src])

  function seek(seconds) {
    if (hasVideo) video.current.currentTime = seconds
    silent.current = { offset: seconds, started: phase === 'playing' ? performance.now() : null }
    setTime(seconds)
    if (phase !== 'playing') setPhase('paused')
    setRound(n => n + 1)
  }

  const play = useCallback(() => {
    setBlocked(false)
    if (hasVideo) {
      const media = video.current
      media.play().catch(error => {
        if (media !== video.current || error.name === 'AbortError') return
        setBlocked(true)
        setPhase('paused')
      })
    } else {
      silent.current.started = performance.now()
    }
    setPhase('playing')
  }, [hasVideo])

  function toggle() {
    if (!length) return
    if (phase === 'countdown') return reset()
    if (phase === 'playing') {
      silent.current = { offset: getTime(), started: null }
      video.current.pause()
      setPhase('paused')
      return
    }
    if (phase === 'finished') reset()
    if (phase !== 'paused' && countIn) {
      setCount(3)
      setPhase('countdown')
    } else play()
  }

  useEffect(() => {
    if (phase !== 'countdown') return
    const end = performance.now() + 3000
    const timer = setInterval(() => {
      const left = Math.ceil((end - performance.now()) / 1000)
      if (left > 0) setCount(left)
      else {
        clearInterval(timer)
        play()
      }
    }, 50)
    return () => clearInterval(timer)
  }, [phase, play])

  useEffect(() => {
    if (phase !== 'playing') return
    let animation
    function tick() {
      const position = getTime()
      setTime(position)
      if (!hasVideo && position >= length) {
        silent.current = { offset: length, started: null }
        setTime(length)
        setPhase('finished')
        return
      }
      animation = requestAnimationFrame(tick)
    }
    animation = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(animation)
  }, [phase, getTime, hasVideo, length])

  const videoProps = {
    ref: video, src: src || undefined, playsInline: true, preload: 'auto', muted,
    onDurationChange: e => {
      const value = e.currentTarget.duration
      if (Number.isFinite(value)) setDuration(value)
    },
    onPause: e => {
      if (e.currentTarget.paused && !e.currentTarget.ended) {
        setPhase(prev => prev === 'playing' ? 'paused' : prev)
      }
    },
    onEnded: () => {
      setTime(length)
      setPhase('finished')
    },
    onError: () => {
      setFailed(true)
      reset()
    },
  }
  function changeVolume(value) {
    setVolume(value)
    setMuted(value === 0)
  }
  function toggleMute() {
    if (!volume) changeVolume(0.8)
    else setMuted(!muted)
  }
  return { phase, round, time, length, count, hasVideo, failed, blocked, getTime,
    videoProps, toggle, reset, seek, volume: muted ? 0 : volume, changeVolume, toggleMute }
}
