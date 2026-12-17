import { useEffect, useRef, useState } from 'react'

export function useCamera() {
  const video = useRef(null)
  const [ratio, setRatio] = useState(16 / 9)
  const [status, setStatus] = useState('off')
  function disable() {
    const camera = video.current
    camera.srcObject?.getTracks().forEach(track => track.stop())
    camera.srcObject = null
    setStatus('off')
  }
  async function enable() {
    setStatus('asking')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 1280, height: 720, facingMode: 'user' }, audio: false,
      })
      if (!video.current) {
        stream.getTracks().forEach(track => track.stop())
        return
      }
      video.current.srcObject = stream
      stream.getVideoTracks()[0].onended = disable
      await video.current.play()
      setRatio(video.current.videoWidth / video.current.videoHeight)
      setStatus('on')
    } catch {
      if (video.current) {
        disable()
        setStatus('blocked')
      }
    }
  }
  useEffect(() => {
    const camera = video.current
    return () => camera.srcObject?.getTracks().forEach(track => track.stop())
  }, [])
  return { video, status, enable, disable, ratio }
}

const empty = { total_points: 0 }

export function useScoring(camera, scoring, display, getTime, phase, round) {
  const [frame, setFrame] = useState(empty)
  const [connection, setConnection] = useState('offline')
  const [attempt, retry] = useState(0)
  const socket = useRef(null)
  const ready = camera.status === 'on' && !!scoring
  const video = camera.video

  useEffect(() => {
    setFrame(empty)
    if (!ready) {
      setConnection('offline')
      return
    }
    setConnection('connecting')
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws'
    const ws = new WebSocket(`${scheme}://${location.host}/ws/game`)
    socket.current = ws
    let busy = false
    let initialized = false
    ws.onopen = () => ws.send(JSON.stringify({ scoring_chart: scoring, choreo_chart: display, clock: 'media', grouped: true }))
    ws.onmessage = event => {
      const result = JSON.parse(event.data)
      if (result.type === 'ready') {
        initialized = true
        setConnection('online')
      } else if (result.type === 'frame_result') {
        busy = false
        setFrame(result)
      } else if (result.type === 'ack' && result.action === 'finish') {
        setFrame(prev => ({ ...prev, ...result, feedback: null }))
      }
    }
    ws.onclose = () => setConnection('failed')
    const capture = document.createElement('canvas')
    const ctx = capture.getContext('2d')
    const source = video.current
    let lastCapture = -Infinity
    function captureFrame(now) {
      if (!initialized || busy || ws.readyState !== WebSocket.OPEN || source.readyState < 2) return
      if (now - lastCapture < 30 || !source.videoWidth) return
      lastCapture = now
      const media_ms = Math.round(getTime() * 1000)
      const height = Math.round(640 * source.videoHeight / source.videoWidth)
      if (capture.height !== height || capture.width !== 640) {
        capture.width = 640
        capture.height = height
      }
      ctx.drawImage(source, 0, 0, capture.width, height)
      const image_b64 = capture.toDataURL('image/jpeg', 0.8).split(',')[1]
      ws.send(JSON.stringify({ type: 'frame', image_b64, media_ms }))
      busy = true
    }
    // Sample new camera images as they arrive. Keep at most one detection in flight.
    let pending
    function nextFrame(now) {
      captureFrame(now)
      pending = source.requestVideoFrameCallback(nextFrame)
    }
    if (source.requestVideoFrameCallback) pending = source.requestVideoFrameCallback(nextFrame)
    else pending = setInterval(() => captureFrame(performance.now()), 40)
    return () => {
      if (source.requestVideoFrameCallback) source.cancelVideoFrameCallback(pending)
      else clearInterval(pending)
      ws.onclose = ws.onmessage = ws.onopen = null
      ws.close()
      socket.current = null
    }
  }, [ready, scoring, display, video, getTime, attempt])

  const previous = useRef({})
  useEffect(() => {
    const ws = socket.current
    const prev = previous.current
    const fresh = prev.ws !== ws || prev.round !== round
    if (fresh) setFrame(empty)
    if (connection !== 'online' || ws?.readyState !== WebSocket.OPEN) return
    const command = action => ws.send(JSON.stringify({ type: 'command', action, media_ms: Math.round(getTime() * 1000) }))
    if (fresh) command('reset')
    if (phase === 'playing') command(!fresh && prev.phase === 'paused' ? 'resume' : 'start')
    if (phase === 'paused') {
      if (fresh) command('start')
      command('pause')
    }
    if (phase === 'finished') command('finish')
    previous.current = { ws, round, phase }
  }, [phase, round, connection])
  return { frame, connection, reconnect: () => retry(n => n + 1) }
}
