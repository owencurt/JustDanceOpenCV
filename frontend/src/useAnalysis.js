import { useEffect, useState } from 'react'

export function useAnalysis(upload, enabled, onSaved) {
  const [result, setResult] = useState(null)
  useEffect(() => {
    if (!upload?.file || !enabled) {
      setResult(null)
      return
    }
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws'
    const socket = new WebSocket(`${scheme}://${location.host}/ws/analyze`)
    let done = false
    const fail = () => {
      if (!done) setResult({ upload, error: 'Analysis interrupted. Check the local server and retry.' })
    }
    setResult({ upload, progress: 0 })
    socket.onopen = async () => {
      socket.send(JSON.stringify({ title: upload.title, type: upload.file.type }))
      const chunk = 1024 * 1024
      for (let start = 0; start < upload.file.size; start += chunk) {
        while (socket.readyState === WebSocket.OPEN && socket.bufferedAmount > 4 * chunk) {
          await new Promise(resolve => setTimeout(resolve, 30))
        }
        if (socket.readyState !== WebSocket.OPEN) return
        socket.send(upload.file.slice(start, start + chunk))
      }
      socket.send(new Uint8Array())
    }
    socket.onmessage = event => {
      const update = JSON.parse(event.data)
      done = Boolean(update.key || update.error)
      if (update.song) onSaved(update.song)
      else setResult({ ...update, upload })
    }
    socket.onclose = fail
    return () => {
      socket.onmessage = socket.onclose = socket.onopen = null
      socket.close()
    }
  }, [upload, enabled, onSaved])
  return upload && result?.upload === upload ? result : {}
}

// Sample away from opening slates without ever moving the player's playhead.
export function useCoverFrame(upload, duration) {
  const [still, setStill] = useState(null)
  useEffect(() => {
    if (!upload || !duration) return
    const video = document.createElement('video')
    video.muted = true
    video.playsInline = true
    video.onloadedmetadata = () => { video.currentTime = duration * .31 }
    video.onseeked = () => {
      if (!video.videoWidth) return
      const canvas = document.createElement('canvas')
      const scale = Math.min(1, 1600 / Math.max(video.videoWidth, video.videoHeight))
      canvas.width = video.videoWidth * scale
      canvas.height = video.videoHeight * scale
      canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height)
      setStill({ url: upload.url, data: canvas.toDataURL('image/jpeg', .92) })
      video.removeAttribute('src')
      video.load()
    }
    video.src = upload.url
    return () => {
      video.onloadedmetadata = video.onseeked = null
      video.removeAttribute('src')
      video.load()
    }
  }, [upload, duration])
  return still?.url === upload?.url ? still?.data : null
}
