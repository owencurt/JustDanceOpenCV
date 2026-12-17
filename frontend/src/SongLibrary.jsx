import { useEffect, useRef, useState } from 'react'
import { Check, ChevronLeft, ChevronRight, Music, Upload } from 'lucide-react'
import { IconButton } from './Hud'
import disco from './assets/disco.jpg'

export function SongLibrary({ chartTitle, songs, selected, onSelect, onUpload }) {
  const rail = useRef(null)
  const [edges, setEdges] = useState({ start: true, end: true })
  useEffect(() => {
    const row = rail.current
    function measure() {
      const start = row.scrollLeft < 2
      const end = row.scrollLeft + row.clientWidth >= row.scrollWidth - 2
      setEdges(prev => prev.start === start && prev.end === end ? prev : { start, end })
    }
    const observer = new ResizeObserver(() => {
      measure()
      const active = row.querySelector('[aria-pressed=true]')
      if (active && (active.offsetLeft < row.scrollLeft ||
        active.offsetLeft + active.offsetWidth > row.scrollLeft + row.clientWidth)) {
        active.scrollIntoView({ block: 'nearest', inline: 'start' })
      }
    })
    observer.observe(row)
    row.addEventListener('scroll', measure)
    return () => {
      observer.disconnect()
      row.removeEventListener('scroll', measure)
    }
  }, [songs, chartTitle, selected])

  function scroll(direction) {
    const row = rail.current
    const step = row.children[1].offsetLeft - row.children[0].offsetLeft
    const page = Math.max(1, Math.floor(row.clientWidth / step))
    row.scrollBy({ left: direction * page * step })
  }

  function tile(item) {
    const active = item ? item.key === selected?.key : !selected
    const title = item ? item.title.replace(/_+/g, ' ') : chartTitle
    return <button key={item?.key ?? 'authored'} className="song-tile" aria-pressed={active}
      title={title} onClick={() => onSelect(item)}>
      <img className={item?.cover ? undefined : 'disco-cover'} src={item?.cover || disco} alt="" loading="lazy" />
      <span>{title}</span>
      {active && <Check aria-hidden="true" />}
    </button>
  }

  return <section className="library" aria-labelledby="library-heading">
    <div className="library-heading">
      <h2 id="library-heading"><Music fill="currentColor" />My songs</h2>
      {(!edges.start || !edges.end) && <>
        <IconButton label="Previous songs" disabled={edges.start} onClick={() => scroll(-1)}><ChevronLeft /></IconButton>
        <IconButton label="More songs" disabled={edges.end} onClick={() => scroll(1)}><ChevronRight /></IconButton>
      </>}
    </div>
    <div className="song-rail" ref={rail} onKeyDown={event => {
      if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return
      event.preventDefault()
      const next = event.key === 'ArrowLeft' ? event.target.previousElementSibling : event.target.nextElementSibling
      next?.focus()
    }}>
      {chartTitle && tile(null)}
      {songs.map(tile)}
      <button className="song-tile add-song" onClick={onUpload}><Upload />Upload video</button>
    </div>
  </section>
}
