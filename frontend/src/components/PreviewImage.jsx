// The uploaded photo with a box drawn over every detected garment.
// Boxes come back from the API normalised to 0-1, so they scale with the image.
export default function PreviewImage({ src, items = [], active, onSelect }) {
  const boxes = items.filter((it) => it.source === 'detector')
  return (
    <div className="relative rounded-2xl overflow-hidden border border-white/8 shadow-2xl shadow-black/60 inline-block">
      <img src={src} alt="Uploaded outfit" className="max-h-80 max-w-[260px] object-contain block" />
      {boxes.map((it) => {
        const [x1, y1, x2, y2] = it.box
        const on = active === it.det_idx
        return (
          <button
            key={it.det_idx}
            type="button"
            onMouseEnter={() => onSelect?.(it.det_idx)}
            onMouseLeave={() => onSelect?.(null)}
            onClick={() => document.getElementById(`det-${it.det_idx}`)?.scrollIntoView({ behavior: 'smooth' })}
            className={`absolute rounded-md transition-all duration-200 border-2 ${
              on ? 'border-emerald-400 bg-emerald-400/10' : 'border-white/70 hover:border-white'
            }`}
            style={{ left: `${x1 * 100}%`, top: `${y1 * 100}%`, width: `${(x2 - x1) * 100}%`, height: `${(y2 - y1) * 100}%` }}
            aria-label={`${it.category} detection`}
          >
            <span className={`absolute -top-px -left-px text-[10px] font-semibold px-1.5 py-0.5 rounded-br-md capitalize ${
              on ? 'bg-emerald-400 text-black' : 'bg-white text-black'
            }`}>
              {it.category}
            </span>
          </button>
        )
      })}
    </div>
  )
}
