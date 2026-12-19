import { useState } from 'react'

export default function ProductCard({ item, rating, onRate }) {
  const [imgError, setImgError] = useState(false)
  const [hovered, setHovered] = useState(false)

  const score = Math.round(item.similarity * 100)
  const isMyntra = item.product_url?.includes('myntra.com')
  const detail = [item.colour, item.article_type].filter(Boolean).join(' · ')

  return (
    <div
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      className="group relative flex flex-col rounded-2xl overflow-hidden bg-[#111] border border-white/5 hover:border-white/15 transition-all duration-300 hover:-translate-y-1 hover:shadow-2xl hover:shadow-black/50"
    >
      {/* image */}
      <div className="relative overflow-hidden bg-white aspect-[3/4]">
        {!imgError ? (
          <img
            src={item.image_url}
            alt={item.name}
            loading="lazy"
            className="w-full h-full object-contain transition-transform duration-500 group-hover:scale-105"
            onError={() => setImgError(true)}
          />
        ) : (
          <div className="w-full h-full flex items-center justify-center text-5xl opacity-10 bg-[#1a1a1a]">
            {categoryEmoji(item.category)}
          </div>
        )}

        {/* score badge */}
        <div className="absolute top-3 right-3">
          <span className={`
            text-xs font-bold px-2.5 py-1 rounded-full backdrop-blur-sm
            ${score >= 85 ? 'bg-emerald-500/80 text-white border border-emerald-400/40'
            : score >= 70 ? 'bg-amber-500/80 text-white border border-amber-400/40'
            : 'bg-black/60 text-white/80 border border-white/10'}
          `} title="Cosine similarity of the learned embeddings">
            {score}%
          </span>
        </div>

        {/* category pill */}
        <div className="absolute top-3 left-3">
          <span className="text-xs px-2.5 py-1 rounded-full bg-black/60 backdrop-blur-sm text-white/80 border border-white/10 capitalize">
            {item.category}
          </span>
        </div>

        {/* hover overlay with buy button */}
        {item.product_url && (
          <div className={`
            absolute inset-0 flex items-end p-3 transition-all duration-300
            bg-gradient-to-t from-black/80 via-black/20 to-transparent
            ${hovered ? 'opacity-100' : 'opacity-0'}
          `}>
            <a
              href={item.product_url}
              target="_blank"
              rel="noopener noreferrer"
              onClick={(e) => e.stopPropagation()}
              className="w-full text-center text-sm font-semibold text-black bg-white hover:bg-white/90 rounded-xl py-2.5 transition-colors"
            >
              {isMyntra ? 'View on Myntra →' : 'View product →'}
            </a>
          </div>
        )}
      </div>

      {/* info */}
      <div className="p-3 flex flex-col gap-1 flex-1">
        {item.brand && (
          <p className="text-xs text-white/35 uppercase tracking-widest font-medium">{item.brand}</p>
        )}
        <p className="text-sm text-white/80 font-medium leading-snug line-clamp-2">{item.name}</p>
        {detail && !item.brand && <p className="text-xs text-white/30">{detail}</p>}
        <div className="flex items-center justify-between mt-auto pt-1">
          {item.price != null
            ? <p className="text-sm font-bold text-white">₹{item.price.toLocaleString('en-IN')}</p>
            : <span />}
          {onRate && (
            <div className="flex gap-1" role="group" aria-label="Was this a good match?">
              <RateButton on={rating === 1} onClick={() => onRate(1)} label="Good match">
                <path d="M7 10v11H3V10h4zm2 11h8.6a2 2 0 0 0 2-1.6l1.3-7A2 2 0 0 0 18.9 10H14V5a2 2 0 0 0-2-2l-3 7v11z" />
              </RateButton>
              <RateButton on={rating === -1} onClick={() => onRate(-1)} label="Bad match" down>
                <path d="M17 14V3h4v11h-4zm-2-11H6.4a2 2 0 0 0-2 1.6l-1.3 7A2 2 0 0 0 5.1 14H10v5a2 2 0 0 0 2 2l3-7V3z" />
              </RateButton>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

function RateButton({ on, onClick, label, down, children }) {
  return (
    <button
      type="button"
      onClick={onClick}
      title={label}
      aria-label={label}
      aria-pressed={on}
      className={`w-7 h-7 rounded-lg flex items-center justify-center transition-all border ${
        on
          ? down ? 'bg-red-500/20 border-red-500/40 text-red-400' : 'bg-emerald-500/20 border-emerald-500/40 text-emerald-400'
          : 'border-white/5 text-white/25 hover:text-white/70 hover:bg-white/5'
      }`}
    >
      <svg viewBox="0 0 24 24" className="w-3.5 h-3.5" fill="currentColor">{children}</svg>
    </button>
  )
}

function categoryEmoji(cat) {
  const map = { topwear: '👕', bottomwear: '👖', footwear: '👟', eyewear: '🕶️', handbag: '👜' }
  return map[cat?.toLowerCase()] ?? '👗'
}
