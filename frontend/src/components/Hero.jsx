import { useEffect, useRef } from 'react'
import './Hero.css'

// Full-screen coin photo fixed behind the whole app, plus the hero text.
// The dashboard cards float above it as frosted-glass widgets (styles.css).
// Effects (transform/opacity only):
// - on load: the photo zooms 1.1 -> 1.0 and fades from black-and-white to colour
// - on scroll: the photo drifts up much slower than the page (parallax)
// - the kicker, heading and caption fade + slide up, staggered
// Reduced motion: no animation, full-colour photo.
export default function Hero() {
  const mediaRef = useRef(null)
  const colorRef = useRef(null)
  const textRef = useRef(null)

  useEffect(() => {
    const media = mediaRef.current
    const color = colorRef.current
    const reveals = textRef.current.querySelectorAll('.hero-reveal')

    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      reveals.forEach((el) => el.classList.add('is-visible'))
      return undefined
    }

    // Intro: zoom out + black-and-white -> colour, then reveal the text.
    let zoomed = false
    const frame = requestAnimationFrame(() => requestAnimationFrame(() => {
      zoomed = true
      color.style.opacity = '1'
      reveals.forEach((el) => el.classList.add('is-visible'))
      update()
    }))
    media.style.transition = 'transform 1.8s cubic-bezier(0.22, 1, 0.36, 1)'
    // Drop the transition afterwards so the parallax tracks the scroll exactly.
    const timer = setTimeout(() => { media.style.transition = '' }, 1900)

    let ticking = false
    function update() {
      ticking = false
      const vh = window.innerHeight
      const mobile = window.innerWidth <= 700
      // Drift up at a small fraction of the scroll, capped inside the bleed area.
      const y = -Math.min(window.scrollY * (mobile ? 0.03 : 0.06), vh * (mobile ? 0.04 : 0.07))
      const scale = zoomed ? 1 : 1.1
      media.style.transform = `translate3d(0, ${y.toFixed(1)}px, 0) scale(${scale})`
    }
    const onScroll = () => { if (!ticking) { ticking = true; requestAnimationFrame(update) } }
    window.addEventListener('scroll', onScroll, { passive: true })
    window.addEventListener('resize', onScroll, { passive: true })
    update()

    return () => {
      cancelAnimationFrame(frame)
      clearTimeout(timer)
      window.removeEventListener('scroll', onScroll)
      window.removeEventListener('resize', onScroll)
    }
  }, [])

  return (
    <>
      {/* Fixed background for the whole app */}
      <div className="bgphoto" aria-hidden="true">
        <div ref={mediaRef} className="bgphoto__media">
          <picture>
            <source srcSet="/images/hero-money.webp" type="image/webp" />
            <img className="bgphoto__img bgphoto__img--mono" src="/images/hero-money.jpg" alt=""
              width="1440" height="900" loading="eager" fetchpriority="high" decoding="async" />
          </picture>
          <picture>
            <source srcSet="/images/hero-money.webp" type="image/webp" />
            <img ref={colorRef} className="bgphoto__img bgphoto__img--color" src="/images/hero-money.jpg" alt=""
              width="1440" height="900" loading="eager" decoding="async" />
          </picture>
        </div>
        <div className="bgphoto__overlay" />
      </div>

      {/* Hero text, floating over the photo */}
      <section ref={textRef} className="hero" aria-labelledby="hero-heading">
        <p className="hero__kicker hero-reveal" style={{ '--d': '300ms' }}>
          <span className="hero__rule" aria-hidden="true" />AI budgeting · SDG 1 &amp; 8
        </p>
        <h2 id="hero-heading" className="hero__heading hero-reveal" style={{ '--d': '420ms' }}>
          Every pound, understood
        </h2>
        <p className="hero__text hero-reveal" style={{ '--d': '560ms' }}>
          Smart Money Planner reads each bank payment the moment it happens. A deep learning model
          sorts it into one of eight spending categories, then tells you straight away whether
          you’re on track, where your month is heading, and how much is safe to spend today.
        </p>
      </section>

      <p className="bgphoto__credit">
        Photo: Ikrash Muhammad on{' '}
        <a href="https://unsplash.com/s/photos/money-dark-background" target="_blank" rel="noopener">Unsplash</a>
      </p>
    </>
  )
}
