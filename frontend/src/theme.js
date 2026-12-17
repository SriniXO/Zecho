// Light / dark theme. The choice is saved in localStorage; with no saved choice the page follows the
// system setting. index.html sets data-theme before the first paint, so the page never flashes light.
import { useEffect, useState } from 'react'

const KEY = 'zecho-theme'

function initial() {
  const saved = localStorage.getItem(KEY)
  if (saved === 'light' || saved === 'dark') return saved
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
}

export function useTheme() {
  const [theme, setTheme] = useState(initial)
  useEffect(() => {
    document.documentElement.dataset.theme = theme
  }, [theme])
  function toggle() {
    const next = theme === 'dark' ? 'light' : 'dark'
    localStorage.setItem(KEY, next)
    setTheme(next)
  }
  return { theme, toggle }
}
