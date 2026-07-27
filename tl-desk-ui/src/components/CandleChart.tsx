import { useEffect, useRef } from "react"
import {
  createChart,
  CandlestickSeries,
  createSeriesMarkers,
  type IChartApi,
  type ISeriesApi,
  type CandlestickData,
  type Time,
  ColorType,
  CrosshairMode,
} from "lightweight-charts"

export type CandleBar = {
  t: string
  o: number
  h: number
  l: number
  c: number
  v?: number
}

export type TradeMarker = {
  time: string
  side: "buy" | "sell"
  text?: string
  price?: number
}

function toUnix(t: string): number {
  // OKX bars often "2024-01-01 12:00:00+00:00"
  const normalized = t.includes("T") ? t : t.replace(" ", "T")
  const ms = Date.parse(normalized)
  if (!Number.isFinite(ms)) return Math.floor(Date.now() / 1000)
  return Math.floor(ms / 1000)
}

export function CandleChart({
  bars,
  markers = [],
  height = 360,
  dark = false,
}: {
  bars: CandleBar[]
  markers?: TradeMarker[]
  height?: number
  dark?: boolean
}) {
  const ref = useRef<HTMLDivElement>(null)
  const chartRef = useRef<IChartApi | null>(null)
  const seriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null)
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const markersApiRef = useRef<any>(null)

  useEffect(() => {
    if (!ref.current) return
    const chart = createChart(ref.current, {
      height,
      layout: {
        background: { type: ColorType.Solid, color: dark ? "#141413" : "#fcfcfb" },
        textColor: dark ? "#c3c2b7" : "#52514e",
      },
      grid: {
        vertLines: { color: dark ? "#242422" : "#eeeae4" },
        horzLines: { color: dark ? "#242422" : "#eeeae4" },
      },
      crosshair: { mode: CrosshairMode.Normal },
      rightPriceScale: { borderColor: dark ? "#333" : "#e5e2dc" },
      timeScale: { borderColor: dark ? "#333" : "#e5e2dc", timeVisible: true, secondsVisible: false },
    })
    const series = chart.addSeries(CandlestickSeries, {
      upColor: "#1baf7a",
      downColor: "#e34948",
      borderUpColor: "#1baf7a",
      borderDownColor: "#e34948",
      wickUpColor: "#1baf7a",
      wickDownColor: "#e34948",
    })
    chartRef.current = chart
    seriesRef.current = series
    markersApiRef.current = createSeriesMarkers(series, [])

    const ro = new ResizeObserver(() => {
      if (ref.current) chart.applyOptions({ width: ref.current.clientWidth })
    })
    ro.observe(ref.current)
    return () => {
      ro.disconnect()
      chart.remove()
      chartRef.current = null
      seriesRef.current = null
      markersApiRef.current = null
    }
  }, [height, dark])

  useEffect(() => {
    const series = seriesRef.current
    const chart = chartRef.current
    if (!series || !chart) return
    const data: CandlestickData<Time>[] = []
    const seen = new Set<number>()
    for (const b of bars) {
      const time = toUnix(b.t) as Time
      const key = Number(time)
      if (seen.has(key)) continue
      seen.add(key)
      if (![b.o, b.h, b.l, b.c].every((x) => Number.isFinite(x) && x > 0)) continue
      data.push({ time, open: b.o, high: Math.max(b.h, b.o, b.c), low: Math.min(b.l, b.o, b.c), close: b.c })
    }
    data.sort((a, b) => Number(a.time) - Number(b.time))
    series.setData(data)

    const mks = markers
      .map((m) => {
        const time = toUnix(m.time) as Time
        const isBuy = m.side === "buy"
        return {
          time,
          position: (isBuy ? "belowBar" : "aboveBar") as "belowBar" | "aboveBar",
          color: isBuy ? "#2a78d6" : "#e34948",
          shape: (isBuy ? "arrowUp" : "arrowDown") as "arrowUp" | "arrowDown",
          text: m.text || (isBuy ? "买" : "卖"),
        }
      })
      .filter((m) => data.some((d) => Number(d.time) === Number(m.time)))
    markersApiRef.current?.setMarkers(mks)
    chart.timeScale().fitContent()
  }, [bars, markers])

  return <div ref={ref} className="w-full rounded-lg border" style={{ height }} />
}
