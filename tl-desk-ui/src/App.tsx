import { useEffect, useMemo, useState } from "react"
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts"
import {
  Activity,
  ArrowDownRight,
  ArrowUpRight,
  Banknote,
  CandlestickChart,
  CheckCircle2,
  CircleDollarSign,
  Clock3,
  Gauge,
  History,
  LayoutDashboard,
  Layers,
  ListOrdered,
  Lock,
  Radio,
  Shield,
  ShieldCheck,
  Sparkles,
  Table2,
  Target,
  TrendingUp,
  Waves,
  Wallet,
} from "lucide-react"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Separator } from "@/components/ui/separator"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { cn } from "@/lib/utils"
import { CandleChart, type TradeMarker } from "@/components/CandleChart"

type Ticket = {
  symbol: string
  symbol_short: string
  side: string
  action: string
  weight: number
  prev_weight: number
  delta_weight: number
  notional_usdt: number
  delta_notional_usdt: number
}

type PerSym = {
  symbol: string
  symbol_short: string
  total_pnl: number
  win_rate: number
  payoff_ratio: number
  profit_factor: number
  n_win: number
  n_loss: number
  avg_weight: number
  avg_abs_weight: number
}

type Trade = {
  time: string
  symbol_short: string
  action: string
  delta_w: number
  weight: number
  bar_pnl: number
}

type Dash = {
  title: string
  subtitle: string
  generated_at: string
  labels?: { agents: Record<string, string>; regimes: Record<string, string> }
  palette: { agents: Record<string, string> }
  symbols: string[]
  metrics: Record<string, number | string | Record<string, number>>
  equity: { t: string[]; v: number[] }
  step: {
    t: string[]
    returns: number[]
    turnover: number[]
    net: number[]
    gross: number[]
    regimes: string[]
  }
  agent_weights: { t: string[]; series: Record<string, number[]> }
  attribution_cum: { t: string[]; series: Record<string, number[]> }
  latest_weights: { symbols: string[]; weights: number[] }
  avg_agent_weights: Record<string, number>
  operations?: {
    as_of: string | null
    equity_usdt: number
    regime: string
    regime_zh: string
    allowed: boolean
    gross: number
    net: number
    agent_weights: Record<string, number>
    attribution: Record<string, number>
    tickets: Ticket[]
    summary: {
      n_long: number
      n_short: number
      n_rebalance: number
      long_notional: number
      short_notional: number
    }
  }
  action_log?: Array<{
    time: string
    regime: string
    gross: number
    net: number
    allowed: boolean
    status: string
    agent_weights: Record<string, number>
    attribution: Record<string, number>
  }>
  algorithm: Record<string, string | string[]>
  corr_matrix?: {
    symbols?: string[]
    corr?: number[][]
    clusters?: string[][]
    window?: number
  }
  profitability?: {
    verdict: string
    level: string
    detail: string
    total_return: number
    sharpe: number
    max_drawdown: number
    avg_turnover: number
    n_steps: number
    diagnosis?: string
  }
  research_baselines?: Array<{
    name: string
    total_return: number
    sharpe: number
    avg_turnover?: number
  }>
  research_cost_grid_best?: Record<string, number>
  panel_meta?: { T?: number; N?: number; F?: number }
  per_symbol?: PerSym[]
  trade_history?: Trade[]
  equity_kline?: Array<{ t: string; o: number; h: number; l: number; c: number }>
  pages?: string[]
}

const FALLBACK_COLORS: Record<string, string> = {
  momentum: "#2a78d6",
  mean_reversion: "#eb6834",
  quality: "#1baf7a",
  rl: "#4a3aa7",
  funding: "#eda100",
}

const AGENT_ZH: Record<string, string> = {
  momentum: "动量",
  mean_reversion: "均值回归",
  quality: "质量因子",
  rl: "强化学习",
  funding: "资金费率",
}

/** Active book — mirrors configs/agents.yaml + goal_factor_scan best (fee5/slip2). */
const STRATEGY_BOOK = {
  id: "ir_mom_24",
  name: "ir_mom_24",
  title: "TL Desk · ir_mom_24 截面中性",
  subtitle: "纯动量 · fee5/slip2 · α0.18 × gate0.20 · Live 24h",
  factor: "ir_mom_24",
  agents: ["momentum", "regime"] as const,
  agent_prior: { momentum: 1.0 } as Record<string, number>,
  rebalance_alpha: 0.18,
  min_rebalance_l1: 0.2,
  fee_bps: 5,
  slip_bps: 2,
  poll_seconds: 86400,
  enable_rl: false,
  enable_quality: false,
  enable_mean_reversion: false,
  oos_note: "goal scan OOS: Sharpe~6.5 · ret~10% · MDD~2.3% · TO~0.036",
}

type PageId = "overview" | "positions" | "symbols" | "history" | "research" | "live"

const NAV: { id: PageId; label: string; icon: React.ReactNode }[] = [
  { id: "overview", label: "总览", icon: <LayoutDashboard className="h-4 w-4" /> },
  { id: "positions", label: "持仓", icon: <ListOrdered className="h-4 w-4" /> },
  { id: "symbols", label: "分币种", icon: <Table2 className="h-4 w-4" /> },
  { id: "history", label: "历史", icon: <History className="h-4 w-4" /> },
  { id: "research", label: "研究", icon: <Layers className="h-4 w-4" /> },
  { id: "live", label: "模拟 Live", icon: <Radio className="h-4 w-4" /> },
]

function agentName(k: string, labels?: Record<string, string>) {
  return labels?.[k] || AGENT_ZH[k] || k
}
function fmtPct(x: number, digits = 2) {
  if (!Number.isFinite(x)) return "—"
  return `${(x * 100).toFixed(digits)}%`
}
function fmtNum(x: number, digits = 2) {
  if (!Number.isFinite(x)) return "—"
  return x.toFixed(digits)
}
function fmtMoney(x: number) {
  if (!Number.isFinite(x)) return "—"
  const sign = x < 0 ? "-" : ""
  return `${sign}$${Math.abs(x).toLocaleString("zh-CN", { maximumFractionDigits: 0 })}`
}
function shortTime(t: string) {
  if (!t) return ""
  const s = String(t)
  return s.length > 16 ? s.slice(5, 16).replace("T", " ") : s
}

function StatTile({
  label,
  value,
  hint,
  tone = "neutral",
}: {
  label: string
  value: string
  hint?: string
  tone?: "neutral" | "good" | "bad"
}) {
  return (
    <div className="group rounded-xl border bg-card/80 p-4 shadow-sm transition hover:-translate-y-0.5 hover:border-[color:var(--series-1)]/40 hover:shadow-md">
      <div className="text-[11px] uppercase tracking-[0.12em] text-muted-foreground">{label}</div>
      <div
        className={cn(
          "mt-2 text-2xl font-semibold tabular-nums tracking-tight transition group-hover:scale-[1.02]",
          tone === "good" && "text-[color:var(--series-3)]",
          tone === "bad" && "text-[color:var(--div-neg)]"
        )}
      >
        {value}
      </div>
      {hint ? <div className="mt-1 text-xs text-muted-foreground">{hint}</div> : null}
    </div>
  )
}

function ChartFrame({
  title,
  children,
  legend,
}: {
  title: string
  children: React.ReactNode
  legend?: React.ReactNode
}) {
  return (
    <div className="viz-root rounded-xl border p-4 transition hover:border-[color:var(--series-1)]/30">
      <div className="mb-3 flex items-end justify-between gap-3">
        <h3 className="text-sm font-medium text-[color:var(--ink-1)]">{title}</h3>
        {legend}
      </div>
      <div className="h-[260px] w-full">{children}</div>
    </div>
  )
}

const tipStyle = {
  background: "hsl(var(--card))",
  border: "1px solid hsl(var(--border))",
  borderRadius: 8,
  fontSize: 12,
  color: "hsl(var(--foreground))",
}

const API = "http://127.0.0.1:8787"

export default function App() {
  const [page, setPage] = useState<PageId>("overview")
  const [data, setData] = useState<Dash | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [theme, setTheme] = useState<"light" | "dark">("light")
  const [kline, setKline] = useState<Array<{ t: string; o: number; h: number; l: number; c: number; v?: number }>>([])
  const [klineSym, setKlineSym] = useState("BTC-USDT-SWAP")
  const [account, setAccount] = useState<{
    equity?: number
    free_usdt?: number
    used_usdt?: number
    unrealized_pnl?: number
    day_pnl?: number
    day_pnl_pct?: number
    day_start_equity?: number
    long_notional?: number
    short_notional?: number
    gross_notional?: number
    n_positions?: number
    positions?: Array<{
      okx_id: string
      symbol_short: string
      side: string
      contracts: number
      mark_price: number
      entry_price: number
      notional_usdt: number
      upl_usdt: number
      upl_pct: number
    }>
    positions_contracts?: Record<string, number>
    has_keys?: boolean
    demo?: boolean
    ts?: number
  } | null>(null)
  const [liveMsg, setLiveMsg] = useState<string>("")
  const [orderToast, setOrderToast] = useState<{
    ok: boolean
    status: string
    message: string
  } | null>(null)
  const [orderNotional, setOrderNotional] = useState(100)
  const [orderSide, setOrderSide] = useState<"buy" | "sell">("buy")
  const [loopOn, setLoopOn] = useState(false)
  const [loopInterval, setLoopInterval] = useState(86400) // default 24h rebalance
  const [system, setSystem] = useState<any>(null)
  const [autoConfirm, setAutoConfirm] = useState(false)
  const [retrainSteps, setRetrainSteps] = useState(50000)
  const [markers, setMarkers] = useState<TradeMarker[]>([])
  const [historyItems, setHistoryItems] = useState<Array<Record<string, unknown>>>([])
  const [audit, setAudit] = useState<{
    ok?: boolean
    version?: string
    generated_at?: string
    summary?: Record<string, number | string | boolean | null>
    windows?: Array<{
      fold: number
      start: number
      end: number
      n_steps: number
      total_return: number
      sharpe: number
      max_drawdown: number
      avg_turnover: number
    }>
    book_factor_ic?: Array<{
      factor: string
      blend_weight?: number
      mean_ic: number
      t_stat?: number
      hit_rate?: number
    }>
    blend_ic?: { factor: string; mean_ic: number; hit_rate?: number; n_components?: number } | null
    fold_primary_ic?: Array<{ fold: number; mean_ic: number; hit_rate?: number }>
    research_path_risk?: { max_drawdown_pct?: number; max_daily_loss_pct?: number; note?: string }
    pass_gate?: Record<string, boolean>
    hard_gates?: Record<string, boolean>
    aspirational_gates?: Record<string, boolean>
    all_gates_pass?: boolean
    aspirational_all_pass?: boolean
    message?: string
  } | null>(null)
  const [journalRows, setJournalRows] = useState<Array<Record<string, unknown>>>([])
  const [pkgVersion, setPkgVersion] = useState<string>("")
  const [auditRunning, setAuditRunning] = useState(false)
  const [researchBusy, setResearchBusy] = useState<string>("")
  const [researchMsg, setResearchMsg] = useState<string>("")

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark")
  }, [theme])

  useEffect(() => {
    const load = () => {
      fetch("/dashboard.json")
        .then((r) => {
          if (!r.ok) throw new Error(`dashboard.json ${r.status}`)
          return r.json()
        })
        .then(setData)
        .catch((e) => setErr(String(e)))
      fetch(`${API}/api/account`)
        .then((r) => (r.ok ? r.json() : null))
        .then((j) => j && setAccount(j))
        .catch(() => null)
      fetch(`${API}/api/system`)
        .then((r) => (r.ok ? r.json() : null))
        .then((j) => {
          if (!j) return
          setSystem(j)
          const poll = Number(j?.safety?.poll_seconds || j?.strategy?.poll_seconds || STRATEGY_BOOK.poll_seconds)
          if (Number.isFinite(poll) && poll >= 300) setLoopInterval(poll)
        })
        .catch(() => null)
      fetch(`${API}/api/history?limit=30`)
        .then((r) => (r.ok ? r.json() : null))
        .then((j) => j?.items && setHistoryItems(j.items))
        .catch(() => null)
      fetch(`${API}/api/loop/status`)
        .then((r) => (r.ok ? r.json() : null))
        .then((j) => j && setLoopOn(!!j.running))
        .catch(() => null)
      fetch(`${API}/api/audit`)
        .then((r) => (r.ok ? r.json() : null))
        .then((j) => j && setAudit(j))
        .catch(() => null)
      fetch(`${API}/api/journal?limit=20`)
        .then((r) => (r.ok ? r.json() : null))
        .then((j) => j?.rows && setJournalRows(j.rows))
        .catch(() => null)
      fetch(`${API}/api/version`)
        .then((r) => (r.ok ? r.json() : null))
        .then((j) => j?.version && setPkgVersion(String(j.version)))
        .catch(() => null)
    }
    load()
  }, [])

  // Research page: refresh audit/journal when opened
  useEffect(() => {
    if (page !== "research") return
    fetch(`${API}/api/audit`)
      .then((r) => (r.ok ? r.json() : null))
      .then((j) => {
        if (!j) return
        setAudit(j)
        if (j.job?.running) setAuditRunning(true)
      })
      .catch(() => null)
    fetch(`${API}/api/journal?limit=30`)
      .then((r) => (r.ok ? r.json() : null))
      .then((j) => j?.rows && setJournalRows(j.rows))
      .catch(() => null)
    fetch(`${API}/api/audit/status`)
      .then((r) => (r.ok ? r.json() : null))
      .then((j) => j && setAuditRunning(!!j.running))
      .catch(() => null)
  }, [page])

  // Poll audit job while running
  useEffect(() => {
    if (!auditRunning) return
    const tick = () => {
      fetch(`${API}/api/audit/status`)
        .then((r) => (r.ok ? r.json() : null))
        .then((j) => {
          if (!j) return
          if (j.running) {
            setAuditRunning(true)
            setResearchMsg("审计运行中…（多窗 OOS，约 1–3 分钟）")
            return
          }
          setAuditRunning(false)
          if (j.error) setResearchMsg(`审计失败: ${j.error}`)
          else setResearchMsg(j.all_gates_pass ? "审计完成 · 门禁通过" : "审计完成 · 查看门禁")
          fetch(`${API}/api/audit`)
            .then((r) => (r.ok ? r.json() : null))
            .then((a) => a && setAudit(a))
            .catch(() => null)
        })
        .catch(() => null)
    }
    tick()
    const id = window.setInterval(tick, 4000)
    return () => window.clearInterval(id)
  }, [auditRunning])

  useEffect(() => {
    const loadK = () => {
      fetch(`${API}/api/ohlcv?symbol=${encodeURIComponent(klineSym)}&limit=180`)
        .then((r) => (r.ok ? r.json() : null))
        .then((j) => {
          if (j?.bars) setKline(j.bars)
          else if (data?.equity_kline) setKline(data.equity_kline)
        })
        .catch(() => {
          if (data?.equity_kline) setKline(data.equity_kline)
        })
      fetch(`${API}/api/markers?symbol=${encodeURIComponent(klineSym)}&limit=80`)
        .then((r) => (r.ok ? r.json() : null))
        .then((j) => j?.markers && setMarkers(j.markers))
        .catch(() => null)
    }
    loadK()
    if (page === "live" && loopOn) {
      // chart refresh is independent of order cadence (order default 24h)
      const chartPoll = Math.min(60, Math.max(15, loopInterval > 300 ? 30 : loopInterval))
      const id = window.setInterval(loadK, chartPoll * 1000)
      return () => window.clearInterval(id)
    }
    return undefined
  }, [klineSym, data?.equity_kline, page, loopOn, loopInterval])

  // Live page: poll demo account PnL every 12s
  useEffect(() => {
    if (page !== "live") return
    const tick = () => {
      fetch(`${API}/api/account`)
        .then((r) => (r.ok ? r.json() : null))
        .then((j) => j && setAccount(j))
        .catch(() => null)
    }
    tick()
    const id = window.setInterval(tick, 12_000)
    return () => window.clearInterval(id)
  }, [page])

  const agentColors = data?.palette?.agents ?? FALLBACK_COLORS
  const agentLabels = data?.labels?.agents

  const equityRows = useMemo(() => {
    if (!data) return []
    return data.equity.v.map((v, i) => ({
      t: shortTime(data.equity.t[i] ?? String(i)),
      净值: v,
    }))
  }, [data])

  const agentRows = useMemo(() => {
    if (!data) return []
    const keys = Object.keys(data.agent_weights.series)
    return data.agent_weights.t.map((t, i) => {
      const row: Record<string, string | number> = { t: shortTime(t) }
      keys.forEach((k) => {
        row[agentName(k, agentLabels)] = data.agent_weights.series[k][i] ?? 0
      })
      return row
    })
  }, [data, agentLabels])

  const weightBars = useMemo(() => {
    if (!data) return []
    return data.latest_weights.symbols.map((s, i) => ({
      币种: s.replace("-USDT-SWAP", "").replace("/USDT:USDT", ""),
      权重: data.latest_weights.weights[i] ?? 0,
      full: s,
    }))
  }, [data])

  const candleRows = useMemo(() => {
    return kline.map((b) => ({
      t: shortTime(b.t),
      o: b.o,
      h: b.h,
      l: b.l,
      c: b.c,
      收盘: b.c,
      最高: b.h,
      最低: b.l,
    }))
  }, [kline])

  if (err) {
    return (
      <div className="mx-auto max-w-3xl p-10">
        <h1 className="text-2xl font-semibold">仪表盘数据缺失</h1>
        <p className="mt-2 text-muted-foreground">
          运行 <code className="rounded bg-muted px-1">python scripts/run_system.py --mode backtest --no-rl</code> 后复制{" "}
          <code className="rounded bg-muted px-1">logs/dashboard/latest.json</code> →{" "}
          <code className="rounded bg-muted px-1">tl-desk-ui/public/dashboard.json</code>
        </p>
        <p className="mt-4 text-sm text-destructive">{err}</p>
      </div>
    )
  }

  if (!data) {
    return <div className="grid min-h-screen place-items-center text-muted-foreground">正在加载交易台…</div>
  }

  const m = data.metrics
  const totalReturn = Number(m.total_return ?? data.profitability?.total_return ?? 0)
  const sharpe = Number(m.sharpe ?? data.profitability?.sharpe ?? 0)
  const mdd = Number(m.max_drawdown ?? data.profitability?.max_drawdown ?? 0)
  const gross = Number(m.avg_gross_exposure ?? 0)
  const net = Number(m.abs_avg_net ?? m.avg_net_exposure ?? 0)
  const turn = Number(m.avg_turnover ?? data.profitability?.avg_turnover ?? 0)
  const agentKeys = Object.keys(data.agent_weights.series)
  const ops = data.operations
  const tickets = ops?.tickets ?? []
  const actionLog = data.action_log ?? []
  const profit = data.profitability
  const baselines = data.research_baselines ?? []
  const gridBest = data.research_cost_grid_best
  const panelMeta = data.panel_meta
  const perSym = data.per_symbol ?? []
  const trades = data.trade_history ?? []

  const dominantAgent = Object.entries(ops?.agent_weights || {})
    .sort((a, b) => Number(b[1]) - Number(a[1]))[0]

  async function runReleaseAudit() {
    if (auditRunning) return
    setResearchBusy("audit")
    setResearchMsg("启动离线多窗审计…")
    try {
      const r = await fetch(`${API}/api/audit/run?folds=4`, { method: "POST" })
      const j = await r.json().catch(() => ({}))
      if (!r.ok) {
        setResearchMsg(typeof j?.detail === "string" ? j.detail : j?.message || `HTTP ${r.status}`)
        return
      }
      if (j.running) {
        setAuditRunning(true)
        setResearchMsg(j.message || "审计已启动")
      } else {
        setResearchMsg(j.message || "未能启动审计")
      }
    } catch (e) {
      setResearchMsg(String(e))
    } finally {
      setResearchBusy("")
    }
  }

  async function seedJournalOnce() {
    setResearchBusy("journal")
    setResearchMsg("写入末 bar 决策 journal（offline）…")
    try {
      const r = await fetch(`${API}/api/journal/seed`, { method: "POST" })
      const j = await r.json().catch(() => ({}))
      if (!r.ok) {
        setResearchMsg(typeof j?.detail === "string" ? j.detail : j?.message || `HTTP ${r.status}`)
        return
      }
      setResearchMsg(`journal t=${j.t} gross=${Number(j.gross ?? 0).toFixed(3)}`)
      const jr = await fetch(`${API}/api/journal?limit=30`).then((x) => x.json()).catch(() => null)
      if (jr?.rows) setJournalRows(jr.rows)
    } catch (e) {
      setResearchMsg(String(e))
    } finally {
      setResearchBusy("")
    }
  }

  async function refreshAccount() {
    const acc = await fetch(`${API}/api/account`).then((x) => x.json()).catch(() => null)
    if (acc) setAccount(acc)
    const hist = await fetch(`${API}/api/history?limit=30`).then((x) => x.json()).catch(() => null)
    if (hist?.items) setHistoryItems(hist.items)
    const mk = await fetch(`${API}/api/markers?symbol=${encodeURIComponent(klineSym)}&limit=80`)
      .then((x) => x.json())
      .catch(() => null)
    if (mk?.markers) setMarkers(mk.markers)
    const sys = await fetch(`${API}/api/system`).then((x) => x.json()).catch(() => null)
    if (sys) setSystem(sys)
  }

  function applyOrderResult(j: any, fallbackFail: string) {
    const ok = Boolean(j?.ok)
    const status = String(j?.status || (ok ? "success" : "failed"))
    const message = String(j?.message || fallbackFail)
    setOrderToast({ ok, status, message })
    const diag = j?.fill_diag
    const extra = diag
      ? `\nn_ok=${diag.n_ok ?? "—"} n_err=${diag.n_err ?? "—"} n_orders=${diag.n_orders ?? "—"}`
      : ""
    setLiveMsg(`${ok ? "✓" : "✗"} [${status}] ${message}${extra}\n\n` + JSON.stringify(j, null, 2).slice(0, 1400))
    // auto-clear banner after 12s
    window.setTimeout(() => setOrderToast((t) => (t?.message === message ? null : t)), 12000)
  }

  async function runLive(confirm: boolean, retrain: boolean) {
    setOrderToast(null)
    setLiveMsg(retrain ? "触发特征刷新/重训 + 决策…" : confirm ? "执行决策并提交 Demo 单…" : "执行模拟决策（dry-run）…")
    try {
      const r = await fetch(`${API}/api/live`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          confirm,
          refresh_features: retrain,
          retrain,
          timesteps: retrainSteps,
        }),
      })
      const j = await r.json().catch(() => ({}))
      if (!r.ok) {
        applyOrderResult(
          { ok: false, status: "failed", message: j?.detail || j?.message || `HTTP ${r.status}` },
          "决策/下单请求失败"
        )
      } else {
        applyOrderResult(j, confirm ? "下单结果未知" : "决策完成")
      }
      const d = await fetch("/dashboard.json").then((x) => x.json()).catch(() => null)
      if (d) setData(d)
      await refreshAccount()
    } catch (e) {
      applyOrderResult(
        { ok: false, status: "failed", message: String(e) + " — 请先启动: python scripts/desk_api.py" },
        "网络错误"
      )
    }
  }

  async function startLoop() {
    setOrderToast(null)
    setLiveMsg(`启动主循环 interval=${loopInterval}s confirm=${autoConfirm}…`)
    try {
      const r = await fetch(
        `${API}/api/loop/start?interval=${loopInterval}&confirm=${autoConfirm}&retrain_every=0`,
        { method: "POST" }
      )
      const j = await r.json()
      setLoopOn(true)
      const msg = j?.pid
        ? `循环已启动 · pid=${j.pid} · 间隔 ${j.interval || loopInterval}s · confirm=${autoConfirm}`
        : JSON.stringify(j)
      setOrderToast({ ok: true, status: "loop_on", message: msg })
      setLiveMsg(msg + "\n" + JSON.stringify(j, null, 2))
    } catch (e) {
      applyOrderResult({ ok: false, status: "failed", message: String(e) }, "启动循环失败")
    }
  }

  async function stopLoop() {
    try {
      const r = await fetch(`${API}/api/loop/stop`, { method: "POST" })
      const j = await r.json()
      setLoopOn(false)
      setOrderToast({ ok: true, status: "loop_off", message: "循环已停止" })
      setLiveMsg("循环已停止\n" + JSON.stringify(j, null, 2))
    } catch (e) {
      applyOrderResult({ ok: false, status: "failed", message: String(e) }, "停止循环失败")
    }
  }

  async function placeOrder(confirm = false) {
    setOrderToast(null)
    setLiveMsg(confirm ? "提交模拟实单…" : "提交 dry-run…")
    try {
      const r = await fetch(`${API}/api/order`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          symbol: klineSym,
          side: orderSide,
          notional_usdt: orderNotional,
          confirm,
          dry_run: !confirm,
        }),
      })
      const j = await r.json().catch(() => ({}))
      if (!r.ok) {
        applyOrderResult(
          {
            ok: false,
            status: "failed",
            message: typeof j?.detail === "string" ? j.detail : j?.message || `HTTP ${r.status}`,
            fill_diag: j?.fill_diag,
          },
          "下单请求失败"
        )
      } else {
        applyOrderResult(j, confirm ? "下单结果未知" : "dry-run 完成")
      }
      await refreshAccount()
    } catch (e) {
      applyOrderResult({ ok: false, status: "failed", message: String(e) }, "网络错误")
    }
  }

  return (
    <div className="app-shell bg-[radial-gradient(1200px_600px_at_10%_-10%,hsl(212_68%_50%/0.08),transparent),radial-gradient(900px_500px_at_100%_0%,hsl(24_80%_55%/0.06),transparent)]">
      <header className="app-header border-b bg-background/90 backdrop-blur">
        <div className="mx-auto flex max-w-[1400px] flex-wrap items-center justify-between gap-4 px-6 py-3">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant="outline" className="rounded-full gap-1">
                <ShieldCheck className="h-3 w-3" /> 市场中性
              </Badge>
              <Badge variant="secondary" className="rounded-full gap-1">
                <Target className="h-3 w-3" /> {system?.strategy?.name?.split(" ")[0] || STRATEGY_BOOK.name}
              </Badge>
              <Badge variant="secondary" className="rounded-full gap-1">
                <Banknote className="h-3 w-3" /> fee{STRATEGY_BOOK.fee_bps}/slip{STRATEGY_BOOK.slip_bps}
              </Badge>
              <Badge variant="secondary" className="rounded-full gap-1">
                <Clock3 className="h-3 w-3" /> α{STRATEGY_BOOK.rebalance_alpha}·gate{STRATEGY_BOOK.min_rebalance_l1}
              </Badge>
              {pkgVersion ? (
                <Badge variant="outline" className="rounded-full gap-1">
                  <Sparkles className="h-3 w-3" /> v{pkgVersion}
                </Badge>
              ) : null}
              {audit?.all_gates_pass === true ? (
                <Badge className="rounded-full gap-1 bg-[color:var(--series-3)]/15 text-[color:var(--series-3)]">
                  <CheckCircle2 className="h-3 w-3" /> audit pass
                </Badge>
              ) : audit?.ok === false || audit?.all_gates_pass === false ? (
                <Badge variant="destructive" className="rounded-full gap-1">
                  audit
                </Badge>
              ) : null}
              <Badge variant="secondary" className="rounded-full gap-1">
                <Activity className="h-3 w-3" /> {Math.round((system?.safety?.poll_seconds || STRATEGY_BOOK.poll_seconds) / 3600)}h 调仓
              </Badge>
              {system?.safety?.demo_only ? (
                <Badge className="rounded-full gap-1 bg-[color:var(--series-3)]/15 text-[color:var(--series-3)]" variant="outline">
                  <Lock className="h-3 w-3" /> DEMO ONLY
                </Badge>
              ) : (
                <Badge variant="destructive" className="rounded-full gap-1">
                  <Shield className="h-3 w-3" /> CHECK DEMO
                </Badge>
              )}
              {profit ? (
                <Badge
                  className={cn(
                    "rounded-full font-semibold gap-1",
                    profit.level === "good" && "bg-[color:var(--series-3)]/20 text-[color:var(--series-3)]",
                    profit.level === "bad" && "bg-destructive/15 text-destructive"
                  )}
                  variant="outline"
                >
                  <TrendingUp className="h-3 w-3" />
                  {profit.verdict}
                </Badge>
              ) : null}
            </div>
            <h1 className="mt-1 truncate text-xl font-semibold tracking-tight md:text-2xl">
              {STRATEGY_BOOK.title}
            </h1>
            <p className="truncate text-xs text-muted-foreground">
              {STRATEGY_BOOK.subtitle}
              {" · "}
              {new Date(data.generated_at).toLocaleString("zh-CN")}
              {panelMeta?.F ? ` · T=${panelMeta.T} N=${panelMeta.N} F=${panelMeta.F}` : ""}
              {account?.equity != null ? ` · 模拟权益 $${fmtNum(account.equity, 0)}` : ""}
            </p>
          </div>
          <button
            type="button"
            onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
            className="shrink-0 rounded-lg border px-3 py-1.5 text-xs text-muted-foreground transition hover:bg-muted hover:text-foreground"
          >
            {theme === "light" ? "深色" : "浅色"}
          </button>
        </div>
        <nav className="mx-auto flex max-w-[1400px] gap-1 overflow-x-auto px-6 pb-3">
          {NAV.map((n) => (
            <button
              key={n.id}
              type="button"
              onClick={() => setPage(n.id)}
              className={cn(
                "inline-flex shrink-0 items-center gap-2 rounded-full border px-3.5 py-1.5 text-sm transition",
                "hover:-translate-y-0.5 hover:border-[color:var(--series-1)]/50 hover:bg-[color:var(--series-1)]/10 hover:shadow-sm",
                page === n.id
                  ? "border-[color:var(--series-1)] bg-[color:var(--series-1)]/15 font-medium text-[color:var(--series-1)]"
                  : "border-transparent bg-muted/40 text-muted-foreground"
              )}
            >
              {n.icon}
              {n.label}
            </button>
          ))}
        </nav>
      </header>

      <main className="app-main">
        <div className="mx-auto flex max-w-[1400px] flex-col gap-6 px-6 py-6">
        {page === "overview" && (
          <>
            {system ? (
              <section className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <StatTile
                  label="策略书"
                  value={STRATEGY_BOOK.name}
                  hint={`agents=${(system.strategy?.enabled_agents || STRATEGY_BOOK.agents).join("+")} · α=${system.strategy?.rebalance_alpha ?? STRATEGY_BOOK.rebalance_alpha} · gate=${system.strategy?.min_rebalance_l1 ?? STRATEGY_BOOK.min_rebalance_l1}`}
                  tone="neutral"
                />
                <StatTile
                  label="模拟权益"
                  value={fmtMoney(Number(system.book?.equity || account?.equity || 0))}
                  hint={`持仓 ${system.book?.n_positions ?? "—"} · free ${fmtNum(Number(system.book?.free_usdt || 0), 0)}`}
                  tone="good"
                />
                <StatTile
                  label="安全闸门"
                  value={system.safety?.demo_only && system.safety?.hold_gate ? "ON" : "CHECK"}
                  hint={`min名义 ${system.safety?.min_notional_usdt}U · hold L1 ${system.safety?.min_rebalance_l1}`}
                  tone={system.safety?.demo_only ? "good" : "bad"}
                />
                <StatTile
                  label="上次 Live"
                  value={system.last_live?.aligned ? "ALIGNED" : system.last_live?.fill_executed ? "FILLED" : "HOLD"}
                  hint={
                    Array.isArray(system.last_live?.why_no_fill) && system.last_live.why_no_fill.length
                      ? String(system.last_live.why_no_fill[0]).slice(0, 48)
                      : `gross ${fmtNum(Number(system.last_live?.gross || 0), 3)}`
                  }
                  tone={system.last_live?.aligned ? "good" : "neutral"}
                />
              </section>
            ) : null}
            {profit ? (
              <section
                className={cn(
                  "rounded-2xl border p-5 shadow-sm transition hover:shadow-md",
                  profit.level === "good" && "border-[color:var(--series-3)]/40 bg-[color:var(--series-3)]/5",
                  profit.level === "bad" && "border-destructive/40 bg-destructive/5"
                )}
              >
                <div className="text-xs uppercase tracking-[0.14em] text-muted-foreground">赚不赚钱 · 研究 OOS</div>
                <div className="mt-1 text-2xl font-semibold">{profit.verdict}</div>
                <p className="mt-2 max-w-3xl text-sm text-muted-foreground">{profit.detail}</p>
                {profit.diagnosis ? <p className="mt-2 text-xs text-muted-foreground">诊断：{profit.diagnosis}</p> : null}
              </section>
            ) : null}

            <section className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
              <StatTile label="区间收益" value={fmtPct(totalReturn)} tone={totalReturn >= 0 ? "good" : "bad"} hint="含成本模型" />
              <StatTile label="夏普比率" value={fmtNum(sharpe, 2)} tone={sharpe >= 0 ? "good" : "bad"} />
              <StatTile label="最大回撤" value={fmtPct(mdd)} tone="bad" />
              <StatTile label="平均总敞口" value={fmtNum(gross, 3)} />
              <StatTile label="平均净敞口" value={fmtNum(Math.abs(net), 4)} tone="good" hint="应≈0" />
              <StatTile label="平均换手" value={fmtNum(turn, 3)} />
            </section>

            <section className="grid gap-4 lg:grid-cols-3">
              <Card className="border-0 shadow-sm ring-1 ring-border/60 transition hover:ring-[color:var(--series-1)]/40 lg:col-span-2">
                <CardHeader className="pb-2">
                  <CardTitle className="flex items-center gap-2 text-base">
                    <CandlestickChart className="h-4 w-4" /> 净值 / 价格
                  </CardTitle>
                  <CardDescription>
                    <select
                      className="rounded border bg-background px-2 py-1 text-xs"
                      value={klineSym}
                      onChange={(e) => setKlineSym(e.target.value)}
                    >
                      {(data.symbols || []).map((s) => (
                        <option key={s} value={s}>
                          {s.replace("-USDT-SWAP", "")}
                        </option>
                      ))}
                    </select>
                    <span className="ml-2">K 线（OHLC）· 净值曲线</span>
                  </CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                  <ChartFrame title={`${klineSym.replace("-USDT-SWAP", "")} 收盘价`}>
                    <ResponsiveContainer width="100%" height="100%">
                      <ComposedChart data={candleRows}>
                        <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                        <XAxis dataKey="t" tick={{ fontSize: 10, fill: "var(--ink-2)" }} minTickGap={28} />
                        <YAxis domain={["auto", "auto"]} tick={{ fontSize: 10, fill: "var(--ink-2)" }} width={56} />
                        <Tooltip contentStyle={tipStyle} />
                        <Line type="monotone" dataKey="最高" stroke="var(--series-3)" strokeWidth={1} dot={false} opacity={0.35} />
                        <Line type="monotone" dataKey="最低" stroke="var(--div-neg)" strokeWidth={1} dot={false} opacity={0.35} />
                        <Line type="monotone" dataKey="收盘" stroke="var(--series-1)" strokeWidth={2} dot={false} />
                      </ComposedChart>
                    </ResponsiveContainer>
                  </ChartFrame>
                  <ChartFrame title="组合净值 (USDT)">
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={equityRows}>
                        <defs>
                          <linearGradient id="eqFill" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="0%" stopColor="var(--series-1)" stopOpacity={0.28} />
                            <stop offset="100%" stopColor="var(--series-1)" stopOpacity={0.02} />
                          </linearGradient>
                        </defs>
                        <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                        <XAxis dataKey="t" tick={{ fontSize: 10, fill: "var(--ink-2)" }} minTickGap={28} />
                        <YAxis domain={["auto", "auto"]} tick={{ fontSize: 10, fill: "var(--ink-2)" }} width={56} />
                        <Tooltip contentStyle={tipStyle} />
                        <Area type="monotone" dataKey="净值" stroke="var(--series-1)" fill="url(#eqFill)" strokeWidth={2} />
                      </AreaChart>
                    </ResponsiveContainer>
                  </ChartFrame>
                </CardContent>
              </Card>

              <Card className="border-0 shadow-sm ring-1 ring-border/60 transition hover:ring-[color:var(--series-1)]/40">
                <CardHeader className="pb-2">
                  <CardTitle className="text-base">Agent 平均混合</CardTitle>
                  <CardDescription>收益动态配权 · 成本控制</CardDescription>
                </CardHeader>
                <CardContent className="space-y-3">
                  {Object.entries(data.avg_agent_weights || {})
                    .sort((a, b) => Number(b[1]) - Number(a[1]))
                    .map(([k, v]) => (
                      <div key={k} className="group">
                        <div className="mb-1 flex justify-between text-sm">
                          <span className="flex items-center gap-2">
                            <span className="h-2.5 w-2.5 rounded-full transition group-hover:scale-125" style={{ background: agentColors[k] || "#888" }} />
                            {agentName(k, agentLabels)}
                          </span>
                          <span className="tabular-nums text-muted-foreground">{fmtPct(Number(v), 1)}</span>
                        </div>
                        <div className="h-2 overflow-hidden rounded-full bg-muted">
                          <div
                            className="h-full rounded-full transition group-hover:opacity-90"
                            style={{ width: `${Math.min(100, Number(v) * 100)}%`, background: agentColors[k] || "#888" }}
                          />
                        </div>
                      </div>
                    ))}
                  <Separator />
                  <div className="space-y-2 text-xs text-muted-foreground">
                    <div className="flex gap-2"><Sparkles className="mt-0.5 h-3.5 w-3.5 shrink-0" /><span>{String(data.algorithm.meta)}</span></div>
                    <div className="flex gap-2"><Shield className="mt-0.5 h-3.5 w-3.5 shrink-0" /><span>{String(data.algorithm.cost_control || data.algorithm.neutralization)}</span></div>
                    <div className="flex gap-2"><Waves className="mt-0.5 h-3.5 w-3.5 shrink-0" /><span>{String(data.algorithm.regime)}</span></div>
                  </div>
                </CardContent>
              </Card>
            </section>
          </>
        )}

        {page === "positions" && (
          <section className="grid gap-4 lg:grid-cols-12">
            <Card className="border-0 shadow-sm ring-1 ring-border/60 lg:col-span-4">
              <CardHeader>
                <CardTitle className="text-base">持仓摘要</CardTitle>
                <CardDescription>
                  状态 {ops?.regime_zh ?? "—"} · 权益 {fmtMoney(ops?.equity_usdt ?? 0)}
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-3 text-sm">
                <div className="grid grid-cols-2 gap-2">
                  <div className="rounded-lg bg-muted/50 p-3 transition hover:bg-muted"><div className="text-xs text-muted-foreground">多头腿</div><div className="text-xl font-semibold">{ops?.summary.n_long ?? 0}</div></div>
                  <div className="rounded-lg bg-muted/50 p-3 transition hover:bg-muted"><div className="text-xs text-muted-foreground">空头腿</div><div className="text-xl font-semibold">{ops?.summary.n_short ?? 0}</div></div>
                  <div className="rounded-lg bg-muted/50 p-3 transition hover:bg-muted"><div className="text-xs text-muted-foreground">多头名义</div><div className="font-semibold text-[color:var(--div-pos)]">{fmtMoney(ops?.summary.long_notional ?? 0)}</div></div>
                  <div className="rounded-lg bg-muted/50 p-3 transition hover:bg-muted"><div className="text-xs text-muted-foreground">空头名义</div><div className="font-semibold text-[color:var(--div-neg)]">{fmtMoney(ops?.summary.short_notional ?? 0)}</div></div>
                </div>
                <div className="rounded-lg border p-3 text-xs leading-relaxed text-muted-foreground transition hover:border-[color:var(--series-1)]/40">
                  <div className="mb-1 font-medium text-foreground">持仓原因（组合层）</div>
                  主导 Agent：{dominantAgent ? `${agentName(dominantAgent[0], agentLabels)} (${fmtPct(Number(dominantAgent[1]), 0)})` : "—"}
                  <br />
                  市场状态：{ops?.regime_zh ?? "—"} · 风控：{ops?.allowed ? "放行" : "拦截"}
                  <br />
                  Meta 混合见左侧 Agent 权重；单币贡献见「分币种」页。
                </div>
                <ChartFrame title="最新目标权重">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={weightBars}>
                      <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                      <XAxis dataKey="币种" tick={{ fontSize: 10 }} interval={0} angle={-25} textAnchor="end" height={48} />
                      <YAxis tick={{ fontSize: 10 }} width={40} />
                      <Tooltip contentStyle={tipStyle} />
                      <ReferenceLine y={0} stroke="hsl(var(--border))" />
                      <Bar dataKey="权重" radius={[4, 4, 0, 0]}>
                        {weightBars.map((row, i) => (
                          <Cell key={i} fill={row.权重 >= 0 ? "var(--div-pos)" : "var(--div-neg)"} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </ChartFrame>
              </CardContent>
            </Card>

            <Card className="border-0 shadow-sm ring-1 ring-border/60 lg:col-span-8">
              <CardHeader>
                <CardTitle className="text-base">目标持仓明细</CardTitle>
                <CardDescription>Hover 行查看原因 · 名义=权重×权益</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="max-h-[520px] overflow-auto rounded-lg border">
                  <Table>
                    <TableHeader>
                      <TableRow className="bg-muted/40">
                        <TableHead>币种</TableHead>
                        <TableHead>方向</TableHead>
                        <TableHead>动作</TableHead>
                        <TableHead className="text-right">权重</TableHead>
                        <TableHead className="text-right">Δ</TableHead>
                        <TableHead className="text-right">名义</TableHead>
                        <TableHead>原因</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {tickets.map((t) => {
                        const reason = `状态=${ops?.regime_zh ?? "—"} · 主导=${dominantAgent ? agentName(dominantAgent[0], agentLabels) : "—"} · ${t.action}`
                        return (
                          <TableRow
                            key={t.symbol}
                            className="cursor-default transition hover:bg-[color:var(--series-1)]/8"
                            title={reason}
                          >
                            <TableCell className="font-medium">{t.symbol_short}</TableCell>
                            <TableCell>
                              <span className={cn("inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs", t.side === "多头" ? "bg-[color:var(--div-pos)]/10 text-[color:var(--div-pos)]" : "bg-[color:var(--div-neg)]/10 text-[color:var(--div-neg)]")}>
                                {t.side === "多头" ? <ArrowUpRight className="h-3 w-3" /> : <ArrowDownRight className="h-3 w-3" />}
                                {t.side}
                              </span>
                            </TableCell>
                            <TableCell><Badge variant="outline" className="rounded-full font-normal">{t.action}</Badge></TableCell>
                            <TableCell className="text-right tabular-nums">{fmtPct(t.weight, 2)}</TableCell>
                            <TableCell className={cn("text-right tabular-nums", t.delta_weight > 0 && "text-[color:var(--div-pos)]", t.delta_weight < 0 && "text-[color:var(--div-neg)]")}>
                              {t.delta_weight > 0 ? "+" : ""}{fmtPct(t.delta_weight, 2)}
                            </TableCell>
                            <TableCell className="text-right tabular-nums">{fmtMoney(t.notional_usdt)}</TableCell>
                            <TableCell className="max-w-[200px] truncate text-xs text-muted-foreground" title={reason}>{reason}</TableCell>
                          </TableRow>
                        )
                      })}
                    </TableBody>
                  </Table>
                </div>
              </CardContent>
            </Card>
          </section>
        )}

        {page === "symbols" && (
          <Card className="border-0 shadow-sm ring-1 ring-border/60">
            <CardHeader>
              <CardTitle className="text-base">分币种净贡献 · 胜率 · 盈亏比</CardTitle>
              <CardDescription>OOS 路径 w×r 归因（含成本分摊）· Hover 查看明细</CardDescription>
            </CardHeader>
            <CardContent>
              {perSym.length === 0 ? (
                <p className="text-sm text-muted-foreground">暂无 per_symbol。请重新运行 backtest 导出 dashboard。</p>
              ) : (
                <div className="max-h-[640px] overflow-auto rounded-lg border">
                  <Table>
                    <TableHeader>
                      <TableRow className="bg-muted/40">
                        <TableHead>币种</TableHead>
                        <TableHead className="text-right">净贡献</TableHead>
                        <TableHead className="text-right">胜率</TableHead>
                        <TableHead className="text-right">盈亏比</TableHead>
                        <TableHead className="text-right">Profit Factor</TableHead>
                        <TableHead className="text-right">均权</TableHead>
                        <TableHead className="text-right">胜/负 bar</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {perSym.map((r) => (
                        <TableRow
                          key={r.symbol}
                          className="transition hover:bg-[color:var(--series-1)]/8"
                          title={`${r.symbol_short}: 净贡献=${r.total_pnl.toFixed(5)} 胜率=${(r.win_rate * 100).toFixed(1)}% 盈亏比=${r.payoff_ratio.toFixed(2)}`}
                        >
                          <TableCell className="font-medium">{r.symbol_short}</TableCell>
                          <TableCell className={cn("text-right tabular-nums", r.total_pnl >= 0 ? "text-[color:var(--series-3)]" : "text-destructive")}>
                            {r.total_pnl.toFixed(5)}
                          </TableCell>
                          <TableCell className="text-right tabular-nums">{fmtPct(r.win_rate, 1)}</TableCell>
                          <TableCell className="text-right tabular-nums">{fmtNum(r.payoff_ratio, 2)}</TableCell>
                          <TableCell className="text-right tabular-nums">{fmtNum(r.profit_factor, 2)}</TableCell>
                          <TableCell className="text-right tabular-nums">{fmtPct(r.avg_weight, 2)}</TableCell>
                          <TableCell className="text-right tabular-nums text-muted-foreground">{r.n_win}/{r.n_loss}</TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </div>
              )}
            </CardContent>
          </Card>
        )}

        {page === "history" && (
          <div className="grid gap-4 lg:grid-cols-2">
            <Card className="border-0 shadow-sm ring-1 ring-border/60">
              <CardHeader>
                <CardTitle className="text-base">决策流水</CardTitle>
                <CardDescription>每根 K 线状态 · 风控 · 主导 Agent</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="max-h-[520px] overflow-auto rounded-lg border">
                  <Table>
                    <TableHeader>
                      <TableRow className="bg-muted/40">
                        <TableHead>时间</TableHead>
                        <TableHead>状态</TableHead>
                        <TableHead>风控</TableHead>
                        <TableHead className="text-right">总敞口</TableHead>
                        <TableHead>主导</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {[...actionLog].reverse().map((row, idx) => {
                        const top = Object.entries(row.agent_weights || {}).sort((a, b) => b[1] - a[1])[0]
                        return (
                          <TableRow key={`${row.time}-${idx}`} className="transition hover:bg-muted/50" title={JSON.stringify(row.attribution || {})}>
                            <TableCell className="text-xs tabular-nums">{shortTime(row.time)}</TableCell>
                            <TableCell><Badge variant="secondary" className="rounded-full font-normal">{row.regime}</Badge></TableCell>
                            <TableCell className={cn("text-xs", row.allowed ? "text-[color:var(--series-3)]" : "text-destructive")}>{row.status}</TableCell>
                            <TableCell className="text-right tabular-nums">{fmtNum(row.gross, 3)}</TableCell>
                            <TableCell className="text-sm">{top ? `${top[0]} (${fmtPct(top[1], 0)})` : "—"}</TableCell>
                          </TableRow>
                        )
                      })}
                    </TableBody>
                  </Table>
                </div>
              </CardContent>
            </Card>
            <Card className="border-0 shadow-sm ring-1 ring-border/60">
              <CardHeader>
                <CardTitle className="text-base">调仓事件</CardTitle>
                <CardDescription>|Δw|≥2% 记录 · Hover 看 bar PnL</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="max-h-[520px] overflow-auto rounded-lg border">
                  <Table>
                    <TableHeader>
                      <TableRow className="bg-muted/40">
                        <TableHead>时间</TableHead>
                        <TableHead>币种</TableHead>
                        <TableHead>动作</TableHead>
                        <TableHead className="text-right">Δw</TableHead>
                        <TableHead className="text-right">权重</TableHead>
                        <TableHead className="text-right">bar PnL</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {[...trades].reverse().slice(0, 200).map((t, i) => (
                        <TableRow key={i} className="transition hover:bg-[color:var(--series-1)]/8" title={`${t.symbol_short} ${t.action}`}>
                          <TableCell className="text-xs tabular-nums">{shortTime(t.time)}</TableCell>
                          <TableCell className="font-medium">{t.symbol_short}</TableCell>
                          <TableCell><Badge variant="outline" className="rounded-full font-normal">{t.action}</Badge></TableCell>
                          <TableCell className="text-right tabular-nums">{fmtPct(t.delta_w, 2)}</TableCell>
                          <TableCell className="text-right tabular-nums">{fmtPct(t.weight, 2)}</TableCell>
                          <TableCell className={cn("text-right tabular-nums", t.bar_pnl >= 0 ? "text-[color:var(--series-3)]" : "text-destructive")}>{t.bar_pnl.toFixed(5)}</TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </div>
              </CardContent>
            </Card>
          </div>
        )}

        {page === "research" && (
          <div className="grid gap-4 lg:grid-cols-2">
            {/* v1.1 multi-window OOS audit */}
            <Card className="border-0 shadow-sm ring-1 ring-border/60 lg:col-span-2">
              <CardHeader className="pb-2">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <CardTitle className="flex items-center gap-2 text-base">
                      <ShieldCheck className="h-4 w-4" /> 发布审计 · 多窗 OOS
                    </CardTitle>
                    <CardDescription className="mt-1">
                      {audit?.ok
                        ? `audit v${audit.version || "?"} · ${audit.generated_at || ""} · mean Sharpe ${fmtNum(Number(audit.summary?.mean_sharpe ?? 0), 2)} · blend IC ${fmtNum(Number(audit.summary?.blend_mean_ic ?? audit.blend_ic?.mean_ic ?? 0), 4)}`
                        : audit?.message || "运行审计生成 logs/audit/latest.json"}
                    </CardDescription>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <Button
                      size="sm"
                      variant="default"
                      className="rounded-full"
                      disabled={auditRunning || researchBusy === "audit"}
                      onClick={() => void runReleaseAudit()}
                    >
                      {auditRunning || researchBusy === "audit" ? "审计中…" : "运行审计"}
                    </Button>
                    <Button
                      size="sm"
                      variant="outline"
                      className="rounded-full"
                      disabled={researchBusy === "journal"}
                      onClick={() => void seedJournalOnce()}
                    >
                      {researchBusy === "journal" ? "写入中…" : "写入 Journal"}
                    </Button>
                  </div>
                </div>
                {researchMsg ? (
                  <p className="mt-2 text-xs text-muted-foreground">{researchMsg}</p>
                ) : null}
              </CardHeader>
              <CardContent className="grid gap-4 lg:grid-cols-3">
                <div className="lg:col-span-2">
                  {audit?.windows?.length ? (
                    <ChartFrame title="各窗收益 / 夏普">
                      <ResponsiveContainer width="100%" height="100%">
                        <ComposedChart
                          data={audit.windows.map((w) => ({
                            fold: `F${w.fold}`,
                            ret: w.total_return * 100,
                            sharpe: w.sharpe,
                            to: w.avg_turnover,
                          }))}
                        >
                          <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                          <XAxis dataKey="fold" tick={{ fontSize: 11 }} />
                          <YAxis yAxisId="l" tick={{ fontSize: 10 }} width={40} unit="%" />
                          <YAxis yAxisId="r" orientation="right" tick={{ fontSize: 10 }} width={36} />
                          <Tooltip contentStyle={tipStyle} />
                          <Legend />
                          <Bar yAxisId="l" dataKey="ret" name="收益%" fill="#2a78d6" radius={[4, 4, 0, 0]} />
                          <Line yAxisId="r" type="monotone" dataKey="sharpe" name="Sharpe" stroke="#eb6834" strokeWidth={2} dot />
                          <ReferenceLine yAxisId="l" y={0} stroke="hsl(var(--border))" />
                        </ComposedChart>
                      </ResponsiveContainer>
                    </ChartFrame>
                  ) : (
                    <p className="text-sm text-muted-foreground py-8 text-center">暂无多窗数据</p>
                  )}
                </div>
                <div className="space-y-2 text-sm">
                    <div className="rounded-lg bg-muted/50 p-3">
                    <div className="text-xs text-muted-foreground">门禁</div>
                    {audit?.research_path_risk ? (
                      <div className="mt-1 text-[10px] text-muted-foreground">
                        研究路径 MDD {audit.research_path_risk.max_drawdown_pct}% / 日亏 {audit.research_path_risk.max_daily_loss_pct}%（live yaml 仍为 5/3）
                      </div>
                    ) : null}
                    <div className="mt-2 space-y-1">
                      {Object.entries(audit?.pass_gate || audit?.hard_gates || {}).map(([k, v]) => (
                        <div key={k} className="flex items-center justify-between gap-2">
                          <span className="truncate text-xs">{k}</span>
                          <Badge variant={v ? "secondary" : "destructive"} className="rounded-full text-[10px]">
                            {v ? "pass" : "fail"}
                          </Badge>
                        </div>
                      ))}
                      {!audit?.pass_gate && !audit?.hard_gates && <span className="text-muted-foreground text-xs">—</span>}
                    </div>
                    {audit?.aspirational_gates && Object.keys(audit.aspirational_gates).length > 0 ? (
                      <div className="mt-3 pt-2 border-t border-border/60">
                        <div className="text-[10px] uppercase tracking-wide text-muted-foreground mb-1">研究目标（不阻断发布）</div>
                        {Object.entries(audit.aspirational_gates).map(([k, v]) => (
                          <div key={k} className="flex items-center justify-between gap-2">
                            <span className="truncate text-xs">{k}</span>
                            <Badge variant={v ? "secondary" : "outline"} className="rounded-full text-[10px]">
                              {v ? "hit" : "miss"}
                            </Badge>
                          </div>
                        ))}
                      </div>
                    ) : null}
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    <div className="rounded-lg bg-muted/50 p-3">
                      <div className="text-xs text-muted-foreground">min ret</div>
                      <div className={cn("font-semibold tabular-nums", Number(audit?.summary?.min_return ?? 0) >= 0 ? "text-[color:var(--series-3)]" : "text-destructive")}>
                        {fmtPct(Number(audit?.summary?.min_return ?? 0))}
                      </div>
                    </div>
                    <div className="rounded-lg bg-muted/50 p-3">
                      <div className="text-xs text-muted-foreground">std Sharpe</div>
                      <div className="font-semibold tabular-nums">{fmtNum(Number(audit?.summary?.std_sharpe ?? 0), 2)}</div>
                    </div>
                  </div>
                  {audit?.blend_ic && (
                    <div className="rounded-lg bg-muted/50 p-3">
                      <div className="text-xs text-muted-foreground">momentum blend IC</div>
                      <div className="font-semibold tabular-nums">{fmtNum(audit.blend_ic.mean_ic, 4)} · hit {fmtPct(Number(audit.blend_ic.hit_rate ?? 0), 1)}</div>
                    </div>
                  )}
                </div>
              </CardContent>
            </Card>

            <Card className="border-0 shadow-sm ring-1 ring-border/60">
              <CardHeader>
                <CardTitle className="text-base">策略书因子 IC</CardTitle>
                <CardDescription>与 MomentumAgent blend 对齐 · 最近 OOS 窗</CardDescription>
              </CardHeader>
              <CardContent>
                {audit?.book_factor_ic?.length ? (
                  <div className="max-h-[320px] overflow-auto rounded-lg border">
                    <Table>
                      <TableHeader>
                        <TableRow className="bg-muted/40">
                          <TableHead>因子</TableHead>
                          <TableHead className="text-right">w</TableHead>
                          <TableHead className="text-right">mean IC</TableHead>
                          <TableHead className="text-right">t</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {audit.book_factor_ic.map((r) => (
                          <TableRow key={r.factor} className="transition hover:bg-muted/50">
                            <TableCell className="text-xs font-medium">{r.factor}</TableCell>
                            <TableCell className="text-right tabular-nums text-xs">{fmtNum(Number(r.blend_weight ?? 0), 2)}</TableCell>
                            <TableCell className={cn("text-right tabular-nums", r.mean_ic >= 0 ? "text-[color:var(--series-3)]" : "text-destructive")}>{fmtNum(r.mean_ic, 4)}</TableCell>
                            <TableCell className="text-right tabular-nums text-xs">{fmtNum(Number(r.t_stat ?? 0), 2)}</TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </div>
                ) : (
                  <p className="text-sm text-muted-foreground">无 book IC — 先跑 release audit</p>
                )}
              </CardContent>
            </Card>

            <Card className="border-0 shadow-sm ring-1 ring-border/60">
              <CardHeader>
                <CardTitle className="text-base">决策 Journal</CardTitle>
                <CardDescription>logs/journal · live/step 溯源</CardDescription>
              </CardHeader>
              <CardContent>
                {journalRows.length ? (
                  <div className="max-h-[320px] overflow-auto rounded-lg border">
                    <Table>
                      <TableHeader>
                        <TableRow className="bg-muted/40">
                          <TableHead>t</TableHead>
                          <TableHead>regime</TableHead>
                          <TableHead className="text-right">gross</TableHead>
                          <TableHead>status</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {[...journalRows].reverse().map((r, i) => (
                          <TableRow key={i} className="transition hover:bg-muted/50">
                            <TableCell className="text-xs tabular-nums">{String(r.t ?? "—")}</TableCell>
                            <TableCell className="text-xs">{String(r.regime ?? "—")}</TableCell>
                            <TableCell className="text-right tabular-nums text-xs">{fmtNum(Number(r.gross ?? 0), 3)}</TableCell>
                            <TableCell className="text-xs">{String(r.fill_status ?? (r.allowed ? "ok" : "block"))}</TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </div>
                ) : (
                  <p className="text-sm text-muted-foreground">尚无 journal（跑一次 paper/live step 后出现）</p>
                )}
              </CardContent>
            </Card>

            <Card className="border-0 shadow-sm ring-1 ring-border/60 transition hover:shadow-md">
              <CardHeader>
                <CardTitle className="text-base">成本网格最优</CardTitle>
                <CardDescription>fee5 / slip2 · α × gate</CardDescription>
              </CardHeader>
              <CardContent className="grid grid-cols-2 gap-3 text-sm">
                {gridBest ? (
                  <>
                    <div className="rounded-lg bg-muted/50 p-3 transition hover:bg-muted"><div className="text-xs text-muted-foreground">α</div><div className="font-semibold">{fmtNum(Number(gridBest.rebalance_alpha ?? 0), 2)}</div></div>
                    <div className="rounded-lg bg-muted/50 p-3 transition hover:bg-muted"><div className="text-xs text-muted-foreground">门槛 L1</div><div className="font-semibold">{fmtNum(Number(gridBest.min_rebalance_l1 ?? 0), 2)}</div></div>
                    <div className="rounded-lg bg-muted/50 p-3 transition hover:bg-muted"><div className="text-xs text-muted-foreground">收益</div><div className="font-semibold text-[color:var(--series-3)]">{fmtPct(Number(gridBest.total_return ?? 0))}</div></div>
                    <div className="rounded-lg bg-muted/50 p-3 transition hover:bg-muted"><div className="text-xs text-muted-foreground">夏普</div><div className="font-semibold">{fmtNum(Number(gridBest.sharpe ?? 0), 2)}</div></div>
                  </>
                ) : (
                  <p className="col-span-2 text-sm text-muted-foreground">运行 python scripts/run_cost_grid.py</p>
                )}
              </CardContent>
            </Card>
            <Card className="border-0 shadow-sm ring-1 ring-border/60">
              <CardHeader>
                <CardTitle className="text-base">基线对照</CardTitle>
              </CardHeader>
              <CardContent>
                {baselines.length ? (
                  <div className="max-h-[320px] overflow-auto rounded-lg border">
                    <Table>
                      <TableHeader>
                        <TableRow className="bg-muted/40">
                          <TableHead>策略</TableHead>
                          <TableHead className="text-right">收益</TableHead>
                          <TableHead className="text-right">夏普</TableHead>
                          <TableHead className="text-right">换手</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {baselines.map((r) => (
                          <TableRow key={r.name} className="transition hover:bg-muted/50">
                            <TableCell className="text-xs font-medium">{r.name}</TableCell>
                            <TableCell className={cn("text-right tabular-nums", r.total_return >= 0 ? "text-[color:var(--series-3)]" : "text-destructive")}>{fmtPct(r.total_return)}</TableCell>
                            <TableCell className="text-right tabular-nums">{fmtNum(r.sharpe, 2)}</TableCell>
                            <TableCell className="text-right tabular-nums">{fmtNum(Number(r.avg_turnover ?? 0), 3)}</TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </div>
                ) : (
                  <p className="text-sm text-muted-foreground">运行 python scripts/run_baselines.py</p>
                )}
              </CardContent>
            </Card>
            <Card className="border-0 shadow-sm ring-1 ring-border/60 lg:col-span-2">
              <CardHeader>
                <CardTitle className="flex items-center gap-2 text-base"><Activity className="h-4 w-4" /> Agent 权重时序</CardTitle>
              </CardHeader>
              <CardContent>
                <ChartFrame title="动态配权">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={agentRows}>
                      <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                      <XAxis dataKey="t" tick={{ fontSize: 10 }} minTickGap={28} />
                      <YAxis tick={{ fontSize: 10 }} width={36} />
                      <Tooltip contentStyle={tipStyle} />
                      <Legend />
                      {agentKeys.map((k) => (
                        <Line key={k} type="monotone" dataKey={agentName(k, agentLabels)} stroke={agentColors[k] || "#888"} strokeWidth={2} dot={false} />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </ChartFrame>
              </CardContent>
            </Card>
          </div>
        )}

        {page === "live" && (
          <div className="flex flex-col gap-4">
            <div className="grid gap-4 xl:grid-cols-12">
              <Card className="border-0 shadow-sm ring-1 ring-border/60 hover-lift xl:col-span-8">
                <CardHeader className="pb-2">
                  <CardTitle className="flex items-center gap-2 text-base">
                    <CandlestickChart className="h-4 w-4" /> 模拟 Live · 蜡烛图
                  </CardTitle>
                  <CardDescription className="flex flex-wrap items-center gap-2">
                    <select
                      className="rounded border bg-background px-2 py-1 text-xs"
                      value={klineSym}
                      onChange={(e) => setKlineSym(e.target.value)}
                    >
                      {(data.symbols || []).map((s) => (
                        <option key={s} value={s}>
                          {s.replace("-USDT-SWAP", "")}
                        </option>
                      ))}
                    </select>
                    <span>蓝↑买入 · 红↓卖出标记来自历史决策/订单</span>
                    {loopOn ? <Badge className="rounded-full bg-[color:var(--series-3)]/20 text-[color:var(--series-3)]">循环运行中</Badge> : null}
                  </CardDescription>
                </CardHeader>
                <CardContent>
                  <CandleChart bars={kline} markers={markers} height={380} dark={theme === "dark"} />
                </CardContent>
              </Card>

              <Card className="border-0 shadow-sm ring-1 ring-border/60 hover-lift xl:col-span-4">
                <CardHeader className="pb-2">
                  <CardTitle className="text-base flex items-center gap-2">
                    <Gauge className="h-4 w-4" /> {STRATEGY_BOOK.name} · Live
                  </CardTitle>
                  <CardDescription className="flex flex-wrap items-center gap-2">
                    {STRATEGY_BOOK.subtitle}
                    {system?.safety?.demo_only ? (
                      <Badge className="rounded-full gap-1 text-[10px]" variant="outline">
                        <ShieldCheck className="h-3 w-3" /> DEMO
                      </Badge>
                    ) : null}
                  </CardDescription>
                </CardHeader>
                <CardContent className="flex flex-col gap-3 text-sm">
                  <div className="rounded-lg border border-[color:var(--series-1)]/30 bg-[color:var(--series-1)]/5 p-3 text-xs">
                    <div className="font-medium text-foreground flex items-center gap-1">
                      <Target className="h-3.5 w-3.5" /> 当前策略书
                    </div>
                    <ul className="mt-1.5 space-y-0.5 text-muted-foreground">
                      <li>因子：{STRATEGY_BOOK.factor}（Momentum only）</li>
                      <li>
                        成本：fee {STRATEGY_BOOK.fee_bps} + slip {STRATEGY_BOOK.slip_bps} bps · α=
                        {STRATEGY_BOOK.rebalance_alpha} · gate={STRATEGY_BOOK.min_rebalance_l1}
                      </li>
                      <li>调仓：默认 {Math.round(STRATEGY_BOOK.poll_seconds / 3600)}h 一轮 · hold 若 L1&lt;gate</li>
                      <li className="text-[10px]">{STRATEGY_BOOK.oos_note}</li>
                    </ul>
                  </div>
                  {system?.book ? (
                    <div className="grid grid-cols-2 gap-2 text-xs">
                      <div className="rounded-lg border bg-card/60 p-2">
                        <div className="flex items-center gap-1 text-muted-foreground">
                          <Wallet className="h-3 w-3" /> 权益
                        </div>
                        <div className="mt-1 font-semibold tabular-nums">{fmtMoney(Number(system.book.equity || 0))}</div>
                      </div>
                      <div className="rounded-lg border bg-card/60 p-2">
                        <div className="flex items-center gap-1 text-muted-foreground">
                          <CircleDollarSign className="h-3 w-3" /> 持仓数
                        </div>
                        <div className="mt-1 font-semibold tabular-nums">{system.book.n_positions}</div>
                      </div>
                      <div className="rounded-lg border bg-card/60 p-2 col-span-2">
                        <div className="flex items-center gap-1 text-muted-foreground">
                          <CheckCircle2 className="h-3 w-3" /> 上次对齐
                        </div>
                        <div className="mt-1 font-medium">
                          {system.last_live?.aligned ? "ALIGNED" : "—"} · n_ok{" "}
                          {system.last_live?.fill_diag?.n_ok ?? "—"} / n_err{" "}
                          {system.last_live?.fill_diag?.n_err ?? "—"}
                        </div>
                      </div>
                    </div>
                  ) : null}
                  <div className="rounded-lg border bg-muted/30 p-3 text-xs text-muted-foreground">
                    权益：{account?.equity != null ? fmtMoney(account.equity) : "—"}
                    <br />
                    间隔(秒，默认 86400=24h)：
                    <input
                      type="number"
                      className="ml-1 w-24 rounded border bg-background px-1 py-0.5"
                      value={loopInterval}
                      min={300}
                      step={60}
                      onChange={(e) => setLoopInterval(Math.max(300, Number(e.target.value) || 86400))}
                    />
                    <div className="mt-1 flex flex-wrap gap-1">
                      {[
                        { label: "24h", v: 86400 },
                        { label: "12h", v: 43200 },
                        { label: "4h", v: 14400 },
                        { label: "1h", v: 3600 },
                      ].map((p) => (
                        <button
                          key={p.v}
                          type="button"
                          className="rounded border px-1.5 py-0.5 text-[10px] hover:bg-muted"
                          onClick={() => setLoopInterval(p.v)}
                        >
                          {p.label}
                        </button>
                      ))}
                    </div>
                    <br />
                    重训步数：
                    <input
                      type="number"
                      className="ml-1 w-24 rounded border bg-background px-1 py-0.5"
                      value={retrainSteps}
                      onChange={(e) => setRetrainSteps(Math.max(10000, Number(e.target.value) || 50000))}
                    />
                    <label className="mt-2 flex items-center gap-2">
                      <input type="checkbox" checked={autoConfirm} onChange={(e) => setAutoConfirm(e.target.checked)} />
                      循环中真实模拟下单 (--confirm)
                    </label>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {!loopOn ? (
                      <Button className="hover:scale-[1.02]" onClick={startLoop}>启动轮询下单</Button>
                    ) : (
                      <Button variant="destructive" className="hover:scale-[1.02]" onClick={stopLoop}>停止循环</Button>
                    )}
                    <Button variant="secondary" className="hover:scale-[1.02]" onClick={() => runLive(autoConfirm, false)}>
                      单次 {STRATEGY_BOOK.name}
                      {autoConfirm ? " +下单" : " (dry-run)"}
                    </Button>
                    {STRATEGY_BOOK.enable_rl ? (
                      <Button variant="outline" className="hover:scale-[1.02]" onClick={() => runLive(false, true)}>
                        决策+重训
                      </Button>
                    ) : (
                      <Button
                        variant="outline"
                        className="hover:scale-[1.02] opacity-60"
                        title="当前策略书 RL 关闭；重训不参与默认路径"
                        onClick={() => runLive(false, true)}
                      >
                        研究重训(可选)
                      </Button>
                    )}
                  </div>
                  <Separator />
                  <div className="text-xs font-medium">手动名义</div>
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <select className="rounded border bg-background px-2 py-1" value={orderSide} onChange={(e) => setOrderSide(e.target.value as "buy" | "sell")}>
                      <option value="buy">买/开多</option>
                      <option value="sell">卖/开空</option>
                    </select>
                    <input type="number" className="w-24 rounded border bg-background px-2 py-1" value={orderNotional} onChange={(e) => setOrderNotional(Number(e.target.value))} />
                    <Button size="sm" variant="outline" onClick={() => placeOrder(false)}>dry-run</Button>
                    <Button size="sm" variant="destructive" onClick={() => window.confirm("模拟盘真实下单？") && placeOrder(true)}>模拟实单</Button>
                  </div>
                  {orderToast ? (
                    <div
                      className={cn(
                        "rounded-lg border px-3 py-2 text-xs font-medium leading-snug",
                        orderToast.ok
                          ? "border-[color:var(--series-3)]/40 bg-[color:var(--series-3)]/10 text-[color:var(--series-3)]"
                          : "border-destructive/40 bg-destructive/10 text-destructive"
                      )}
                      role="status"
                    >
                      <div className="flex items-start gap-2">
                        {orderToast.ok ? (
                          <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                        ) : (
                          <Shield className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                        )}
                        <div>
                          <div>
                            {orderToast.ok ? "成功" : "失败"} · {orderToast.status}
                          </div>
                          <div className="mt-0.5 font-normal opacity-90">{orderToast.message}</div>
                        </div>
                      </div>
                    </div>
                  ) : null}
                  <pre className="max-h-40 overflow-auto rounded-lg border bg-muted/40 p-2 text-[10px] leading-relaxed allow-select">{liveMsg || "日志…"}</pre>
                </CardContent>
              </Card>
            </div>

            <div className="grid gap-4 lg:grid-cols-2">
              <Card className="border-0 shadow-sm ring-1 ring-border/60">
                <CardHeader className="pb-2">
                  <CardTitle className="text-base flex items-center gap-2">
                    <Wallet className="h-4 w-4" /> 模拟仓 · 动态盈亏
                  </CardTitle>
                  <CardDescription>
                    每 12s 刷新 · 未实现盈亏来自 OKX Demo 持仓
                    {account?.ts ? ` · 更新 ${new Date(Number(account.ts) * 1000).toLocaleTimeString("zh-CN")}` : ""}
                  </CardDescription>
                </CardHeader>
                <CardContent className="space-y-3">
                  <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                    <div className="rounded-lg border bg-card/60 p-2">
                      <div className="text-[10px] text-muted-foreground">权益</div>
                      <div className="mt-0.5 text-sm font-semibold tabular-nums">
                        {account?.equity != null ? fmtMoney(account.equity) : "—"}
                      </div>
                    </div>
                    <div className="rounded-lg border bg-card/60 p-2">
                      <div className="text-[10px] text-muted-foreground">未实现盈亏</div>
                      <div
                        className={cn(
                          "mt-0.5 text-sm font-semibold tabular-nums",
                          Number(account?.unrealized_pnl) > 0 && "text-[color:var(--series-3)]",
                          Number(account?.unrealized_pnl) < 0 && "text-destructive"
                        )}
                      >
                        {account?.unrealized_pnl != null
                          ? `${Number(account.unrealized_pnl) >= 0 ? "+" : ""}${fmtNum(Number(account.unrealized_pnl), 2)}`
                          : "—"}
                      </div>
                    </div>
                    <div className="rounded-lg border bg-card/60 p-2">
                      <div className="text-[10px] text-muted-foreground">今日盈亏</div>
                      <div
                        className={cn(
                          "mt-0.5 text-sm font-semibold tabular-nums",
                          Number(account?.day_pnl) > 0 && "text-[color:var(--series-3)]",
                          Number(account?.day_pnl) < 0 && "text-destructive"
                        )}
                      >
                        {account?.day_pnl != null
                          ? `${Number(account.day_pnl) >= 0 ? "+" : ""}${fmtNum(Number(account.day_pnl), 2)}`
                          : "—"}
                        {account?.day_pnl_pct != null ? (
                          <span className="ml-1 text-[10px] font-normal opacity-80">
                            ({Number(account.day_pnl_pct) >= 0 ? "+" : ""}
                            {fmtNum(Number(account.day_pnl_pct), 2)}%)
                          </span>
                        ) : null}
                      </div>
                    </div>
                    <div className="rounded-lg border bg-card/60 p-2">
                      <div className="text-[10px] text-muted-foreground">名义敞口 L/S</div>
                      <div className="mt-0.5 text-xs font-semibold tabular-nums">
                        <span className="text-[color:var(--series-3)]">
                          {fmtNum(Number(account?.long_notional || 0), 0)}
                        </span>
                        {" / "}
                        <span className="text-destructive">
                          {fmtNum(Number(account?.short_notional || 0), 0)}
                        </span>
                      </div>
                    </div>
                  </div>
                  <div className="max-h-[280px] overflow-auto rounded-lg border">
                    <Table>
                      <TableHeader>
                        <TableRow className="bg-muted/40">
                          <TableHead>币种</TableHead>
                          <TableHead className="text-right">张数</TableHead>
                          <TableHead className="text-right">标记价</TableHead>
                          <TableHead className="text-right">名义</TableHead>
                          <TableHead className="text-right">未实现</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {(account?.positions || []).length > 0
                          ? (account?.positions || []).map((p) => (
                              <TableRow key={p.okx_id} className="transition hover:bg-muted/50">
                                <TableCell>
                                  <span className="font-medium">{p.symbol_short}</span>
                                  <span
                                    className={cn(
                                      "ml-1 text-[10px]",
                                      p.side === "long" ? "text-[color:var(--series-3)]" : "text-destructive"
                                    )}
                                  >
                                    {p.side === "long" ? "多" : "空"}
                                  </span>
                                </TableCell>
                                <TableCell
                                  className={cn(
                                    "text-right tabular-nums",
                                    p.contracts > 0 && "text-[color:var(--series-3)]",
                                    p.contracts < 0 && "text-destructive"
                                  )}
                                >
                                  {fmtNum(p.contracts, 4)}
                                </TableCell>
                                <TableCell className="text-right tabular-nums text-xs">
                                  {fmtNum(p.mark_price, p.mark_price < 10 ? 4 : 2)}
                                </TableCell>
                                <TableCell className="text-right tabular-nums text-xs">
                                  {fmtNum(Math.abs(p.notional_usdt), 1)}
                                </TableCell>
                                <TableCell
                                  className={cn(
                                    "text-right tabular-nums font-medium",
                                    p.upl_usdt > 0 && "text-[color:var(--series-3)]",
                                    p.upl_usdt < 0 && "text-destructive"
                                  )}
                                >
                                  {p.upl_usdt >= 0 ? "+" : ""}
                                  {fmtNum(p.upl_usdt, 2)}
                                </TableCell>
                              </TableRow>
                            ))
                          : Object.entries(account?.positions_contracts || {})
                              .filter(([, v]) => Math.abs(Number(v)) > 1e-8)
                              .map(([k, v]) => (
                                <TableRow key={k} className="transition hover:bg-muted/50">
                                  <TableCell>{k.replace("-USDT-SWAP", "")}</TableCell>
                                  <TableCell
                                    className={cn(
                                      "text-right tabular-nums",
                                      Number(v) > 0 && "text-[color:var(--series-3)]",
                                      Number(v) < 0 && "text-destructive"
                                    )}
                                  >
                                    {fmtNum(Number(v), 4)}
                                  </TableCell>
                                  <TableCell colSpan={3} className="text-right text-xs text-muted-foreground">
                                    —
                                  </TableCell>
                                </TableRow>
                              ))}
                        {!account?.positions_contracts && !(account?.positions || []).length && (
                          <TableRow>
                            <TableCell colSpan={5} className="text-sm text-muted-foreground">
                              启动 <code className="rounded bg-muted px-1">python scripts/desk_api.py</code>
                            </TableCell>
                          </TableRow>
                        )}
                        {(account?.positions || []).length === 0 &&
                          Object.values(account?.positions_contracts || {}).every((v) => Math.abs(Number(v)) < 1e-8) && (
                            <TableRow>
                              <TableCell colSpan={5} className="text-sm text-muted-foreground">
                                暂无持仓
                              </TableCell>
                            </TableRow>
                          )}
                      </TableBody>
                    </Table>
                  </div>
                </CardContent>
              </Card>
              <Card className="border-0 shadow-sm ring-1 ring-border/60">
                <CardHeader className="pb-2">
                  <CardTitle className="text-base">买卖标记 / 近期操作</CardTitle>
                  <CardDescription>循环下单会写入 logs/demo 与 markers</CardDescription>
                </CardHeader>
                <CardContent>
                  <div className="max-h-[280px] overflow-auto rounded-lg border">
                    <Table>
                      <TableHeader>
                        <TableRow className="bg-muted/40">
                          <TableHead>时间</TableHead>
                          <TableHead>方向</TableHead>
                          <TableHead>备注</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {markers.slice().reverse().slice(0, 40).map((m, i) => (
                          <TableRow key={i} className="transition hover:bg-muted/50">
                            <TableCell className="text-xs tabular-nums">{shortTime(m.time)}</TableCell>
                            <TableCell className={m.side === "buy" ? "text-[color:var(--series-3)]" : "text-destructive"}>{m.side === "buy" ? "买入" : "卖出"}</TableCell>
                            <TableCell className="text-xs text-muted-foreground">{m.text || "—"}</TableCell>
                          </TableRow>
                        ))}
                        {markers.length === 0 && (
                          <TableRow>
                            <TableCell colSpan={3} className="text-sm text-muted-foreground">尚无买卖标记 · 启动轮询或单次决策后显示</TableCell>
                          </TableRow>
                        )}
                      </TableBody>
                    </Table>
                  </div>
                  {historyItems.length > 0 ? (
                    <p className="mt-2 text-[11px] text-muted-foreground">历史记录 {historyItems.length} 条（API /api/history）</p>
                  ) : null}
                </CardContent>
              </Card>
            </div>
          </div>
        )}

        <footer className="app-footer border-t py-4 text-center text-xs text-muted-foreground">
          研究 / OKX 模拟盘 · 非投资建议 · 密钥仅本地 .env · 布局 fixed flex · 正文不可选中
        </footer>
        </div>
      </main>
    </div>
  )
}
