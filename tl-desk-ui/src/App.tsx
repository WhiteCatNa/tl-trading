import { useEffect, useMemo, useState } from "react"
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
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
  Layers,
  ListOrdered,
  Shield,
  Sparkles,
  Waves,
} from "lucide-react"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Separator } from "@/components/ui/separator"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { cn } from "@/lib/utils"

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

const REGIME_ZH: Record<string, string> = {
  trend: "趋势",
  chop: "震荡",
  stress: "压力",
  "n/a": "未知",
}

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
    <div className="rounded-xl border bg-card/80 p-4 shadow-sm">
      <div className="text-[11px] uppercase tracking-[0.12em] text-muted-foreground">{label}</div>
      <div
        className={cn(
          "mt-2 text-2xl font-semibold tabular-nums tracking-tight",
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
    <div className="viz-root rounded-xl border p-4">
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

export default function App() {
  const [data, setData] = useState<Dash | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [theme, setTheme] = useState<"light" | "dark">("light")

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark")
  }, [theme])

  useEffect(() => {
    fetch("/dashboard.json")
      .then((r) => {
        if (!r.ok) throw new Error(`dashboard.json ${r.status}`)
        return r.json()
      })
      .then(setData)
      .catch((e) => setErr(String(e)))
  }, [])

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

  const attrRows = useMemo(() => {
    if (!data) return []
    const keys = Object.keys(data.attribution_cum.series)
    return data.attribution_cum.t.map((t, i) => {
      const row: Record<string, string | number> = { t: shortTime(t) }
      keys.forEach((k) => {
        row[agentName(k, agentLabels)] = data.attribution_cum.series[k][i] ?? 0
      })
      return row
    })
  }, [data, agentLabels])

  const weightBars = useMemo(() => {
    if (!data) return []
    return data.latest_weights.symbols.map((s, i) => ({
      币种: s.replace("-USDT-SWAP", "").replace("/USDT:USDT", ""),
      权重: data.latest_weights.weights[i] ?? 0,
    }))
  }, [data])

  const regimeCounts = useMemo(() => {
    if (!data) return [] as { name: string; n: number }[]
    const c: Record<string, number> = {}
    data.step.regimes.forEach((r) => {
      const zh = REGIME_ZH[r || "n/a"] || r || "未知"
      c[zh] = (c[zh] || 0) + 1
    })
    return Object.entries(c).map(([name, n]) => ({ name, n }))
  }, [data])

  if (err) {
    return (
      <div className="mx-auto max-w-3xl p-10">
        <h1 className="text-2xl font-semibold">仪表盘数据缺失</h1>
        <p className="mt-2 text-muted-foreground">
          请先运行{" "}
          <code className="rounded bg-muted px-1">python scripts/run_system.py --mode backtest</code>
          ，再复制{" "}
          <code className="rounded bg-muted px-1">logs/dashboard/latest.json</code> 到{" "}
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
  const totalReturn = Number(m.total_return ?? 0)
  const sharpe = Number(m.sharpe ?? 0)
  const mdd = Number(m.max_drawdown ?? 0)
  const gross = Number(m.avg_gross_exposure ?? 0)
  const net = Number(m.abs_avg_net ?? m.avg_net_exposure ?? 0)
  const turn = Number(m.avg_turnover ?? 0)
  const agentKeys = Object.keys(data.agent_weights.series)
  const ops = data.operations
  const tickets = ops?.tickets ?? []
  const actionLog = data.action_log ?? []
  const pipeline = Array.isArray(data.algorithm.pipeline) ? data.algorithm.pipeline : []

  return (
    <div className="min-h-screen bg-[radial-gradient(1200px_600px_at_10%_-10%,hsl(212_68%_50%/0.08),transparent),radial-gradient(900px_500px_at_100%_0%,hsl(24_80%_55%/0.06),transparent)]">
      <header className="border-b bg-background/80 backdrop-blur">
        <div className="mx-auto flex max-w-[1400px] items-start justify-between gap-6 px-6 py-6">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant="outline" className="rounded-full border-[color:var(--series-1)]/30 text-[color:var(--series-1)]">
                市场中性
              </Badge>
              <Badge variant="secondary" className="rounded-full">
                多 Agent
              </Badge>
              <Badge variant="secondary" className="rounded-full">
                LSTM-PPO
              </Badge>
              {ops ? (
                <Badge
                  className={cn(
                    "rounded-full",
                    ops.allowed ? "bg-[color:var(--series-3)]/15 text-[color:var(--series-3)]" : "bg-destructive/15 text-destructive"
                  )}
                  variant="outline"
                >
                  {ops.allowed ? "风控放行" : "风控拦截"}
                </Badge>
              ) : null}
            </div>
            <h1 className="mt-3 text-3xl font-semibold tracking-tight md:text-4xl">{data.title}</h1>
            <p className="mt-1 max-w-2xl text-sm text-muted-foreground">{data.subtitle}</p>
            <p className="mt-2 text-xs text-muted-foreground">
              生成时间 {new Date(data.generated_at).toLocaleString("zh-CN")} · 样本步数 {String(m.n_steps ?? "—")}
              {ops?.as_of ? ` · 决策时点 ${shortTime(ops.as_of)}` : ""}
            </p>
          </div>
          <button
            type="button"
            onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
            className="rounded-lg border px-3 py-1.5 text-xs text-muted-foreground hover:bg-muted"
          >
            {theme === "light" ? "深色" : "浅色"}
          </button>
        </div>
      </header>

      <main className="mx-auto max-w-[1400px] space-y-6 px-6 py-6">
        {/* KPI */}
        <section className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
          <StatTile label="区间收益" value={fmtPct(totalReturn)} tone={totalReturn >= 0 ? "good" : "bad"} hint="已扣成本" />
          <StatTile label="夏普比率" value={fmtNum(sharpe, 2)} tone={sharpe >= 0 ? "good" : "bad"} hint="年化" />
          <StatTile label="最大回撤" value={fmtPct(mdd)} tone="bad" />
          <StatTile label="平均总敞口" value={fmtNum(gross, 3)} hint="Σ|权重| ≈ 1" />
          <StatTile label="平均净敞口" value={fmtNum(Math.abs(net), Math.abs(net) < 1e-3 ? 6 : 3)} hint="应接近 0" tone="good" />
          <StatTile label="平均换手" value={fmtNum(turn, 3)} hint="每根 K 线 L1" />
        </section>

        {/* Concrete operations hero */}
        {ops ? (
          <section className="grid gap-4 lg:grid-cols-12">
            <Card className="border-0 shadow-sm ring-1 ring-border/60 lg:col-span-4">
              <CardHeader className="pb-2">
                <CardTitle className="flex items-center gap-2 text-base">
                  <ListOrdered className="h-4 w-4" />
                  本根 K 线操作摘要
                </CardTitle>
                <CardDescription>
                  状态：{ops.regime_zh} · 权益 {fmtMoney(ops.equity_usdt)}
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="grid grid-cols-2 gap-3">
                  <div className="rounded-lg bg-muted/50 p-3">
                    <div className="text-xs text-muted-foreground">多头腿数</div>
                    <div className="mt-1 text-xl font-semibold tabular-nums">{ops.summary.n_long}</div>
                  </div>
                  <div className="rounded-lg bg-muted/50 p-3">
                    <div className="text-xs text-muted-foreground">空头腿数</div>
                    <div className="mt-1 text-xl font-semibold tabular-nums">{ops.summary.n_short}</div>
                  </div>
                  <div className="rounded-lg bg-muted/50 p-3">
                    <div className="text-xs text-muted-foreground">需调仓币种</div>
                    <div className="mt-1 text-xl font-semibold tabular-nums">{ops.summary.n_rebalance}</div>
                  </div>
                  <div className="rounded-lg bg-muted/50 p-3">
                    <div className="text-xs text-muted-foreground">总敞口 / 净敞口</div>
                    <div className="mt-1 text-sm font-semibold tabular-nums">
                      {fmtNum(ops.gross, 3)} / {fmtNum(ops.net, 4)}
                    </div>
                  </div>
                </div>
                <div className="rounded-lg border p-3 text-sm">
                  <div className="mb-2 flex items-center justify-between">
                    <span className="text-muted-foreground">多头名义</span>
                    <span className="tabular-nums font-medium text-[color:var(--div-pos)]">
                      {fmtMoney(ops.summary.long_notional)}
                    </span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-muted-foreground">空头名义</span>
                    <span className="tabular-nums font-medium text-[color:var(--div-neg)]">
                      {fmtMoney(ops.summary.short_notional)}
                    </span>
                  </div>
                </div>
                <div>
                  <div className="mb-2 text-xs font-medium text-muted-foreground">本步 Agent 混合权重</div>
                  <div className="space-y-2">
                    {Object.entries(ops.agent_weights || {})
                      .sort((a, b) => Number(b[1]) - Number(a[1]))
                      .map(([k, v]) => (
                        <div key={k} className="flex items-center gap-2 text-sm">
                          <span className="h-2 w-2 rounded-full" style={{ background: agentColors[k] || "#888" }} />
                          <span className="w-20">{agentName(k, agentLabels)}</span>
                          <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-muted">
                            <div
                              className="h-full rounded-full"
                              style={{ width: `${Math.min(100, Number(v) * 100)}%`, background: agentColors[k] || "#888" }}
                            />
                          </div>
                          <span className="w-12 text-right tabular-nums text-muted-foreground">{fmtPct(Number(v), 0)}</span>
                        </div>
                      ))}
                  </div>
                </div>
              </CardContent>
            </Card>

            <Card className="border-0 shadow-sm ring-1 ring-border/60 lg:col-span-8">
              <CardHeader className="pb-2">
                <CardTitle className="text-base">具体调仓指令（目标仓位）</CardTitle>
                <CardDescription>
                  美元中性投影后的目标权重 · 名义按当前权益 {fmtMoney(ops.equity_usdt)} 估算 · 仅研究/模拟
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="max-h-[420px] overflow-auto rounded-lg border">
                  <Table>
                    <TableHeader>
                      <TableRow className="bg-muted/40">
                        <TableHead>币种</TableHead>
                        <TableHead>方向</TableHead>
                        <TableHead>动作</TableHead>
                        <TableHead className="text-right">目标权重</TableHead>
                        <TableHead className="text-right">变动 Δ</TableHead>
                        <TableHead className="text-right">目标名义</TableHead>
                        <TableHead className="text-right">调仓名义</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {tickets.map((t) => (
                        <TableRow key={t.symbol}>
                          <TableCell className="font-medium">{t.symbol_short}</TableCell>
                          <TableCell>
                            <span
                              className={cn(
                                "inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs",
                                t.side === "多头"
                                  ? "bg-[color:var(--div-pos)]/10 text-[color:var(--div-pos)]"
                                  : "bg-[color:var(--div-neg)]/10 text-[color:var(--div-neg)]"
                              )}
                            >
                              {t.side === "多头" ? <ArrowUpRight className="h-3 w-3" /> : <ArrowDownRight className="h-3 w-3" />}
                              {t.side}
                            </span>
                          </TableCell>
                          <TableCell>
                            <Badge variant="outline" className="rounded-full font-normal">
                              {t.action}
                            </Badge>
                          </TableCell>
                          <TableCell className="text-right tabular-nums">{fmtPct(t.weight, 2)}</TableCell>
                          <TableCell
                            className={cn(
                              "text-right tabular-nums",
                              t.delta_weight > 0 && "text-[color:var(--div-pos)]",
                              t.delta_weight < 0 && "text-[color:var(--div-neg)]"
                            )}
                          >
                            {t.delta_weight > 0 ? "+" : ""}
                            {fmtPct(t.delta_weight, 2)}
                          </TableCell>
                          <TableCell className="text-right tabular-nums">{fmtMoney(t.notional_usdt)}</TableCell>
                          <TableCell className="text-right tabular-nums">{fmtMoney(t.delta_notional_usdt)}</TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </div>
              </CardContent>
            </Card>
          </section>
        ) : null}

        <section className="grid gap-4 lg:grid-cols-3">
          <Card className="border-0 shadow-sm ring-1 ring-border/60 lg:col-span-2">
            <CardHeader className="pb-2">
              <CardTitle className="text-base">净值曲线</CardTitle>
              <CardDescription>多 Agent 混合组合 · 美元中性约束</CardDescription>
            </CardHeader>
            <CardContent>
              <ChartFrame title="账户净值（USDT）">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={equityRows} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
                    <defs>
                      <linearGradient id="eqFill" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor="var(--series-1)" stopOpacity={0.28} />
                        <stop offset="100%" stopColor="var(--series-1)" stopOpacity={0.02} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                    <XAxis dataKey="t" tick={{ fontSize: 11, fill: "var(--ink-2)" }} minTickGap={28} />
                    <YAxis tick={{ fontSize: 11, fill: "var(--ink-2)" }} width={56} domain={["auto", "auto"]} />
                    <Tooltip contentStyle={tipStyle} />
                    <Area type="monotone" dataKey="净值" name="净值" stroke="var(--series-1)" strokeWidth={2} fill="url(#eqFill)" />
                  </AreaChart>
                </ResponsiveContainer>
              </ChartFrame>
            </CardContent>
          </Card>

          <Card className="border-0 shadow-sm ring-1 ring-border/60">
            <CardHeader className="pb-2">
              <CardTitle className="text-base">Agent 平均混合</CardTitle>
              <CardDescription>先验 × 置信 × 表现 × 多样性</CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              {Object.entries(data.avg_agent_weights || {})
                .sort((a, b) => Number(b[1]) - Number(a[1]))
                .map(([k, v]) => (
                  <div key={k}>
                    <div className="mb-1 flex items-center justify-between text-sm">
                      <span className="flex items-center gap-2">
                        <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: agentColors[k] || "#888" }} />
                        {agentName(k, agentLabels)}
                      </span>
                      <span className="tabular-nums text-muted-foreground">{fmtPct(Number(v), 1)}</span>
                    </div>
                    <div className="h-2 overflow-hidden rounded-full bg-muted">
                      <div
                        className="h-full rounded-full"
                        style={{ width: `${Math.min(100, Number(v) * 100)}%`, background: agentColors[k] || "#888" }}
                      />
                    </div>
                  </div>
                ))}
              <Separator className="my-3" />
              <div className="space-y-2 text-xs leading-relaxed text-muted-foreground">
                <div className="flex items-start gap-2">
                  <Sparkles className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                  <span>{String(data.algorithm.meta)}</span>
                </div>
                <div className="flex items-start gap-2">
                  <Waves className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                  <span>{String(data.algorithm.regime)}</span>
                </div>
                <div className="flex items-start gap-2">
                  <Activity className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                  <span>{String(data.algorithm.rl)}</span>
                </div>
                <div className="flex items-start gap-2">
                  <Shield className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                  <span>{String(data.algorithm.neutralization)}</span>
                </div>
              </div>
            </CardContent>
          </Card>
        </section>

        {/* Recent action log */}
        {actionLog.length > 0 ? (
          <Card className="border-0 shadow-sm ring-1 ring-border/60">
            <CardHeader className="pb-2">
              <CardTitle className="text-base">近期决策流水（最近 {actionLog.length} 根）</CardTitle>
              <CardDescription>每根 K 线：市场状态 · 风控 · Agent 混合 · 归因</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="max-h-[320px] overflow-auto rounded-lg border">
                <Table>
                  <TableHeader>
                    <TableRow className="bg-muted/40">
                      <TableHead>时间</TableHead>
                      <TableHead>状态</TableHead>
                      <TableHead>风控</TableHead>
                      <TableHead className="text-right">总敞口</TableHead>
                      <TableHead className="text-right">净敞口</TableHead>
                      <TableHead>主导 Agent</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {[...actionLog].reverse().map((row, idx) => {
                      const topAgent = Object.entries(row.agent_weights || {}).sort((a, b) => b[1] - a[1])[0]
                      return (
                        <TableRow key={`${row.time}-${idx}`}>
                          <TableCell className="tabular-nums text-xs">{shortTime(row.time)}</TableCell>
                          <TableCell>
                            <Badge variant="secondary" className="rounded-full font-normal">
                              {row.regime}
                            </Badge>
                          </TableCell>
                          <TableCell>
                            <span className={cn("text-xs", row.allowed ? "text-[color:var(--series-3)]" : "text-destructive")}>
                              {row.status}
                            </span>
                          </TableCell>
                          <TableCell className="text-right tabular-nums">{fmtNum(row.gross, 3)}</TableCell>
                          <TableCell className="text-right tabular-nums">{fmtNum(row.net, 4)}</TableCell>
                          <TableCell className="text-sm">
                            {topAgent ? (
                              <span>
                                {topAgent[0]} <span className="text-muted-foreground">({fmtPct(topAgent[1], 0)})</span>
                              </span>
                            ) : (
                              "—"
                            )}
                          </TableCell>
                        </TableRow>
                      )
                    })}
                  </TableBody>
                </Table>
              </div>
            </CardContent>
          </Card>
        ) : null}

        <Tabs defaultValue="agents" className="space-y-4">
          <TabsList className="bg-muted/70">
            <TabsTrigger value="agents">Agent 权重</TabsTrigger>
            <TabsTrigger value="attr">收益归因</TabsTrigger>
            <TabsTrigger value="book">持仓结构</TabsTrigger>
            <TabsTrigger value="corr">币间相关</TabsTrigger>
            <TabsTrigger value="regime">市场状态</TabsTrigger>
            <TabsTrigger value="pipeline">决策链路</TabsTrigger>
          </TabsList>

          <TabsContent value="agents">
            <ChartFrame
              title="Meta Agent 权重时序"
              legend={
                <div className="flex flex-wrap gap-3 text-xs text-muted-foreground">
                  {agentKeys.map((k) => (
                    <span key={k} className="inline-flex items-center gap-1.5">
                      <span className="h-2 w-2 rounded-full" style={{ background: agentColors[k] }} />
                      {agentName(k, agentLabels)}
                    </span>
                  ))}
                </div>
              }
            >
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={agentRows} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                  <XAxis dataKey="t" tick={{ fontSize: 11, fill: "var(--ink-2)" }} minTickGap={28} />
                  <YAxis tick={{ fontSize: 11, fill: "var(--ink-2)" }} width={40} domain={[0, "auto"]} />
                  <Tooltip contentStyle={tipStyle} />
                  <Legend />
                  {agentKeys.map((k) => (
                    <Line
                      key={k}
                      type="monotone"
                      dataKey={agentName(k, agentLabels)}
                      name={agentName(k, agentLabels)}
                      stroke={agentColors[k] || "#888"}
                      strokeWidth={2}
                      dot={false}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </ChartFrame>
          </TabsContent>

          <TabsContent value="attr">
            <ChartFrame title="累计归因（权重 · 收益）">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={attrRows} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                  <XAxis dataKey="t" tick={{ fontSize: 11, fill: "var(--ink-2)" }} minTickGap={28} />
                  <YAxis tick={{ fontSize: 11, fill: "var(--ink-2)" }} width={48} />
                  <Tooltip contentStyle={tipStyle} />
                  <Legend />
                  <ReferenceLine y={0} stroke="hsl(var(--border))" />
                  {Object.keys(data.attribution_cum.series).map((k) => (
                    <Line
                      key={k}
                      type="monotone"
                      dataKey={agentName(k, agentLabels)}
                      name={agentName(k, agentLabels)}
                      stroke={agentColors[k] || "#888"}
                      strokeWidth={2}
                      dot={false}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </ChartFrame>
          </TabsContent>

          <TabsContent value="book" className="grid gap-4 lg:grid-cols-2">
            <ChartFrame title="最新目标权重（多空分歧色）">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={weightBars} margin={{ top: 8, right: 12, left: 0, bottom: 24 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                  <XAxis dataKey="币种" tick={{ fontSize: 11, fill: "var(--ink-2)" }} interval={0} angle={-25} textAnchor="end" height={50} />
                  <YAxis tick={{ fontSize: 11, fill: "var(--ink-2)" }} width={48} />
                  <Tooltip contentStyle={tipStyle} />
                  <ReferenceLine y={0} stroke="hsl(var(--border))" />
                  <Bar dataKey="权重" name="权重" radius={[4, 4, 0, 0]}>
                    {weightBars.map((row, i) => (
                      <Cell key={i} fill={row.权重 >= 0 ? "var(--div-pos)" : "var(--div-neg)"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </ChartFrame>
            <ChartFrame title="总敞口 / 换手 / |净敞口|">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart
                  data={data.step.t.map((t, i) => ({
                    t: shortTime(t),
                    总敞口: data.step.gross[i],
                    换手: data.step.turnover[i],
                    净敞口绝对值: Math.abs(data.step.net[i] || 0),
                  }))}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                  <XAxis dataKey="t" tick={{ fontSize: 11, fill: "var(--ink-2)" }} minTickGap={28} />
                  <YAxis tick={{ fontSize: 11, fill: "var(--ink-2)" }} width={40} />
                  <Tooltip contentStyle={tipStyle} />
                  <Legend />
                  <Line type="monotone" dataKey="总敞口" stroke="var(--series-1)" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="换手" stroke="var(--series-2)" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="净敞口绝对值" stroke="var(--series-3)" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </ChartFrame>
          </TabsContent>

          <TabsContent value="corr" className="space-y-4">
            <Card className="border-0 shadow-sm ring-1 ring-border/60">
              <CardHeader className="pb-2">
                <CardTitle className="text-base">币种相关矩阵热力图</CardTitle>
                <CardDescription>
                  近 {data.corr_matrix?.window ?? 72} 根 1H 收益相关 · 用于簇压缩与联动分析
                </CardDescription>
              </CardHeader>
              <CardContent>
                {data.corr_matrix?.corr && data.corr_matrix.corr.length > 0 ? (
                  <div className="overflow-auto">
                    <table className="min-w-full border-collapse text-xs">
                      <thead>
                        <tr>
                          <th className="sticky left-0 z-10 bg-card p-2 text-left text-muted-foreground">币种</th>
                          {(data.corr_matrix.symbols || []).map((s) => (
                            <th key={s} className="p-2 text-center font-medium">
                              {String(s).replace("-USDT-SWAP", "")}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {(data.corr_matrix.symbols || []).map((rowSym, i) => (
                          <tr key={rowSym}>
                            <td className="sticky left-0 z-10 bg-card p-2 font-medium">
                              {String(rowSym).replace("-USDT-SWAP", "")}
                            </td>
                            {(data.corr_matrix?.corr?.[i] || []).map((v, j) => {
                              const x = Number(v)
                              const t = Math.max(-1, Math.min(1, x))
                              const bg =
                                t >= 0
                                  ? `rgba(42,120,214,${0.12 + 0.75 * t})`
                                  : `rgba(227,73,72,${0.12 + 0.75 * -t})`
                              return (
                                <td
                                  key={j}
                                  className="p-2 text-center tabular-nums"
                                  style={{ background: bg, color: "var(--ink-1)" }}
                                  title={`${rowSym} vs ${(data.corr_matrix?.symbols || [])[j]}: ${x.toFixed(3)}`}
                                >
                                  {x.toFixed(2)}
                                </td>
                              )
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    {data.corr_matrix.clusters && data.corr_matrix.clusters.length > 0 ? (
                      <div className="mt-4 space-y-2">
                        <div className="text-sm font-medium">谱聚类簇（k=3，高相关市场仍可分组）</div>
                        <div className="flex flex-wrap gap-2">
                          {data.corr_matrix.clusters.map((cl, idx) => (
                            <Badge key={idx} variant="secondary" className="rounded-full font-normal">
                              簇{idx + 1}: {cl.map((s) => String(s).replace("-USDT-SWAP", "")).join(" · ")}
                            </Badge>
                          ))}
                        </div>
                      </div>
                    ) : null}
                  </div>
                ) : (
                  <p className="text-sm text-muted-foreground">
                    暂无相关矩阵。请先运行特征构建与回测以生成 corr_snapshot。
                  </p>
                )}
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="regime">
            <div className="grid gap-4 lg:grid-cols-2">
              <ChartFrame title="市场状态分布（趋势 / 震荡 / 压力）">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={regimeCounts}>
                    <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                    <XAxis dataKey="name" tick={{ fontSize: 12, fill: "var(--ink-2)" }} />
                    <YAxis tick={{ fontSize: 11, fill: "var(--ink-2)" }} width={36} />
                    <Tooltip contentStyle={tipStyle} />
                    <Bar dataKey="n" name="K线数" fill="var(--series-4)" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </ChartFrame>
              <Card className="border-0 shadow-sm ring-1 ring-border/60">
                <CardHeader>
                  <CardTitle className="flex items-center gap-2 text-base">
                    <Layers className="h-4 w-4" /> 状态如何改操作
                  </CardTitle>
                  <CardDescription>RegimeAgent 对 Meta 先验的缩放</CardDescription>
                </CardHeader>
                <CardContent className="space-y-3 text-sm leading-relaxed text-muted-foreground">
                  <div className="rounded-lg border p-3">
                    <div className="font-medium text-foreground">趋势</div>
                    <p className="mt-1">提高动量、强化学习权重；压低均值回归。</p>
                  </div>
                  <div className="rounded-lg border p-3">
                    <div className="font-medium text-foreground">震荡</div>
                    <p className="mt-1">提高均值回归；降低动量。</p>
                  </div>
                  <div className="rounded-lg border p-3">
                    <div className="font-medium text-foreground">压力</div>
                    <p className="mt-1">提高质量/低波与流动性偏好；降低激进动量；相关簇压缩更严。</p>
                  </div>
                </CardContent>
              </Card>
            </div>
          </TabsContent>

          <TabsContent value="pipeline">
            <Card className="border-0 shadow-sm ring-1 ring-border/60">
              <CardHeader>
                <CardTitle className="text-base">完整决策链路</CardTitle>
                <CardDescription>从特征到调仓指令的每一步</CardDescription>
              </CardHeader>
              <CardContent>
                <ol className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">
                  {(pipeline.length ? pipeline : [
                    "1. 特征截面标准化",
                    "2. 币间联系（PCA / 共跳 / 相关图 / 量能同步）",
                    "3. 多路信号并行",
                    "4. 状态机调节先验",
                    "5. Meta 多样性混合",
                    "6. 相关簇压缩 + 风控",
                    "7. 生成调仓指令",
                  ]).map((step, i) => (
                    <li key={i} className="rounded-xl border bg-card p-4 shadow-sm">
                      <div className="text-xs text-muted-foreground">步骤 {i + 1}</div>
                      <div className="mt-1 text-sm font-medium leading-relaxed">{String(step).replace(/^\d+\.\s*/, "")}</div>
                    </li>
                  ))}
                </ol>
              </CardContent>
            </Card>
          </TabsContent>
        </Tabs>

        <footer className="border-t py-6 text-center text-xs text-muted-foreground">
          仅供研究与模拟 · 非投资建议 · 切勿在聊天中发送实盘 API 密钥
        </footer>
      </main>
    </div>
  )
}
