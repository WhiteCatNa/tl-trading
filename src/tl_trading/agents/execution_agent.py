"""ExecutionAgent — turns approved weights into (paper) orders."""

from __future__ import annotations

from typing import Any

import numpy as np
from loguru import logger

from tl_trading.agents.base import AgentRole, BaseAgent, MessageBus, PortfolioDecision
from tl_trading.config import AppConfig, SymbolSpec
from tl_trading.paper.broker import PaperBroker


class ExecutionAgent(BaseAgent):
    role = AgentRole.EXECUTION

    def __init__(
        self,
        cfg: AppConfig,
        bus: MessageBus | None = None,
        dry_run: bool | None = None,
    ) -> None:
        super().__init__(bus=bus)
        self.cfg = cfg
        self.dry_run = cfg.paper.dry_run if dry_run is None else dry_run
        self.broker: PaperBroker | None = None
        self.current_weights: np.ndarray | None = None
        self.equity: float = cfg.backtest.initial_equity
        self.order_log: list[dict[str, Any]] = []
        self.active_symbols: list[SymbolSpec] = list(cfg.symbols)
        # offline=True: never hit network (used for historical backtest speed)
        self.offline: bool = False
        self.leverage: float = 1.0
        self.margin_buffer: float = 0.80
        self.max_name_notional: float = 0.0
        # A failed live reconciliation makes subsequent target changes unsafe.
        self.alignment_blocked: bool = False

    def setup(self, context: dict[str, Any]) -> None:
        # Prefer symbols actually present in the feature panel (after smart drop)
        panel_syms = context.get("symbols")
        if panel_syms:
            by_id = {s.okx_id: s for s in self.cfg.symbols}
            self.active_symbols = []
            for sid in panel_syms:
                if sid in by_id:
                    self.active_symbols.append(by_id[sid])
                else:
                    base = str(sid).replace("-USDT-SWAP", "")
                    self.active_symbols.append(
                        SymbolSpec(okx_id=str(sid), ccxt_symbol=f"{base}/USDT:USDT")
                    )
        else:
            self.active_symbols = list(self.cfg.symbols)

        self.offline = bool(context.get("offline_execution", False))
        self.alignment_blocked = False
        risk_cfg = context.get("risk_cfg") or {}
        self.leverage = float(risk_cfg.get("leverage", getattr(self.cfg.paper, "leverage", 1.0) or 1.0))
        self.margin_buffer = float(risk_cfg.get("margin_buffer", 0.75))
        self.max_name_notional = float(risk_cfg.get("max_name_notional", 0.0) or 0.0)
        self.broker = None if self.offline else PaperBroker(self.active_symbols, dry_run=self.dry_run)
        # Prefer live broker equity over cfg initial (demo ~5k vs default 10k)
        self.equity = float(context.get("initial_equity", self.cfg.backtest.initial_equity))
        if self.broker is not None and not self.offline:
            try:
                eq_live = float(self.broker.fetch_equity())
                if eq_live > 0 and np.isfinite(eq_live):
                    self.equity = eq_live
            except Exception:
                pass
        n = context.get("n_assets") or len(self.active_symbols)
        # Prefer exchange book over zeros so first bar doesn't full-rebalance from flat
        self.current_weights = np.zeros(int(n), dtype=np.float64)
        if self.broker is not None and not self.offline:
            try:
                book = self.sync_book_from_exchange()
                if book is not None:
                    self.current_weights = book
            except Exception:
                pass
        logger.info(
            "[ExecutionAgent] dry_run={} offline={} equity={:.2f} n_symbols={}",
            self.dry_run,
            self.offline,
            self.equity,
            len(self.active_symbols),
        )

    def execute(self, decision: PortfolioDecision) -> dict[str, Any]:
        from tl_trading.utils.robust import sanitize_weights

        n = len(self.active_symbols) if self.active_symbols else int(
            np.asarray(decision.weights).reshape(-1).size
        )
        if n <= 0:
            raise ValueError("ExecutionAgent has no active symbols and empty decision weights")
        if self.current_weights is None or int(np.asarray(self.current_weights).reshape(-1).size) != n:
            self.current_weights = np.zeros(n, dtype=np.float64)

        if not decision.allowed:
            result = {
                "executed": False,
                "reason": decision.reasons,
                "weights": self.current_weights.tolist(),
                "ok": True,
                "status": "blocked",
                "message": "risk blocked",
            }
            self.publish("execution.skipped", result)
            return result

        target = sanitize_weights(decision.weights, n=n)
        raw_n = int(np.asarray(decision.weights).reshape(-1).size)
        if raw_n != n and len(self.active_symbols) > 0:
            raise ValueError(
                f"weight dim {raw_n} != active symbols {n} "
                f"({[s.okx_id for s in self.active_symbols]})"
            )

        # A confirmed demo order needs fresh account, margin, position and
        # market reads. Never continue with configured/research equity after a
        # failed dependency read.
        if not self.offline and not self.dry_run and self.broker is not None:
            try:
                readiness = self.broker.verify_order_readiness()
                self.set_equity(float(readiness["equity"]))
            except Exception as e:  # Fail closed for any unexpected readiness failure.
                reason = f"demo execution safety block: {e}"
                result = {
                    "executed": False,
                    "ok": False,
                    "status": "safety_blocked",
                    "message": reason,
                    "aligned": False,
                    "turnover": 0.0,
                    "weights": self.current_weights.tolist(),
                    "target_weights": target.tolist(),
                    "gross": float(np.sum(np.abs(target))),
                    "net": float(np.sum(target)),
                    "orders": [],
                    "dry_run": self.dry_run,
                    "offline": self.offline,
                    "equity": float(self.equity),
                    "symbols": [s.okx_id for s in self.active_symbols],
                    "fill_diag": {"n_orders": 0, "n_ok": 0, "n_err": 1, "reasons": [reason]},
                    "reconcile": {"aligned": False, "note": "readiness_failed"},
                    "why_no_fill": [reason],
                }
                self.order_log.append(result)
                self.publish("execution.failed", result)
                return result

        turnover = float(np.sum(np.abs(target - self.current_weights)))
        if self.alignment_blocked and not self.offline:
            reducing = bool(np.sum(np.abs(target)) <= np.sum(np.abs(self.current_weights)) + 1e-12)
            if not reducing:
                result = {
                    "executed": False,
                    "ok": False,
                    "status": "unaligned_blocked",
                    "message": "live target blocked until exchange reconciliation succeeds",
                    "aligned": False,
                    "turnover": turnover,
                    "weights": self.current_weights.tolist(),
                    "target_weights": target.tolist(),
                    "dry_run": self.dry_run,
                    "offline": self.offline,
                    "why_no_fill": ["previous reconcile failed; risk increases are blocked"],
                }
                self.order_log.append(result)
                self.publish("execution.skipped", result)
                return result
        fill_diag: dict[str, Any] = {}
        orders: list[dict[str, Any]] = []
        reconcile: dict[str, Any] = {}
        if self.offline or self.broker is None:
            # Fast path for research backtests — no ticker network
            orders = [
                {
                    "okx_id": s.okx_id,
                    "symbol": s.ccxt_symbol,
                    "weight": float(target[i]),
                    "target_notional": float(target[i] * self.equity),
                    "side": "buy" if target[i] >= 0 else "sell",
                    "offline": True,
                }
                for i, s in enumerate(self.active_symbols)
                if abs(target[i]) > 1e-8
            ]
            fill_diag = {
                "n_orders": len(orders),
                "n_ok": len(orders),
                "n_err": 0,
                "offline": True,
                "reasons": ["offline backtest path — no exchange orders"],
            }
            self.current_weights = target.copy()
            reconcile = {"aligned": True, "note": "offline"}
        else:
            # Always size against live equity (cfg 10k vs demo 5k was 2× notional blowup)
            try:
                if self.broker is not None and getattr(self.broker, "_has_keys", False):
                    eq_live = float(self.broker.fetch_equity())
                    if eq_live > 0 and np.isfinite(eq_live):
                        self.equity = eq_live
            except Exception as e:  # noqa: BLE001
                logger.debug("live equity refresh skipped: {}", e)

            # Always query exchange book first. With positions: only residual top-up
            # (rebalance_to_weights already uses target−current deltas).
            min_l1 = float(getattr(self.cfg.paper, "min_rebalance_l1", 0.20) or 0.20)
            try:
                min_l1 = max(
                    min_l1,
                    float(getattr(self.cfg.env, "min_rebalance_l1", 0.0) or 0.0),
                )
            except Exception:
                pass
            if min_l1 <= 0:
                min_l1 = 0.20
            force_fill = not self.dry_run
            book = None
            n_open = 0
            try:
                book = self.sync_book_from_exchange()
                if book is not None:
                    n_open = int(np.sum(np.abs(book) > 1e-8))
                    l1 = float(np.sum(np.abs(target - book)))
                    if n_open > 0:
                        logger.info(
                            "[ExecutionAgent] book has {} names · residual L1={:.4f} → top-up only",
                            n_open,
                            l1,
                        )
                    # Soft hold (dry-run / loop): skip micro residuals
                    if not force_fill and l1 < min_l1:
                        logger.info(
                            "[ExecutionAgent] HOLD residual L1={:.4f} < min_l1={:.4f} — no top-up",
                            l1,
                            min_l1,
                        )
                        self.current_weights = book.copy()
                        fill_diag = {
                            "n_orders": 0,
                            "n_ok": 0,
                            "n_err": 0,
                            "n_hold": n,
                            "hold": True,
                            "mode": "top_up" if n_open > 0 else "open_new",
                            "existing_positions": n_open,
                            "residual_l1": l1,
                            "reasons": [
                                f"hold: residual L1 {l1:.4f} < min_rebalance_l1 {min_l1:.4f}"
                                + (f" · 已有持仓 {n_open}" if n_open else "")
                            ],
                        }
                        reconcile = {"aligned": True, "note": "hold_gate"}
                        result = {
                            "executed": False,
                            "ok": True,
                            "status": "hold",
                            "message": fill_diag["reasons"][0],
                            "aligned": True,
                            "turnover": l1,
                            "weights": book.tolist(),
                            "target_weights": target.tolist(),
                            "gross": float(np.sum(np.abs(target))),
                            "net": float(np.sum(target)),
                            "orders": [],
                            "dry_run": self.dry_run,
                            "offline": self.offline,
                            "equity": float(self.equity),
                            "symbols": [s.okx_id for s in self.active_symbols],
                            "fill_diag": fill_diag,
                            "reconcile": reconcile,
                            "why_no_fill": fill_diag["reasons"],
                        }
                        self.order_log.append(result)
                        self.publish("execution.skipped", result)
                        return result
                    # Confirm: still only residual, but skip if dust residual
                    if force_fill and l1 < 1e-4:
                        logger.info(
                            "[ExecutionAgent] already aligned (L1={:.6f}) — skip orders",
                            l1,
                        )
                        self.current_weights = book.copy()
                        fill_diag = {
                            "n_orders": 0,
                            "n_ok": 0,
                            "n_err": 0,
                            "n_hold": n,
                            "hold": True,
                            "mode": "top_up",
                            "existing_positions": n_open,
                            "residual_l1": l1,
                            "reasons": [f"aligned: residual L1 {l1:.6f} — 已有持仓无需补齐"],
                        }
                        result = {
                            "executed": False,
                            "ok": True,
                            "status": "hold",
                            "message": fill_diag["reasons"][0],
                            "aligned": True,
                            "turnover": l1,
                            "weights": book.tolist(),
                            "target_weights": target.tolist(),
                            "gross": float(np.sum(np.abs(target))),
                            "net": float(np.sum(target)),
                            "orders": [],
                            "dry_run": self.dry_run,
                            "offline": self.offline,
                            "equity": float(self.equity),
                            "symbols": [s.okx_id for s in self.active_symbols],
                            "fill_diag": fill_diag,
                            "reconcile": {"aligned": True, "note": "already_aligned"},
                            "why_no_fill": fill_diag["reasons"],
                        }
                        self.order_log.append(result)
                        self.publish("execution.skipped", result)
                        return result
                    if force_fill:
                        logger.info(
                            "[ExecutionAgent] top-up residual L1={:.4f} (confirm, existing={})",
                            l1,
                            n_open,
                        )
            except Exception as e:  # noqa: BLE001
                logger.debug("book query / hold-gate skipped: {}", e)

            max_leg = float(self.max_name_notional) if self.max_name_notional > 0 else 50_000.0
            try:
                orders = self.broker.rebalance_to_weights(
                    target,
                    equity=self.equity,
                    order_type=self.cfg.paper.order_type,
                    min_notional=float(getattr(self.cfg.paper, "min_notional_usdt", 10.0)),
                    max_notional=max_leg,
                    leverage=float(self.leverage),
                    margin_buffer=float(self.margin_buffer),
                )
            except Exception as e:  # noqa: BLE001 — never crash live loop on order batch
                logger.exception("[ExecutionAgent] rebalance_to_weights failed: {}", e)
                orders = []
                fill_diag = {
                    "n_orders": 0,
                    "n_ok": 0,
                    "n_err": 1,
                    "mode": "top_up" if n_open > 0 else "open_new",
                    "existing_positions": n_open,
                    "reasons": [f"rebalance exception: {e}"],
                    "errors": [{"symbol": "*", "error": str(e)}],
                }
            else:
                fill_diag = self.broker.summarize_orders(orders)
                fill_diag["mode"] = "top_up" if n_open > 0 else "open_new"
                fill_diag["existing_positions"] = n_open

            if fill_diag.get("n_err"):
                logger.error(
                    "[ExecutionAgent] exchange rejections: {} | {}",
                    fill_diag["n_err"],
                    fill_diag.get("reasons"),
                )
                for e in fill_diag.get("errors") or []:
                    logger.error("  {} → {}", e.get("symbol"), e.get("error"))
            elif fill_diag.get("n_sim"):
                logger.info(
                    "[ExecutionAgent] dry-run simulated {} legs | reasons={}",
                    fill_diag["n_sim"],
                    fill_diag.get("reasons"),
                )
            else:
                logger.info(
                    "[ExecutionAgent] placed ok={} hold={} equity={:.2f}",
                    fill_diag.get("n_ok"),
                    fill_diag.get("n_hold"),
                    self.equity,
                )

            # Post-fill: re-query positions and try residual alignment before next flow
            if not self.dry_run:
                try:
                    reconcile = self.broker.reconcile_positions(
                        order_type=self.cfg.paper.order_type,
                        max_rounds=3 if not self.dry_run else 2,
                    )
                    fill_diag["reconcile"] = {
                        "aligned": reconcile.get("aligned"),
                        "rounds": reconcile.get("rounds"),
                        "n_corrective": len(reconcile.get("corrective_orders") or []),
                        "n_errors": len(reconcile.get("errors") or []),
                        "misaligned": reconcile.get("misaligned") or [],
                    }
                    if reconcile.get("aligned"):
                        self.alignment_blocked = False
                        logger.info("[ExecutionAgent] book ALIGNED with targets")
                    else:
                        self.alignment_blocked = True
                        logger.warning(
                            "[ExecutionAgent] book NOT fully aligned: {}",
                            reconcile.get("misaligned"),
                        )
                except Exception as e:  # noqa: BLE001
                    logger.exception("[ExecutionAgent] reconcile failed: {}", e)
                    self.alignment_blocked = True
                    reconcile = {"aligned": False, "errors": [str(e)]}
                    fill_diag["reconcile"] = {"aligned": False, "errors": [str(e)]}

                synced = self.sync_book_from_exchange()
                if synced is None and not fill_diag.get("n_err"):
                    self.current_weights = target.copy()
            else:
                reconcile = {"aligned": True, "note": "dry_run"}
                fill_diag["reconcile"] = reconcile
                if not fill_diag.get("n_err"):
                    self.current_weights = target.copy()

        n_err = int(fill_diag.get("n_err") or 0)
        n_orders = int(fill_diag.get("n_orders") or 0)
        n_live = int(fill_diag.get("n_live_fill") or 0)
        live_path = not self.offline and not self.dry_run and self.broker is not None
        all_failed = live_path and n_orders > 0 and n_err >= n_orders and n_live == 0
        if not live_path and not n_err:
            self.current_weights = target.copy()

        any_placed = bool(fill_diag.get("n_ok", 0)) or self.offline or self.dry_run
        aligned = bool((reconcile or {}).get("aligned", False) or self.offline or self.dry_run)

        if fill_diag.get("hold"):
            status, ok = "hold", True
            message = (fill_diag.get("reasons") or ["hold"])[0]
        elif self.offline:
            status, ok, message = "offline", True, "offline backtest — no exchange orders"
        elif self.dry_run:
            status = "dry_run_ok" if n_err == 0 else "dry_run_partial"
            ok = n_err == 0
            message = f"DRY-RUN: {fill_diag.get('n_ok', 0)}/{n_orders} legs simulated"
        elif all_failed:
            status, ok, message = "failed", False, f"下单失败：{n_err}/{n_orders} 腿被拒"
        elif n_err > 0 and (n_live > 0 or int(fill_diag.get("n_ok") or 0) > n_err):
            status, ok, message = "partial", False, f"部分成功：ok={fill_diag.get('n_ok')} err={n_err}"
        elif n_orders > 0 and n_err == 0:
            status, ok = "success", True
            message = f"下单成功：ok={fill_diag.get('n_ok')}/{n_orders}"
            if aligned:
                message += " · 已对齐"
            elif not aligned:
                message += " · 残差已 reconcile"
        elif n_orders == 0:
            status, ok, message = "no_orders", True, "无订单生成"
        else:
            status, ok, message = "unknown", bool(any_placed and not all_failed), "见 fill_diag"

        if n_err and fill_diag.get("errors"):
            message += " — " + str((fill_diag["errors"][0] or {}).get("error", ""))[:60]

        result = {
            "executed": bool(any_placed and not all_failed),
            "ok": ok,
            "status": status,
            "message": message,
            "aligned": aligned,
            "turnover": turnover,
            "weights": (self.current_weights if self.current_weights is not None else target).tolist(),
            "target_weights": target.tolist(),
            "gross": float(np.sum(np.abs(target))),
            "net": float(np.sum(target)),
            "orders": [{k: v for k, v in o.items() if k != "response"} for o in orders],
            "dry_run": self.dry_run,
            "offline": self.offline,
            "equity": float(self.equity),
            "symbols": [s.okx_id for s in self.active_symbols],
            "fill_diag": fill_diag,
            "reconcile": reconcile,
            "why_no_fill": list(fill_diag.get("reasons") or [])
            + (
                [f"{e.get('symbol')}: {e.get('error')}" for e in (fill_diag.get("errors") or [])[:5]]
                if n_err
                else []
            ),
        }
        self.order_log.append(result)
        self.publish(
            "execution.filled" if result["executed"] else "execution.failed",
            {
                "turnover": turnover,
                "gross": result["gross"],
                "net": result["net"],
                "aligned": aligned,
                "ok": ok,
                "status": status,
                "message": message,
                "fill_diag": fill_diag,
                "why_no_fill": result["why_no_fill"],
            },
        )
        return result

    def set_equity(self, equity: float) -> None:
        """Update sizing equity; ignore non-finite / non-positive values."""
        try:
            eq = float(equity)
        except (TypeError, ValueError):
            return
        if not np.isfinite(eq) or eq <= 0:
            logger.warning("[ExecutionAgent] ignore bad equity={}", equity)
            return
        self.equity = eq

    def sync_book_from_exchange(self) -> np.ndarray | None:
        """Pull live contracts → weights; seed current_weights + meta continuity.

        Returns weight vector or None if offline / no broker / no keys.
        """
        if self.offline or self.broker is None or not getattr(self.broker, "_has_keys", False):
            return None
        try:
            eq = float(self.broker.fetch_equity())
            if eq > 0 and np.isfinite(eq):
                self.equity = eq
            contracts = self.broker.fetch_positions_contracts()
            w = self.broker.contracts_to_weights(contracts, equity=self.equity)
            n = len(self.active_symbols)
            if w.shape[0] != n:
                w = np.pad(w, (0, max(0, n - w.shape[0])))[:n]
            self.current_weights = w.astype(np.float64)
            logger.info(
                "[ExecutionAgent] synced book from exchange gross={:.3f} net={:.4f} n_pos={}",
                float(np.sum(np.abs(w))),
                float(np.sum(w)),
                int(np.sum(np.abs(w) > 1e-8)),
            )
            return self.current_weights
        except Exception as e:
            self.alignment_blocked = True
            logger.warning("[ExecutionAgent] sync_book_from_exchange failed: {}", e)
            return None
