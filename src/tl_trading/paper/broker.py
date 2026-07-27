"""OKX paper/demo broker via ccxt — weight → contract delta rebalance."""

from __future__ import annotations

from typing import Any

import numpy as np
from loguru import logger

from tl_trading.config import SymbolSpec, okx_credentials
from tl_trading.data.okx_client import OkxClient


class DemoOrderSafetyError(RuntimeError):
    """Raised before a non-demo or unverified broker write can reach OKX."""


def assert_demo_order_environment() -> None:
    """Validate the process-level requirements for confirmed Demo orders."""
    creds = okx_credentials()
    if str(creds.get("demo", "")) not in {"1", "true", "True"}:
        raise DemoOrderSafetyError("refusing order: OKX_DEMO must be 1 for simulated trading")
    if not (creds.get("apiKey") and creds.get("secret") and creds.get("password")):
        raise DemoOrderSafetyError("refusing demo order: OKX API credentials are incomplete")


class PaperBroker:
    """Fetch balance/positions and rebalance to target weights on OKX demo (or dry-run)."""

    def __init__(self, symbols: list[SymbolSpec], dry_run: bool = True) -> None:
        creds = okx_credentials()
        demo = str(creds.get("demo", "1")) in ("1", "true", "True")
        self.client = OkxClient(
            api_key=creds.get("apiKey", ""),
            secret=creds.get("secret", ""),
            password=creds.get("password", ""),
            demo=demo,
        )
        self.symbols = symbols
        self.dry_run = dry_run
        self.demo = demo
        self._has_keys = bool(creds.get("apiKey") and creds.get("secret") and creds.get("password"))
        self._markets: dict[str, Any] = {}
        self._sim_positions: dict[str, float] = {s.okx_id: 0.0 for s in symbols}

    def _require_demo_order_capability(self) -> None:
        """Fail closed before any non-dry-run exchange write.

        CLI checks are useful diagnostics, but this guard is the authoritative
        boundary because broker helpers can also be called directly.
        """
        if self.dry_run:
            return
        assert_demo_order_environment()
        if not self.demo:
            raise DemoOrderSafetyError("refusing order: broker was not constructed in demo mode")
        if not self._has_keys:
            raise DemoOrderSafetyError("refusing demo order: broker credentials are incomplete")

    @staticmethod
    def _valid_account_value(value: Any) -> float | None:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return None
        return parsed if np.isfinite(parsed) and parsed > 0 else None

    def _ensure_markets(self) -> None:
        if self._markets:
            return
        try:
            self.client.load_markets()
            self._markets = self.client.exchange.markets or {}
        except Exception as e:
            logger.warning("load_markets failed: {}", e)
            self._markets = {}

    def market_info(self, ccxt_symbol: str) -> dict[str, Any]:
        self._ensure_markets()
        return self._markets.get(ccxt_symbol) or {}

    def fetch_equity(self) -> float:
        if not self._has_keys:
            if self.dry_run:
                return 10_000.0
            raise DemoOrderSafetyError("cannot size demo order without verified account equity")
        try:
            bal = self.client.exchange.fetch_balance({"type": "swap"})
            # Prefer USDT equity in trading account
            total = bal.get("total", {}) or {}
            usdt = total.get("USDT")
            if usdt is None:
                # OKX often nests under info
                info = bal.get("info") or {}
                data = info.get("data") if isinstance(info, dict) else None
                if isinstance(data, list) and data:
                    details = data[0].get("details") or []
                    for d in details:
                        if d.get("ccy") == "USDT":
                            # eq = equity, cashBal = cash
                            usdt = d.get("eq") or d.get("cashBal") or d.get("availEq")
                            break
            if usdt is None:
                free = bal.get("free", {}) or {}
                usdt = free.get("USDT")
            value = self._valid_account_value(usdt)
            if value is None:
                raise RuntimeError("OKX returned no valid USDT equity")
            return value
        except Exception as e:
            logger.warning("fetch_equity failed: {}", e)
            if self.dry_run:
                return 10_000.0
            raise DemoOrderSafetyError("cannot size demo order: account equity unavailable") from e

    def fetch_free_usdt(self) -> float:
        """Available USDT margin (prefer free; fall back to verified equity)."""
        if not self._has_keys:
            if self.dry_run:
                return 10_000.0
            raise DemoOrderSafetyError("cannot size demo order without verified free margin")
        try:
            bal = self.client.exchange.fetch_balance({"type": "swap"})
            free = (bal.get("free") or {}).get("USDT")
            value = self._valid_account_value(free)
            if value is not None:
                return value
            return self.fetch_equity()
        except Exception as e:
            logger.warning("fetch_free_usdt failed: {}", e)
            if self.dry_run:
                return self.fetch_equity()
            raise DemoOrderSafetyError("cannot size demo order: free margin unavailable") from e

    def verify_order_readiness(self) -> dict[str, Any]:
        """Verify current Demo account and market dependencies before sizing orders."""
        self._require_demo_order_capability()
        equity = self.fetch_equity()
        free_usdt = self.fetch_free_usdt()
        try:
            positions = self.client.exchange.fetch_positions(
                [symbol.ccxt_symbol for symbol in self.symbols]
            )
        except Exception as e:
            raise DemoOrderSafetyError("cannot place demo order: positions unavailable") from e

        prices: dict[str, float] = {}
        for symbol in self.symbols:
            try:
                ticker = self.client.exchange.fetch_ticker(symbol.ccxt_symbol)
                price = self._valid_account_value(ticker.get("last") or ticker.get("close"))
            except Exception as e:
                raise DemoOrderSafetyError(
                    f"cannot place demo order: market data unavailable for {symbol.okx_id}"
                ) from e
            if price is None:
                raise DemoOrderSafetyError(
                    f"cannot place demo order: invalid market price for {symbol.okx_id}"
                )
            prices[symbol.ccxt_symbol] = price

        return {
            "equity": equity,
            "free_usdt": free_usdt,
            "positions": positions,
            "prices": prices,
        }

    def contracts_to_weights(
        self,
        contracts: dict[str, float],
        equity: float,
        prices: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Map okx_id→contracts to weight vector aligned with self.symbols.

        Non-finite / non-positive equity → all-zero weights (never divide by ~0).
        """
        out = np.zeros(len(self.symbols), dtype=np.float64)
        try:
            eq = float(equity)
        except (TypeError, ValueError):
            eq = 0.0
        if not np.isfinite(eq) or eq <= 0:
            logger.warning("contracts_to_weights: invalid equity={!r} — returning zeros", equity)
            return out
        for i, sym in enumerate(self.symbols):
            try:
                c = float(contracts.get(sym.okx_id, 0.0))
            except (TypeError, ValueError):
                c = 0.0
            if not np.isfinite(c) or abs(c) < 1e-12:
                continue
            px = 0.0
            if prices and sym.ccxt_symbol in prices:
                try:
                    px = float(prices[sym.ccxt_symbol])
                except (TypeError, ValueError):
                    px = 0.0
            if not np.isfinite(px) or px <= 0:
                try:
                    t = self.client.exchange.fetch_ticker(sym.ccxt_symbol)
                    px = float(t.get("last") or t.get("close") or 0.0)
                except Exception:
                    px = 0.0
            if not np.isfinite(px) or px <= 0:
                continue
            ct = self._contract_size(sym.ccxt_symbol)
            if not np.isfinite(ct) or ct <= 0:
                continue
            out[i] = (c * ct * px) / eq
        out = np.where(np.isfinite(out), out, 0.0)
        return out

    def fetch_positions_contracts(self, *, strict: bool = False) -> dict[str, float]:
        """okx_id → signed contracts (long +, short −)."""
        out = {s.okx_id: 0.0 for s in self.symbols}
        if not self._has_keys:
            return out
        try:
            positions = self.client.exchange.fetch_positions([s.ccxt_symbol for s in self.symbols])
            for p in positions:
                sym = p.get("symbol")
                contracts = float(p.get("contracts") or 0.0)
                if contracts == 0:
                    continue
                side = (p.get("side") or "").lower()
                # OKX/ccxt: side long/short, or use signed contracts
                if side == "short":
                    signed = -abs(contracts)
                elif side == "long":
                    signed = abs(contracts)
                else:
                    # fallback: some versions put sign in contracts/info
                    signed = contracts
                for s in self.symbols:
                    if s.ccxt_symbol == sym:
                        out[s.okx_id] = signed
        except Exception as e:
            logger.warning("fetch_positions failed: {}", e)
            if strict:
                raise DemoOrderSafetyError("cannot verify demo positions") from e
        return out

    def fetch_positions(self) -> dict[str, float]:
        return self.fetch_positions_contracts()

    def fetch_positions_detail(self) -> list[dict[str, Any]]:
        """Rich position rows for desk: contracts, mark, notional, unrealized PnL.

        Source of truth: exchange fetch_positions. On failure returns [].
        Each row: okx_id, symbol, side, contracts, mark_price, entry_price,
        notional_usdt, upl_usdt, upl_pct.
        """
        rows: list[dict[str, Any]] = []
        if not self._has_keys:
            return rows
        by_ccxt = {s.ccxt_symbol: s for s in self.symbols}
        try:
            positions = self.client.exchange.fetch_positions([s.ccxt_symbol for s in self.symbols])
        except Exception as e:
            logger.warning("fetch_positions_detail failed: {}", e)
            return rows

        for p in positions:
            try:
                contracts = float(p.get("contracts") or 0.0)
            except Exception:
                contracts = 0.0
            if abs(contracts) < 1e-12:
                continue
            sym = p.get("symbol") or ""
            spec = by_ccxt.get(sym)
            if spec is None:
                # try match by base
                for s in self.symbols:
                    if s.ccxt_symbol == sym or s.okx_id in str(p.get("info") or {}):
                        spec = s
                        break
            if spec is None:
                continue
            side_raw = (p.get("side") or "").lower()
            if side_raw == "short":
                signed = -abs(contracts)
                side = "short"
            elif side_raw == "long":
                signed = abs(contracts)
                side = "long"
            else:
                signed = contracts
                side = "long" if signed > 0 else "short"

            info = p.get("info") or {}
            def _f(*keys: str, default: float = 0.0) -> float:
                for k in keys:
                    if k in p and p[k] is not None:
                        try:
                            return float(p[k])
                        except Exception:
                            pass
                    if isinstance(info, dict) and info.get(k) is not None:
                        try:
                            return float(info[k])
                        except Exception:
                            pass
                return default

            mark = _f("markPrice", "markPx", "last", "lastPrice")
            entry = _f("entryPrice", "avgPx", "openAvgPx")
            upl = _f("unrealizedPnl", "upl", "uplRatio")  # upl preferred below
            # prefer explicit upl field from info
            if info.get("upl") is not None:
                try:
                    upl = float(info["upl"])
                except Exception:
                    pass
            elif p.get("unrealizedPnl") is not None:
                try:
                    upl = float(p["unrealizedPnl"])
                except Exception:
                    pass
            notional = _f("notional", "notionalUsd", "notionalCcy")
            ct = self._contract_size(spec.ccxt_symbol)
            if abs(notional) < 1e-12 and mark > 0:
                notional = abs(signed) * ct * mark
            # signed notional (long +, short -)
            notional_signed = notional if signed >= 0 else -abs(notional)
            upl_pct = _f("percentage", "uplRatio")
            if abs(upl_pct) > 0 and abs(upl_pct) < 1.5:
                # some venues give ratio not percent
                pass
            elif abs(entry) > 1e-12 and mark > 0:
                raw = (mark - entry) / entry
                upl_pct = raw * 100.0 if signed > 0 else -raw * 100.0

            rows.append(
                {
                    "okx_id": spec.okx_id,
                    "symbol": spec.ccxt_symbol,
                    "symbol_short": spec.okx_id.replace("-USDT-SWAP", "").replace("-USDT", ""),
                    "side": side,
                    "contracts": float(signed),
                    "contracts_abs": abs(float(signed)),
                    "mark_price": float(mark),
                    "entry_price": float(entry),
                    "notional_usdt": float(notional_signed),
                    "upl_usdt": float(upl),
                    "upl_pct": float(upl_pct),
                    "contract_size": float(ct),
                }
            )
        rows.sort(key=lambda r: -abs(float(r.get("upl_usdt") or 0.0)))
        return rows

    def fetch_account_pnl(self) -> dict[str, Any]:
        """Equity + free + per-position UPL for desk dynamic P&L."""
        equity = self.fetch_equity()
        free = self.fetch_free_usdt()
        details = self.fetch_positions_detail()
        upl = float(sum(float(r.get("upl_usdt") or 0.0) for r in details))
        long_n = float(sum(float(r["notional_usdt"]) for r in details if float(r["notional_usdt"]) > 0))
        short_n = float(sum(-float(r["notional_usdt"]) for r in details if float(r["notional_usdt"]) < 0))
        contracts = {r["okx_id"]: float(r["contracts"]) for r in details}
        return {
            "equity": float(equity),
            "free_usdt": float(free),
            "used_usdt": max(0.0, float(equity) - float(free)),
            "unrealized_pnl": upl,
            "long_notional": long_n,
            "short_notional": short_n,
            "gross_notional": long_n + short_n,
            "n_positions": len(details),
            "positions": details,
            "positions_contracts": contracts,
            "has_keys": self._has_keys,
            "demo": self.demo,
            "ts": __import__("time").time(),
        }

    def _contract_size(self, ccxt_symbol: str) -> float:
        m = self.market_info(ccxt_symbol)
        cs = m.get("contractSize")
        if cs is None:
            info = m.get("info") or {}
            cs = info.get("ctVal") or info.get("ctMult") or 1.0
        try:
            return float(cs) if float(cs) > 0 else 1.0
        except Exception:
            return 1.0

    def _amount_to_precision(self, ccxt_symbol: str, amount: float) -> float:
        try:
            return float(self.client.exchange.amount_to_precision(ccxt_symbol, amount))
        except Exception:
            # fallback round to 2 decimals (many OKX swaps use 1–2)
            return float(round(amount, 2))

    def notional_to_contracts(self, ccxt_symbol: str, notional_usdt: float, price: float) -> float:
        """USDT notional → number of contracts (absolute)."""
        if price <= 0:
            return 0.0
        ct = self._contract_size(ccxt_symbol)
        # For linear USDT swaps: notional ≈ contracts * ctVal * price
        contracts = abs(notional_usdt) / (ct * price)
        return self._amount_to_precision(ccxt_symbol, contracts)

    def top_up_symbol(
        self,
        okx_id: str,
        target_notional_usdt: float,
        *,
        order_type: str = "market",
        min_notional: float = 10.0,
        max_notional: float = 50_000.0,
        leverage: float = 1.0,
        margin_buffer: float = 0.85,
    ) -> dict[str, Any]:
        """Query position for one symbol; only send residual contracts (never touch others).

        Correct logic:
          1) fetch live contracts for okx_id
          2) target_c = signed notional → contracts
          3) delta = target_c − current_c
          4) if |delta| notional < min_notional → hold
          5) place only that delta (dry-run or live with 51008 shrink)
        """
        from tl_trading.utils.robust import clip_order_notional

        self._require_demo_order_capability()
        # resolve symbol
        spec = None
        for s in self.symbols:
            if s.okx_id == okx_id or s.ccxt_symbol == okx_id:
                spec = s
                break
        if spec is None:
            return {
                "ok": False,
                "status": "failed",
                "message": f"unknown symbol {okx_id}",
                "orders": [],
            }

        if self._has_keys:
            try:
                current_map = self.fetch_positions_contracts()
                self._sim_positions.update(current_map)
            except Exception as e:
                logger.warning("top_up fetch positions: {}", e)
                current_map = dict(self._sim_positions)
        else:
            current_map = dict(self._sim_positions)

        cur = float(current_map.get(spec.okx_id, 0.0))
        n_open_book = int(sum(1 for v in current_map.values() if abs(float(v)) > 1e-8))

        tgt_n = float(
            clip_order_notional(target_notional_usdt, min_n=min_notional, max_n=max_notional)
        )
        # allow explicit flatten to 0 without floor-to-10
        if abs(float(target_notional_usdt)) < 1e-12:
            tgt_n = 0.0

        try:
            ticker = self.client.exchange.fetch_ticker(spec.ccxt_symbol)
            price = float(ticker.get("last") or ticker.get("close") or 0.0)
        except Exception as e:
            return {
                "ok": False,
                "status": "failed",
                "message": f"ticker failed: {e}",
                "orders": [],
                "existing_positions": n_open_book,
            }
        if price <= 0:
            return {
                "ok": False,
                "status": "failed",
                "message": "invalid price",
                "orders": [],
                "existing_positions": n_open_book,
            }

        ct = self._contract_size(spec.ccxt_symbol)
        if abs(tgt_n) < 1e-12:
            target_c = 0.0
        else:
            raw_c = abs(tgt_n) / (ct * price)
            target_c = self._amount_to_precision(spec.ccxt_symbol, raw_c)
            if tgt_n < 0:
                target_c = -target_c

        delta = target_c - cur
        residual_notional = abs(delta) * ct * price
        mode = "top_up" if abs(cur) > 1e-12 or n_open_book > 0 else "open_new"

        base = {
            "existing_positions": n_open_book,
            "mode": mode,
            "okx_id": spec.okx_id,
            "symbol": spec.ccxt_symbol,
            "current_contracts": cur,
            "target_contracts": target_c,
            "target_notional": tgt_n,
            "residual_notional": float(delta * ct * price),
            "price": price,
            "ctVal": ct,
            "dry_run": self.dry_run,
        }

        if abs(delta) < 1e-12 or residual_notional < float(min_notional) - 1e-12:
            msg = (
                f"已有持仓，无需补齐：{spec.okx_id} cur={cur:.4f} → tgt={target_c:.4f} "
                f"（残差名义 ${residual_notional:.1f} < ${min_notional:.0f}）"
            )
            return {
                **base,
                "ok": True,
                "status": "hold",
                "message": msg,
                "orders": [
                    {
                        "symbol": spec.ccxt_symbol,
                        "okx_id": spec.okx_id,
                        "side": "hold",
                        "delta_contracts": 0.0,
                        "amount": 0.0,
                        "current_contracts": cur,
                        "target_contracts": target_c,
                        "price": price,
                        "placed": True,
                    }
                ],
                "fill_diag": {
                    "n_orders": 1,
                    "n_ok": 1,
                    "n_live_fill": 0,
                    "n_err": 0,
                    "n_hold": 1,
                    "hold": True,
                    "errors": [],
                },
            }

        # place residual only
        fill = self._place_delta_with_retry(
            spec.ccxt_symbol,
            delta,
            order_type=order_type,
            max_attempts=6,
        )
        # apply margin headroom shrink for live increases if first attempt failed margin
        if (
            not self.dry_run
            and not fill.get("placed")
            and fill.get("error")
            and ("51008" in str(fill.get("error")) or "Insufficient" in str(fill.get("error")))
        ):
            # already retried inside _place_delta_with_retry
            pass

        order_row = {
            "symbol": spec.ccxt_symbol,
            "okx_id": spec.okx_id,
            "side": fill.get("side"),
            "delta_contracts": delta,
            "amount": fill.get("amount"),
            "current_contracts": cur,
            "target_contracts": target_c,
            "price": price,
            "ctVal": ct,
            "approx_notional": residual_notional,
            "placed": bool(fill.get("placed")),
            "simulated": bool(fill.get("simulated")),
            "error": fill.get("error"),
            "id": fill.get("id"),
        }
        if fill.get("placed") and not fill.get("error"):
            # update sim book to intended target (or partial amount)
            amt = float(fill.get("amount") or 0.0)
            if fill.get("side") == "buy":
                self._sim_positions[spec.okx_id] = cur + amt
            elif fill.get("side") == "sell":
                self._sim_positions[spec.okx_id] = cur - amt
            else:
                self._sim_positions[spec.okx_id] = float(target_c)
            prefix = "补齐残差" if mode == "top_up" else "新开仓"
            if self.dry_run:
                status, ok, message = "dry_run_ok", True, f"DRY-RUN {prefix}：{spec.okx_id} 残差 ${residual_notional:.1f}"
            else:
                status, ok, message = "success", True, f"{prefix}成功：{spec.okx_id} Δ={amt:.4f} 张"
            return {
                **base,
                "ok": ok,
                "status": status,
                "message": message,
                "orders": [order_row],
                "fill_diag": {
                    "n_orders": 1,
                    "n_ok": 1,
                    "n_live_fill": 0 if self.dry_run else 1,
                    "n_err": 0,
                    "n_hold": 0,
                    "errors": [],
                },
            }

        prefix = "补齐残差" if mode == "top_up" else "新开仓"
        return {
            **base,
            "ok": False,
            "status": "failed",
            "message": f"{prefix}失败：{fill.get('error') or 'unknown'}",
            "orders": [order_row],
            "fill_diag": {
                "n_orders": 1,
                "n_ok": 0,
                "n_live_fill": 0,
                "n_err": 1,
                "n_hold": 0,
                "errors": [{"symbol": spec.ccxt_symbol, "error": str(fill.get("error") or "")[:160]}],
            },
        }

    def rebalance_to_weights(
        self,
        target_weights: np.ndarray,
        equity: float,
        order_type: str = "market",
        min_notional: float = 10.0,
        max_notional: float = 50_000.0,
        leverage: float = 1.0,
        margin_buffer: float = 0.85,
    ) -> list[dict[str, Any]]:
        """Delta-rebalance to target weights; keep positions under free-margin budget.

        Correct live book logic:
          1) Read exchange contracts (source of truth)
          2) Scale target notionals so gross fits free_margin × leverage × buffer
          3) Floor non-zero legs to min_notional (10 USDT default)
          4) Place reduce-risk legs first, then increase — avoids mid-book margin kills
          5) On success update sim book; never invent flat book when exchange has holdings
        """
        from tl_trading.utils.robust import clip_order_notional, sanitize_weights

        if not self.symbols:
            logger.error("rebalance_to_weights: empty symbol list")
            return []
        self._require_demo_order_capability()
        n = len(self.symbols)
        raw_n = int(np.asarray(target_weights).reshape(-1).size)
        if raw_n != n:
            logger.warning(
                "rebalance_to_weights: weight dim {} != n_symbols {} — pad/truncate",
                raw_n,
                n,
            )
        wvec = sanitize_weights(target_weights, n=n)
        try:
            eq_in = float(equity)
        except (TypeError, ValueError):
            eq_in = 0.0
        # Non-finite / non-positive equity: refuse live; dry-run falls back to 10k placeholder
        if not np.isfinite(eq_in) or eq_in <= 0:
            if not self.dry_run:
                raise RuntimeError(
                    f"live rebalance refused: invalid equity={equity!r} (need finite > 0)"
                )
            logger.warning("rebalance_to_weights: bad equity={!r} — dry-run fallback 10000", equity)
            equity = 10_000.0
        else:
            equity = eq_in

        self._ensure_markets()
        if not hasattr(self, "_sim_positions"):
            self._sim_positions = {s.okx_id: 0.0 for s in self.symbols}

        # Always query live book when keys present (even dry-run) so residual top-up
        # is correct. Write path still gated by dry_run below.
        if self._has_keys:
            try:
                current = self.fetch_positions_contracts()
                self._sim_positions.update(current)
            except Exception as e:
                logger.warning("fetch positions for residual: {}", e)
                current = dict(self._sim_positions)
            free = self.fetch_free_usdt() if not self.dry_run else equity
        else:
            current = dict(self._sim_positions)
            free = equity

        n_open = int(sum(1 for v in current.values() if abs(float(v)) > 1e-8))
        if n_open > 0:
            logger.info(
                "[Broker] existing positions={} — residual top-up only (no full rebuild)",
                n_open,
            )

        # --- margin-aware scale ---
        # With existing positions, free margin is residual capacity for INCREASES only.
        # Scaling the whole absolute book would rewrite every "keep" leg — wrong for top-up.
        lev = max(float(leverage), 1e-8)
        buf = float(np.clip(margin_buffer, 0.3, 1.0))
        raw_notionals = wvec * equity
        gross_raw = float(np.sum(np.abs(raw_notionals)))
        scale = 1.0
        if n_open == 0:
            max_gross_from_margin = max(free, 0.0) * lev * buf
            if gross_raw > 1e-8 and max_gross_from_margin > 0 and gross_raw > max_gross_from_margin:
                scale = max_gross_from_margin / gross_raw
                logger.warning(
                    "[Broker] scale NEW book {:.3f} to fit free_margin={:.1f} lev={} cap={:.1f} (gross was {:.1f})",
                    scale,
                    free,
                    lev,
                    max_gross_from_margin,
                    gross_raw,
                )
                wvec = wvec * scale
        # else: top-up path — per-leg increase shrink later; do not scale keeps

        # Build per-leg plans first (no network order yet)
        plans: list[dict[str, Any]] = []
        for i, sym in enumerate(self.symbols):
            w = float(wvec[i])
            raw_notional = float(w * equity)
            cur = float(current.get(sym.okx_id, 0.0))
            plan: dict[str, Any] = {
                "i": i,
                "sym": sym,
                "weight": w,
                "type": order_type,
            }
            try:
                ticker = self.client.exchange.fetch_ticker(sym.ccxt_symbol)
                price = float(ticker.get("last") or ticker.get("close") or 0.0)
            except Exception as e:
                plan["error"] = f"ticker: {e}"
                plan["target_notional"] = raw_notional
                plans.append(plan)
                logger.error("ticker failed {}: {}", sym.ccxt_symbol, e)
                continue
            if price <= 0:
                plan["error"] = "invalid price"
                plan["target_notional"] = raw_notional
                plans.append(plan)
                continue

            ct = self._contract_size(sym.ccxt_symbol)
            # Dust absolute target: keep current contracts if already open (top-up),
            # else flat. Never floor keep-legs up to min_notional (that rewrites the book).
            if abs(raw_notional) < float(min_notional) - 1e-12:
                if abs(cur) > 1e-12:
                    target_contracts = cur
                    target_notional = cur * ct * price  # approx for logging
                else:
                    target_contracts = 0.0
                    target_notional = 0.0
            else:
                target_notional = float(
                    clip_order_notional(raw_notional, min_n=min_notional, max_n=max_notional)
                )
                raw_c = target_notional / (ct * price)
                target_contracts = self._amount_to_precision(sym.ccxt_symbol, abs(raw_c))
                if target_notional < 0:
                    target_contracts = -target_contracts

            delta = target_contracts - cur
            # Dust residual: keep current (top-up only meaningful size)
            dust_n = abs(delta) * ct * price if price > 0 else 0.0
            if abs(delta) > 1e-12 and dust_n < float(min_notional) - 1e-12:
                target_contracts = cur
                delta = 0.0
                target_notional = cur * ct * price if abs(cur) > 1e-12 else 0.0
            plan.update(
                {
                    "target_notional": target_notional,
                    "price": price,
                    "ctVal": ct,
                    "target_contracts": target_contracts,
                    "current_contracts": cur,
                    "delta_contracts": delta,
                    "approx_notional": abs(delta) * ct * price,
                }
            )
            # classify: reduce frees margin when |target| < |cur| (same sign) or flip toward 0
            plan["reduces"] = abs(target_contracts) < abs(cur) - 1e-12 or (
                abs(cur) > 1e-12 and abs(target_contracts) < 1e-12
            )
            plans.append(plan)

        # Order: holds/errors last; reduces first; then increases by size ascending
        def _sort_key(p: dict[str, Any]) -> tuple:
            if p.get("error"):
                return (3, 0.0)
            d = abs(float(p.get("delta_contracts") or 0.0))
            if d < 1e-8:
                return (2, 0.0)
            if p.get("reduces"):
                return (0, -d)  # larger reduces first
            return (1, d)  # smaller increases first (preserve margin)

        plans.sort(key=_sort_key)
        orders: list[dict[str, Any]] = []

        for plan in plans:
            sym = plan["sym"]
            order: dict[str, Any] = {
                "symbol": sym.ccxt_symbol,
                "okx_id": sym.okx_id,
                "weight": plan.get("weight", 0.0),
                "target_notional": plan.get("target_notional", 0.0),
                "type": order_type,
            }
            if plan.get("error"):
                order["error"] = plan["error"]
                order["placed"] = False
                orders.append(order)
                continue

            delta = float(plan.get("delta_contracts") or 0.0)
            target_contracts = float(plan.get("target_contracts") or 0.0)
            cur = float(plan.get("current_contracts") or 0.0)
            price = float(plan.get("price") or 0.0)
            ct = float(plan.get("ctVal") or 1.0)

            if abs(delta) < 1e-8:
                order.update(
                    {
                        "side": "hold",
                        "delta_contracts": 0.0,
                        "target_contracts": target_contracts,
                        "current_contracts": cur,
                        "price": price,
                        "ctVal": ct,
                        "placed": True,
                    }
                )
                orders.append(order)
                continue

            side = "buy" if delta > 0 else "sell"
            amount = abs(delta)
            order.update(
                {
                    "side": side,
                    "delta_contracts": delta,
                    "amount": amount,
                    "target_contracts": target_contracts,
                    "current_contracts": cur,
                    "price": price,
                    "ctVal": ct,
                    "approx_notional": amount * ct * price,
                    "reduces": bool(plan.get("reduces")),
                }
            )

            if self.dry_run or not self._has_keys:
                logger.info(
                    "[DRY-RUN] {} {} contracts={:.4f} (~${:.1f}) w={:.4f} target_c={:.4f} cur_c={:.4f}",
                    side,
                    sym.ccxt_symbol,
                    amount,
                    amount * ct * price,
                    plan.get("weight", 0.0),
                    target_contracts,
                    cur,
                )
                self._sim_positions[sym.okx_id] = float(target_contracts)
                order["simulated"] = True
                order["placed"] = True
                orders.append(order)
                continue

            # Live increase: always re-fetch free margin and shrink to residual headroom
            if not plan.get("reduces"):
                try:
                    free = self.fetch_free_usdt()
                except Exception:
                    pass
                need = (amount * ct * price) / max(lev, 1e-8)
                # demo IM can be higher than notional/lev — keep conservative buffer
                headroom = max(0.0, free) * buf * 0.5
                if need > headroom + 1e-8:
                    if headroom < min_notional:
                        order["error"] = (
                            f"skip increase: free≈{free:.1f} headroom={headroom:.1f} "
                            f"< min_notional={min_notional}"
                        )
                        order["placed"] = False
                        orders.append(order)
                        logger.warning("Order skipped {}: {}", sym.ccxt_symbol, order["error"])
                        continue
                    scale_leg = headroom / need
                    amount = self._amount_to_precision(sym.ccxt_symbol, amount * scale_leg)
                    if amount <= 0:
                        order["error"] = "scaled amount rounds to 0"
                        order["placed"] = False
                        orders.append(order)
                        continue
                    if delta > 0:
                        target_contracts = cur + amount
                    else:
                        target_contracts = cur - amount
                    order["amount"] = amount
                    order["delta_contracts"] = target_contracts - cur
                    order["target_contracts"] = target_contracts
                    order["approx_notional"] = amount * ct * price
                    order["margin_scaled"] = True
                    logger.info(
                        "[Broker] scaled {} increase ×{:.3f} free≈{:.1f} headroom≈{:.1f}",
                        sym.ccxt_symbol,
                        scale_leg,
                        free,
                        headroom,
                    )

            try:
                params: dict[str, Any] = {"tdMode": "cross"}
                # Retry loop: OKX demo often rejects large single increases (51008)
                # even when free balance looks ample — shrink amount until it fills.
                placed_amt = 0.0
                last_err: str | None = None
                try_amt = float(amount)
                for attempt in range(6):
                    if try_amt <= 0:
                        break
                    try_amt = self._amount_to_precision(sym.ccxt_symbol, try_amt)
                    if try_amt <= 0:
                        break
                    try:
                        resp = self.client.exchange.create_order(
                            sym.ccxt_symbol,
                            order_type,
                            side,
                            try_amt,
                            None,
                            params,
                        )
                        placed_amt = try_amt
                        order["response"] = {"id": resp.get("id"), "status": resp.get("status")}
                        order["placed"] = True
                        order["amount"] = try_amt
                        if attempt > 0:
                            order["margin_scaled"] = True
                            order["retry_attempts"] = attempt + 1
                        # signed progress toward target
                        if side == "buy":
                            new_pos = cur + try_amt
                        else:
                            new_pos = cur - try_amt
                        self._sim_positions[sym.okx_id] = float(new_pos)
                        order["target_contracts"] = float(new_pos)
                        order["delta_contracts"] = float(new_pos - cur)
                        order["approx_notional"] = try_amt * ct * price
                        logger.info(
                            "[ORDER] {} {} amount={} id={} demo={} attempt={}",
                            side,
                            sym.ccxt_symbol,
                            try_amt,
                            resp.get("id"),
                            self.demo,
                            attempt + 1,
                        )
                        last_err = None
                        break
                    except Exception as e:
                        last_err = str(e)
                        # only shrink on margin / size errors
                        if "51008" in last_err or "Insufficient" in last_err or "margin" in last_err.lower():
                            try_amt = try_amt * 0.45
                            logger.warning(
                                "[Broker] {} margin reject attempt {} — shrink to {:.4f}: {}",
                                sym.ccxt_symbol,
                                attempt + 1,
                                try_amt,
                                last_err[:120],
                            )
                            continue
                        # hard error — don't retry
                        break
                if placed_amt <= 0:
                    order["error"] = last_err or "order failed"
                    order["placed"] = False
                    logger.error("Order failed {}: {}", sym.ccxt_symbol, order["error"])
            except Exception as e:
                order["error"] = str(e)
                order["placed"] = False
                logger.error("Order failed {}: {}", sym.ccxt_symbol, e)
            orders.append(order)

        # After live batch, resync sim book from exchange (partial fills / rejects)
        if self._has_keys and not self.dry_run:
            try:
                live = self.fetch_positions_contracts()
                self._sim_positions.update(live)
            except Exception as e:
                logger.debug("post-rebalance position sync skipped: {}", e)
        # stash intended targets for reconcile_after_orders
        self._last_target_contracts = {
            p["sym"].okx_id: float(p.get("target_contracts") or 0.0)
            for p in plans
            if p.get("sym") is not None and not p.get("error")
        }
        return orders

    def _place_delta_with_retry(
        self,
        ccxt_symbol: str,
        delta: float,
        order_type: str = "market",
        max_attempts: int = 6,
    ) -> dict[str, Any]:
        """Place |delta| contracts (signed); shrink on 51008. All failures caught."""
        self._require_demo_order_capability()
        out: dict[str, Any] = {
            "symbol": ccxt_symbol,
            "delta_requested": float(delta),
            "placed": False,
        }
        if abs(delta) < 1e-8:
            out["placed"] = True
            out["side"] = "hold"
            out["amount"] = 0.0
            return out
        side = "buy" if delta > 0 else "sell"
        try_amt = abs(float(delta))
        last_err: str | None = None
        params: dict[str, Any] = {"tdMode": "cross"}
        for attempt in range(max_attempts):
            try:
                try_amt = self._amount_to_precision(ccxt_symbol, try_amt)
                if try_amt <= 0:
                    last_err = "amount rounds to 0"
                    break
                if self.dry_run or not self._has_keys:
                    out.update(
                        {
                            "placed": True,
                            "simulated": True,
                            "side": side,
                            "amount": try_amt,
                            "attempt": attempt + 1,
                        }
                    )
                    return out
                resp = self.client.exchange.create_order(
                    ccxt_symbol, order_type, side, try_amt, None, params
                )
                out.update(
                    {
                        "placed": True,
                        "side": side,
                        "amount": try_amt,
                        "attempt": attempt + 1,
                        "id": resp.get("id"),
                        "status": resp.get("status"),
                    }
                )
                return out
            except Exception as e:  # noqa: BLE001 — boundary: exchange errors
                last_err = str(e)
                if "51008" in last_err or "Insufficient" in last_err or "margin" in last_err.lower():
                    try_amt *= 0.45
                    continue
                break
        out["error"] = last_err or "order failed"
        out["side"] = side
        out["amount"] = try_amt
        return out

    def reconcile_positions(
        self,
        target_contracts: dict[str, float] | None = None,
        *,
        order_type: str = "market",
        min_delta: float = 0.01,
        max_rounds: int = 2,
        tol_contracts: float = 0.05,
        tol_notional: float = 15.0,
    ) -> dict[str, Any]:
        """Re-query exchange after fills; try residual deltas until aligned.

        Correct sequence:
          1) fetch live positions
          2) residual = target − actual
          3) try place residual (shrink on margin)
          4) re-fetch; report aligned / residual table
        Never raises — all exchange errors captured in report.
        """
        self._require_demo_order_capability()
        targets = dict(target_contracts or getattr(self, "_last_target_contracts", {}) or {})
        report: dict[str, Any] = {
            "aligned": False,
            "rounds": 0,
            "before": {},
            "after": {},
            "targets": {k: float(v) for k, v in targets.items()},
            "residuals": [],
            "corrective_orders": [],
            "errors": [],
        }
        if not targets:
            report["aligned"] = True
            report["note"] = "no targets to reconcile"
            return report

        try:
            before = self.fetch_positions_contracts() if (self._has_keys and not self.dry_run) else dict(
                self._sim_positions
            )
        except Exception as e:  # noqa: BLE001
            report["errors"].append(f"fetch before: {e}")
            before = dict(self._sim_positions)
        report["before"] = {k: float(v) for k, v in before.items() if abs(float(v)) > 1e-8 or k in targets}

        live = dict(before)
        for rnd in range(max(1, int(max_rounds))):
            report["rounds"] = rnd + 1
            # Build residual list first; process REDUCE (toward 0 / smaller |pos|) before increases
            work: list[dict[str, Any]] = []
            for sym in self.symbols:
                tid = sym.okx_id
                if tid not in targets:
                    continue
                tgt = float(targets[tid])
                cur = float(live.get(tid, 0.0))
                residual = tgt - cur
                try:
                    tkr = self.client.exchange.fetch_ticker(sym.ccxt_symbol)
                    px = float(tkr.get("last") or tkr.get("close") or 0.0)
                except Exception:
                    px = 0.0
                ct = self._contract_size(sym.ccxt_symbol)
                res_notional = abs(residual) * ct * px if px > 0 else 0.0
                reduces = abs(tgt) < abs(cur) - 1e-12 or (abs(cur) > 1e-12 and abs(tgt) < 1e-12)
                work.append(
                    {
                        "sym": sym,
                        "okx_id": tid,
                        "target": tgt,
                        "actual": cur,
                        "residual": residual,
                        "residual_notional": res_notional,
                        "reduces": reduces,
                        "price": px,
                        "ctVal": ct,
                    }
                )
            # reduces first (free margin), then smaller increases
            work.sort(
                key=lambda r: (
                    0 if r["reduces"] else 1,
                    -abs(r["residual"]) if r["reduces"] else abs(r["residual"]),
                )
            )

            residuals: list[dict[str, Any]] = []
            for item in work:
                sym = item["sym"]
                tid = item["okx_id"]
                tgt = item["target"]
                cur = float(live.get(tid, item["actual"]))
                residual = tgt - cur
                res_notional = abs(residual) * item["ctVal"] * item["price"] if item["price"] > 0 else 0.0
                row = {
                    "okx_id": tid,
                    "symbol": sym.ccxt_symbol,
                    "target": tgt,
                    "actual": cur,
                    "residual": residual,
                    "residual_notional": res_notional,
                }
                if abs(residual) <= tol_contracts or res_notional <= tol_notional:
                    row["status"] = "aligned"
                    residuals.append(row)
                    continue
                if abs(residual) < min_delta:
                    row["status"] = "dust"
                    residuals.append(row)
                    continue
                try:
                    fill = self._place_delta_with_retry(sym.ccxt_symbol, residual, order_type=order_type)
                    report["corrective_orders"].append(fill)
                    if fill.get("placed") and not fill.get("error"):
                        row["status"] = "corrected"
                        row["corrective"] = {
                            "side": fill.get("side"),
                            "amount": fill.get("amount"),
                            "id": fill.get("id"),
                            "attempt": fill.get("attempt"),
                        }
                        amt = float(fill.get("amount") or 0.0)
                        if fill.get("side") == "buy":
                            live[tid] = cur + amt
                        elif fill.get("side") == "sell":
                            live[tid] = cur - amt
                        self._sim_positions[tid] = float(live[tid])
                    else:
                        row["status"] = "failed"
                        row["error"] = fill.get("error")
                        report["errors"].append(f"{tid}: {fill.get('error')}")
                except Exception as e:  # noqa: BLE001
                    row["status"] = "failed"
                    row["error"] = str(e)
                    report["errors"].append(f"{tid}: {e}")
                residuals.append(row)

            report["residuals"] = residuals
            # re-fetch truth
            try:
                if self._has_keys and not self.dry_run:
                    live = self.fetch_positions_contracts()
                    self._sim_positions.update(live)
                else:
                    live = dict(self._sim_positions)
            except Exception as e:  # noqa: BLE001
                report["errors"].append(f"fetch after round {rnd+1}: {e}")

            # check alignment
            mis = []
            for tid, tgt in targets.items():
                cur = float(live.get(tid, 0.0))
                residual = tgt - cur
                px = 0.0
                ct = 1.0
                for s in self.symbols:
                    if s.okx_id == tid:
                        try:
                            tkr = self.client.exchange.fetch_ticker(s.ccxt_symbol)
                            px = float(tkr.get("last") or tkr.get("close") or 0.0)
                        except Exception:
                            px = 0.0
                        ct = self._contract_size(s.ccxt_symbol)
                        break
                res_n = abs(residual) * ct * px if px > 0 else abs(residual) * 1e9
                if abs(residual) > tol_contracts and res_n > tol_notional:
                    mis.append({"okx_id": tid, "target": tgt, "actual": cur, "residual": residual})
            if not mis:
                report["aligned"] = True
                break
            report["misaligned"] = mis

        report["after"] = {k: float(v) for k, v in live.items() if abs(float(v)) > 1e-8 or k in targets}
        if report["aligned"]:
            logger.info("[Broker] reconcile ALIGNED after {} round(s)", report["rounds"])
        else:
            logger.warning(
                "[Broker] reconcile NOT aligned after {} round(s); mis={}",
                report["rounds"],
                report.get("misaligned"),
            )
        return report

    def summarize_orders(self, orders: list[dict[str, Any]]) -> dict[str, Any]:
        """Human-readable fill diagnostics for local + cloud logs.

        n_ok counts legs that actually progressed:
          - live: placed=True and no error
          - dry-run: simulated=True
        """
        n = len(orders)
        n_err = sum(1 for o in orders if o.get("error"))
        n_sim = sum(1 for o in orders if o.get("simulated"))
        n_hold = sum(1 for o in orders if o.get("side") == "hold")
        n_ok = sum(
            1
            for o in orders
            if not o.get("error")
            and (o.get("placed") or o.get("simulated") or o.get("side") == "hold")
        )
        n_live_fill = sum(
            1 for o in orders if o.get("placed") and not o.get("simulated") and not o.get("error") and o.get("side") != "hold"
        )
        errors = []
        for o in orders:
            if o.get("error"):
                msg = str(o["error"])
                if "Parameter tag error" in msg:
                    short = "Parameter tag error (invalid order tag)"
                elif "Insufficient" in msg or "51008" in msg:
                    short = "Insufficient USDT margin"
                elif "sMsg" in msg:
                    short = msg[msg.find("sMsg") : msg.find("sMsg") + 80]
                else:
                    short = msg[:160]
                errors.append({"symbol": o.get("symbol") or o.get("okx_id"), "error": short})
        reasons: list[str] = []
        if self.dry_run:
            reasons.append("dry_run=True (pass --confirm to place demo orders)")
        if not self._has_keys:
            reasons.append("missing API keys in .env")
        if not self.demo and self._has_keys and not self.dry_run:
            reasons.append("OKX_DEMO!=1 — refusing non-demo in PaperBroker path")
        if n_err:
            reasons.append(f"{n_err}/{n} orders rejected by exchange")
        if n_hold and n_hold == n:
            reasons.append("all symbols hold (delta≈0 vs current book)")
        if n == 0:
            reasons.append("no orders generated (zero weights or empty universe)")
        return {
            "n_orders": n,
            "n_ok": n_ok,
            "n_live_fill": n_live_fill,
            "n_err": n_err,
            "n_sim": n_sim,
            "n_hold": n_hold,
            "dry_run": self.dry_run,
            "has_keys": self._has_keys,
            "demo": self.demo,
            "reasons": reasons,
            "errors": errors[:12],
        }

    def health(self) -> dict[str, Any]:
        return {
            "has_keys": self._has_keys,
            "dry_run": self.dry_run,
            "demo": self.demo,
            "n_symbols": len(self.symbols),
        }
