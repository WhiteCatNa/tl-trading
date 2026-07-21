"""OKX paper/demo broker via ccxt (skeleton)."""

from __future__ import annotations

from typing import Any

import numpy as np
from loguru import logger

from tl_trading.config import SymbolSpec, okx_credentials
from tl_trading.data.okx_client import OkxClient


class PaperBroker:
    """Thin wrapper: fetch balance/positions and place target-weight orders on demo."""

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
        self._has_keys = bool(creds.get("apiKey") and creds.get("secret") and creds.get("password"))

    def fetch_equity(self) -> float:
        if not self._has_keys:
            return 10_000.0
        try:
            bal = self.client.exchange.fetch_balance()
            total = bal.get("total", {}) or {}
            usdt = total.get("USDT")
            if usdt is None:
                free = bal.get("free", {}) or {}
                usdt = free.get("USDT", 10_000.0)
            return float(usdt)
        except Exception as e:
            logger.warning("fetch_equity failed: {}", e)
            return 10_000.0

    def fetch_positions(self) -> dict[str, float]:
        """Return signed notional weights-ish map okx_id → contracts (simplified)."""
        out = {s.okx_id: 0.0 for s in self.symbols}
        if not self._has_keys:
            return out
        try:
            positions = self.client.exchange.fetch_positions(
                [s.ccxt_symbol for s in self.symbols]
            )
            for p in positions:
                sym = p.get("symbol")
                contracts = float(p.get("contracts") or 0.0)
                side = p.get("side")
                signed = contracts if side != "short" else -contracts
                for s in self.symbols:
                    if s.ccxt_symbol == sym:
                        out[s.okx_id] = signed
        except Exception as e:
            logger.warning("fetch_positions failed: {}", e)
        return out

    def rebalance_to_weights(
        self,
        target_weights: np.ndarray,
        equity: float,
        order_type: str = "market",
    ) -> list[dict[str, Any]]:
        """Convert target portfolio weights to demo orders (or dry-run log)."""
        orders: list[dict[str, Any]] = []
        for i, sym in enumerate(self.symbols):
            w = float(target_weights[i])
            notional = w * equity
            order = {
                "symbol": sym.ccxt_symbol,
                "okx_id": sym.okx_id,
                "weight": w,
                "notional": notional,
                "side": "buy" if notional >= 0 else "sell",
                "type": order_type,
            }
            orders.append(order)
            if self.dry_run or not self._has_keys:
                logger.info(
                    "[DRY-RUN] {} {} notional={:.2f} weight={:.4f}",
                    order["side"],
                    sym.ccxt_symbol,
                    abs(notional),
                    w,
                )
                continue
            try:
                # Simplified: market order by notional via amount estimation
                ticker = self.client.exchange.fetch_ticker(sym.ccxt_symbol)
                price = float(ticker.get("last") or ticker.get("close") or 0.0)
                if price <= 0:
                    continue
                amount = abs(notional) / price
                side = "buy" if notional >= 0 else "sell"
                resp = self.client.exchange.create_order(
                    sym.ccxt_symbol,
                    order_type,
                    side,
                    amount,
                )
                order["response"] = {"id": resp.get("id")}
                logger.info("Order placed {} {} amount={}", side, sym.ccxt_symbol, amount)
            except Exception as e:
                order["error"] = str(e)
                logger.error("Order failed {}: {}", sym.ccxt_symbol, e)
        return orders
