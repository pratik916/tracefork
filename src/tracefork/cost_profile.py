"""Per-run cost/profile aggregation for the report's cost-profile panel
(tracefork-bge.52).

Each exchange is priced by `blame.priced_exchanges` -- the same per-exchange
provider, model and recorded-usage resolution the blame budget uses, so a
profile's total matches `sum(blame.exchange_costs(tape))`. This module only
groups those priced exchanges into per-model (`ModelCost`) and per-tool
(`ToolCost`) rows; tool names come from the serving provider's adapter (a
response it cannot parse, such as a stream, contributes no tools).
`ModelCost.total_cost_usd` (and `ToolCost.total_cost_usd`) fold in each
exchange's cache-read/cache-creation cost at the cached rate.

Per-tool cost attribution is an honest over-count for multi-tool exchanges:
Anthropic bills per-exchange, not per-tool-call, so an exchange invoking more
than one tool attributes its FULL modeled cost (base + cache) to each tool
name it called — no token-level sub-split is invented.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .blame import priced_exchanges
from .providers import default_adapter, get_adapter
from .tape import Tape

__all__ = ["ModelCost", "ToolCost", "CostProfile", "compute_cost_profile", "cost_profile_to_dict"]


@dataclass(frozen=True)
class ModelCost:
    model: str
    n_exchanges: int
    input_tokens: int
    output_tokens: int
    total_cost_usd: float
    # Prompt-cache token totals + their own cost slice (already folded into
    # total_cost_usd above, not additional on top of it). Default 0/0.0 so
    # every pre-existing construction call site (none outside this module —
    # see compute_cost_profile) and every existing test asserting the
    # original five fields stays byte-identical; a tape with no cache
    # activity at all
    # leaves total_cost_usd unaffected.
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_cost_usd: float = 0.0


@dataclass(frozen=True)
class ToolCost:
    tool_name: str
    n_calls: int
    total_cost_usd: float


@dataclass(frozen=True)
class CostProfile:
    by_model: tuple[ModelCost, ...] = ()
    by_tool: tuple[ToolCost, ...] = ()
    total_cost_usd: float = 0.0


def _tool_names(provider: str | None, resp: bytes) -> set[str]:
    try:
        adapter = get_adapter(provider) if provider else default_adapter()
        content = adapter.parse_response(resp).content
        return {p.tool_name for p in content if p.type == "tool_use" and p.tool_name}
    except Exception:
        return set()


def compute_cost_profile(tape: Tape, *, provider: str | None = None) -> CostProfile:
    """Aggregate `tape`'s exchanges into a per-model/per-tool cost profile.

    `provider` overrides per-exchange detection; an unregistered name raises
    `KeyError`.
    """
    if not tape.exchanges:
        return CostProfile()

    model_totals: dict[str, dict[str, float]] = {}
    tool_totals: dict[str, dict[str, float]] = {}
    total_cost = 0.0

    priced = priced_exchanges(tape, provider=provider)
    for p, (_req, resp) in zip(priced, tape.exchanges, strict=True):
        total_cost += p.cost_usd

        mt = model_totals.setdefault(
            p.model,
            {
                "n": 0.0,
                "in": 0.0,
                "out": 0.0,
                "cost": 0.0,
                "cache_read": 0.0,
                "cache_creation": 0.0,
                "cache_cost": 0.0,
            },
        )
        mt["n"] += 1
        mt["in"] += p.input_tokens
        mt["out"] += p.output_tokens
        mt["cost"] += p.cost_usd
        mt["cache_read"] += p.cache_read_tokens
        mt["cache_creation"] += p.cache_write_tokens
        mt["cache_cost"] += p.cache_cost_usd

        for name in _tool_names(p.provider, resp):
            tt = tool_totals.setdefault(name, {"n": 0.0, "cost": 0.0})
            tt["n"] += 1
            tt["cost"] += p.cost_usd

    by_model = tuple(
        ModelCost(
            model=m,
            n_exchanges=int(v["n"]),
            input_tokens=int(v["in"]),
            output_tokens=int(v["out"]),
            total_cost_usd=v["cost"],
            cache_read_tokens=int(v["cache_read"]),
            cache_creation_tokens=int(v["cache_creation"]),
            cache_cost_usd=v["cache_cost"],
        )
        for m, v in sorted(model_totals.items())
    )
    by_tool = tuple(
        ToolCost(tool_name=t, n_calls=int(v["n"]), total_cost_usd=v["cost"])
        for t, v in sorted(tool_totals.items())
    )
    return CostProfile(by_model=by_model, by_tool=by_tool, total_cost_usd=total_cost)


def cost_profile_to_dict(profile: CostProfile) -> dict[str, Any]:
    """JSON-safe view of a `CostProfile`, mirroring
    `replay.verification_result_to_dict`'s dataclass -> dict conversion."""
    return {
        "by_model": [
            {
                "model": m.model,
                "n_exchanges": m.n_exchanges,
                "input_tokens": m.input_tokens,
                "output_tokens": m.output_tokens,
                "total_cost_usd": m.total_cost_usd,
                "cache_read_tokens": m.cache_read_tokens,
                "cache_creation_tokens": m.cache_creation_tokens,
                "cache_cost_usd": m.cache_cost_usd,
            }
            for m in profile.by_model
        ],
        "by_tool": [
            {
                "tool_name": t.tool_name,
                "n_calls": t.n_calls,
                "total_cost_usd": t.total_cost_usd,
            }
            for t in profile.by_tool
        ],
        "total_cost_usd": profile.total_cost_usd,
    }
