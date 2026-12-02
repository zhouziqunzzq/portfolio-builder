import logging
from datetime import datetime
from unittest.mock import Mock

import pandas as pd
import pytest

from v2.src.allocator.multi_sleeve_allocator import MultiSleeveAllocator
from v2.src.allocator.multi_sleeve_config import MultiSleeveConfig
from v2.src.context.rebalance import RebalanceContext
from v2.src.sleeves.defensive.defensive_config import DefensiveConfig
from v2.src.sleeves.defensive.defensive_sleeve import DefensiveSleeve, DefensiveState
from v2.src.sleeves.sideways_base.sideways_base_config import SidewaysBaseConfig
from v2.src.sleeves.sideways_base.sideways_base_sleeve import (
    SidewaysBaseSleeve,
    SidewaysBaseState,
)
from v2.src.sleeves.trend.trend_config import TrendConfig
from v2.src.sleeves.trend.trend_sleeve import TrendSleeve, TrendState


class _FakeRegimeEngine:
    def __init__(self):
        # MultiSleeveAllocator.__init__ grabs this, but should_rebalance() never uses it.
        self.signals = None


class _FakeSleeve:
    def __init__(self, *, should_rebalance_value: bool):
        self._should_rebalance_value = bool(should_rebalance_value)

    def should_rebalance(
        self, now: datetime | str, *, regime: str | None = None
    ) -> bool:
        return self._should_rebalance_value


def _mk_allocator(
    *, sleeve_should_rebalance: bool, config: MultiSleeveConfig
) -> MultiSleeveAllocator:
    sleeves = {"stub": _FakeSleeve(should_rebalance_value=sleeve_should_rebalance)}
    return MultiSleeveAllocator(
        regime_engine=_FakeRegimeEngine(), sleeves=sleeves, config=config
    )


def test_should_rebalance_true_if_any_sleeve_requires_rebalance():
    cfg = MultiSleeveConfig(
        trend_filter_enabled=False,
        enable_friction_control=False,
        sleeve_regime_weights={"bull": {"stub": 1.0, "cash": 0.0}},
    )
    alloc = _mk_allocator(sleeve_should_rebalance=True, config=cfg)

    assert alloc.should_rebalance("2025-12-18") is True


def test_should_rebalance_true_if_no_prior_regime_context():
    cfg = MultiSleeveConfig(
        trend_filter_enabled=False,
        enable_friction_control=False,
        sleeve_regime_weights={"bull": {"stub": 1.0, "cash": 0.0}},
        regime_sample_freq="M",
    )
    alloc = _mk_allocator(sleeve_should_rebalance=False, config=cfg)

    # With no cached regime context, allocator should force a rebalance.
    assert alloc.state.last_regime_context is None
    assert alloc.should_rebalance("2025-12-18") is True


def test_should_rebalance_true_when_regime_sampling_frequency_triggers():
    cfg = MultiSleeveConfig(
        trend_filter_enabled=False,
        enable_friction_control=False,
        sleeve_regime_weights={"bull": {"stub": 1.0, "cash": 0.0}},
        regime_sample_freq="M",
    )
    alloc = _mk_allocator(sleeve_should_rebalance=False, config=cfg)

    alloc.state.last_regime_context = ("bull", {"bull": 1.0})
    alloc.state.last_regime_sample_ts = pd.Timestamp("2025-11-30")

    # Month boundary => should_rebalance=True
    assert alloc.should_rebalance(pd.Timestamp("2025-12-01")) is True


def test_should_rebalance_false_when_sleeves_and_regime_do_not_require():
    cfg = MultiSleeveConfig(
        trend_filter_enabled=False,
        enable_friction_control=False,
        sleeve_regime_weights={"bull": {"stub": 1.0, "cash": 0.0}},
        regime_sample_freq="M",
    )
    alloc = _mk_allocator(sleeve_should_rebalance=False, config=cfg)

    alloc.state.last_regime_context = ("bull", {"bull": 1.0})
    alloc.state.last_regime_sample_ts = pd.Timestamp("2025-12-01")

    # Same month, later day => no rebalance required.
    assert alloc.should_rebalance("2025-12-15") is False


def test_should_rebalance_true_if_trend_filter_enabled_and_no_prior_trend_status():
    cfg = MultiSleeveConfig(
        trend_filter_enabled=True,
        enable_friction_control=False,
        sleeve_regime_weights={"bull": {"stub": 1.0, "cash": 0.0}},
        regime_sample_freq="M",
        trend_sample_freq="M",
    )
    alloc = _mk_allocator(sleeve_should_rebalance=False, config=cfg)

    # Regime is up-to-date
    alloc.state.last_regime_context = ("bull", {"bull": 1.0})
    alloc.state.last_regime_sample_ts = pd.Timestamp("2025-12-01")

    # Trend filter enabled but no cached status => rebalance required.
    assert alloc.state.last_trend_status is None
    assert alloc.should_rebalance("2025-12-15") is True


def test_should_rebalance_true_when_trend_sampling_frequency_triggers():
    cfg = MultiSleeveConfig(
        trend_filter_enabled=True,
        enable_friction_control=False,
        sleeve_regime_weights={"bull": {"stub": 1.0, "cash": 0.0}},
        regime_sample_freq="M",
        trend_sample_freq="M",
    )
    alloc = _mk_allocator(sleeve_should_rebalance=False, config=cfg)

    # Regime is up-to-date
    alloc.state.last_regime_context = ("bull", {"bull": 1.0})
    alloc.state.last_regime_sample_ts = pd.Timestamp("2025-12-01")

    # Trend status exists but is stale across month boundary.
    alloc.state.last_trend_status = "risk-on"
    alloc.state.last_trend_sample_ts = pd.Timestamp("2025-11-30")

    # Use a date after the cached regime sample ts to avoid the helper's
    # "current_ts must be after last_rebalance_ts" guard.
    assert alloc.should_rebalance("2025-12-02") is True


def test_should_rebalance_false_when_everything_is_fresh_including_trend():
    cfg = MultiSleeveConfig(
        trend_filter_enabled=True,
        enable_friction_control=False,
        sleeve_regime_weights={"bull": {"stub": 1.0, "cash": 0.0}},
        regime_sample_freq="M",
        trend_sample_freq="M",
    )
    alloc = _mk_allocator(sleeve_should_rebalance=False, config=cfg)

    alloc.state.last_regime_context = ("bull", {"bull": 1.0})
    alloc.state.last_regime_sample_ts = pd.Timestamp("2025-12-01")

    alloc.state.last_trend_status = "risk-on"
    alloc.state.last_trend_sample_ts = pd.Timestamp("2025-12-01")

    assert alloc.should_rebalance("2025-12-15") is False


def test_should_rebalance_propagates_backwards_time_error_from_helper():
    cfg = MultiSleeveConfig(
        trend_filter_enabled=False,
        enable_friction_control=False,
        sleeve_regime_weights={"bull": {"stub": 1.0, "cash": 0.0}},
        regime_sample_freq="M",
    )
    alloc = _mk_allocator(sleeve_should_rebalance=False, config=cfg)

    alloc.state.last_regime_context = ("bull", {"bull": 1.0})
    alloc.state.last_regime_sample_ts = pd.Timestamp("2025-12-10")

    with pytest.raises(ValueError):
        alloc.should_rebalance("2025-12-09")


@pytest.fixture
def allocator_with_due_trend():
    trend = TrendSleeve.__new__(TrendSleeve)
    trend.config = TrendConfig(
        rebalance_freq="M", use_regime_gating=True, gated_off_regimes=("CRISIS",)
    )
    trend.state = TrendState(
        last_rebalance_ts=pd.Timestamp("2026-11-02"),
        last_sector_weights=pd.Series({"Technology": 1.0}),
        last_stock_weights={"TEST": 1.0},
    )
    trend.log = logging.getLogger("test.trend")
    alloc = MultiSleeveAllocator(
        regime_engine=_FakeRegimeEngine(),
        sleeves={"trend": trend},
        config=MultiSleeveConfig(
            trend_filter_enabled=False,
            enable_friction_control=False,
            regime_sample_freq="M",
            sleeve_regime_weights={"crisis": {"trend": 1.0}, "bull": {"trend": 1.0}},
        ),
    )
    alloc.state.last_regime_context = ("crisis", {"crisis": 1.0})
    alloc.state.last_regime_sample_ts = pd.Timestamp("2026-12-01")
    return alloc, trend


def test_crisis_gated_trend_does_not_repeatedly_trigger_rebalance(
    allocator_with_due_trend,
):
    alloc, trend = allocator_with_due_trend
    trend_state_before = trend.state.to_payload()
    alloc.config.trend_filter_enabled = True
    alloc.state.last_trend_status = "risk-on"
    alloc.state.last_trend_sample_ts = pd.Timestamp("2026-12-01")

    assert trend.generate_target_weights_for_date(
        as_of="2026-11-30", start_for_signals="2026-10-01", regime="CrIsIs"
    ) == {}

    for poll in ("2026-12-01 00:01", "2026-12-01 00:02"):
        assert not trend.should_rebalance(poll, regime="CrIsIs")
        assert not alloc.should_rebalance(poll)

    assert trend.state.to_payload() == trend_state_before


def test_trend_scheduling_without_a_regime_or_with_gating_disabled(
    allocator_with_due_trend,
):
    alloc, trend = allocator_with_due_trend
    due = "2026-12-02"
    assert trend.should_rebalance(due)
    assert trend.should_rebalance(due, regime=None)
    assert not trend.should_rebalance("2026-11-15", regime=None)

    trend.config.use_regime_gating = False
    assert trend.should_rebalance(due, regime="crisis")
    assert alloc.should_rebalance(due)


def test_crisis_gate_applies_before_first_trend_rebalance(allocator_with_due_trend):
    _, trend = allocator_with_due_trend
    trend.state = TrendState.empty()

    assert not trend.should_rebalance("2026-12-02", regime="crisis")
    assert trend.should_rebalance("2026-12-02", regime="bull")
    assert trend.should_rebalance("2026-12-02")


@pytest.mark.parametrize(
    ("as_of", "rebalance_ctx"),
    [
        ("2026-11-15", None),
        ("2026-10-31", RebalanceContext(rebalance_ts="2026-11-15")),
    ],
)
def test_active_trend_returns_cached_weights_when_not_due(
    allocator_with_due_trend, monkeypatch, as_of, rebalance_ctx
):
    _, trend = allocator_with_due_trend
    trend_state_before = trend.state.to_payload()
    compute_signals = Mock()
    monkeypatch.setattr(trend, "_compute_signals_snapshot", compute_signals)

    assert trend.generate_target_weights_for_date(
        as_of=as_of,
        start_for_signals="2026-10-01",
        regime="bull",
        rebalance_ctx=rebalance_ctx,
    ) == {"TEST": 1.0}

    compute_signals.assert_not_called()
    assert trend.state.to_payload() == trend_state_before


def test_regime_refresh_can_reenable_due_trend(allocator_with_due_trend, monkeypatch):
    alloc, trend = allocator_with_due_trend
    trend_state_before = trend.state.to_payload()
    get_regime_frame = Mock(
        side_effect=[
            pd.DataFrame({"primary_regime": ["crisis"], "crisis": [1.0]}),
            pd.DataFrame({"primary_regime": ["bull"], "bull": [1.0]}),
        ]
    )
    monkeypatch.setattr(
        alloc.regime_engine, "get_regime_frame", get_regime_frame, raising=False
    )

    # Seed deterministic scores for the bull run so the real Trend path can
    # generate weights without a market data store.
    bull_as_of = pd.Timestamp("2027-01-31")
    trend._cached_stock_scores_mat = pd.DataFrame({"NEW": [2.0]}, index=[bull_as_of])
    trend._cached_sector_scores_mat = pd.DataFrame(
        {"Technology": [2.0]}, index=[bull_as_of]
    )
    smooth_sectors = Mock(return_value=pd.Series({"Technology": 1.0}))
    allocate_stocks = Mock(return_value={"NEW": 1.0})
    monkeypatch.setattr(trend, "_compute_smoothed_sector_weights", smooth_sectors)
    monkeypatch.setattr(trend, "_allocate_to_stocks", allocate_stocks)

    assert alloc.should_rebalance("2027-01-01")
    weights, context = alloc.generate_global_target_weights(
        as_of="2026-12-31", rebalance_ctx=RebalanceContext(rebalance_ts="2027-01-01")
    )
    assert context["primary_regime"] == "crisis"
    assert alloc.state.last_regime_sample_ts == pd.Timestamp("2027-01-01")
    assert weights == {}
    assert trend.state.to_payload() == trend_state_before
    smooth_sectors.assert_not_called()
    allocate_stocks.assert_not_called()
    assert not alloc.should_rebalance("2027-01-01 00:01")

    assert alloc.should_rebalance("2027-02-01")
    weights, context = alloc.generate_global_target_weights(
        as_of=bull_as_of, rebalance_ctx=RebalanceContext(rebalance_ts="2027-02-01")
    )
    assert context["primary_regime"] == "bull"
    assert alloc.state.last_regime_context == ("bull", {"bull": 1.0})
    assert alloc.state.last_regime_sample_ts == pd.Timestamp("2027-02-01")
    assert weights == {"NEW": 1.0}
    assert trend.state.last_stock_weights == {"NEW": 1.0}
    assert trend.state.last_rebalance_ts == pd.Timestamp("2027-02-01")
    assert get_regime_frame.call_count == 2
    smooth_sectors.assert_called_once()
    assert smooth_sectors.call_args.args[0] == bull_as_of
    allocate_stocks.assert_called_once()
    assert not alloc.should_rebalance("2027-02-01 00:01")


def test_trend_filter_refresh_can_trigger_plan_while_trend_is_gated(
    allocator_with_due_trend,
):
    alloc, trend = allocator_with_due_trend
    trend_state_before = trend.state.to_payload()
    alloc.config.trend_filter_enabled = True
    alloc.state.last_trend_status = "risk-on"
    alloc.state.last_trend_sample_ts = pd.Timestamp("2026-11-30")
    as_of = pd.Timestamp("2026-12-01")
    alloc.signals = Mock()
    alloc.signals.get_series.side_effect = [
        pd.Series([100.0], index=[as_of]),
        pd.Series([110.0], index=[as_of]),
    ]

    assert alloc.should_rebalance("2026-12-02")
    weights, context = alloc.generate_global_target_weights(
        as_of=as_of, rebalance_ctx=RebalanceContext(rebalance_ts="2026-12-02")
    )

    assert context["trend_status"] == "risk-on"
    assert alloc.state.last_trend_sample_ts == pd.Timestamp("2026-12-02")
    assert weights == {}
    assert trend.state.to_payload() == trend_state_before
    assert not alloc.should_rebalance("2026-12-02 00:01")


@pytest.mark.parametrize(
    ("sleeve_type", "config_type", "state_type"),
    [
        (DefensiveSleeve, DefensiveConfig, DefensiveState),
        (SidewaysBaseSleeve, SidewaysBaseConfig, SidewaysBaseState),
    ],
)
def test_ungated_sleeves_keep_calendar_schedule(sleeve_type, config_type, state_type):
    sleeve = sleeve_type.__new__(sleeve_type)
    sleeve.config = config_type(rebalance_freq="M")
    sleeve.state = state_type(
        last_rebalance_ts=pd.Timestamp("2026-11-02"), last_weights={"TEST": 1.0}
    )

    for regime in (None, "crisis"):
        assert not sleeve.should_rebalance("2026-11-15", regime=regime)
        assert sleeve.should_rebalance("2026-12-02", regime=regime)
