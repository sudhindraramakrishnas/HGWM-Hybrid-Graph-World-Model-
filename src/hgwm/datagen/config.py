"""Typed generator configuration (config/data_gen.yaml) with cross-checks."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

DEMAND_EVENTS = ("demand_spike", "tender_pulse", "demand_dip", "execution_pause")
SUPPLIER_EVENTS = ("supply_short", "unreliable", "lead_time_requote", "lead_time_drift", "delivery_delay")
LANE_EVENTS = ("freight_surge", "fuel_spike")
EventType = Literal["demand_spike", "tender_pulse", "demand_dip", "execution_pause",
                    "supply_short", "unreliable", "lead_time_requote", "lead_time_drift",
                    "delivery_delay", "freight_surge", "fuel_spike", "commodity", "capacity_expansion",
                    "line_outage"]
Shape = Literal["flat", "triangle", "step", "ramp"]
Quarter = Literal["Q1", "Q2", "Q3", "Q4"]
ALL_LANES = "all_lanes"


class ConfigError(ValueError):
    """Raised when the generator configuration is invalid."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RunConfig(_Frozen):
    weeks: int = Field(ge=8)
    num_seeds: int = Field(ge=1)
    burn_in_weeks: int = Field(ge=0)
    start_date: date
    output_dir: str


class SkuSpec(_Frozen):
    name: str
    type: Literal["finished", "component", "raw"]
    stage: str
    make_or_buy: Literal["make", "buy"]
    source: str
    lead_time_wk: int = Field(ge=1)
    unit_cost: float = Field(gt=0)


class LineSpec(_Frozen):
    role: str
    capacity_per_wk: int = Field(gt=0)
    makes: tuple[str, ...]


class SupplierSpec(_Frozen):
    """A supplier serves one part (`supplies_sku`) or several (`supplies`, data v3)."""
    name: str
    supplies_sku: str = "-"
    supplies: tuple[str, ...] = ()
    nominal_lt_wk: int = Field(ge=1)
    order_cost: float = Field(ge=0)

    @model_validator(mode="after")
    def _one_form(self) -> "SupplierSpec":
        if self.supplies and self.supplies_sku != "-":
            raise ValueError("give supplies_sku or supplies, not both")
        return self

    @property
    def parts(self) -> tuple[str, ...]:
        """SKUs this supplier delivers (empty for a supplier outside the network)."""
        return self.supplies or ((self.supplies_sku,) if self.supplies_sku != "-" else ())


class MiscSuppliers(_Frozen):
    count: int = Field(ge=0)
    first_index: int = Field(ge=1)
    lead_time_choices: tuple[int, ...]
    order_cost: float = Field(ge=0)


class NetworkConfig(_Frozen):
    mfg_transfer_wk: int = Field(ge=0)
    skus: dict[str, SkuSpec]
    bom: tuple[tuple[str, str, int], ...]
    lines: dict[str, LineSpec]
    suppliers: dict[str, SupplierSpec]
    misc_suppliers: MiscSuppliers

    @model_validator(mode="after")
    def _check(self) -> "NetworkConfig":
        known = set(self.skus)
        for parent, child, qty in self.bom:
            if parent not in known or child not in known:
                raise ValueError(f"BOM row {parent}->{child} references an unknown SKU")
            if qty <= 0:
                raise ValueError(f"BOM qty for {parent}->{child} must be positive")
        for sku, spec in self.skus.items():
            if spec.make_or_buy == "make":
                line = self.lines.get(spec.source)
                if line is None or sku not in line.makes:
                    raise ValueError(f"made SKU {sku}: line {spec.source} missing or does not list it")
            else:
                sup = self.suppliers.get(spec.source)
                if sup is None or sku not in sup.parts:
                    raise ValueError(f"bought SKU {sku}: supplier {spec.source} missing or does not list it")
        for name, sup in self.suppliers.items():
            for part in sup.parts:
                if part not in known or self.skus[part].source != name:
                    raise ValueError(f"supplier {name} lists {part}, which is unknown or sourced elsewhere")
        return self

    @property
    def finished(self) -> tuple[str, ...]:
        return tuple(s for s, v in self.skus.items() if v.type == "finished")

    @property
    def bought(self) -> tuple[str, ...]:
        return tuple(s for s, v in self.skus.items() if v.make_or_buy == "buy")

    @property
    def made(self) -> tuple[str, ...]:
        return tuple(s for s, v in self.skus.items() if v.make_or_buy == "make")

    def supplier_names(self) -> tuple[str, ...]:
        m = self.misc_suppliers
        misc = tuple(f"S{m.first_index + i}" for i in range(m.count))
        return tuple(self.suppliers) + misc


class CapacityExpansion(_Frozen):
    reference_week: int = Field(ge=1)
    random_week_range: tuple[int, int]
    new_capacity: dict[str, int]


class FestivalShutdown(_Frozen):
    weeks: tuple[int, ...]                 # calendar weeks (same in every seed)
    lines: tuple[str, ...]
    capacity_loss: float = Field(gt=0, le=1)
    announced_weeks: int = Field(ge=0)
    label: str


class PlannedMaintenance(_Frozen):
    lines: tuple[str, ...]
    quarter: Quarter                       # fiscal quarter it is scheduled in each year
    duration_weeks: int = Field(ge=1)
    capacity_loss: float = Field(gt=0, le=1)
    announced_weeks: int = Field(ge=0)
    reference_week_of_quarter: dict[str, int]   # seed 0: fixed week within the quarter


class LineOutages(_Frozen):
    festival: FestivalShutdown
    maintenance: PlannedMaintenance
    prebuild_weeks: int = Field(ge=0)      # how far ahead planners pre-build for known outages


class SeasonSpec(_Frozen):
    source: Literal["agri_monthly", "quarterly", "none"]
    weight: float = Field(ge=0, le=1)


class Drift(_Frozen):
    """A stationary AR(1): weekly persistence `rho`, standard deviation `sd` (data v3.1)."""
    rho: float = Field(ge=0, lt=1)
    sd: float = Field(ge=0)


class ForecastSpec(_Frozen):
    bias: dict[str, float]
    level_alpha: float = Field(gt=0, le=1)       # level smoothing (Holt)
    trend_beta: float = Field(ge=0, le=1)        # trend smoothing (Holt)
    judgement_sd: float = Field(ge=0)            # log-sd of planners' judgement error
    judgement_ar: float = Field(ge=0, lt=1)      # week-to-week persistence of that error
    lag_sd: float = Field(ge=0)                  # extra log-sd per sqrt(lag - 1)
    snapshot_lags: int = Field(ge=1)
    pause_optimism: float = Field(ge=0, le=1)    # share of a B pause the forecast ignores
    announce_share: float = Field(ge=0, le=1)    # share of an announced event put in the forecast
    target_accuracy: float = Field(gt=0, lt=1)   # documented target, checked by tests
    # data v3.1 (H2b): planners' optimism / pessimism drifts: every forecast made in week i is
    # x exp(b_i), b an AR(1) per pump (so actual / forecast stays off for weeks). None = off.
    bias_drift: Drift | None = None


class DispositionMix(_Frozen):
    on_time: float = Field(ge=0)
    lump: float = Field(ge=0)
    cancel: float = Field(ge=0)

    @model_validator(mode="after")
    def _sums_to_one(self) -> "DispositionMix":
        if abs(self.on_time + self.lump + self.cancel - 1) > 1e-6:
            raise ValueError("backlog disposition mix must sum to 1")
        return self


class BacklogSpec(_Frozen):
    patience_weeks: int = Field(ge=0)            # cancel-type backlog waits this long (0 = walks away)
    mix: dict[Quarter, DispositionMix]


class DemandPersistence(_Frozen):
    """Data v3.1 (H2): a share of each pump's log-demand noise variance becomes a persistent AR(1)
    bias, so demand runs above / below the forecast for weeks; the total variance is unchanged."""
    rho: float = Field(ge=0, lt=1)               # weekly persistence of the bias
    share: float = Field(ge=0, lt=1)             # share of the noise variance that persists


class CustomerMemory(_Frozen):
    """Data v3.1 (H4): customers let down recently cancel sooner. The cancel share of a pump's
    shortfall is multiplied by (1 + cancel_gain x share of short weeks in the last `weeks`); the
    extra comes out of "waits" (then "lump")."""
    weeks: int = Field(ge=1)
    cancel_gain: float = Field(ge=0)


class DemandConfig(_Frozen):
    base_weekly: dict[str, float]
    noise_cv: dict[str, float]
    growth_bounds: tuple[float, float]
    residual_damping: float = Field(ge=0, le=1)
    seasonality: dict[str, SeasonSpec]
    smoothing_weeks: int = Field(ge=1)
    forecast: ForecastSpec
    backlog: dict[str, BacklogSpec]
    # finished SKU -> calibration segment_map key whose level curve it follows (default: itself)
    calibration_family: dict[str, str] = Field(default_factory=dict)
    persistence: DemandPersistence | None = None          # data v3.1 (H2); None = off
    customer_memory: CustomerMemory | None = None         # data v3.1 (H4); None = off


class Overreaction(_Frozen):
    boost: float = Field(ge=0)
    weeks: int = Field(ge=0)
    min_short_share: float = Field(ge=0, le=1)   # shortfall / demand that counts as a stock-out
    cooldown_weeks: int = Field(ge=0)            # no new boost this long after one ends


class InventoryConfig(_Frozen):
    z: float = Field(gt=0)
    review_weeks: int = Field(ge=1)
    service_target: float = Field(gt=0, le=1)
    error_window_weeks: int = Field(ge=4)        # trailing window for forecast-error sigma
    fallback_cv: float = Field(gt=0)             # sigma / demand before enough history
    holding_rate_per_year: float = Field(gt=0)
    overreaction: Overreaction


class LotSpec(_Frozen):
    moq: int = Field(ge=1)
    multiple: int = Field(ge=1)


class MakeLtStretch(_Frozen):
    utilization: float = Field(gt=0, le=1)
    extra_weeks: int = Field(ge=0)
    probability: float = Field(ge=0, le=1)
    # data v3.1 (H5): wear = EWMA of overloaded weeks (wear <- decay x wear + (1 - decay) x overloaded);
    # P(stretch) += wear_probability x wear, overloaded or not. 0 = off.
    wear_decay: float = Field(default=0.0, ge=0, lt=1)
    wear_probability: float = Field(default=0.0, ge=0, le=1)


class EfficiencySpec(_Frozen):
    mean: float = Field(gt=0, le=1)
    sd: float = Field(ge=0)
    floor: float = Field(gt=0, le=1)
    congestion_start: float = Field(gt=0, lt=1)
    congestion_loss: float = Field(ge=0, lt=1)


class AllocationSpec(_Frozen):
    priority_mean: dict[str, float]
    priority_log_sd: float = Field(ge=0)


class ExpediteSpec(_Frozen):
    probability: float = Field(ge=0, le=1)
    cost_rate: float = Field(ge=0)
    fixed_cost: float = Field(ge=0)
    trigger_ss_fraction: float = Field(ge=0)
    lookahead_weeks: int = Field(ge=1)


class ReliabilityDrift(_Frozen):
    """Data v3.1 (H1): each supplier's real OTIF = sigmoid(logit(baseline) + x_t), x_t a stationary
    AR(1) with weekly persistence `rho` and standard deviation `sd` (good and bad patches)."""
    rho: float = Field(ge=0, lt=1)
    sd: float = Field(ge=0)


class SupplierBehaviour(_Frozen):
    otif_baseline: float = Field(gt=0, le=1)
    late_weeks: dict[int, float]
    miss_kind: dict[Literal["late", "short", "both"], float]
    short_fraction: tuple[float, float]
    freight_delay_prob: float = Field(ge=0, le=1)
    early_prob: float = Field(ge=0, le=1)
    load_sensitivity: float = Field(ge=0)       # miss odds scale with (qty / usual qty)^this
    max_miss_prob: float = Field(gt=0, le=1)
    reliability_drift: ReliabilityDrift | None = None    # data v3.1 (H1); None = off


class OperationsConfig(_Frozen):
    yield_: dict[str, tuple[float, float]] = Field(alias="yield")
    efficiency: EfficiencySpec
    allocation: AllocationSpec
    expedite: ExpediteSpec
    supplier: SupplierBehaviour
    lots: dict[str, LotSpec]
    batches: dict[str, int]
    frozen_weeks: dict[str, int]
    make_lt_stretch: MakeLtStretch


class OvertimeLever(_Frozen):
    uplift: float = Field(gt=0, le=1)          # extra share of installed capacity
    weeks: int = Field(ge=1)
    cost_per_unit: float = Field(ge=0)


class ReallocateLever(_Frozen):
    priority_factor: float = Field(gt=1)       # rationing weight multiplier for the favoured SKU
    weeks: int = Field(ge=1)


class TrimLever(_Frozen):
    max_share: float = Field(gt=0, le=1)       # never trim more than this share of the forecast


class RaiseLever(_Frozen):
    ramp_threshold: float = Field(gt=0)        # later weeks' forecast this much above the next 4
    share: tuple[float, float]                 # raise the next weeks by U(share)
    weeks: int = Field(ge=1)
    spare_utilization: float = Field(gt=0, le=1)   # only when planned load / capacity is below this


class SopConfig(_Frozen):
    """Monthly S&OP: gap check on the supply plan, then levers, then the consensus plan."""
    enabled: bool = True
    horizon_weeks: int = Field(ge=4)
    act_probability: float = Field(ge=0, le=1)     # planner judgement: a lever is not always pulled
    shortfall_trigger: float = Field(ge=0)         # projected shortfall share that calls for action
    overtime: OvertimeLever
    reallocate: ReallocateLever
    trim: TrimLever
    raise_: RaiseLever = Field(alias="raise")


class PlanningConfig(_Frozen):
    por_horizon_weeks: int = Field(ge=4)           # supply plan of record published every week


class PriceSeries(_Frozen):
    base: float = Field(gt=0)
    weekly_drift: float
    noise_sd: float = Field(ge=0)


class PricesConfig(_Frozen):
    commodities: dict[str, PriceSeries]
    freight: PriceSeries
    fuel: PriceSeries
    fuel_freight_passthrough: float = Field(ge=0)


class EventSpec(_Frozen):
    type: EventType
    week_start: int = Field(ge=1)
    week_end: int = Field(ge=1)
    targets: tuple[str, ...]
    magnitude: float
    shape: Shape = "flat"
    announced_weeks: int = Field(default=0, ge=0)
    description: str | None = None


class RandomEventSpec(_Frozen):
    type: EventType
    count: tuple[int, int]
    duration: tuple[int, int]
    magnitude: tuple[float, float]
    targets: tuple[tuple[str, ...], ...]
    shape: Shape = "flat"
    announce_probability: float = Field(default=0.0, ge=0, le=1)
    announce_lead: tuple[int, int] = (0, 0)
    quarters: tuple[Quarter, ...] | None = None   # only start in these fiscal quarters
    label: str | None = None                       # description prefix, e.g. "Unplanned breakdown"


class EventsConfig(_Frozen):
    reference_seed: int = Field(ge=0)
    reference: tuple[EventSpec, ...]
    random: tuple[RandomEventSpec, ...]


class SubtierSpec(_Frozen):
    """Phase 6E test C: a hidden sub-supplier shared by two suppliers (off by default).

    In each episode the real OTIF of `first` drops to a level in `otif` for `duration_weeks`;
    `then` follows `lag_weeks` later. The drop is not written to tx_supplier_performance or
    events_ground_truth: it shows only in realised deliveries (episodes are written to
    diagnostics_subtier.csv for analysis)."""
    enabled: bool = False
    first: str = "S5"
    then: str = "S4"
    episodes: tuple[int, int] = (2, 3)
    duration_weeks: tuple[int, int] = (4, 10)
    lag_weeks: tuple[int, int] = (2, 3)
    otif: tuple[float, float] = (0.55, 0.70)
    min_gap_weeks: int = Field(default=8, ge=0)


class SubSupplierSpec(_Frozen):
    """A hidden sub-supplier (data v3): its episodes cap the real OTIF of every supplier it
    feeds, `feeds[0]` first and each next one `lag_weeks` later. Never published; episodes are
    written to diagnostics_subtier.csv for analysis only."""
    name: str
    feeds: tuple[str, ...] = Field(min_length=2)
    episodes: tuple[int, int] = (2, 3)
    duration_weeks: tuple[int, int] = (4, 10)
    lag_weeks: tuple[int, int] = (2, 3)
    otif: tuple[float, float] = (0.55, 0.70)
    min_gap_weeks: int = Field(default=8, ge=0)


class GeneratorConfig(_Frozen):
    # named groups usable as event targets, e.g. agri: [A, A2, A3]; expanded when loaded
    groups: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    run: RunConfig
    network: NetworkConfig
    capacity_expansion: CapacityExpansion
    line_outages: LineOutages
    demand: DemandConfig
    inventory: InventoryConfig
    operations: OperationsConfig
    planning: PlanningConfig
    sop: SopConfig
    prices: PricesConfig
    events: EventsConfig
    subtier: SubtierSpec = SubtierSpec()
    subsuppliers: tuple[SubSupplierSpec, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _expand_groups(cls, raw):
        """Replace group names in event targets by their members (order kept, no repeats)."""
        if not isinstance(raw, dict) or not raw.get("groups") or "events" not in raw:
            return raw
        groups = raw["groups"]

        def expand(targets):
            out = []
            for name in targets:
                for member in groups.get(name, [name]):
                    if member not in out:
                        out.append(member)
            return out
        ev = raw["events"]
        ev = {**ev,
              "reference": [{**e, "targets": expand(e["targets"])} for e in ev.get("reference", [])],
              "random": [{**e, "targets": [expand(ts) for ts in e["targets"]]} for e in ev.get("random", [])]}
        return {**raw, "events": ev}

    @model_validator(mode="after")
    def _check(self) -> "GeneratorConfig":
        net, ops = self.network, self.operations
        for sub in self.subsuppliers:
            unknown = set(sub.feeds) - set(net.suppliers)
            if unknown:
                raise ValueError(f"subsupplier {sub.name}: unknown suppliers {sorted(unknown)}")
        family = self.demand.calibration_family
        if set(family) - set(net.finished):
            raise ValueError("demand.calibration_family names an unknown finished SKU")
        if self.subtier.enabled:
            unknown = {self.subtier.first, self.subtier.then} - set(net.supplier_names())
            if unknown:
                raise ValueError(f"subtier: unknown suppliers {sorted(unknown)}")
        finished = set(net.finished)
        for name, mapping in (("demand.base_weekly", self.demand.base_weekly),
                              ("demand.noise_cv", self.demand.noise_cv),
                              ("demand.seasonality", self.demand.seasonality),
                              ("demand.forecast.bias", self.demand.forecast.bias),
                              ("demand.backlog", self.demand.backlog)):
            if set(mapping) != finished:
                raise ValueError(f"{name} must cover exactly the finished SKUs {sorted(finished)}")
        for sku, spec in self.demand.backlog.items():
            if set(spec.mix) != {"Q1", "Q2", "Q3", "Q4"}:
                raise ValueError(f"demand.backlog.{sku}.mix needs Q1..Q4")
        _same_keys("operations.yield", ops.yield_, net.made)
        _same_keys("operations.batches", ops.batches, net.made)
        _same_keys("operations.lots", ops.lots, net.bought)
        _same_keys("operations.frozen_weeks", ops.frozen_weeks, tuple(net.lines))
        if set(self.capacity_expansion.new_capacity) - set(net.lines):
            raise ValueError("capacity_expansion.new_capacity names an unknown line")
        outages = self.line_outages
        for name, lines in (("festival", outages.festival.lines), ("maintenance", outages.maintenance.lines),
                            ("maintenance.reference_week_of_quarter",
                             tuple(outages.maintenance.reference_week_of_quarter))):
            if set(lines) - set(net.lines):
                raise ValueError(f"line_outages.{name} names an unknown line")
        for spec in self.events.reference:
            self._check_targets(spec.type, spec.targets)
            if spec.week_end < spec.week_start or spec.week_end > self.run.weeks:
                raise ValueError(f"event {spec.description or spec.type}: bad window "
                                 f"{spec.week_start}-{spec.week_end}")
        for spec in self.events.random:
            for targets in spec.targets:
                self._check_targets(spec.type, targets)
        return self

    def _check_targets(self, event_type: str, targets: tuple[str, ...]) -> None:
        if event_type in DEMAND_EVENTS:
            valid = set(self.network.finished)
        elif event_type in SUPPLIER_EVENTS:
            valid = set(self.network.supplier_names())
        elif event_type in LANE_EVENTS:
            valid = {ALL_LANES}
        elif event_type == "commodity":
            valid = set(self.prices.commodities)
        else:
            valid = set(self.network.lines)
        bad = set(targets) - valid
        if bad or not targets:
            raise ValueError(f"{event_type} event has invalid targets {sorted(bad) or targets}")


def _same_keys(name: str, mapping: dict, expected: tuple[str, ...]) -> None:
    if set(mapping) != set(expected):
        raise ValueError(f"{name} must cover exactly {sorted(expected)}, got {sorted(mapping)}")


def load_generator_config(path: str | Path, weeks: int | None = None,
                          num_seeds: int | None = None) -> GeneratorConfig:
    """Load and validate the config; optional CLI overrides for weeks / seeds."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Generator config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if weeks is not None:
        raw = {**raw, "run": {**raw["run"], "weeks": weeks},
               "events": {**raw["events"], "reference": _trim_events(raw["events"]["reference"], weeks)}}
    if num_seeds is not None:
        raw = {**raw, "run": {**raw["run"], "num_seeds": num_seeds}}
    try:
        return GeneratorConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid generator config {path.name}:\n{exc}") from exc


def _trim_events(events: list[dict], weeks: int) -> list[dict]:
    """Fit the reference calendar to a shorter run: clip permanent steps, drop the rest."""
    kept = []
    for e in events:
        if e.get("shape") == "step" and e["week_start"] <= weeks:
            kept.append({**e, "week_end": weeks})
        elif e["week_end"] <= weeks:
            kept.append(e)
    return kept
