"""Fixed-capacity all-SRAM NeonGrid projections for discrete studies."""

from dataclasses import dataclass
from math import ceil, isfinite
from statistics import mean

if __package__:
    from . import grid_perf, neon_cost
else:
    import grid_perf
    import neon_cost


PAGES = 16384
FIRST_SEED = 87
SCENARIOS = {"low": neon_cost.LOW, "base": neon_cost.BASE, "high": neon_cost.HIGH}
Candidate = tuple[int, int, int]  # streams, clusters, engines per cluster


@dataclass(frozen=True)
class Config:
    context: int = 2048
    ghz: float = 1.5
    seeds: int = 1
    streams: tuple[int, ...] = tuple(range(16, 129, 16))
    max_usd: float | None = None
    max_area: float | None = None
    minimum: float = 0.0
    scenario: str = "base"

    def __post_init__(self):
        if type(self.context) is not int or not 1 <= self.context <= 32768:
            raise ValueError("context must be an integer in 1..32768")
        if type(self.seeds) is not int or self.seeds < 1:
            raise ValueError("seeds must be a positive integer")
        if (not isinstance(self.streams, (tuple, list)) or not self.streams
                or any(type(n) is not int or not 2 <= n <= 128 or n % 2 for n in self.streams)
                or len(set(self.streams)) != len(self.streams)):
            raise ValueError("streams must contain distinct even integers in 2..128")
        object.__setattr__(self, "streams", tuple(sorted(self.streams)))
        if not isinstance(self.scenario, str) or self.scenario not in SCENARIOS:
            raise ValueError("scenario must be low, base or high")
        for key in ("ghz", "minimum", "max_usd", "max_area"):
            value = getattr(self, key)
            if value is None and key in ("max_usd", "max_area"):
                continue
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if not self.ghz:
            raise ValueError("ghz must be positive")


def candidates(config: Config) -> list[Candidate]:
    """Enumerate balanced designs that fit the full-attention page pool."""
    return [(streams, clusters, engines)
            for streams in config.streams if streams * ceil(config.context / 16) <= PAGES
            for clusters in (2, 4) if streams % clusters == 0
            for engines in (8, 16)]


def evaluate(config: Config, candidate: Candidate) -> dict | None:
    """Return an analytical projection, or None when a study limit fails."""
    if (candidate not in candidates(config)
            or any(type(value) is not int for value in candidate)):
        raise ValueError("invalid Grid candidate for this workload")
    streams, clusters, engines = candidate
    tiles = 64 * clusters
    # The physical package always reserves 128 streams at 2048 tokens.
    # Changing the workload changes occupancy, never the manufactured area.
    package = next(p for p in neon_cost.packages(context=2048)
                   if p.name == f"Grid SRAM {tiles}")
    area, usd = package.estimate(SCENARIOS[config.scenario])
    if ((config.max_usd is not None and usd > config.max_usd)
            or (config.max_area is not None and area > config.max_area)):
        return None

    grid = grid_perf.Grid(ghz=config.ghz, clusters=clusters, engines=engines,
                          sram=True, fast_io=True, pages=PAGES)
    rates = []
    for seed in range(FIRST_SEED, FIRST_SEED + config.seeds):
        timing = grid_perf.schedule(streams, config.context, grid, seed)
        rates.append(streams * config.ghz * 1e9 / timing.cycles)
    worst = min(rates) / streams
    if worst < config.minimum:
        return None
    average = mean(rates)
    rtl = dict(C=clusters, ENGINES=engines, WIDTH=256, ALL_SRAM=1, KV_PAGES=PAGES // clusters)
    return dict(aggregate_tps=average, per_stream_tps=average / streams,
                worst_stream_mean=worst, seed_tps=rates, streams=streams,
                tiles=tiles, rtl=rtl, sram_gb=package.sram_gb, area_mm2=area,
                usd=usd, tps_per_usd=average / usd, peak_seed_watts=None)
