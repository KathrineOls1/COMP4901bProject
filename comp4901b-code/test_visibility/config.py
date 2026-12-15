from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    model: str
    reasoning_effort: str
    input_usd_per_million: float
    cached_input_usd_per_million: float
    output_usd_per_million: float
    cost_limit_usd: float
    seed: int
    main_repeats: int
    pilot_repeats: int
    development_checks: int
    max_output_tokens: int
    development_cases: int
    held_out_cases: int
    case_seconds: int
    image: str
    pilot: list[str]
    main: list[str]

    def __post_init__(self):
        ids = self.pilot + self.main
        if not self.pilot or not self.main or len(set(ids)) != len(ids):
            raise ValueError("Pilot and main task lists must be nonempty and disjoint")
        if min(self.pilot_repeats, self.main_repeats, self.development_checks,
               self.development_cases, self.held_out_cases, self.case_seconds,
               self.max_output_tokens) < 1:
            raise ValueError("Repetitions, check count, case counts, and limits must be positive")
        if min(self.input_usd_per_million, self.cached_input_usd_per_million,
               self.output_usd_per_million) < 0 or self.cost_limit_usd <= 0:
            raise ValueError("Rates must be nonnegative and the cost limit must be positive")
