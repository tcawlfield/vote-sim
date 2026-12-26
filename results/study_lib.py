# © Copyright 2026 Topher Cawlfield
# SPDX-License-Identifier: Apache-2.0

"""Helpers for running a simulation over a range of configs and comparing methods.

Write a function that builds a config from the parameters of interest, then sweep it::

    def polarized(sigma, halfsep=1.5):
        return Config(
            voters=51,
            candidates=5,
            considerations=[
                Issues([Issue(sigma=sigma, halfcsep=halfsep, halfvsep=halfsep)])
            ],
            methods=[Plurality(strat="Honest"), InstantRunoff()],
        )

    df = run_experiment(sweep(polarized, sigma=[0.25, 1, 2], halfsep=[0, 1.5]))
    df.pivot("method", index=["sigma", "halfsep"], values="mean_regret")

To vary a config from a file, have the function change a copy of it::

    base = Config.from_file("../configs/default.toml")

    def with_voters(voters):
        config = base.model_copy(deep=True)
        config.voters = voters
        return config
"""

from collections.abc import Callable, Iterable, Iterator
from itertools import product
from typing import Any

import mcelect
import polars as pl
import pyarrow as pa
from mcelect.config import Config


def sweep(
    make_config: Callable[..., Config], **params: Iterable[Any]
) -> Iterator[tuple[dict[str, Any], Config]]:
    """
    Yields (point, config) for every combination of the parameter values, where point
    is a dict of the arguments that make_config was called with.
    """
    for values in product(*params.values()):
        point = dict(zip(params, values))
        yield point, make_config(**point)


def summarize(results: pa.Table) -> pl.DataFrame:
    """
    Summarizes single-winner results from mcelect.simulate, one row per method:
    mean_regret
    pct_ideal: percent of elections won by the ideal candidate
    pct_in_smith: percent of elections won by a member of the Smith set
    mean_num_smith: average size of the Smith set (1 if no cycles); same for all methods
    """
    df = pl.DataFrame(results)
    summaries = []
    for method in df["methods"].struct.fields:
        result = pl.col("methods").struct.field(method).struct
        regret = result.field("regret")
        in_smith = pl.col("in_smith").arr.get(result.field("winner"))
        summaries.append(
            df.select(
                method=pl.lit(method),
                mean_regret=regret.mean(),
                pct_ideal=(regret == 0).mean() * 100,
                pct_in_smith=in_smith.mean() * 100,
                mean_num_smith=pl.col("num_smith").mean(),
            )
        )
    return pl.concat(summaries)


def run_experiment(
    points: Iterable[tuple[dict[str, Any], Config]], trials: int = 2000
) -> pl.DataFrame:
    """
    Simulates each config from a sweep. Returns the columns of summarize, preceded by
    one for each swept parameter, with one row per sweep point and method.
    """
    summaries = []
    for point, config in points:
        summary = summarize(mcelect.simulate(config, trials))
        params = [pl.lit(value).alias(name) for name, value in point.items()]
        summaries.append(summary.select(*params, pl.all()))
    # Relaxed, so that a parameter can take a mix of ints and floats.
    return pl.concat(summaries, how="vertical_relaxed")
