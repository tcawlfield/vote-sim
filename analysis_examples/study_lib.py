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


def summarize_committee(results: pa.Table) -> pl.DataFrame:
    """
    Summarizes multi-winner results from mcelect.simulate, one row per method and
    welfare function. The config needs committee_welfare.
    welfare: column name of the welfare function that the committees are judged by
    mean_regret: 0 for the best possible committee, 1 for an average one
    pct_ideal: percent of elections won by the best possible committee
    """
    df = pl.DataFrame(results)
    if "welfare" not in df.columns:
        raise ValueError("no welfare columns: set committee_welfare in the config")
    summaries = []
    for method in df["methods"].struct.fields:
        for welfare in df["welfare"].struct.fields:
            method_welfare = (
                pl.col("methods").struct.field(method).struct.field("welfare")
            )
            regret = method_welfare.struct.field(welfare).struct.field("regret")
            summaries.append(
                df.select(
                    method=pl.lit(method),
                    welfare=pl.lit(welfare),
                    mean_regret=regret.mean(),
                    # Rounding leaves the best committee's regret not quite 0.
                    pct_ideal=(regret < 1e-9).mean() * 100,
                )
            )
    return pl.concat(summaries)


def run_experiment(
    points: Iterable[tuple[dict[str, Any], Config]], trials: int = 2000
) -> pl.DataFrame:
    """
    Simulates each config from a sweep. Returns the rows of summarize for every sweep
    point, or of summarize_committee for multi-winner configs, with a column for each
    swept parameter in front.
    """
    summaries = []
    for point, config in points:
        results = mcelect.simulate(config, trials)
        if config.mode == "multi_winner":
            summary = summarize_committee(results)
        else:
            summary = summarize(results)
        params = [pl.lit(value).alias(name) for name, value in point.items()]
        summaries.append(summary.select(*params, pl.all()))
    # Relaxed, so that a parameter can take a mix of ints and floats.
    return pl.concat(summaries, how="vertical_relaxed")
