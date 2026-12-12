import pandas as pd

from . import _attribution
from .acs import puma


def build_attributes(
    puma: puma,
    level: str,
    variables: list,
) -> pd.DataFrame:
    """
    Builds attributes for a PUMA at person or household level
    on a defined list of variables.

    Parameters
    ----------
    puma : livelike.acs.puma
        Symbolic representation of PUMA.
    level : str
        PUMS level (``'person'`` or ``'household'``).
    variables : list
        Variables of interest.

    Returns
    -------
    atts : pandas.DataFrame
        PUMA attributes at the level of interest.
    """
    if level not in ["person", "household"]:
        raise ValueError(
            "Argument ``level`` must be one of ``'person'``, ``'household'``."
        )

    if getattr(puma, f"est_{level}") is None:
        raise ValueError(
            f"PUMS attributes ``puma.est_{level}`` "
            "cannot be ``None``. "
            "Use ``livelike.acs.puma(keep_intermediates=True)`` "
            "to retain these in ``puma``."
        )

    pums = getattr(puma, f"est_{level}").copy()
    # rename index for consistency with `homesim.synthesize()`
    pums = pums.rename_axis(index="pums_id")
    if level == "person":
        pums["SPORDER"] = pums["SPORDER"].astype("str").str.zfill(2)
        pums = pums.reset_index().set_index(["pums_id", "SPORDER"])

    atts = pd.concat([getattr(_attribution, v)(pums) for v in variables], axis=1)
    return atts
