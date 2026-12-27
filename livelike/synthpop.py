import pathlib

import geopandas as gpd
import numpy as np
import pandas as pd
from likeness_vitals.vitals import get_censusapikey, match
from livelike.config import _attribution_constraints
from pymedm import PMEDM, diagnostics

from livelike import acs, homesim

class SynthPop:
    def __init__(
            self, 
            fips, 
            year, 
            atts, 
            cache=True, 
            key=''
        ):
        self.fips = fips
        self.year = year
        self.atts = atts

        # constraint selection 
        self.cst = {
            "universe" : True,
            "demographic" : ["hhtype_hhsize"],
        }

        if len(self.fips) > 1:
            raise NotImplementedError(
                "Only single PUMA is currently supported."
            )

        elif len(self.fips) == 1:
            ...

        else:
            raise ValueError(
                "Length of ``fips`` "
                "must be nonzero and positive."
            )

    def constraint_selection_from_attributes(self):
        for att in self.atts:
            reqs = _attribution_constraints[att]

            for k,v in reqs.items():
                if k == "universe":
                    continue
                
                else: 
                    if k not in self.cst:
                        self.cst.update({k : v})

                    else:
                        for v_ in v:
                            if v_ not in self.cst[k]:
                                self.cst[k] += [v_]

        