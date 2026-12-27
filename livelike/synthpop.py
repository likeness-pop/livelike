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
            zone="bg",
            nsim=1,
            cache=True, 
            key=''
        ):
        self.fips = fips
        self.year = year
        self.atts = atts

        valid_zone = ["bg", "trt"]
        if zone not in valid_zone:
            raise ValueError(
                f"Argument ``zone`` must be one of : {valid_zone}."
            )
        self.zone = zone

        if nsim > 1:
            raise NotImplementedError(
                "Only ``nsim==1` is currently supported."
            )
        self.nsim = nsim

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
            self.fips = self.fips[0]
            
            # ACS PUMA instance
            self.puma = acs.puma(
                self.fips, 
                year=self.year, 
                constraints_selection=self.cst, 
                censusapikey=key, 
                keep_intermediates=True, 
                cache=cache
            )

            # Make + solve P-MEDM problem
            self.pmd = PMEDM(
                self.puma.year,
                self.puma.est_ind.index,
                self.puma.wt,
                self.puma.est_ind,
                self.puma.est_g1,
                self.puma.est_g2,
                self.puma.se_g1,
                self.puma.se_g2,
            )
            self.pmd.solve()

            # Get P-MEDM diagnostics
            self.pmedm_diagnostics = diagnostics.moe_fit_rate(
                self.puma.est_ind, 
                self.puma.est_g2, 
                self.puma.se_g2, 
                self.pmd.almat
            )             

            # # Population synthesis
            # hs = homesim.synthesize(
            #     self.pmd.almat,
            #     self.puma.est_ind,
            #     self.puma.est_g2,
            #     self.puma.sporder,
            #     random_state=int(self.puma.fips),
            #     # nsim=1,
            # )            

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

        