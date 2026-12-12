"""Atlas-matched neurons for the tissue: IT, PV and SST from the stage 2 refit.

Each profile is its base cell (``neuron_E`` for IT, ``neuron_I`` for PV and SST) moved by the
parameters that the single-compartment refit with Kv1, BK and a separate Kdr offset found
(``docs/experiments/cell-atlas-stage0-2.md``, 25 generations against Scala et al. 2021 at 36 C).
The vectors are in ``cell_atlas.make_profile`` order: 13 channel levels as log2 factors, then
log2 area, log2 kinetic rate, Nav offset (mV) and Kdr offset relative to it (mV).
"""

from __future__ import annotations

from . import cell_atlas as ca

STAGE2_REFIT_X = {
    "IT": [-0.6615042487231462, -2.786075489037909, -1.4966756618915429, -0.528767374744082,
           0.6706490991811306, 0.8414183144184273, -2.501852784166072, -0.3252818284469086,
           -0.1916355727800235, 0.3542395202507344, 1.4911432744686857, -0.2749133106737361,
           -1.6874944006507735, 0.2237631756959832, 1.4778784137272565, 5.88706734949333,
           6.916424658408498],
    "Pvalb": [-1.126646683476009, -0.7372999219637664, -2.9063304450933733, 0.8948993577060178,
              1.2204963746509816, 0.5744256621773431, -0.0781431264458072, 0.1361080741362056,
              2.237404203606072, 0.268462182375446, 3.261502703902509, 0.0717153453908313,
              -0.4910183512714866, -0.803174038127602, 0.8721220988048193, -8.689764386963446,
              6.27448178060728],
    "Sst": [-0.4756382069213721, -1.369752538652565, -3.779077544259824, 1.5012733026327043,
            -0.7967423840412611, 1.3916491885367908, -0.6475919272923278, -0.9020874139015512,
            1.3467946197050034, 0.8021212732604244, -0.1542830746382243, 0.1175708464138337,
            -0.9177384592201984, 0.359501635299232, 0.6336951690657326, -1.9384667758309213,
            14.79996686483005],
}

IT = ca.make_profile("IT", STAGE2_REFIT_X["IT"])
PV = ca.make_profile("Pvalb", STAGE2_REFIT_X["Pvalb"])
SST = ca.make_profile("Sst", STAGE2_REFIT_X["Sst"])
ATLAS_TYPES = {"IT": IT, "Pvalb": PV, "Sst": SST}
