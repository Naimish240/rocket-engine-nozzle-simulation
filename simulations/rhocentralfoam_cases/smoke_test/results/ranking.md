# smoke_test: final ranking

Objective: `average_isp`; ambient mode `constant`.

| # | design | topology | 1D score | Isp avg 1D [s] | CFD/1D | Isp avg corrected [s] | CFD runs |
|---|---|---|---|---|---|---|---|
| 1 | `rao_bell_e6_lf0.8` | rao_bell | 267.4 | 267.4 | 0.778 | 208.1 | 1 |

## CFD runs

| case | p_a [kPa] | thrust [kN] | mdot [kg/s] | Isp CFD [s] | Isp 1D [s] | unsteadiness |
|---|---|---|---|---|---|---|
| `rao_bell_e6_lf0.8__101.325_kPa` | 101.33 | 26.39 | 12.93 | 208.1 | 267.4 | 2.50 % |
