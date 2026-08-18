# Multicolumn heat redistribution

This page is the mathematical and code-level contract for horizontal heat
redistribution in AGNI. Read it before changing or diagnosing a multicolumn run.

## Energy equation and sign convention

For column $j$ and model layer $i$, AGNI stores a layer-integrated redistribution
source

```math
S_{j,i}\quad [\mathrm{W\,m^{-2}}],
```

where positive values heat the column and negative values cool it. The corresponding
specific power is

```math
q_{j,i} = \frac{S_{j,i}}{\sigma_{j,i}}
\quad [\mathrm{W\,kg^{-1}}],
```

where $\sigma_{j,i}$ is the layer mass per unit column area. If $F_\mathrm{net}$
contains all resolved **vertical** energy fluxes other than redistribution, the
finite-volume temperature tendency is

```math
\frac{\mathrm{d}T_{j,i}}{\mathrm{d}t}
= \frac{q_{j,i}}{c_{p,j,i}}
+ \frac{F_{\mathrm{net},j,i+1}-F_{\mathrm{net},j,i}}
       {\sigma_{j,i}c_{p,j,i}}.
```

Under the thin, constant-gravity approximation,
$\sigma_i\simeq\Delta p_i/g_i$, so this becomes

```math
\frac{\mathrm{d}T}{\mathrm{d}t}
\simeq \frac{q}{c_p}+\frac{g}{c_p}\frac{\partial F_\mathrm{net}}{\partial p}.
```

The equilibrium residual used by the temperature solver is therefore

```math
R_{j,i}=F_{\mathrm{net},j,i+1}-F_{\mathrm{net},j,i}+S_{j,i}.
```

Redistribution is deliberately **not** added to `flux_tot`: it is a horizontal
layer source rather than a vertical flux at the bottom or top boundary. Single-column
`deep_heating` remains an independent physical source and can be enabled in a
multicolumn calculation.

## Difference from the legacy implementation

The previous multicolumn path reused `set_deep_heating!`. It converted the requested
redistribution into a cumulative cell-edge flux `flux_deep`, added that array to
`flux_tot`, and obtained layer heating only by differencing adjacent edges. In discrete
form, a legacy redistribution flux $F_{\mathrm{red}}$ implied

```math
S_i^{\mathrm{legacy}}=F_{\mathrm{red},i+1}-F_{\mathrm{red},i}.
```

A direct source and a cumulative flux are mathematically interchangeable only when
the cumulative flux is constructed from the same $S_i$, has no unintentional boundary
remainder, and uses the same vertical integration measure. Those conditions were not
explicit in the old interface: redistribution shared the single-column deep-heating
normalisation and its `boundary_flux` behaviour, so part of the requested power could
appear as a bottom boundary flux. It also made a horizontal exchange look like a
resolved vertical transport in `fl_tot`.

The new representation stores $S_i$ and $q_i=S_i/\sigma_i$ directly. It therefore
keeps both model boundaries unchanged, makes the conservation constraint explicit,
and separates the choice of a pressure-space deposition profile from a mass-specific
heating profile. In particular, under hydrostatic balance a prescribed $q(p)$ gives

```math
S_i \simeq q(p_i)\frac{\Delta p_i}{g_i},
```

whereas the legacy log-pressure Gaussian deposited power approximately as
$S_i\propto G_i\Delta\ln p_i$. These are different profiles even when they use the
same Gaussian centre and width: the former follows atmospheric mass and gravity,
while the latter follows equal intervals of log pressure.

## Prescribed vertical profiles

The user provides the integrated source $Q_j=\sum_i S_{j,i}$ for each column through
`redistribution_power`. Let $\Delta p_i=p_{i+1/2}-p_{i-1/2}$,
$\Delta\ln p_i=\ln(p_{i+1/2}/p_{i-1/2})$, and

```math
G_i=\exp\left[-\frac{1}{2}
\left(\frac{\log_{10}p_i-\log_{10}p_0}{w}\right)^2\right],
```

where $p_0$ is in bar in the configuration (Pa internally) and $w$ is in dex.
The four prescribed choices are:

| `redistribution_sol_type` | `redistribution_form` | Layer source |
|:--|:--|:--|
| `constant` | `flux` | $S_i=Q\,\Delta p_i/\sum_k\Delta p_k$ |
| `log_pressure_gaussian` | `flux` | $S_i=Q\,G_i\Delta\ln p_i/\sum_kG_k\Delta\ln p_k$ |
| `constant` | `q` | $S_i=Q\,\sigma_i/\sum_k\sigma_k$ |
| `log_pressure_gaussian` | `q` | $S_i=Q\,G_i\sigma_i/\sum_kG_k\sigma_k$ |

The distinction is the integration measure. A `flux` profile prescribes how the
column-integrated power is deposited in pressure or log-pressure space. A `q` profile
prescribes specific power and converts it to layer power using mass. The Gaussian
width is always interpreted in base-10 log pressure; no hidden factor of $\ln 10$
is applied.

All four profiles are first restricted to the shared active mask described below.
Their normalisation sums include only active layers, so truncation does not change
the requested column-integrated power $Q_j$. Sources and specific powers are exactly
zero outside the window.

For column area fractions $w_j$, prescribed redistribution must satisfy

```math
\sum_j w_j Q_j=0.
```

This is a global integral constraint. Prescribed columns may deposit their gains and
losses at different levels, so conservation is not required separately in every
layer.

## Static-energy wind exchange

`static_energy_wind` is a two-column closure with exactly one `day` and one `night`
column. The dry static energy is

```math
h_j(p)=h_{\mathrm{sens},j}(p)+\Phi_j(p),
```

with mixture sensible enthalpy

```math
h_{\mathrm{sens},j}=\sum_g y_{g,j}
\int_0^{T_j} c_{p,g}(T')\,\mathrm{d}T',
```

where $y_g$ is gas mass fraction. AGNI integrates its piecewise-linear $c_p(T)$
tables exactly. The potential $\Phi$ is integrated upwards from the surface using
the effective acceleration already calculated for the column.

With $\tau=L/u$, area fractions $w_D,w_N$, and layer masses
$M_D=w_D\sigma_D$, $M_N=w_N\sigma_N$, the globally referenced layer exchange is

```math
E_i=\frac{M_{D,i}M_{N,i}}{M_{D,i}+M_{N,i}}
\frac{h_{D,i}-h_{N,i}}{\tau}.
```

The local column sources are

```math
S_{D,i}=-\frac{E_i}{w_D},\qquad
S_{N,i}=+\frac{E_i}{w_N}.
```

Thus the hotter or higher-static-energy column loses energy and
$w_DS_{D,i}+w_NS_{N,i}=0$ in every layer. The default length scale is $\pi R_p$.

## Simplified day--night circulation

`day_night_circulation` is also restricted to one day and one night column. The
parameter $\dot M_0$ is the one-way, branch-integrated mass transport per unit global
area. It is therefore invariant to vertical resolution. Let $x$ be normalised
log-pressure across the active layer edges and let $r_i$ be the layer integral of a
linear overturning shape:

```math
x=\frac{\ln p-\ln p_{\mathrm{top,edge}}}
        {\ln p_{\mathrm{bottom,edge}}-\ln p_{\mathrm{top,edge}}},
\qquad r_i=\int_{x_{i-1/2}}^{x_{i+1/2}}(1-2x)\,\mathrm{d}x.
```

The positive and negative parts are normalised separately:

```math
\dot m_i =
\begin{cases}
\dot M_0 r_i/\sum_{r_k>0}r_k, & r_i>0,\\
\dot M_0 r_i/(-\sum_{r_k<0}r_k), & r_i<0,\\
0, & r_i=0.
\end{cases}
```

Consequently $\sum_{\dot m_i>0}\dot m_i=\dot M_0$,
$\sum_{\dot m_i<0}\dot m_i=-\dot M_0$, and $\sum_i\dot m_i=0$ for every valid
vertical grid. Positive values carry dayside air to the nightside; negative values
carry nightside air to the dayside. Energy is evaluated with the donor's static energy:

```math
E_i =
\begin{cases}
\dot m_i h_{D,i}, & \dot m_i\geq0,\\
\dot m_i h_{N,i}, & \dot m_i<0,
\end{cases}
\qquad
S_{D,i}=-E_i/w_D,\quad S_{N,i}=E_i/w_N.
```

This conserves energy area-weightedly in every layer and closes the column-integrated
mass exchange. Version 1 does not transport composition, clouds, condensates, or
momentum, and it does not represent explicit vertical energy transport along the two
return branches. A future generalisation could accept double-Gaussian, tabulated, or
smooth mass-flux profiles and a resolved vertical loop.

## Configuration

A prescribed Gaussian specific-power profile can be configured as follows:

```toml
[planet.globe]
lons = [0.0, 180.0]
lats = [0.0, 0.0]
area_weights = [0.5, 0.5]
column_roles = ["day", "night"]
redistribution_sol_type = "log_pressure_gaussian"
redistribution_form = "q"
redistribution_power = [-100.0, 100.0] # W m-2, local column area
redistribution_pmid = [0.1, 0.1]       # bar
redistribution_pwid = [0.7, 0.7]       # dex
```

For static-energy exchange, replace the scheme-specific keys with:

```toml
redistribution_sol_type = "static_energy_wind"
redistribution_wind_speed = 50.0       # m s-1
redistribution_length_scale = 2.0e7    # m; optional, default pi*planet.radius
redistribution_relaxation = 0.5
```

For the simplified circulation, use:

```toml
redistribution_sol_type = "day_night_circulation"
redistribution_mass_flux = 2.0e-4      # one-way branch total, kg m-2(global) s-1
redistribution_relaxation = 0.5
```

Dynamic schemes require identical pressure grids, exactly two columns, explicit area
weights, and exactly one `day` and one `night` role. All schemes require one role per
column chosen from `day`, `night`, and `terminator`; prescribed modes require at least
one day and one night. Prescribed schemes default to equal area weights if omitted.

## Frozen vertical redistribution window

Horizontal redistribution is active only where layer-centre pressure obeys

```math
p_{\mathrm{top}}\leq p_i\leq p_{\mathrm{bottom}}.
```

The same two scalar pressures and active-layer mask apply to every column and every
redistribution scheme. `redistribution_power`, `redistribution_q`, and circulation
mass flux are exactly zero outside this mask. For `day_night_circulation`, the
upper and lower return branches are constructed only within the mask, which must
contain at least two layers.

By default AGNI diagnoses the bounds once, after the initial temperature and
composition have been established, and freezes them for the entire globe solve.
For column $j$, its TOA outgoing LW band fluxes define normalised weights $f_{jb}$.
The column broadband transmissivity and area-weighted common profile are

```math
\mathcal T_j(p)=\sum_b f_{jb}\exp[-\tau_{jb}(p)],\qquad
\tau_{\mathrm{eff}}(p)=-\ln\left[\sum_j w_j\mathcal T_j(p)\right].
```

The first crossings of `redistribution_tau_top` (default 0.01) and
`redistribution_tau_bottom` (default 10) define the two pressures. SOCRATES obtains
band optical depths with a dedicated LW contribution-function calculation. The grey
scheme instead evaluates the pure-LW cumulative depth
$\sum_i\kappa_{\mathrm{LW}}\Delta p_i/g_i$ and never includes SW opacity.
Missing crossings are clamped to TOA or BOA with a warning. A coarse-grid window
without a layer centre is expanded to its nearest layer with a warning; invalid,
non-finite, or severely non-monotonic optical-depth data fail initialisation.

To bypass the diagnostic calculation, provide both bounds in bar:

```toml
redistribution_ptop = 1e-3
redistribution_pbottom = 10.0
```

Explicit pressures override the tau thresholds. They constrain only the horizontal
redistribution source and do not alter the independent single-column `deep_heating`.
Optical depth therefore selects *where* exchange is allowed, not its efficiency:
the scheme-specific amplitude still represents competition between radiative and
advective or wave timescales. See
[Perez-Becker & Showman (2013)](https://arxiv.org/abs/1306.4673),
[Koll & Abbot (2016)](https://arxiv.org/abs/1605.01066), and
[Koll (2019)](https://arxiv.org/abs/1907.13145) for the relevant scaling arguments.

## Restarting a multicolumn solve

Each column must be restarted from its own saved NetCDF file, in the same order as
`lons`, `lats`, `column_roles`, and `area_weights`:

```toml
[planet.globe]
restart_files = [
    "/previous/output/atm.col001.nc",
    "/previous/output/atm.col002.nc",
]
```

The paths must be absolute, existing, distinct, and outside the new output directory
when `execution.clean_output=true`. A restart restores each column's temperature,
surface temperature, type-2 conductive skin depth, composition, redistribution
source/specific power/mass flux, and the frozen `redist_tau_eff`, `ptop`, and
`pbottom`. The optical-depth window is not diagnosed again, and one column's state is
never copied into another.

The configuration remains authoritative for fixed physics and solver settings. AGNI
rejects incompatible pressure grids, gases, redistribution scheme/form, role, area
weight, boundary mode or thresholds, `tmp_magma`, and `skin_k`. For dynamic schemes,
the saved source is the old Picard iterate used in the first new update. For a type-2
surface, the first new outer iteration performs the surface-boundary update, exactly
as the next iteration of an uninterrupted run would. `execution.globe_iters` is the
maximum number of **additional** outer iterations for this invocation.

`day_night_circulation` restart files must also declare
`redistribution_mass_flux_convention="branch_integrated_log_pressure_v1"`. Files
written before this convention was introduced are rejected rather than silently
changing the circulation strength. Historical outputs remain valid records of the old
endpoint-amplitude convention, but their configured mass-flux values must be
recalibrated before a new run.

Always choose a new `files.output_dir` (and `files.io_dir`, when set). Restart never
appends to or cleans the directory containing its input NetCDF files.

## Solver coupling and diagnostics

Prescribed sources are calculated once. Dynamic sources are updated after each pair
of column solves with Picard under-relaxation

```math
S^{(n+1)}=(1-\alpha)S^{(n)}+\alpha S^*,
```

where `redistribution_relaxation` is $\alpha$ (default 0.5). The globe converges when
both column solves succeed, the largest source update is below the flux tolerance,
and the area-weighted conservation check passes. Equal top-of-atmosphere flux in all
columns is not imposed: stellar forcing and local states may legitimately produce
different TOA fluxes.

Each column NetCDF file contains:

* `redist_power` -- $S_i$ in W m$^{-2}$;
* `redist_q` -- $q_i$ in W kg$^{-1}$;
* `redist_mass_flux` -- the signed circulation profile in kg m$^{-2}$ s$^{-1}$;
* `redist_tau_eff` -- the frozen common effective LW optical-depth profile (NaN when
  explicit pressure bounds intentionally bypass the RT diagnostic);
* global attributes for scheme, form, role, area weight, boundary mode, boundary
  pressures, tau thresholds, and direction status.

The direction diagnostic expects every day column to lose net energy and every night
column to gain it; terminators are unrestricted. A reversal is preserved rather than
clipped, emits a prominent warning, and records `redistribution_direction_ok=false`.

`fl_tot` continues to contain only resolved vertical fluxes. `hrate` includes both
vertical flux convergence and redistribution.
