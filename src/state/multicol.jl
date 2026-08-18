# This file is part of AGNI. License is Apache-2.0: https://apache.org/licenses/LICENSE-2.0
# Contains the multicol module

"""
**Main multicol module for handling multiple 1D-atmospheric columns**

The user should create a single instance of `Atmos_t` first, and then use that to
instantiate the `Globe_t` struct.

SOCRATES is not thread-safe, so the original `atmos` will be modified in-place.
Other variables will be copied to/from it as needed, using auxiliary `atmos` variables.

"""
module multicol

    # System libraries
    using Printf
    using Logging
    using NCDatasets
    using Statistics: median

    # Local files
    import ..atmosphere
    import ..species
    import ..energy
    import ..energy: skin_depth
    import ..load

    const REDIST_PRESCRIBED = ("constant", "log_pressure_gaussian")
    const REDIST_DYNAMIC = ("static_energy_wind", "day_night_circulation")

    """Configuration shared by all heat-redistribution parameterisations."""
    mutable struct Redistribution_t
        sol_type::String                 # redistribution parameterisation
        form::String                     # prescribed vertical measure: flux or q
        area_weights::Array{Float64,1}   # fractional area represented by each column
        column_roles::Array{String,1}    # semantic roles (day/night for dynamic modes)
        power::Array{Float64,1}          # prescribed column-integrated source [W m-2]
        pmid::Array{Float64,1}           # Gaussian centre pressure [Pa]
        pwid::Array{Float64,1}           # Gaussian width [dex]
        wind_speed::Float64              # characteristic horizontal wind speed [m s-1]
        length_scale::Float64             # characteristic exchange length [m]
        mass_flux::Float64               # one-way overturning branch transport [kg m-2 s-1]
        relaxation::Float64              # Picard under-relaxation factor
        boundary_mode::String            # "optical_depth" or explicit "pressure"
        ptop::Float64                    # active-window top pressure [Pa]
        pbottom::Float64                 # active-window bottom pressure [Pa]
        tau_top::Float64                 # automatic top effective optical depth
        tau_bottom::Float64              # automatic bottom effective optical depth
        active_mask::BitVector           # active layer centres on the shared grid
        tau_eff::Array{Float64,1}        # frozen shared effective LW optical depth at edges
        boundary_initialized::Bool       # true after pressure bounds and mask are frozen
        direction_ok::Bool               # day loses and night gains in column-integrated power
    end

    """Return true for redistribution modes that depend on the evolving column states."""
    is_dynamic(redist::Redistribution_t)::Bool = redist.sol_type in REDIST_DYNAMIC

    function _cfg_vector(cfg::Dict, key::String)::Union{Nothing,Array{Float64,1}}
        if !haskey(cfg, key) || !(cfg[key] isa AbstractVector)
            @error "Config: `planet.globe.$key` must be an array"
            return nothing
        end
        try
            return Float64.(cfg[key])
        catch
            @error "Config: `planet.globe.$key` must contain only numbers"
            return nothing
        end
    end

    function _cfg_number(cfg::Dict, key::String;
                            default::Union{Nothing,Float64}=nothing)::Union{Nothing,Float64}
        if !haskey(cfg, key)
            if !isnothing(default)
                return default
            end
            @error "Config: missing `planet.globe.$key`"
            return nothing
        end
        if !(cfg[key] isa Real) || (cfg[key] isa Bool)
            @error "Config: `planet.globe.$key` must be a number"
            return nothing
        end
        return Float64(cfg[key])
    end

    function _reject_keys(cfg::Dict, keys, sol_type::String)::Bool
        for key in keys
            if haskey(cfg, key)
                @error "Config: `planet.globe.$key` is incompatible with $sol_type"
                return false
            end
        end
        return true
    end

    """
    **Parse and validate a multicolumn heat-redistribution configuration.**

    Configuration pressures are converted from bar to Pa here. Invalid combinations
    are reported through AGNI's logger and return `nothing`.
    """
    function configure_redistribution(cfg::Dict, ncol::Int64,
                                        planet_radius::Float64)::Union{Nothing,Redistribution_t}
        if (ncol <= 0) || !isfinite(planet_radius) || (planet_radius <= 0.0)
            @error "Config: redistribution requires at least one column and a positive planet radius"
            return nothing
        end
        legacy_keys = ("redist_flux", "redist_Pmid", "redist_Pwid")
        if any(k -> haskey(cfg, k), legacy_keys)
            @error "Config: legacy redist_flux/redist_Pmid/redist_Pwid keys are unsupported; use redistribution_sol_type"
            return nothing
        end
        if !haskey(cfg, "redistribution_sol_type")
            @error "Config: missing `planet.globe.redistribution_sol_type`"
            return nothing
        end

        if !(cfg["redistribution_sol_type"] isa AbstractString)
            @error "Config: redistribution_sol_type must be a string"
            return nothing
        end
        sol_type = lowercase(strip(String(cfg["redistribution_sol_type"])))
        if !(sol_type in REDIST_PRESCRIBED) && !(sol_type in REDIST_DYNAMIC)
            @error "Config: invalid redistribution_sol_type '$sol_type'"
            return nothing
        end

        dynamic = sol_type in REDIST_DYNAMIC
        if dynamic && (ncol != 2)
            @error "Config: $sol_type requires exactly two columns"
            return nothing
        end

        area_weights = if haskey(cfg, "area_weights")
            _cfg_vector(cfg, "area_weights")
        elseif dynamic
            @error "Config: dynamic redistribution requires explicit `planet.globe.area_weights`"
            return nothing
        else
            fill(1.0 / ncol, ncol)
        end
        isnothing(area_weights) && return nothing
        if (length(area_weights) != ncol) || any(x -> !isfinite(x) || x <= 0.0, area_weights)
            @error "Config: area_weights must contain one positive finite value per column"
            return nothing
        end
        if !isapprox(sum(area_weights), 1.0; rtol=1e-10, atol=1e-12)
            @error "Config: area_weights must sum to one"
            return nothing
        end

        if !haskey(cfg, "column_roles")
            @error "Config: redistribution requires `planet.globe.column_roles`"
            return nothing
        end
        if !(cfg["column_roles"] isa AbstractVector)
            @error "Config: column_roles must be an array of strings"
            return nothing
        end
        if any(x -> !(x isa AbstractString), cfg["column_roles"])
            @error "Config: column_roles must contain only strings"
            return nothing
        end
        roles = lowercase.(strip.(String.(cfg["column_roles"])))
        if length(roles) != ncol
            @error "Config: column_roles must contain one value per column"
            return nothing
        end
        allowed_roles = ("day", "night", "terminator")
        if any(role -> !(role in allowed_roles), roles)
            @error "Config: column_roles values must be day, night, or terminator"
            return nothing
        end
        if dynamic && ((count(==("day"), roles) != 1) || (count(==("night"), roles) != 1))
            @error "Config: dynamic redistribution requires exactly one day and one night column"
            return nothing
        end
        if !dynamic && ((count(==("day"), roles) < 1) || (count(==("night"), roles) < 1))
            @error "Config: prescribed redistribution requires at least one day and one night column"
            return nothing
        end

        has_ptop = haskey(cfg, "redistribution_ptop")
        has_pbottom = haskey(cfg, "redistribution_pbottom")
        if has_ptop != has_pbottom
            @error "Config: redistribution_ptop and redistribution_pbottom must be provided together"
            return nothing
        end
        boundary_mode = has_ptop ? "pressure" : "optical_depth"
        ptop = 0.0
        pbottom = 0.0
        if has_ptop
            ptop_cfg = _cfg_number(cfg, "redistribution_ptop")
            pbottom_cfg = _cfg_number(cfg, "redistribution_pbottom")
            (isnothing(ptop_cfg) || isnothing(pbottom_cfg)) && return nothing
            ptop = ptop_cfg * 1e5
            pbottom = pbottom_cfg * 1e5
            if !isfinite(ptop) || !isfinite(pbottom) || (ptop <= 0.0) || (pbottom <= ptop)
                @error "Config: redistribution pressure bounds must satisfy 0 < ptop < pbottom"
                return nothing
            end
        end
        tau_top = _cfg_number(cfg, "redistribution_tau_top"; default=0.01)
        tau_bottom = _cfg_number(cfg, "redistribution_tau_bottom"; default=10.0)
        (isnothing(tau_top) || isnothing(tau_bottom)) && return nothing
        if !isfinite(tau_top) || !isfinite(tau_bottom) || (tau_top < 0.0) ||
                (tau_bottom <= tau_top)
            @error "Config: redistribution optical-depth bounds must satisfy 0 <= tau_top < tau_bottom"
            return nothing
        end

        relaxation = _cfg_number(cfg, "redistribution_relaxation"; default=0.5)
        isnothing(relaxation) && return nothing
        if !isfinite(relaxation) || !(0.0 < relaxation <= 1.0)
            @error "Config: redistribution_relaxation must lie in (0, 1]"
            return nothing
        end

        form = "none"
        power = Float64[]
        pmid = Float64[]
        pwid = Float64[]
        wind_speed = 0.0
        length_scale = pi * planet_radius
        mass_flux = 0.0

        if sol_type in REDIST_PRESCRIBED
            _reject_keys(cfg, ("redistribution_wind_speed", "redistribution_length_scale",
                                "redistribution_mass_flux"), sol_type) || return nothing
            if (sol_type == "constant") &&
                    !_reject_keys(cfg, ("redistribution_pmid", "redistribution_pwid"), sol_type)
                return nothing
            end
            if !haskey(cfg, "redistribution_form")
                @error "Config: prescribed redistribution requires `redistribution_form`"
                return nothing
            end
            if !(cfg["redistribution_form"] isa AbstractString)
                @error "Config: redistribution_form must be a string"
                return nothing
            end
            form = lowercase(strip(String(cfg["redistribution_form"])))
            if !(form in ("flux", "q"))
                @error "Config: redistribution_form must be 'flux' or 'q'"
                return nothing
            end
            power = _cfg_vector(cfg, "redistribution_power")
            isnothing(power) && return nothing
            if (length(power) != ncol) || any(x -> !isfinite(x), power)
                @error "Config: redistribution_power must contain one finite value per column"
                return nothing
            end
            imbalance = sum(area_weights .* power)
            scale = max(1.0, maximum(abs.(power)))
            if abs(imbalance) > 1e-10 * scale
                @error "Config: prescribed redistribution must satisfy sum(area_weights .* redistribution_power) = 0"
                return nothing
            end

            if sol_type == "log_pressure_gaussian"
                pmid = _cfg_vector(cfg, "redistribution_pmid")
                pwid = _cfg_vector(cfg, "redistribution_pwid")
                (isnothing(pmid) || isnothing(pwid)) && return nothing
                if (length(pmid) != ncol) || any(x -> !isfinite(x) || x <= 0.0, pmid)
                    @error "Config: redistribution_pmid must contain one positive pressure per column"
                    return nothing
                end
                if (length(pwid) != ncol) || any(x -> !isfinite(x) || x <= 0.0, pwid)
                    @error "Config: redistribution_pwid must contain one positive width per column"
                    return nothing
                end
                pmid .*= 1e5 # bar -> Pa
            end
        elseif sol_type == "static_energy_wind"
            _reject_keys(cfg, ("redistribution_form", "redistribution_power",
                                "redistribution_pmid", "redistribution_pwid",
                                "redistribution_mass_flux"), sol_type) || return nothing
            wind_speed = _cfg_number(cfg, "redistribution_wind_speed")
            isnothing(wind_speed) && return nothing
            length_scale = _cfg_number(cfg, "redistribution_length_scale";
                                        default=pi * planet_radius)
            isnothing(length_scale) && return nothing
            if !isfinite(wind_speed) || (wind_speed <= 0.0) ||
                    !isfinite(length_scale) || (length_scale <= 0.0)
                @error "Config: redistribution wind speed and length scale must be positive and finite"
                return nothing
            end
        else
            _reject_keys(cfg, ("redistribution_form", "redistribution_power",
                                "redistribution_pmid", "redistribution_pwid",
                                "redistribution_wind_speed", "redistribution_length_scale"),
                                sol_type) || return nothing
            mass_flux = _cfg_number(cfg, "redistribution_mass_flux")
            isnothing(mass_flux) && return nothing
            if !isfinite(mass_flux) || (mass_flux <= 0.0)
                @error "Config: redistribution_mass_flux branch transport must be positive and finite"
                return nothing
            end
        end

        return Redistribution_t(sol_type, form, area_weights, roles, power, pmid, pwid,
                                wind_speed, length_scale, mass_flux, relaxation,
                                boundary_mode, ptop, pbottom, tau_top, tau_bottom,
                                falses(0), Float64[], false, true)
    end
    """Calculate a shared broadband LW optical-depth profile from column band data."""
    function effective_optical_depth(tau_profiles::AbstractVector,
                                        toa_band_fluxes::AbstractVector,
                                        area_weights::AbstractVector{<:Real})::Array{Float64,1}
        ncol = length(tau_profiles)
        if (ncol == 0) || (length(toa_band_fluxes) != ncol) ||
                (length(area_weights) != ncol)
            throw(DimensionMismatch("Optical-depth columns, band fluxes, and area weights must align"))
        end
        if any(w -> !isfinite(w) || w <= 0.0, area_weights) ||
                !isapprox(sum(area_weights), 1.0; rtol=1e-10, atol=1e-12)
            throw(DomainError(area_weights, "Area weights must be positive, finite, and sum to one"))
        end

        nedge = size(tau_profiles[1], 1)
        transmissivity = zeros(Float64, nedge)
        for j in 1:ncol
            tau = Matrix{Float64}(tau_profiles[j])
            flux = Vector{Float64}(toa_band_fluxes[j])
            if (size(tau, 1) != nedge) || (size(tau, 2) != length(flux))
                throw(DimensionMismatch("Each optical-depth profile must have one column per LW band"))
            end
            if any(x -> !isfinite(x), tau) || any(x -> !isfinite(x) || x < 0.0, flux)
                throw(DomainError(j, "Optical depths and outgoing LW band fluxes must be finite and non-negative"))
            end
            flux_total = sum(flux)
            if !isfinite(flux_total) || (flux_total <= 0.0)
                throw(DomainError(flux_total, "Outgoing TOA LW band flux must have a positive finite sum"))
            end

            tau_clean = similar(tau)
            for b in axes(tau, 2)
                scale = max(1.0, maximum(abs.(tau[:, b])))
                if minimum(tau[:, b]) < -1e-10 * scale
                    throw(DomainError(j, "LW optical depth is negative in column $j band $b"))
                end
                if any(diff(tau[:, b]) .< -1e-8 * scale)
                    throw(DomainError(j, "LW optical depth is severely non-monotonic in column $j band $b"))
                end
                tau_clean[:, b] .= accumulate(max, max.(tau[:, b], 0.0))
            end
            band_weights = flux ./ flux_total
            column_transmissivity = vec(exp.(-tau_clean) * band_weights)
            transmissivity .+= Float64(area_weights[j]) .* column_transmissivity
        end

        if any(x -> !isfinite(x) || x < 0.0 || x > 1.0 + 1e-10, transmissivity)
            throw(DomainError(transmissivity, "Broadband LW transmissivity is invalid"))
        end
        tau_eff = -log.(clamp.(transmissivity, floatmin(Float64), 1.0))
        scale = max(1.0, maximum(abs.(tau_eff)))
        if any(diff(tau_eff) .< -1e-8 * scale)
            throw(DomainError(tau_eff, "Effective LW optical depth is severely non-monotonic"))
        end
        return accumulate(max, max.(tau_eff, 0.0))
    end

    """Return the pure-LW cumulative optical depth for a grey atmosphere."""
    function grey_lw_optical_depth(atmos::atmosphere.Atmos_t)::Array{Float64,1}
        tau = zeros(Float64, atmos.nlev_l)
        if !isfinite(atmos.κ_grey_lw) || (atmos.κ_grey_lw < 0.0)
            throw(DomainError(atmos.κ_grey_lw, "Grey LW opacity must be finite and non-negative"))
        end
        for i in 1:atmos.nlev_c
            if !isfinite(atmos.g[i]) || (atmos.g[i] <= 0.0)
                throw(DomainError(atmos.g[i], "Gravity must be positive and finite"))
            end
            tau[i+1] = tau[i] + atmos.κ_grey_lw * (atmos.pl[i+1] - atmos.pl[i]) / atmos.g[i]
        end
        return tau
    end

    function _crossing_pressure(pl::AbstractVector{<:Real}, tau::AbstractVector{<:Real},
                                    target::Float64, boundary::Symbol)::Float64
        idx = findfirst(x -> x >= target, tau)
        if isnothing(idx)
            if boundary == :top
                @warn "Effective LW optical depth never reaches redistribution_tau_top=$target; clamping ptop to TOA"
                return Float64(first(pl))
            end
            @warn "Effective LW optical depth never reaches redistribution_tau_bottom=$target; clamping pbottom to BOA"
            return Float64(last(pl))
        end
        idx == 1 && return Float64(first(pl))
        t0, t1 = Float64(tau[idx-1]), Float64(tau[idx])
        if t1 <= t0
            return Float64(pl[idx])
        end
        fraction = clamp((target - t0) / (t1 - t0), 0.0, 1.0)
        return exp(log(Float64(pl[idx-1])) + fraction *
                    (log(Float64(pl[idx])) - log(Float64(pl[idx-1]))))
    end

    function _set_active_mask!(redist::Redistribution_t, atmos::atmosphere.Atmos_t)::Bool
        if (redist.pbottom < atmos.pl[1]) || (redist.ptop > atmos.pl[end])
            @warn "Redistribution pressure window does not overlap the model atmosphere"
            return false
        end
        if redist.ptop < atmos.pl[1]
            if !isapprox(redist.ptop, atmos.pl[1]; rtol=1e-12, atol=0.0)
                @warn "Redistribution ptop lies above the model domain; clamping it to TOA"
            end
            redist.ptop = atmos.pl[1]
        end
        if redist.pbottom > atmos.pl[end]
            if !isapprox(redist.pbottom, atmos.pl[end]; rtol=1e-12, atol=0.0)
                @warn "Redistribution pbottom lies below the model domain; clamping it to BOA"
            end
            redist.pbottom = atmos.pl[end]
        end
        redist.active_mask = BitVector((atmos.p .>= redist.ptop) .& (atmos.p .<= redist.pbottom))
        if !any(redist.active_mask)
            centre = sqrt(redist.ptop * redist.pbottom)
            nearest = argmin(abs.(log.(atmos.p) .- log(centre)))
            redist.ptop = min(redist.ptop, atmos.p[nearest])
            redist.pbottom = max(redist.pbottom, atmos.p[nearest])
            redist.active_mask[nearest] = true
            @warn "Redistribution window contained no layer centre; expanding it to include layer $nearest"
        end
        if (redist.sol_type == "day_night_circulation") && (count(redist.active_mask) < 2)
            @warn "day_night_circulation requires at least two active redistribution layers"
            return false
        end
        return true
    end

    function _store_boundary_metadata!(globe)
        redist = globe.redistribution
        for atmos in globe.atmos_arr
            atmos.redistribution_boundary_mode = redist.boundary_mode
            atmos.redistribution_ptop_pa = redist.ptop
            atmos.redistribution_pbottom_pa = redist.pbottom
            atmos.redistribution_tau_top = redist.tau_top
            atmos.redistribution_tau_bottom = redist.tau_bottom
            atmos.redistribution_direction_ok = redist.direction_ok
            atmos.redistribution_tau_eff .= redist.tau_eff
        end
    end

    """
    Determine and freeze the redistribution pressure window, then initialise sources.

    Automatic boundaries use one LW radiative-transfer evaluation per SOCRATES
    column. Grey columns use the analytic pure-LW optical depth and never mix in SW.
    Repeated calls are no-ops so the mask remains frozen through the globe solve.
    """
    function initialize_redistribution!(globe)::Bool
        redist = globe.redistribution
        redist.boundary_initialized && return true
        reference = globe.atmos_arr[1]
        if any(atmos -> (atmos.nlev_l != reference.nlev_l) ||
                !all(isapprox.(atmos.pl, reference.pl; rtol=1e-10, atol=0.0)), globe.atmos_arr)
            @warn "Redistribution boundaries require identical pressure grids in all columns"
            return false
        end

        if redist.boundary_mode == "optical_depth"
            tau_profiles = Matrix{Float64}[]
            toa_fluxes = Vector{Float64}[]
            try
                for atmos in globe.atmos_arr
                    if atmos.rt_scheme == atmosphere.RT_SOCRATES
                        energy.radtrans!(atmos, true; calc_cf=true) ||
                            error("SOCRATES LW radiative transfer returned false")
                        push!(tau_profiles, copy(atmos.tau_band))
                        push!(toa_fluxes, copy(atmos.band_u_lw[1, :]))
                    elseif atmos.rt_scheme == atmosphere.RT_GREYGAS
                        push!(tau_profiles, reshape(grey_lw_optical_depth(atmos), :, 1))
                        push!(toa_fluxes, [1.0])
                    else
                        error("Unsupported radiative-transfer scheme $(atmos.rt_scheme)")
                    end
                end
                redist.tau_eff = effective_optical_depth(tau_profiles, toa_fluxes,
                                                            redist.area_weights)
            catch err
                @error "Could not calculate automatic redistribution boundaries: $err"
                return false
            end
            redist.ptop = _crossing_pressure(reference.pl, redist.tau_eff,
                                                redist.tau_top, :top)
            redist.pbottom = _crossing_pressure(reference.pl, redist.tau_eff,
                                                redist.tau_bottom, :bottom)
        else
            redist.tau_eff = fill(NaN, reference.nlev_l)
        end

        if !_set_active_mask!(redist, reference)
            return false
        end
        redist.boundary_initialized = true
        _store_boundary_metadata!(globe)
        if !set_redist!(globe; apply_relaxation=false)
            redist.boundary_initialized = false
            return false
        end
        return true
    end

    export Redistribution_t, configure_redistribution, is_dynamic,
            effective_optical_depth, grey_lw_optical_depth, initialize_redistribution!

    # For copying variables between atmospheres
    SHARED_TYPES     = Union{AbstractArray, AbstractVector, Number, AbstractDict, AbstractString}
    PROTECTED_FIELDS = Symbol[:num_rt_eval, :tim_rt_eval]
    shared_fields = Symbol[]
    for (field,type) in zip(fieldnames(atmosphere.Atmos_t), fieldtypes(atmosphere.Atmos_t))
        if (type <: SHARED_TYPES) && !(field in PROTECTED_FIELDS)
            push!(shared_fields, field)
        end
    end

    # Contains data for the globe
    mutable struct Globe_t

        # Meta parameters
        is_constructed::Bool               # whether the globe is constructed
        is_restart::Bool                   # first outer iteration resumes a saved state

        # Worker atmosphere
        atmos_wrk::atmosphere.Atmos_t      # worker atmosphere for calculations

        # Arrays of atmosphere columns
        ncol::Int64                                 # number of columns
        atmos_arr::Array{atmosphere.Atmos_t,1}      # auxiliary atmospheric columns

        # Redistribution parameters and outer-iteration convergence state
        redistribution::Redistribution_t
        redistribution_change::Float64             # largest source update [W m-2]
        redistribution_scale::Float64              # largest source magnitude [W m-2]

        # Planetary boundary conditions (global)
        flux_int::Float64                  # flux loss from planet [W m-2]
        tmp_magma::Float64                 # magma ocean temperature [K]
        tmp_surf::Float64                  # surface temperature [K]

        Globe_t() = new()
    end # end Globe_t


    """
    **De-construct the globe**

    This resets the globe and deallocates memory for all atmosphere columns.

    Arguments:
    - `globe::Globe_t`      the globe to de-construct
    """
    function deconstruct!(globe::Globe_t)
        for atmos in globe.atmos_arr
            atmosphere.deallocate!(atmos)
        end
        globe.atmos_arr = Array{atmosphere.Atmos_t,1}(undef,0)
        globe.is_constructed = false
    end

    """
    **Setup the globe with the given parameters**

    Arguments:
    - `globe::Globe_t`              globe struct to setup
    - `atmos::Atmos_t`              original 1D-atmosphere to use as a basis
    - `lons::Array{Float64,1}`      longitudes for each column (degrees)
    - `lats::Array{Float64,1}`      latitudes for each column (degrees)
    - `redistribution::Redistribution_t` validated redistribution configuration

    Returns:
    - `Bool`                        globe was successfully constructed
    """
    function construct!(globe::Globe_t, atmos::atmosphere.Atmos_t,
                            lons::Array{Float64,1},
                            lats::Array{Float64,1},
                            redistribution::Redistribution_t;
                            restart_files::Array{String,1}=String[]
                        )::Bool

        # Fail safe
        globe.is_constructed = false
        globe.is_restart = false
        if !atmos.is_alloc
            @warn "Cannot construct globe because initial atmosphere is not allocated"
            return false
        end

        # Store reference to worker atmosphere - will be updated in place
        globe.atmos_wrk = atmos

        # Set up the column locations
        globe.ncol     = length(lons)
        if globe.ncol == 0
            @warn "Cannot construct a globe with zero columns"
            return false
        end
        if (length(redistribution.area_weights) != globe.ncol) ||
                (length(redistribution.column_roles) != globe.ncol)
            @warn "Redistribution area weights and roles must match the number of columns"
            return false
        end
        if is_dynamic(redistribution) && (globe.ncol != 2)
            @warn "Dynamic redistribution requires exactly two columns"
            return false
        end

        # Check that the longitudes and latitudes are valid
        if (length(lats) != globe.ncol) || (length(lons) != globe.ncol)
            @warn "Num of longitudes & latitudes must match num of columns: $(globe.ncol)"
            return false
        end
        for i in 1:globe.ncol
            if !(0.0 <= lons[i] <= 360.0)
                @warn "Invalid longitude $(lons[i]) for column $i"
                return false
            end
            if !( abs(lats[i]) <= 90.0)
                @warn "Invalid latitude $(lats[i]) for column $i"
                return false
            end
        end

        # Set up other variables
        globe.tmp_magma   = atmos.tmp_magma # BC: magma ocean temperature
        globe.tmp_surf    = atmos.tmp_surf  # BC: surface temperature, same for all
        globe.flux_int    = atmos.flux_int  # BC: global flux loss

        globe.redistribution = redistribution
        globe.redistribution_change = Inf
        globe.redistribution_scale = 0.0

        # Instantiate array of auxiliary atmospheric columns
        globe.atmos_arr = atmosphere.Atmos_t[atmosphere.Atmos_t() for _ in 1:globe.ncol]

        # Copy the original atmosphere to each column
        for i in 1:globe.ncol

            # Make copy of atmosphere for the column
            globe.atmos_arr[i] = deepcopy(atmos)

            # Allocate arrays and copy other variables
            for field in shared_fields
                # Optional facilities such as FastChem may leave fields undefined.
                # Preserve that state instead of turning a valid atmosphere into a
                # multicolumn construction failure.
                isdefined(atmos, field) || continue
                try
                    setfield!(globe.atmos_arr[i], field, deepcopy(getfield(atmos, field)))
                catch e
                    @warn "Cannot copy $field to column $i: $e"
                    return false
                end
            end

            # Set name of atmosphere for the column
            globe.atmos_arr[i].name = atmos.name * @sprintf(".col%03d", i)

            # Set the column's longitude and latitude
            globe.atmos_arr[i].col_lon = lons[i]
            globe.atmos_arr[i].col_lat = lats[i]

            # Set the zenith angle for the column based on its latitude and longitude
            globe.atmos_arr[i].zenith_degrees = atmosphere.calc_zenith_angle(lons[i], lats[i])
            globe.atmos_arr[i].s0_fact        = 1.0

            # Set TOA heating
            globe.atmos_arr[i].toa_heating = atmosphere.calc_toa_heating(globe.atmos_arr[i])

            # Store redistribution metadata independently of deep atmospheric heating.
            globe.atmos_arr[i].redistribution_sol_type = redistribution.sol_type
            globe.atmos_arr[i].redistribution_form = redistribution.form
            globe.atmos_arr[i].redistribution_role = redistribution.column_roles[i]
            globe.atmos_arr[i].redistribution_area_weight = redistribution.area_weights[i]
            globe.atmos_arr[i].redistribution_boundary_mode = redistribution.boundary_mode
            globe.atmos_arr[i].redistribution_tau_top = redistribution.tau_top
            globe.atmos_arr[i].redistribution_tau_bottom = redistribution.tau_bottom
            globe.atmos_arr[i].redistribution_direction_ok = true
            fill!(globe.atmos_arr[i].redistribution_tau_eff, NaN)
            fill!(globe.atmos_arr[i].redistribution_power, 0.0)
            fill!(globe.atmos_arr[i].redistribution_q, 0.0)
            fill!(globe.atmos_arr[i].redistribution_mass_flux, 0.0)

            # Check that arrays have correct length
            if length(globe.atmos_arr[i].tmp) != atmos.nlev_c
                @warn "Globe column $i has unexpected number of vertical levels ($(length(globe.atmos_arr[i].tmp)))"
                return false
            end
        end

        # Set the globe as constructed
        globe.is_constructed = true
        if !isempty(restart_files)
            if !_restore_restart!(globe, restart_files, atmos)
                @warn "Could not restore multicolumn NetCDF restart state"
                globe.is_constructed = false
                return false
            end
            globe.is_restart = true
        elseif !initialize_redistribution!(globe)
            @warn "Could not initialise heat-redistribution boundaries and sources"
            globe.is_constructed = false
            return false
        end
        @debug "Globe constructed with $(globe.ncol) columns"

        return true
    end # end construct!

    # Compare a required saved attribute with its configured value.
    function _restart_attr_matches(ds::NCDataset, key::String, expected, column::Int64)::Bool
        if !haskey(ds.attrib, key)
            @warn "Restart column $column is missing required attribute '$key'"
            return false
        end
        actual = ds.attrib[key]
        matches = if expected isa AbstractFloat
            actual isa Real && isapprox(Float64(actual), expected; rtol=1e-10, atol=1e-12)
        else
            string(actual) == string(expected)
        end
        matches || @warn "Restart column $column has incompatible '$key'" saved=actual configured=expected
        return matches
    end

    function _restart_profile_matches(a::AbstractVector{<:Real},
                                        b::AbstractVector{<:Real})::Bool
        length(a) == length(b) || return false
        return all(((isnan(x) && isnan(y)) ||
                    isapprox(x, y; rtol=1e-10, atol=1e-12)) for (x, y) in zip(a, b))
    end

    """Restore distinct saved states and the frozen redistribution window for every column."""
    function _restore_restart!(globe::Globe_t, restart_files::Array{String,1},
                                configured::atmosphere.Atmos_t)::Bool
        length(restart_files) == globe.ncol || return false
        base_p = copy(configured.p)
        base_pl = copy(configured.pl)
        redist = globe.redistribution
        required_variables = ("redist_power", "redist_q", "redist_mass_flux", "redist_tau_eff")

        for i in 1:globe.ncol
            path = restart_files[i]
            column = globe.atmos_arr[i]
            fixed_state = (
                instellation=column.instellation,
                s0_fact=column.s0_fact,
                albedo_b=column.albedo_b,
                zenith_degrees=column.zenith_degrees,
                toa_heating=column.toa_heating,
                flux_int=column.flux_int,
                rp=column.rp,
                grav_surf=column.grav_surf,
                tmp_magma=column.tmp_magma,
                skin_k=column.skin_k,
            )
            ds = Dataset(path, "r")
            metadata_ok = all(haskey(ds, key) for key in required_variables)
            metadata_ok || @warn "Restart column $i lacks saved redistribution arrays"
            metadata_ok &= _restart_attr_matches(ds, "redistribution_sol_type", redist.sol_type, i)
            metadata_ok &= _restart_attr_matches(ds, "redistribution_form", redist.form, i)
            metadata_ok &= _restart_attr_matches(ds, "redistribution_role", redist.column_roles[i], i)
            metadata_ok &= _restart_attr_matches(ds, "redistribution_area_weight", redist.area_weights[i], i)
            if redist.sol_type == "day_night_circulation"
                metadata_ok &= _restart_attr_matches(ds,
                    "redistribution_mass_flux_convention",
                    "branch_integrated_log_pressure_v1", i)
            end
            metadata_ok &= _restart_attr_matches(ds, "redistribution_boundary_mode", redist.boundary_mode, i)
            metadata_ok &= _restart_attr_matches(ds, "redistribution_tau_top", redist.tau_top, i)
            metadata_ok &= _restart_attr_matches(ds, "redistribution_tau_bottom", redist.tau_bottom, i)
            if redist.boundary_mode == "pressure"
                metadata_ok &= _restart_attr_matches(ds, "redistribution_ptop_pa", redist.ptop, i)
                metadata_ok &= _restart_attr_matches(ds, "redistribution_pbottom_pa", redist.pbottom, i)
            end
            close(ds)
            metadata_ok || return false

            load.load_ncdf!(column, path) || return false
            if !all(isapprox.(column.p, base_p; rtol=1e-10, atol=0.0)) ||
                    !all(isapprox.(column.pl, base_pl; rtol=1e-10, atol=0.0))
                @warn "Restart column $i has an incompatible pressure grid"
                return false
            end
            fixed_compatible = all(isapprox(getproperty(column, key), value;
                                    rtol=1e-10, atol=1e-10)
                                for (key, value) in pairs(fixed_state))
            if !fixed_compatible
                @warn "Restart column $i has fixed physics or forcing incompatible with the configuration"
                return false
            end
            @info "Restored multicolumn restart column $i from '$path'"
        end

        first = globe.atmos_arr[1]
        redist.ptop = first.redistribution_ptop_pa
        redist.pbottom = first.redistribution_pbottom_pa
        redist.tau_eff = copy(first.redistribution_tau_eff)
        for (i, column) in enumerate(globe.atmos_arr[2:end])
            idx = i + 1
            if !isapprox(column.redistribution_ptop_pa, redist.ptop; rtol=1e-10, atol=1e-12) ||
                    !isapprox(column.redistribution_pbottom_pa, redist.pbottom; rtol=1e-10, atol=1e-12) ||
                    !_restart_profile_matches(column.redistribution_tau_eff, redist.tau_eff)
                @warn "Restart column $idx has an incompatible frozen redistribution boundary"
                return false
            end
        end
        _set_active_mask!(redist, first) || return false
        redist.boundary_initialized = true
        outside = .!redist.active_mask
        for (i, column) in enumerate(globe.atmos_arr)
            if any(x -> !iszero(x), column.redistribution_power[outside]) ||
                    any(x -> !iszero(x), column.redistribution_q[outside]) ||
                    any(x -> !iszero(x), column.redistribution_mass_flux[outside])
                @warn "Restart column $i has nonzero redistribution outside the frozen window"
                return false
            end
            if !all(isapprox.(column.redistribution_q,
                    column.redistribution_power ./ column.layer_σ; rtol=1e-10, atol=1e-12))
                @warn "Restart column $i has inconsistent redistribution power and q"
                return false
            end
        end
        redistribution_is_conservative(globe) || return false
        _check_direction!(globe)
        _store_boundary_metadata!(globe)
        globe.redistribution_change = 0.0
        globe.redistribution_scale = maximum(abs.(vcat(
            [column.redistribution_power for column in globe.atmos_arr]...)))
        return true
    end

    """
    **Copy arrays and other data from one atmosphere struct to another.**

    Arguments:
    - `dst::Atmos_t`        destination atmosphere to copy to
    - `src::Atmos_t`        source atmosphere to copy from

    Returns:
    - `Bool`                whether the copy was successful
    """
    function copy_atmos_fields!(dst::atmosphere.Atmos_t, src::atmosphere.Atmos_t)::Bool
        for field in shared_fields
            isdefined(src, field) || continue
            if isa(getfield(src, field), AbstractArray)
                if isdefined(dst, field) && (size(getfield(dst, field)) == size(getfield(src, field)))
                    copyto!(getfield(dst, field), getfield(src, field))
                else
                    setfield!(dst, field, deepcopy(getfield(src, field)))
                end
            else
                setfield!(dst, field, getfield(src, field))
            end
        end
        return true
    end

    """Set a quantity to be a given value, for all columns in the globe**

    Arguments:
    - `globe::Globe_t`      globe struct containing the columns to update
    - `quantity::Symbol`    the quantity to set (e.g. :tmp_surf, :flux_int)
    - `value`               the value to set the quantity to for all columns

    Returns:
    - `succ::Bool`         whether the update was successful
    """
    function set_for_globe!(globe::Globe_t, quantity::Symbol, value)::Bool

        # Check quantity exists
        if !hasfield(atmosphere.Atmos_t, quantity)
            @warn "Invalid quantity $quantity for atmosphere"
            return false
        end

        # Set for worker and for all columns
        setfield!(globe.atmos_wrk, quantity, value)
        for i in 1:globe.ncol
            setfield!(globe.atmos_arr[i], quantity, value)
        end

        return true
    end

    """
    **Check if the output of a function is considered a success**

    Arguments:
    - `out`                 the output to check

    Returns:
    - `Bool`                whether the output is successful
    """
    function _is_succ(out)::Bool
        if isa(out, Bool)
            return out
        elseif isa(out, AbstractFloat)
            return isfinite(out)
        end
        return true
    end

    """
    **Wrapper calling a function across multiple columns in a globe**

    Arguments:
    - `globe::Globe_t`      globe struct instance containing the columns
    - `func::Function`      function to call for each column, which must take an `Atmos_t` as its first argument
    - `args...`             additional arguments to pass to the function, after the `Atmos_t` argument
    - `kwargs...`           additional keyword arguments to pass to the function

    Returns:
    - `succ::Bool`         whether the function succeeded for all cases
    """
    function call_for_globe!(globe::multicol.Globe_t,
                                    func::Function, args...; kwargs...)::Bool

        succ::Bool=true
        for i in 1:globe.ncol
            # Copy data from aux to worker
            succ &= copy_atmos_fields!(globe.atmos_wrk, globe.atmos_arr[i])

            # Run the function for this column, using the worker
            succ &= _is_succ(func(globe.atmos_wrk, args...; kwargs...))

            # Copy data from worker back to aux
            succ &= copy_atmos_fields!(globe.atmos_arr[i], globe.atmos_wrk)
        end
        return succ
    end

    """
    **Wrapper for calling a function agnostically of either an atmosphere or globe**

    If `ag` is a 1D-atmosphere type, `func` will be called directly on it. Alternatively,
    if `ag` is a multicol globe type, `func` will be called for each column using `call_for_globe!`.

    Arguments:
    - `ag::Union{Atmos_t,Globe_t}`      either an atmosphere or globe instance
    - `func::Function`                  function to call, which must take an `Atmos_t` as its first argument
    - `args...`                         additional arguments to pass to the function
    - `kwargs...`                       additional keyword arguments to pass to the function

    Returns:
    - `succ::Bool`                      whether the function succeeded for all cases
    """
    function call_agnostic!(ag::Union{atmosphere.Atmos_t,Globe_t}, func::Function, args...; kwargs...)::Bool
        if ag isa atmosphere.Atmos_t
            return _is_succ(func(ag, args...; kwargs...))
        elseif ag isa Globe_t
            return call_for_globe!(ag, func, args...; kwargs...)
        else
            @warn "Invalid type for call_agnostic!: $(typeof(ag))"
            return false
        end
    end

    """
    **Set surface boundary condition for columns in globe**

    Arguments:
    - `globe::Globe_t`      globe struct containing the columns to update
    - `sol_type::Int64`     solution type for surface boundary condition (1: Tsurf, 2: Tmagma, 3: flux_int)

    """
    function set_surface_bc!(globe::Globe_t, sol_type::Int64)::Bool

        flux_tot_avg::Float64 = globe.flux_int

        # Set the surface boundary condition for each column based on the solution type
        if sol_type == 1
            # Enforce Tsurf
            for i in 1:globe.ncol
                globe.atmos_arr[i].tmp_surf = globe.tmp_surf
            end

        elseif sol_type == 2
            # Enforce Tmagma, same for all columns, since they couple with same interior.
            #    To close the system, we update skin_d for all columns, which
            #    depends on Tmagma and allows them to take different Tsurf. This requires
            #    the total flux from each column to be consistent (~ flux_int).
            for i in 1:globe.ncol
                # Enforce Tmagma
                globe.atmos_arr[i].tmp_magma = globe.tmp_magma

                # Get median value of total flux across columns
                #    Will eventually tend to consistent value,
                #    describing the total flux from the planet.
                flux_tot_avg = median([atmos.flux_tot[end] for atmos in globe.atmos_arr])

                # Update the skin depth for this column
                globe.atmos_arr[i].skin_d = skin_depth(globe.atmos_arr[i], flux_tot_avg)
            end

        elseif sol_type == 3
            # Enforce flux_int
            for i in 1:globe.ncol
                globe.atmos_arr[i].flux_int = globe.flux_int
            end

        # TODO: elseif sol_type == 4
        # TODO:     Enforce a particular OLR

        else
            @warn "Invalid solution type for surface BC: $sol_type"
            return false
        end

        return true
    end

    """
    **Calculate a prescribed redistribution profile's layer weights.**

    The returned weights sum to one. `form="flux"` discretises a deposition
    density in pressure (constant) or log-pressure (Gaussian). `form="q"`
    weights by layer mass so that the corresponding specific power is constant
    or Gaussian in log-pressure.
    """
    function prescribed_weights(atmos::atmosphere.Atmos_t, sol_type::String,
                                    form::String, pmid::Float64=1.0,
                                    pwid::Float64=1.0,
                                    active_mask::AbstractVector{Bool}=trues(atmos.nlev_c)
                                )::Array{Float64,1}
        if !(sol_type in REDIST_PRESCRIBED) || !(form in ("flux", "q"))
            throw(ArgumentError("Unsupported prescribed redistribution combination: $sol_type/$form"))
        end
        length(active_mask) == atmos.nlev_c ||
            throw(DimensionMismatch("Redistribution active mask must match the number of layers"))

        weights = zeros(Float64, atmos.nlev_c)
        if sol_type == "constant"
            if form == "flux"
                @. weights = atmos.pl[2:end] - atmos.pl[1:end-1]
            else
                weights .= atmos.layer_σ
            end
        else
            if !isfinite(pmid) || (pmid <= 0.0) || !isfinite(pwid) || (pwid <= 0.0)
                throw(DomainError((pmid, pwid), "Gaussian centre and width must be positive and finite"))
            end
            gaussian = @. exp(-0.5 * ((log10(atmos.p) - log10(pmid)) / pwid)^2)
            if form == "flux"
                @. weights = gaussian * log(atmos.pl[2:end] / atmos.pl[1:end-1])
            else
                @. weights = gaussian * atmos.layer_σ
            end
        end
        weights .*= active_mask

        norm = sum(weights)
        if !isfinite(norm) || (norm <= 0.0)
            throw(DomainError(norm, "Redistribution profile has no finite positive support"))
        end
        weights ./= norm
        return weights
    end
    export prescribed_weights

    """
    **Calculate layer-centred dry static energy.**

    Sensible enthalpy is the mass-weighted mixture value
    ``sum(y_g integral(Cp_g dT))``. Potential energy is integrated upwards from
    the surface using AGNI's effective (gravity minus centrifugal) acceleration.
    """
    function static_energy(atmos::atmosphere.Atmos_t)::Array{Float64,1}
        h = zeros(Float64, atmos.nlev_c)
        potential_edge::Float64 = 0.0

        # Integrate from the surface upwards; AGNI arrays run from TOA to BOA.
        for i in atmos.nlev_c:-1:1
            potential = potential_edge + 0.5 * atmos.a[i] * atmos.layer_thick[i]
            sensible::Float64 = 0.0
            for gas_name in atmos.gas_names
                mmr = atmos.gas_vmr[gas_name][i] * atmos.gas_dat[gas_name].mmw / atmos.layer_μ[i]
                sensible += mmr * species.get_sensible_enthalpy(atmos.gas_dat[gas_name], atmos.tmp[i])
            end
            h[i] = sensible + potential
            potential_edge += atmos.a[i] * atmos.layer_thick[i]
        end
        return h
    end
    export static_energy

    function _pressure_grids_align(globe::Globe_t)::Bool
        reference = globe.atmos_arr[1]
        for atmos in globe.atmos_arr[2:end]
            if (atmos.nlev_c != reference.nlev_c) ||
                    !all(isapprox.(atmos.pl, reference.pl; rtol=1e-10, atol=0.0))
                @warn "Dynamic redistribution requires identical pressure grids in all columns"
                return false
            end
        end
        return true
    end

    function _prescribed_power(globe::Globe_t)::Array{Array{Float64,1},1}
        redist = globe.redistribution
        result = Array{Float64,1}[]
        for i in 1:globe.ncol
            pmid = redist.sol_type == "log_pressure_gaussian" ? redist.pmid[i] : 1.0
            pwid = redist.sol_type == "log_pressure_gaussian" ? redist.pwid[i] : 1.0
            weights = prescribed_weights(globe.atmos_arr[i], redist.sol_type,
                                            redist.form, pmid, pwid, redist.active_mask)
            push!(result, redist.power[i] .* weights)
        end
        return result
    end

    function _wind_power(globe::Globe_t)::Array{Array{Float64,1},1}
        redist = globe.redistribution
        day = findfirst(==("day"), redist.column_roles)
        night = findfirst(==("night"), redist.column_roles)
        atmos_day = globe.atmos_arr[day]
        atmos_night = globe.atmos_arr[night]
        h_day = static_energy(atmos_day)
        h_night = static_energy(atmos_night)
        tau = redist.length_scale / redist.wind_speed

        result = [zeros(Float64, atmos_day.nlev_c), zeros(Float64, atmos_day.nlev_c)]
        w_day = redist.area_weights[day]
        w_night = redist.area_weights[night]
        for i in 1:atmos_day.nlev_c
            redist.active_mask[i] || continue
            mass_day = w_day * atmos_day.layer_σ[i]
            mass_night = w_night * atmos_night.layer_σ[i]
            reduced_mass = mass_day * mass_night / (mass_day + mass_night)
            exchange = reduced_mass * (h_day[i] - h_night[i]) / tau
            result[day][i] = -exchange / w_day
            result[night][i] = exchange / w_night
        end
        return result
    end

    """
    Construct a resolution-invariant two-branch circulation profile.

    `pressure_edges` contains the increasing pressure edges of the active window.
    The linear overturning shape is integrated in normalised log-pressure, then its
    positive and negative branches are separately normalised so that each carries
    `branch_transport` per unit global area.
    """
    function circulation_mass_profile(pressure_edges::AbstractVector{<:Real},
                                        branch_transport::Float64)::Array{Float64,1}
        nlev = length(pressure_edges) - 1
        if nlev < 2
            throw(ArgumentError("day_night_circulation requires at least two vertical layers"))
        end
        if !isfinite(branch_transport) || (branch_transport <= 0.0)
            throw(DomainError(branch_transport,
                "Circulation branch transport must be positive and finite"))
        end

        edges = Float64.(pressure_edges)
        if any(x -> !isfinite(x) || (x <= 0.0), edges)
            throw(DomainError(edges,
                "Circulation pressure edges must be positive and finite"))
        end
        if any(diff(edges) .<= 0.0)
            throw(DomainError(edges,
                "Circulation pressure edges must be strictly increasing"))
        end

        log_edges = log.(edges)
        x_edges = (log_edges .- log_edges[1]) ./
                    (log_edges[end] - log_edges[1])
        # Integral of the linear shape (1 - 2x) across each model layer.
        primitive = @. x_edges - x_edges^2
        raw_profile = diff(primitive)
        positive = raw_profile .> 0.0
        negative = raw_profile .< 0.0
        if !any(positive) || !any(negative)
            throw(DomainError(raw_profile,
                "Circulation grid must resolve both overturning branches"))
        end

        profile = zeros(Float64, nlev)
        profile[positive] .= branch_transport .* raw_profile[positive] ./
                                sum(raw_profile[positive])
        profile[negative] .= branch_transport .* raw_profile[negative] ./
                                (-sum(raw_profile[negative]))
        # Remove the final floating-point remainder without changing the positive branch.
        profile[findlast(negative)] -= sum(profile)
        return profile
    end

    """Construct the branch-integrated profile on a uniform log-pressure grid."""
    function circulation_mass_profile(nlev::Int64,
                                        branch_transport::Float64)::Array{Float64,1}
        if nlev < 2
            throw(ArgumentError("day_night_circulation requires at least two vertical layers"))
        end
        pressure_edges = exp.(range(0.0, 1.0; length=nlev + 1))
        return circulation_mass_profile(pressure_edges, branch_transport)
    end
    export circulation_mass_profile

    function _circulation_power(globe::Globe_t)::Tuple{Array{Array{Float64,1},1},Array{Float64,1}}
        redist = globe.redistribution
        day = findfirst(==("day"), redist.column_roles)
        night = findfirst(==("night"), redist.column_roles)
        h_day = static_energy(globe.atmos_arr[day])
        h_night = static_energy(globe.atmos_arr[night])
        active_indices = findall(redist.active_mask)
        if any(diff(active_indices) .!= 1)
            throw(ArgumentError("Circulation active layers must form one contiguous window"))
        end
        active_edges = globe.atmos_arr[day].pl[first(active_indices):last(active_indices)+1]
        active_profile = circulation_mass_profile(active_edges, redist.mass_flux)
        mass_profile = zeros(Float64, length(h_day))
        mass_profile[active_indices] .= active_profile
        result = [zeros(Float64, length(h_day)), zeros(Float64, length(h_day))]
        w_day = redist.area_weights[day]
        w_night = redist.area_weights[night]

        for i in eachindex(mass_profile)
            # Positive mass flux is day -> night; negative is night -> day.
            donor_h = mass_profile[i] >= 0.0 ? h_day[i] : h_night[i]
            exchange = mass_profile[i] * donor_h
            result[day][i] = -exchange / w_day
            result[night][i] = exchange / w_night
        end
        return result, mass_profile
    end

    """Verify area-weighted global energy conservation of redistribution sources."""
    function redistribution_is_conservative(globe::Globe_t)::Bool
        weights = globe.redistribution.area_weights
        total = sum(weights[j] * sum(globe.atmos_arr[j].redistribution_power)
                    for j in 1:globe.ncol)
        scale = max(1.0, maximum(abs.(vcat(
                    [atmos.redistribution_power for atmos in globe.atmos_arr]...))))
        if abs(total) > 1e-10 * scale
            return false
        end
        if is_dynamic(globe.redistribution)
            for i in 1:globe.atmos_arr[1].nlev_c
                layer_total = sum(weights[j] * globe.atmos_arr[j].redistribution_power[i]
                                    for j in 1:globe.ncol)
                if abs(layer_total) > 1e-10 * scale
                    return false
                end
            end
        end
        return true
    end
    export redistribution_is_conservative

    function _check_direction!(globe::Globe_t)::Bool
        redist = globe.redistribution
        totals = [sum(atmos.redistribution_power) for atmos in globe.atmos_arr]
        scale = max(1.0, maximum(abs.(totals)))
        tolerance = 1e-10 * scale
        direction_ok = true
        for i in eachindex(totals)
            role = redist.column_roles[i]
            if ((role == "day") && (totals[i] > tolerance)) ||
                    ((role == "night") && (totals[i] < -tolerance))
                direction_ok = false
            end
        end
        redist.direction_ok = direction_ok
        for atmos in globe.atmos_arr
            atmos.redistribution_direction_ok = direction_ok
        end
        if !direction_ok
            @warn "Heat redistribution has reversed net direction: day columns should cool and night columns should warm; preserving calculated sources" roles=redist.column_roles integrated_power=totals
        end
        return direction_ok
    end

    """
    **Set heat-redistribution layer sources for the globe's columns.**

    Positive `redistribution_power[i]` heats a column layer. Dynamic schemes can
    under-relax their Picard update; prescribed schemes are always applied exactly.

    Arguments:
    - `globe::Globe_t`              globe struct containing the columns to update

    Returns:
    - `succ::Bool                   whether the update was successful
    """
    function set_redist!(globe::Globe_t; apply_relaxation::Bool=true)::Bool
        redist = globe.redistribution
        if !redist.boundary_initialized ||
                (length(redist.active_mask) != globe.atmos_arr[1].nlev_c)
            @warn "Heat-redistribution boundaries have not been initialised"
            return false
        end
        if any(atmos -> any(x -> !isfinite(x) || x <= 0.0, atmos.layer_σ), globe.atmos_arr)
            @warn "Heat redistribution requires positive finite layer masses"
            return false
        end
        if is_dynamic(redist) && !_pressure_grids_align(globe)
            return false
        end

        new_power = Array{Array{Float64,1},1}()
        mass_profile = zeros(Float64, globe.atmos_arr[1].nlev_c)
        try
            if redist.sol_type in REDIST_PRESCRIBED
                new_power = _prescribed_power(globe)
            elseif redist.sol_type == "static_energy_wind"
                new_power = _wind_power(globe)
            else
                new_power, mass_profile = _circulation_power(globe)
            end
        catch err
            @warn "Could not calculate heat redistribution: $err"
            return false
        end

        alpha = is_dynamic(redist) && apply_relaxation ? redist.relaxation : 1.0
        globe.redistribution_change = 0.0
        globe.redistribution_scale = 0.0
        for i in 1:globe.ncol
            atmos = globe.atmos_arr[i]
            old_power = copy(atmos.redistribution_power)
            @. atmos.redistribution_power = old_power + alpha * (new_power[i] - old_power)
            atmos.redistribution_power[.!redist.active_mask] .= 0.0
            @. atmos.redistribution_q = atmos.redistribution_power / atmos.layer_σ
            atmos.redistribution_q[.!redist.active_mask] .= 0.0
            if redist.sol_type == "day_night_circulation"
                atmos.redistribution_mass_flux .= mass_profile
            else
                fill!(atmos.redistribution_mass_flux, 0.0)
            end
            atmos.redistribution_mass_flux[.!redist.active_mask] .= 0.0
            globe.redistribution_change = max(globe.redistribution_change,
                                                maximum(abs.(atmos.redistribution_power .- old_power)))
            globe.redistribution_scale = max(globe.redistribution_scale,
                                                maximum(abs.(atmos.redistribution_power)))
        end

        if !redistribution_is_conservative(globe)
            @warn "Heat redistribution violates area-weighted energy conservation"
            return false
        end
        _check_direction!(globe)
        return true
    end
    export set_redist!

end # end module
