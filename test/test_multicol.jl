# Tests for src/state/multicol.jl.
# Exercises configuration error contracts, vertical normalisation, static-energy
# exchange, overturning direction, area-weighted conservation, and state copying.

using Test
using AGNI

ROOT_DIR = abspath(joinpath(dirname(abspath(@__FILE__)), "../"))
OUT_DIR = joinpath(ROOT_DIR, "out/")

# Build the smallest valid grey atmosphere allowed by AGNI for redistribution tests.
function _make_grey_atmos(; nlev_c::Int64=16,
                            instellation::Float64=900.0,
                            p_surf::Float64=1.0,
                            p_top::Float64=1e-6)
    atmos = atmosphere.Atmos_t()
    ok = atmosphere.setup!(atmos, ROOT_DIR, OUT_DIR,
                            "greygas",
                            instellation, 1.0, 0.0, 0.0,
                            400.0,
                            10.0, 1.0e7,
                            nlev_c, p_surf, p_top,
                            Dict("N2" => 1.0), "";
                            real_gas=false,
                            thermo_functions=false,
                            flag_rayleigh=false,
                            tmp_magma=1200.0,
                            flag_cloud=false)
    ok || error("Failed to set up multicolumn test atmosphere")
    atmosphere.allocate!(atmos, ""; check_safe_gas=false) ||
        error("Failed to allocate multicolumn test atmosphere")
    setpt.isothermal!(atmos, 500.0)
    atmosphere.calc_layer_props!(atmos)
    return atmos
end

# Assemble a globally conservative two-column prescribed configuration.
function _prescribed_cfg(; sol_type::String="constant", form::String="flux",
                            area_weights::Array{Float64,1}=[0.25, 0.75],
                            power::Array{Float64,1}=[-30.0, 10.0])
    cfg = Dict{String,Any}(
        "redistribution_sol_type" => sol_type,
        "redistribution_form" => form,
        "area_weights" => area_weights,
        "redistribution_power" => power,
    )
    if sol_type == "log_pressure_gaussian"
        cfg["redistribution_pmid"] = [1e-2, 1e-2]
        cfg["redistribution_pwid"] = [0.7, 0.7]
    end
    return cfg
end

# Parse a configuration and construct its two-column globe, failing the fixture loudly.
function _construct_globe(atmos::atmosphere.Atmos_t, cfg::Dict;
                            lons::Array{Float64,1}=[0.0, 180.0],
                            lats::Array{Float64,1}=[0.0, 0.0])
    redist = multicol.configure_redistribution(cfg, length(lons), atmos.rp)
    isnothing(redist) && error("Test provided an invalid redistribution configuration")
    globe = multicol.Globe_t()
    multicol.construct!(globe, atmos, lons, lats, redist) ||
        error("Failed to construct multicolumn test globe")
    return globe
end

@testset "multicol" begin
    # A valid prescribed configuration conserves global power; malformed and legacy
    # configurations must fail without being silently reinterpreted.
    @testset "configuration_enforces_scheme_contracts" begin
        cfg = _prescribed_cfg()
        redist = multicol.configure_redistribution(cfg, 2, 6.4e6)
        @test !isnothing(redist)
        @test isapprox(sum(redist.area_weights), 1.0; rtol=0.0, atol=1e-12)
        @test isapprox(sum(redist.area_weights .* redist.power), 0.0; rtol=0.0, atol=1e-12)

        legacy = Dict{String,Any}("redistribution_sol_type" => "constant",
                                    "redist_flux" => [-1.0, 1.0])
        @test isnothing(multicol.configure_redistribution(legacy, 2, 6.4e6))

        imbalanced = _prescribed_cfg(power=[-20.0, 10.0])
        @test isnothing(multicol.configure_redistribution(imbalanced, 2, 6.4e6))

        wrong_count = Dict{String,Any}(
            "redistribution_sol_type" => "static_energy_wind",
            "area_weights" => [0.2, 0.3, 0.5],
            "column_roles" => ["day", "night", "night"],
            "redistribution_wind_speed" => 10.0,
        )
        @test isnothing(multicol.configure_redistribution(wrong_count, 3, 6.4e6))

        malformed = _prescribed_cfg()
        malformed["redistribution_relaxation"] = "fast"
        @test isnothing(multicol.configure_redistribution(malformed, 2, 6.4e6))

        incompatible = _prescribed_cfg()
        incompatible["redistribution_mass_flux"] = 1e-4
        @test isnothing(multicol.configure_redistribution(incompatible, 2, 6.4e6))
    end

    # The four prescribed combinations must integrate to the requested column power.
    # Their invariants distinguish pressure, log-pressure, and mass normalisations.
    @testset "prescribed_profiles_use_the_selected_vertical_measure" begin
        atmos = _make_grey_atmos()
        dp = atmos.pl[2:end] .- atmos.pl[1:end-1]
        dlogp = log.(atmos.pl[2:end] ./ atmos.pl[1:end-1])

        w_constant_flux = multicol.prescribed_weights(atmos, "constant", "flux")
        @test isapprox(sum(w_constant_flux), 1.0; rtol=0.0, atol=1e-12)
        @test maximum(w_constant_flux ./ dp) - minimum(w_constant_flux ./ dp) < 1e-12
        @test maximum(w_constant_flux) - minimum(w_constant_flux) > 1e-3

        w_constant_q = multicol.prescribed_weights(atmos, "constant", "q")
        @test maximum(w_constant_q ./ atmos.layer_σ) - minimum(w_constant_q ./ atmos.layer_σ) < 1e-12
        @test !isapprox(w_constant_flux[1], w_constant_q[1]; rtol=1e-8, atol=1e-14)

        p0 = 1e3
        width = 0.7
        gaussian = @. exp(-0.5 * ((log10(atmos.p) - log10(p0)) / width)^2)
        w_gaussian_flux = multicol.prescribed_weights(atmos, "log_pressure_gaussian", "flux", p0, width)
        w_gaussian_q = multicol.prescribed_weights(atmos, "log_pressure_gaussian", "q", p0, width)
        @test isapprox(sum(w_gaussian_flux), 1.0; rtol=0.0, atol=1e-12)
        @test isapprox(sum(w_gaussian_q), 1.0; rtol=0.0, atol=1e-12)
        @test maximum((w_gaussian_flux ./ dlogp) ./ gaussian) -
                minimum((w_gaussian_flux ./ dlogp) ./ gaussian) < 1e-10
        @test maximum((w_gaussian_q ./ atmos.layer_σ) ./ gaussian) -
                minimum((w_gaussian_q ./ atmos.layer_σ) ./ gaussian) < 1e-10
        @test_throws DomainError multicol.prescribed_weights(atmos,
                                "log_pressure_gaussian", "q", p0, 0.0)

        globe = _construct_globe(atmos, _prescribed_cfg(form="q"))
        @test isapprox(sum(globe.atmos_arr[1].redistribution_power), -30.0; rtol=0.0, atol=1e-10)
        @test isapprox(sum(globe.atmos_arr[2].redistribution_power), 10.0; rtol=0.0, atol=1e-10)
        @test multicol.redistribution_is_conservative(globe)
        @test all(isfinite, globe.atmos_arr[1].redistribution_q)
        multicol.deconstruct!(globe)
    end

    # Static energy includes gravitational potential energy, and hotter dayside air
    # must lose energy to the nightside while conserving every pressure layer.
    @testset "wind_exchange_moves_static_energy_down_gradient" begin
        atmos = _make_grey_atmos()
        cfg = Dict{String,Any}(
            "redistribution_sol_type" => "static_energy_wind",
            "area_weights" => [0.25, 0.75],
            "column_roles" => ["day", "night"],
            "redistribution_wind_speed" => 20.0,
            "redistribution_length_scale" => 1.0e7,
            "redistribution_relaxation" => 0.5,
        )
        globe = _construct_globe(atmos, cfg)
        @test maximum(abs.(globe.atmos_arr[1].redistribution_power)) < 1e-10

        h_iso = multicol.static_energy(globe.atmos_arr[1])
        @test h_iso[1] > h_iso[end]
        @test h_iso[1] - h_iso[end] > 1e3

        globe.atmos_arr[1].tmp .+= 100.0
        atmosphere.calc_layer_props!(globe.atmos_arr[1])
        @test multicol.set_redist!(globe; apply_relaxation=false)
        source_day = globe.atmos_arr[1].redistribution_power
        source_night = globe.atmos_arr[2].redistribution_power
        @test all(source_day .< 0.0)
        @test all(source_night .> 0.0)
        @test maximum(abs.(0.25 .* source_day .+ 0.75 .* source_night)) < 1e-10
        @test multicol.redistribution_is_conservative(globe)

        invalid = copy(cfg)
        invalid["redistribution_wind_speed"] = 0.0
        @test isnothing(multicol.configure_redistribution(invalid, 2, atmos.rp))

        original_edge = globe.atmos_arr[2].pl[3]
        globe.atmos_arr[2].pl[3] *= 1.01
        @test !multicol.set_redist!(globe; apply_relaxation=false)
        globe.atmos_arr[2].pl[3] = original_edge
        multicol.deconstruct!(globe)
    end

    # A two-branch overturning profile sends upper mass day-to-night and lower mass
    # night-to-day, closes its mass budget, and exchanges only energy (not composition).
    @testset "circulation_closes_mass_and_energy_budgets" begin
        profile = multicol.circulation_mass_profile(9, 2e-4)
        @test isapprox(profile[1], 2e-4; rtol=0.0, atol=1e-15)
        @test isapprox(profile[end], -2e-4; rtol=0.0, atol=1e-15)
        @test all(diff(profile) .< 0.0)
        @test isapprox(sum(profile), 0.0; rtol=0.0, atol=1e-15)
        @test_throws ArgumentError multicol.circulation_mass_profile(1, 2e-4)
        @test_throws DomainError multicol.circulation_mass_profile(9, 0.0)

        atmos = _make_grey_atmos(nlev_c=15)
        cfg = Dict{String,Any}(
            "redistribution_sol_type" => "day_night_circulation",
            "area_weights" => [0.4, 0.6],
            "column_roles" => ["day", "night"],
            "redistribution_mass_flux" => 2e-4,
        )
        globe = _construct_globe(atmos, cfg)
        composition_before = copy(globe.atmos_arr[1].gas_vmr["N2"])
        day_source = globe.atmos_arr[1].redistribution_power
        night_source = globe.atmos_arr[2].redistribution_power
        @test day_source[1] < 0.0
        @test day_source[end] > 0.0
        @test maximum(abs.(0.4 .* day_source .+ 0.6 .* night_source)) < 1e-10
        @test isapprox(sum(globe.atmos_arr[1].redistribution_mass_flux), 0.0; rtol=0.0, atol=1e-15)
        @test all(isapprox.(globe.atmos_arr[1].gas_vmr["N2"], composition_before;
                            rtol=0.0, atol=1e-15))
        multicol.deconstruct!(globe)
    end

    # Globe construction preserves independent deep-heating state and the generic
    # copying wrappers propagate redistribution arrays without aliasing columns.
    @testset "column_state_copy_keeps_redistribution_independent" begin
        atmos = _make_grey_atmos()
        atmos.deepheat_power_mode = "abs"
        atmos.deepheat_flux_abs = 7.0
        globe = _construct_globe(atmos, _prescribed_cfg())
        @test globe.atmos_arr[1].deepheat_power_mode == "abs"
        @test isapprox(globe.atmos_arr[1].deepheat_flux_abs, 7.0; rtol=0.0, atol=1e-12)

        original_second = copy(globe.atmos_arr[2].redistribution_power)
        globe.atmos_arr[1].redistribution_power[1] += 3.0
        @test all(isapprox.(globe.atmos_arr[2].redistribution_power, original_second;
                            rtol=0.0, atol=1e-15))
        @test multicol.copy_atmos_fields!(atmos, globe.atmos_arr[1])
        @test isapprox(atmos.redistribution_power[1],
                        globe.atmos_arr[1].redistribution_power[1]; rtol=0.0, atol=1e-12)

        @test !multicol.set_surface_bc!(globe, 999)
        multicol.deconstruct!(globe)
        @test !globe.is_constructed
    end
end
