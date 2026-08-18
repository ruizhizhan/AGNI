# Tests for src/state/multicol.jl.
# Exercises configuration error contracts, vertical normalisation, static-energy
# exchange, overturning direction, area-weighted conservation, and state copying.

using Test
using AGNI
using NCDatasets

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
        "column_roles" => ["day", "night"],
        "redistribution_power" => power,
        "redistribution_ptop" => 1e-6,
        "redistribution_pbottom" => 1.0,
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
        @test redist.boundary_mode == "pressure"
        @test isapprox(redist.ptop, 0.1; rtol=0.0, atol=1e-15)
        @test isapprox(redist.pbottom, 1e5; rtol=0.0, atol=1e-10)
        @test isapprox(redist.tau_top, 0.01; rtol=0.0, atol=1e-15)
        @test isapprox(redist.tau_bottom, 10.0; rtol=0.0, atol=1e-14)
        @test isapprox(sum(redist.area_weights), 1.0; rtol=0.0, atol=1e-12)
        @test isapprox(sum(redist.area_weights .* redist.power), 0.0; rtol=0.0, atol=1e-12)

        automatic = _prescribed_cfg()
        delete!(automatic, "redistribution_ptop")
        delete!(automatic, "redistribution_pbottom")
        automatic_redist = multicol.configure_redistribution(automatic, 2, 6.4e6)
        @test automatic_redist.boundary_mode == "optical_depth"
        @test isapprox(automatic_redist.tau_top, 0.01; rtol=0.0, atol=1e-15)
        @test isapprox(automatic_redist.tau_bottom, 10.0; rtol=0.0, atol=1e-14)

        missing_pair = _prescribed_cfg()
        delete!(missing_pair, "redistribution_pbottom")
        @test isnothing(multicol.configure_redistribution(missing_pair, 2, 6.4e6))

        bad_tau = _prescribed_cfg()
        bad_tau["redistribution_tau_top"] = 10.0
        bad_tau["redistribution_tau_bottom"] = 1.0
        @test isnothing(multicol.configure_redistribution(bad_tau, 2, 6.4e6))

        missing_roles = _prescribed_cfg()
        delete!(missing_roles, "column_roles")
        @test isnothing(multicol.configure_redistribution(missing_roles, 2, 6.4e6))

        invalid_role = _prescribed_cfg()
        invalid_role["column_roles"] = ["dayside", "night"]
        @test isnothing(multicol.configure_redistribution(invalid_role, 2, 6.4e6))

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

    # Two spectrally distinct columns discriminate the required nested band-flux
    # and area weighting from equal-band or arithmetic optical-depth averaging.
    @testset "broadband_optical_depth_is_flux_and_area_weighted" begin
        tau_1 = [0.0 0.0; 0.2 1.0; 1.0 3.0]
        tau_2 = [0.0 0.0; 0.5 0.1; 2.0 0.4]
        flux_1 = [3.0, 1.0]
        flux_2 = [1.0, 4.0]
        weights = [0.25, 0.75]
        expected_trans = @. 0.25 * (0.75 * exp(-tau_1[:, 1]) + 0.25 * exp(-tau_1[:, 2])) +
                                0.75 * (0.2 * exp(-tau_2[:, 1]) + 0.8 * exp(-tau_2[:, 2]))
        tau_eff = multicol.effective_optical_depth([tau_1, tau_2],
                                                    [flux_1, flux_2], weights)
        @test all(isapprox.(tau_eff, -log.(expected_trans); rtol=0.0, atol=1e-14))
        wrong_equal_band = -log.(0.25 .* vec(sum(exp.(-tau_1), dims=2) ./ 2.0) .+
                                    0.75 .* vec(sum(exp.(-tau_2), dims=2) ./ 2.0))
        @test maximum(abs.(tau_eff .- wrong_equal_band)) > 0.05
        @test all(diff(tau_eff) .>= 0.0)
        thick_tau = multicol.effective_optical_depth(
            [reshape([0.0, 1000.0], :, 1)], [[1.0]], [1.0])
        @test all(isfinite, thick_tau)
        @test thick_tau[end] > 700.0
        @test_throws DomainError multicol.effective_optical_depth(
            [[0.0; 1.0; 0.1;;]], [[1.0]], [1.0])
        @test_throws DomainError multicol.effective_optical_depth(
            [[0.0; NaN; 1.0;;]], [[1.0]], [1.0])
        @test_throws DomainError multicol.effective_optical_depth(
            [[-1.0; 0.0; 1.0;;]], [[1.0]], [1.0])
        @test_throws DomainError multicol.effective_optical_depth(
            [reshape([0.0, 1.0], :, 1)], [[0.0]], [1.0])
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
            "redistribution_ptop" => 1e-6,
            "redistribution_pbottom" => 1.0,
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

    # A branch-integrated overturning profile must carry the same one-way mass on
    # uniform and non-uniform grids, while rejecting grids that cannot resolve a loop.
    @testset "circulation_closes_mass_and_energy_budgets" begin
        branch_transport = 2e-4
        profile = multicol.circulation_mass_profile(9, branch_transport)
        @test isapprox(sum(max.(profile, 0.0)), branch_transport;
                        rtol=1e-12, atol=1e-18)
        @test isapprox(sum(min.(profile, 0.0)), -branch_transport;
                        rtol=1e-12, atol=1e-18)
        @test all(diff(profile) .< 0.0)
        @test isapprox(sum(profile), 0.0; rtol=0.0, atol=1e-18)

        edges20 = 10.0 .^ range(-5.0, 2.0; length=21)
        edges40 = 10.0 .^ range(-5.0, 2.0; length=41)
        irregular_edges = exp.([0.0, 0.04, 0.18, 0.43, 0.58, 0.81, 1.0])
        profiles = [multicol.circulation_mass_profile(edges20, branch_transport),
                    multicol.circulation_mass_profile(edges40, branch_transport),
                    multicol.circulation_mass_profile(irregular_edges, branch_transport)]
        for candidate in profiles
            @test isapprox(sum(max.(candidate, 0.0)), branch_transport;
                            rtol=1e-12, atol=1e-18)
            @test isapprox(sum(min.(candidate, 0.0)), -branch_transport;
                            rtol=1e-12, atol=1e-18)
            @test isapprox(sum(candidate), 0.0; rtol=0.0, atol=1e-18)
        end

        # A smooth static-energy field must approach the same integrated transport
        # as the log-pressure grid is refined. The old endpoint-amplitude profile
        # instead has almost twice the gross transport at 40 layers.
        function integrated_exchange(edges, mass_profile)
            log_edges = log.(edges)
            x_edges = (log_edges .- log_edges[1]) ./
                        (log_edges[end] - log_edges[1])
            x_centres = @. 0.5 * (x_edges[1:end-1] + x_edges[2:end])
            h_day = @. 1.0e6 + 2.0e5 * x_centres
            h_night = @. 8.0e5 + 1.0e5 * x_centres
            donor = ifelse.(mass_profile .>= 0.0, h_day, h_night)
            return sum(mass_profile .* donor)
        end
        exchange20 = integrated_exchange(edges20, profiles[1])
        exchange40 = integrated_exchange(edges40, profiles[2])
        @test isapprox(exchange20, exchange40; rtol=1e-2, atol=1e-10)
        old20 = collect(range(branch_transport, -branch_transport; length=20))
        old40 = collect(range(branch_transport, -branch_transport; length=40))
        old_ratio = sum(max.(old40, 0.0)) / sum(max.(old20, 0.0))
        @test old_ratio > 1.9
        @test abs(exchange20 - exchange40) < 0.01 * abs(exchange40)

        @test_throws ArgumentError multicol.circulation_mass_profile(1, branch_transport)
        @test_throws ArgumentError multicol.circulation_mass_profile([1.0, 10.0], branch_transport)
        @test_throws DomainError multicol.circulation_mass_profile(9, 0.0)
        @test_throws DomainError multicol.circulation_mass_profile([1.0, 10.0, 5.0], branch_transport)
        @test_throws DomainError multicol.circulation_mass_profile([0.0, 1.0, 10.0], branch_transport)
        @test_throws DomainError multicol.circulation_mass_profile([1.0, NaN, 10.0], branch_transport)

        atmos = _make_grey_atmos(nlev_c=15)
        cfg = Dict{String,Any}(
            "redistribution_sol_type" => "day_night_circulation",
            "area_weights" => [0.4, 0.6],
            "column_roles" => ["day", "night"],
            "redistribution_mass_flux" => 2e-4,
            "redistribution_ptop" => 1e-6,
            "redistribution_pbottom" => 1.0,
        )
        globe = _construct_globe(atmos, cfg)
        composition_before = copy(globe.atmos_arr[1].gas_vmr["N2"])
        day_source = globe.atmos_arr[1].redistribution_power
        night_source = globe.atmos_arr[2].redistribution_power
        @test day_source[1] < 0.0
        @test day_source[end] > 0.0
        @test maximum(abs.(0.4 .* day_source .+ 0.6 .* night_source)) < 1e-10
        @test isapprox(sum(globe.atmos_arr[1].redistribution_mass_flux), 0.0; rtol=0.0, atol=1e-15)
        @test isapprox(sum(max.(globe.atmos_arr[1].redistribution_mass_flux, 0.0)),
                        branch_transport; rtol=1e-12, atol=1e-18)
        @test isapprox(sum(min.(globe.atmos_arr[1].redistribution_mass_flux, 0.0)),
                        -branch_transport; rtol=1e-12, atol=1e-18)
        @test all(isapprox.(globe.atmos_arr[1].gas_vmr["N2"], composition_before;
                            rtol=0.0, atol=1e-15))
        multicol.deconstruct!(globe)

        # End-to-end grey-atmosphere smoke on the same physical pressure window.
        grey_transport = Float64[]
        for nlev_c in (20, 40)
            grey_atmos = _make_grey_atmos(nlev_c=nlev_c)
            grey_cfg = copy(cfg)
            grey_cfg["redistribution_ptop"] = 1e-4
            grey_cfg["redistribution_pbottom"] = 0.1
            grey_globe = _construct_globe(grey_atmos, grey_cfg)
            grey_mask = grey_globe.redistribution.active_mask
            grey_mass = grey_globe.atmos_arr[1].redistribution_mass_flux
            @test isapprox(sum(max.(grey_mass, 0.0)), branch_transport;
                            rtol=1e-12, atol=1e-18)
            @test isapprox(sum(min.(grey_mass, 0.0)), -branch_transport;
                            rtol=1e-12, atol=1e-18)
            @test all(iszero, grey_mass[.!grey_mask])
            @test all(iszero, grey_globe.atmos_arr[1].redistribution_power[.!grey_mask])
            @test maximum(abs.(0.4 .* grey_globe.atmos_arr[1].redistribution_power .+
                                0.6 .* grey_globe.atmos_arr[2].redistribution_power)) < 1e-10
            push!(grey_transport,
                    sum(grey_globe.atmos_arr[1].redistribution_power[grey_mask]))
            multicol.deconstruct!(grey_globe)
        end
        @test isapprox(grey_transport[1], grey_transport[2]; rtol=1e-2, atol=1e-10)
    end

    # A mid-atmosphere explicit window must bound all four schemes without changing
    # prescribed total power or dynamic layer-by-layer conservation.
    @testset "shared_vertical_window_bounds_all_four_schemes" begin
        atmos = _make_grey_atmos(nlev_c=20)
        for sol_type in ("constant", "log_pressure_gaussian")
            cfg = _prescribed_cfg(sol_type=sol_type, form="q")
            cfg["redistribution_ptop"] = 1e-3
            cfg["redistribution_pbottom"] = 0.1
            globe = _construct_globe(atmos, cfg)
            mask = globe.redistribution.active_mask
            @test any(mask) && any(.!mask)
            for column in globe.atmos_arr
                @test all(iszero, column.redistribution_power[.!mask])
                @test all(iszero, column.redistribution_q[.!mask])
            end
            @test isapprox(sum(globe.atmos_arr[1].redistribution_power), -30.0;
                            rtol=0.0, atol=1e-10)
            @test isapprox(sum(globe.atmos_arr[2].redistribution_power), 10.0;
                            rtol=0.0, atol=1e-10)
            multicol.deconstruct!(globe)
        end

        wind_cfg = Dict{String,Any}(
            "redistribution_sol_type" => "static_energy_wind",
            "area_weights" => [0.25, 0.75],
            "column_roles" => ["day", "night"],
            "redistribution_wind_speed" => 20.0,
            "redistribution_ptop" => 1e-3,
            "redistribution_pbottom" => 0.1,
        )
        wind_globe = _construct_globe(atmos, wind_cfg)
        wind_globe.atmos_arr[1].tmp .+= 100.0
        atmosphere.calc_layer_props!(wind_globe.atmos_arr[1])
        @test multicol.set_redist!(wind_globe; apply_relaxation=false)
        mask = wind_globe.redistribution.active_mask
        @test all(iszero, wind_globe.atmos_arr[1].redistribution_power[.!mask])
        @test all(iszero, wind_globe.atmos_arr[2].redistribution_q[.!mask])
        @test maximum(abs.(0.25 .* wind_globe.atmos_arr[1].redistribution_power .+
                            0.75 .* wind_globe.atmos_arr[2].redistribution_power)) < 1e-10
        multicol.deconstruct!(wind_globe)

        circulation_cfg = Dict{String,Any}(
            "redistribution_sol_type" => "day_night_circulation",
            "area_weights" => [0.4, 0.6],
            "column_roles" => ["day", "night"],
            "redistribution_mass_flux" => 2e-4,
            "redistribution_ptop" => 1e-3,
            "redistribution_pbottom" => 0.1,
        )
        circulation_globe = _construct_globe(atmos, circulation_cfg)
        mask = circulation_globe.redistribution.active_mask
        mass_flux = circulation_globe.atmos_arr[1].redistribution_mass_flux
        @test all(iszero, mass_flux[.!mask])
        @test all(iszero, circulation_globe.atmos_arr[1].redistribution_power[.!mask])
        @test isapprox(sum(mass_flux[mask]), 0.0; rtol=0.0, atol=1e-15)
        @test maximum(abs.(0.4 .* circulation_globe.atmos_arr[1].redistribution_power .+
                            0.6 .* circulation_globe.atmos_arr[2].redistribution_power)) < 1e-10
        multicol.deconstruct!(circulation_globe)
    end

    # Identical grey columns have an analytic common pure-LW profile; changing opacity
    # after initialisation must not move the frozen window, and absent crossings clamp.
    @testset "automatic_window_is_common_clamped_and_frozen" begin
        atmos = _make_grey_atmos(nlev_c=24)
        cfg = _prescribed_cfg()
        delete!(cfg, "redistribution_ptop")
        delete!(cfg, "redistribution_pbottom")
        cfg["redistribution_tau_top"] = 0.02
        cfg["redistribution_tau_bottom"] = 2.0
        globe = _construct_globe(atmos, cfg)
        redist = globe.redistribution
        expected_tau = multicol.grey_lw_optical_depth(globe.atmos_arr[1])
        original_sw = globe.atmos_arr[1].κ_grey_sw
        globe.atmos_arr[1].κ_grey_sw = 100.0 * max(original_sw, 1e-6)
        @test all(isapprox.(multicol.grey_lw_optical_depth(globe.atmos_arr[1]), expected_tau;
                            rtol=0.0, atol=1e-12))
        globe.atmos_arr[1].κ_grey_sw = original_sw
        @test redist.boundary_initialized
        @test all(isapprox.(redist.tau_eff, expected_tau; rtol=0.0, atol=1e-12))
        @test all(all(isapprox.(column.redistribution_tau_eff, redist.tau_eff;
                                rtol=0.0, atol=1e-14)) for column in globe.atmos_arr)
        frozen_ptop = redist.ptop
        frozen_pbottom = redist.pbottom
        frozen_mask = copy(redist.active_mask)
        frozen_tau = copy(redist.tau_eff)
        globe.atmos_arr[1].κ_grey_lw *= 100.0
        @test multicol.initialize_redistribution!(globe)
        @test isapprox(redist.ptop, frozen_ptop; rtol=0.0, atol=1e-14)
        @test isapprox(redist.pbottom, frozen_pbottom; rtol=0.0, atol=1e-14)
        @test redist.active_mask == frozen_mask
        @test all(isapprox.(redist.tau_eff, frozen_tau; rtol=0.0, atol=1e-14))
        multicol.deconstruct!(globe)

        clamp_cfg = _prescribed_cfg()
        delete!(clamp_cfg, "redistribution_ptop")
        delete!(clamp_cfg, "redistribution_pbottom")
        clamp_cfg["redistribution_tau_top"] = 1e8
        clamp_cfg["redistribution_tau_bottom"] = 1e9
        clamp_globe = _construct_globe(atmos, clamp_cfg)
        @test isapprox(clamp_globe.redistribution.ptop, clamp_globe.atmos_arr[1].pl[1];
                        rtol=0.0, atol=1e-14)
        @test isapprox(clamp_globe.redistribution.pbottom, clamp_globe.atmos_arr[1].pl[end];
                        rtol=0.0, atol=1e-10)
        multicol.deconstruct!(clamp_globe)

        # Bounds placed strictly between adjacent centres exercise the documented
        # coarse-grid expansion while retaining the prescribed integrated power.
        coarse_cfg = _prescribed_cfg()
        coarse_cfg["redistribution_ptop"] = 1.1 * atmos.p[8] / 1e5
        coarse_cfg["redistribution_pbottom"] = atmos.p[9] / (1.1e5)
        coarse_globe = _construct_globe(atmos, coarse_cfg)
        @test count(coarse_globe.redistribution.active_mask) == 1
        @test isapprox(sum(coarse_globe.atmos_arr[1].redistribution_power), -30.0;
                        rtol=0.0, atol=1e-10)
        multicol.deconstruct!(coarse_globe)
    end

    # A conservative but intentionally reversed prescribed exchange must remain
    # numerically untouched while setting the shared diagnostic state to false.
    @testset "direction_reversal_is_preserved_and_reported" begin
        atmos = _make_grey_atmos()
        cfg = _prescribed_cfg(power=[30.0, -10.0])
        globe_ref = Ref{Any}()
        @test_logs (:warn, r"Heat redistribution has reversed net direction") match_mode=:any begin
            globe_ref[] = _construct_globe(atmos, cfg)
        end
        globe = globe_ref[]
        @test sum(globe.atmos_arr[1].redistribution_power) > 0.0
        @test sum(globe.atmos_arr[2].redistribution_power) < 0.0
        @test !globe.redistribution.direction_ok
        @test all(!column.redistribution_direction_ok for column in globe.atmos_arr)
        @test multicol.redistribution_is_conservative(globe)
        multicol.deconstruct!(globe)
    end

    # A pressure window with only one layer cannot represent two circulation branches
    # and therefore defines an explicit construction failure rather than silent leakage.
    @testset "circulation_rejects_a_one_layer_window" begin
        atmos = _make_grey_atmos(nlev_c=15)
        centre = atmos.p[6] / 1e5
        cfg = Dict{String,Any}(
            "redistribution_sol_type" => "day_night_circulation",
            "area_weights" => [0.5, 0.5],
            "column_roles" => ["day", "night"],
            "redistribution_mass_flux" => 2e-4,
            "redistribution_ptop" => centre * 0.99,
            "redistribution_pbottom" => centre * 1.01,
        )
        redist = multicol.configure_redistribution(cfg, 2, atmos.rp)
        globe = multicol.Globe_t()
        @test !multicol.construct!(globe, atmos, [0.0, 180.0], [0.0, 0.0], redist)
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

    # A two-file restart must preserve distinct column state, the frozen automatic
    # boundary, and the old dynamic source used by the next under-relaxed update.
    @testset "netcdf_restart_restores_columns_and_dynamic_picard_state" begin
        atmos = _make_grey_atmos()
        cfg = Dict{String,Any}(
            "redistribution_sol_type" => "static_energy_wind",
            "area_weights" => [0.4, 0.6],
            "column_roles" => ["day", "night"],
            "redistribution_wind_speed" => 0.2,
            "redistribution_length_scale" => 1.0e7,
            "redistribution_relaxation" => 0.25,
        )
        saved = _construct_globe(atmos, cfg)
        day, night = saved.atmos_arr
        day.tmp .= range(610.0, 760.0, length=day.nlev_c)
        night.tmp .= range(430.0, 520.0, length=night.nlev_c)
        day.tmp_surf = 705.0
        night.tmp_surf = 495.0
        day.skin_d = 0.031
        night.skin_d = 0.074
        day.flux_tot .= range(2.0, 7.0, length=day.nlev_l)
        night.flux_tot .= range(3.0, 11.0, length=night.nlev_l)
        day.flux_dif .= range(-1.0, 1.0, length=day.nlev_c)
        night.flux_dif .= range(-2.0, 2.0, length=night.nlev_c)
        atmosphere.calc_layer_props!(day)
        atmosphere.calc_layer_props!(night)
        profile = zeros(Float64, day.nlev_c)
        profile[saved.redistribution.active_mask] .= range(-0.7, -0.2,
            length=count(saved.redistribution.active_mask))
        day.redistribution_power .= profile
        night.redistribution_power .= -(0.4 / 0.6) .* profile
        @. day.redistribution_q = day.redistribution_power / day.layer_σ
        @. night.redistribution_q = night.redistribution_power / night.layer_σ
        fill!(day.redistribution_mass_flux, 0.0)
        fill!(night.redistribution_mass_flux, 0.0)

        restart_files = [joinpath(OUT_DIR, "restart_day.nc"),
                            joinpath(OUT_DIR, "restart_night.nc")]
        AGNI.save.write_ncdf(day, restart_files[1])
        AGNI.save.write_ncdf(night, restart_files[2])
        old_power = [copy(day.redistribution_power), copy(night.redistribution_power)]
        old_tau = copy(saved.redistribution.tau_eff)
        multicol.deconstruct!(saved)

        restored_redist = multicol.configure_redistribution(cfg, 2, atmos.rp)
        restored = multicol.Globe_t()
        @test multicol.construct!(restored, atmos, [0.0, 180.0], [0.0, 0.0],
                                    restored_redist; restart_files=restart_files)
        @test restored.is_restart
        @test all(isapprox.(restored.atmos_arr[1].tmp,
                            range(610.0, 760.0, length=day.nlev_c); rtol=0.0, atol=1e-12))
        @test all(isapprox.(restored.atmos_arr[2].tmp,
                            range(430.0, 520.0, length=night.nlev_c); rtol=0.0, atol=1e-12))
        @test isapprox(restored.atmos_arr[1].tmp_surf, 705.0; rtol=0.0, atol=1e-12)
        @test isapprox(restored.atmos_arr[2].tmp_surf, 495.0; rtol=0.0, atol=1e-12)
        @test isapprox(restored.atmos_arr[1].skin_d, 0.031; rtol=0.0, atol=1e-14)
        @test isapprox(restored.atmos_arr[2].skin_d, 0.074; rtol=0.0, atol=1e-14)
        @test all(isapprox.(restored.redistribution.tau_eff, old_tau; rtol=0.0, atol=1e-12))
        @test all(isapprox.(restored.atmos_arr[1].redistribution_power,
                            old_power[1]; rtol=0.0, atol=1e-12))
        @test all(isapprox.(restored.atmos_arr[2].redistribution_power,
                            old_power[2]; rtol=0.0, atol=1e-12))
        @test multicol.redistribution_is_conservative(restored)
        outside = .!restored.redistribution.active_mask
        @test all(iszero, restored.atmos_arr[1].redistribution_power[outside])
        @test all(iszero, restored.atmos_arr[2].redistribution_q[outside])

        target = multicol._wind_power(restored)
        @test multicol.set_redist!(restored; apply_relaxation=true)
        for i in 1:2
            expected = @. old_power[i] + 0.25 * (target[i] - old_power[i])
            expected[outside] .= 0.0
            @test all(isapprox.(restored.atmos_arr[i].redistribution_power,
                                expected; rtol=1e-12, atol=1e-12))
        end

        incompatible = deepcopy(cfg)
        incompatible["column_roles"] = ["night", "day"]
        bad_redist = multicol.configure_redistribution(incompatible, 2, atmos.rp)
        bad_globe = multicol.Globe_t()
        @test !multicol.construct!(bad_globe, atmos, [0.0, 180.0], [0.0, 0.0],
                                    bad_redist; restart_files=restart_files)
        multicol.deconstruct!(restored)
    end

    # New circulation restarts must declare the branch-integrated convention;
    # deleting that marker emulates a legacy endpoint-amplitude restart and must fail.
    @testset "circulation_restart_requires_resolution_invariant_convention" begin
        atmos = _make_grey_atmos(nlev_c=15)
        cfg = Dict{String,Any}(
            "redistribution_sol_type" => "day_night_circulation",
            "area_weights" => [0.4, 0.6],
            "column_roles" => ["day", "night"],
            "redistribution_mass_flux" => 2e-4,
            "redistribution_relaxation" => 0.3,
            "redistribution_ptop" => 1e-6,
            "redistribution_pbottom" => 1.0,
        )
        saved = _construct_globe(atmos, cfg)
        restart_files = [joinpath(OUT_DIR, "circulation_restart_day.nc"),
                            joinpath(OUT_DIR, "circulation_restart_night.nc")]
        AGNI.save.write_ncdf(saved.atmos_arr[1], restart_files[1])
        AGNI.save.write_ncdf(saved.atmos_arr[2], restart_files[2])
        multicol.deconstruct!(saved)

        valid_redist = multicol.configure_redistribution(cfg, 2, atmos.rp)
        valid = multicol.Globe_t()
        @test multicol.construct!(valid, atmos, [0.0, 180.0], [0.0, 0.0],
                                    valid_redist; restart_files=restart_files)
        @test valid.is_restart
        @test isapprox(sum(max.(valid.atmos_arr[1].redistribution_mass_flux, 0.0)),
                        2e-4; rtol=1e-12, atol=1e-18)
        multicol.deconstruct!(valid)

        Dataset(restart_files[1], "a") do ds
            delete!(ds.attrib, "redistribution_mass_flux_convention")
        end
        legacy_redist = multicol.configure_redistribution(cfg, 2, atmos.rp)
        legacy = multicol.Globe_t()
        @test !multicol.construct!(legacy, atmos, [0.0, 180.0], [0.0, 0.0],
                                    legacy_redist; restart_files=restart_files)
        @test !legacy.is_constructed
    end
end
