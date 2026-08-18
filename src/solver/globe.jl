# This file is part of AGNI. License is Apache-2.0: https://apache.org/licenses/LICENSE-2.0

"""
**Module for solving the multi-column problem across the globe**
"""
module solve_globe

    using Printf
    using LoggingExtras
    using Statistics

    import ..atmosphere
    import ..multicol
    import ..solve_energy: solve_energy!

    """
    **Solve multi-column problem for radiative-convective equilibrium across the globe**

    Repeatedly call `solve_energy!` on each column, solving them as separate systems of
    equations, until all columns are converged to the specified tolerance.

    Arguments:
    - `globe::Globe_t`              globe struct containing the columns to solve
    - `globe_iters::Int`            maximum number of iterations to perform
    - `kwargs...`                   keyword arguments to pass to `solve_energy!`

    Returns:
    - `succ::Bool`                 whether the solve was successful for all columns
    """
    function solve_globe!(globe::multicol.Globe_t, globe_iters::Int; kwargs...)::Bool

        # extract convergence tolerances from kwargs
        globe_atol::Float64 = kwargs[:conv_atol]
        globe_rtol::Float64 = kwargs[:conv_rtol]

        # Track state of globe solver
        succ::Bool = true       # success during this specific iteration
        conv::Bool = false      # globe converged

        # Iterate until convergence, or until giving up
        for iter in 1:globe_iters
            @info "Iteration $iter/$globe_iters of globe solver (ncol=$(globe.ncol))"

            # Assume success during this iteration
            succ = true

            # A restart resumes after a completed outer iteration, so its first new
            # iteration must perform the surface update that normally starts at two.
            restart_iteration = globe.is_restart && (iter == 1)
            if (iter > 1) || restart_iteration
                succ &= multicol.set_surface_bc!(globe, kwargs[:sol_type])
                @info "Updated columns' surface boundary conditions"
            end

            # Solve each column independently
            #    This function runs `solve_energy!` on each column independently
            succ &= multicol.call_for_globe!(globe, solve_energy!; kwargs...)

            # Check if any of the solvers failed
            succ || @warn "Global solver partially failed during iteration $iter"

            # Prescribed profiles are state independent. Dynamic profiles are updated
            # from the newly solved columns using an under-relaxed outer Picard step.
            source_converged = true
            if multicol.is_dynamic(globe.redistribution)
                succ &= multicol.set_redist!(globe; apply_relaxation=true)
                source_tol = globe_atol + globe_rtol * globe.redistribution_scale
                source_converged = globe.redistribution_change <= source_tol
                @info @sprintf("    Redistribution update = %.2e W m-2 (tolerance %.2e)",
                                globe.redistribution_change, source_tol)
            end

            # A shared type-2 magma temperature is not sufficient by itself: all
            # columns must also approach the same bottom/internal flux.  The
            # surface skin update is first applied at iteration two, so never
            # certify a type-2 globe on its unadjusted first iteration.
            surface_converged = true
            if kwargs[:sol_type] == 2
                bottom_fluxes = [atmos.flux_tot[end] for atmos in globe.atmos_arr]
                flux_reference = median(bottom_fluxes)
                surface_mismatch = maximum(abs.(bottom_fluxes .- flux_reference))
                surface_scale = max(1.0, maximum(abs.(bottom_fluxes)))
                surface_tol = globe_atol + globe_rtol * surface_scale
                surface_converged = ((iter > 1) || restart_iteration) &&
                                        (surface_mismatch <= surface_tol)
                @info @sprintf("    Surface flux mismatch = %.2e W m-2 (tolerance %.2e)",
                                surface_mismatch, surface_tol)
            end

            conservative = multicol.redistribution_is_conservative(globe)
            conservative || @warn "Redistribution failed area-weighted conservation check"
            conv = succ && source_converged && surface_converged && conservative
            globe.is_restart = false

            # Converged?
            conv && break

            @info "-------------------------------"
            @info " "
        end

        if conv
            @info "Globe solve converged"
        else
            @warn "Globe solve did not converge ($globe_iters iterations)"
        end
        return conv
    end
    export solve_globe!

end
