# This file is part of AGNI. License is Apache-2.0: https://apache.org/licenses/LICENSE-2.0

"""
**Module for solving the multi-column problem across the globe**
"""
module solve_globe

    using Printf
    using LoggingExtras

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

            # Update boundary conditions, after first iteration
            if iter>1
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

            conservative = multicol.redistribution_is_conservative(globe)
            conservative || @warn "Redistribution failed area-weighted conservation check"
            conv = succ && source_converged && conservative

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
