# PlotlySupply is supplied by the caller's Julia environment for figure generation.
function with_example_plot(draw, enabled=true)
    enabled || return nothing
    if isnothing(Base.find_package("PlotlySupply"))
        throw(ArgumentError("Figure output requires PlotlySupply on the Julia load path. See examples/README.md for the shared paperplots environment."))
    end
    @eval using PlotlySupply
    # The first request must see the methods imported above.
    return Base.invokelatest(draw)
end

function example_save_png(args)
    isempty(args) && return false
    args == ["--save-png"] && return true
    throw(ArgumentError("expected no arguments or --save-png"))
end
