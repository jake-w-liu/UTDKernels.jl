using Test
include(joinpath(@__DIR__, "example_13_3.jl"))

@testset "Example 13-3 panel titles" begin
    titles = halfplane_panel_titles()
    @test size(titles) == (2, 2)
    @test all(endswith("|Field|"), titles[1, :])
    @test all(endswith("Phase(total)"), titles[2, :])
    @test all(startswith("Example 13-3 Soft:"), titles[:, 1])
    @test all(startswith("Example 13-3 Hard:"), titles[:, 2])
end
