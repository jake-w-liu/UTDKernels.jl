using Test

include(joinpath(@__DIR__, "..", "validation", "compare_wdc.jl"))

const GOOD_WDC_ROW =
    "1.500000,1.000000,89.0000000000,45.0000000000," *
    "8.789964463054159e-02,-4.460242351202439e-02," *
    "-1.862972841036014e-01,1.345128941248050e-01," *
    "-4.919881973652992e-02,4.495523530639031e-02," *
    "-1.370984643670715e-01,8.955765881841470e-02"

const EXACT_BOUNDARY_WDC_ROW =
    "1.500000,1.000000,225.0000000000,45.0000000000," *
    "-6.148426083573795e-01,9.779463156940034e-02," *
    "-3.403819498858196e-01,-1.392309545814321e-01," *
    "-4.776122791215995e-01,-2.071816150601588e-02," *
    "1.372303292357799e-01,-1.185127930754162e-01"

const BAD_REFLECTION_WDC_ROW =
    "1.500000,1.000000,89.0000000000,45.0000000000," *
    "8.789964463054159e-02,-4.460242351202439e-02," *
    "-1.862972841036014e-01,1.345128941248050e-01," *
    "-4.919881973652992e-02,4.495523530639031e-02," *
    "1.000000000000000e+01,0.000000000000000e+00"

function with_wdc_fixture(f::Function, rows::AbstractVector{<:AbstractString})
    return mktemp() do path, io
        println(io, join(WDC_COLUMNS, ','))
        foreach(row -> println(io, row), rows)
        close(io)
        f(path)
    end
end

function validation_cli_result(csvfile::AbstractString)
    validation_dir = normpath(joinpath(@__DIR__, "..", "validation"))
    script = joinpath(validation_dir, "compare_wdc.jl")
    # Pkg.test instantiates its own environment, not validation/Manifest.toml.
    # The subprocess must use the same package and dependencies as this test.
    project = dirname(Base.active_project())
    command = `$(Base.julia_cmd()) --startup-file=no --project=$project $script $csvfile`
    output = IOBuffer()
    process = run(pipeline(ignorestatus(command); stdout=output, stderr=output))
    return (exitcode=process.exitcode, output=String(take!(output)))
end

@testset "WDC image boundaries and the original thresholds" begin
    # The four cotangent poles repeat every 360n degrees.
    for (n,phi,phip) in ((0.75,75.,15.), (0.75,105.,15.), (0.75,30.,120.),
                         (1.25,210.,60.), (1.5,225.,45.), (1.75,135.,315.))
        @test boundary_distance_deg(phi,phip,n)==0
        @test boundary_distance_deg(phi+0.25,phip,n)==0.25
    end
    @test boundary_distance_deg(89.,45.,1.5)==46
    # Extra images retain the 2.5% check, including the exact branch value.
    # A 4% reflected-component error must still fail, even one degree away.
    for phi in (75.,76.,105.,106.)
        n,R,phip=0.75,1.,15.
        u=compute_utd(n,R,phi,phip)
        row(scale)=join((n,R,phi,phip,reim(u.Ds)...,reim(u.Dh)...,reim(u.Di)...,reim(scale*u.Dr)...),",")
        with_wdc_fixture([row(1.),row(1.04)]) do path
            @test run_comparison(;verbose=false,csvfile=path)==(passed=1,failed=1,skipped=0)
        end
    end
end

@testset "Transition checks distinguish the stored points from the generator" begin
    checks = wdc_ftf_samples()
    @test first.(checks) == (0.3, 0.5, 0.7, 1.0, 1.5, 2.3, 4.0, 5.5, 10.0, 50.0)
    # Direct substitution into FTF in generate_wdc_reference.m, including
    # the small-x value at x=0.3 and each interval's right-hand slope.
    generator = (0.5728185845685434 + 0.26752441046091174im,
                 0.6768 + 0.2682im, 0.74389 + 0.25491im, 0.8095 + 0.2322im,
                 0.87296 + 0.19818im, 0.92398 + 0.15762im, 0.96575 + 0.10725im,
                 0.9797 + 0.0828im, 0.99296875 + 0.048125im, 0.99970075 + 0.009985im)
    for ((x, stored, branch), expected) in zip(checks, generator)
        @test branch ≈ expected atol=4eps(Float64) rtol=0
        @test abs(F_utd(x) - stored) <= MATLAB_FTF_TOL * abs(stored)
        @test abs(F_utd(x) - branch) <= MATLAB_FTF_TOL * abs(branch)
    end
    @test checks[1][2] == 0.5729 + 0.2677im
    @test checks[9][2] == 0.993047 + 0.048344im
end

@testset "WDC validation harness fails closed" begin
    @test compare_transition_function(; verbose=false) <= MATLAB_FTF_TOL

    with_wdc_fixture([GOOD_WDC_ROW]) do path
        @test load_reference_data(path) |> length == 1
        @test run_comparison(; verbose=false, csvfile=path) ==
              (passed=1, failed=0, skipped=0)
        @test main([path]; verbose=false) == 0
        cli = validation_cli_result(path)
        @test cli.exitcode == 0
        @test occursin("All validation checks passed.", cli.output)
        @test occursin("Max relative error vs stored values", cli.output)
        @test occursin("Max relative error vs FTF branches", cli.output)
    end

    with_wdc_fixture([EXACT_BOUNDARY_WDC_ROW]) do path
        @test run_comparison(; verbose=false, csvfile=path) ==
              (passed=0, failed=0, skipped=1)
    end

    # The incident component is unchanged, so a Di-only oracle would miss this
    # deliberately corrupted reflected component.
    with_wdc_fixture([BAD_REFLECTION_WDC_ROW]) do path
        @test run_comparison(; verbose=false, csvfile=path) ==
              (passed=0, failed=1, skipped=0)
        @test main([path]; verbose=false) == 1
        cli = validation_cli_result(path)
        @test cli.exitcode == 1
        @test occursin("1 WDC test cases exceeded tolerance", cli.output)
    end

    mktemp() do path, io
        println(io, "wrong,header")
        close(io)
        @test_throws ArgumentError load_reference_data(path)
    end

    mktemp() do path, io
        println(io, join(WDC_COLUMNS, ','))
        println(io, "1.5,1.0,90.0")
        close(io)
        @test_throws ArgumentError load_reference_data(path)
    end

    mktemp() do path, io
        println(io, join(WDC_COLUMNS, ','))
        println(io, replace(GOOD_WDC_ROW, "1.500000" => "NaN"; count=1))
        close(io)
        @test_throws ArgumentError load_reference_data(path)
    end

    mktemp() do path, io
        println(io, join(WDC_COLUMNS, ','))
        close(io)
        @test_throws ArgumentError load_reference_data(path)
    end

    @test main(["first.csv", "second.csv"]; verbose=false) == 2
end

# Each stand-alone example includes its own copy of common.jl.
module SquareMonopoleExample
include(joinpath(@__DIR__, "..", "examples", "example_13_6.jl"))
end

module DiskMonopoleExample
using SpecialFunctions: besselj0, besselj1
include(joinpath(@__DIR__, "..", "examples", "example_13_7.jl"))

# Diffracted field of the rim of a disk. The integral over the rim has the ray
# amplitudes of the near and of the far edge at its two stationary points.
function rim_integral(theta, k, a)
    near = halfplane_package_coeffs(theta + π / 2, 0.0, k, a).Di
    far = halfplane_package_coeffs(mod(π / 2 - theta, 2π), 0.0, k, a).Di
    z = k * a * sin(theta)
    return exp(-im * k * a) * sqrt(k * π / 2) * cispi(1 / 4) *
           ((near - far) * besselj0(z) + im * (near + far) * besselj1(z))
end
end

@testset "Monopole examples add the far edge with its own sign" begin
    # Half a turn about the monopole leaves the ground plane unchanged, so the
    # field on the axis vanishes above and below it.
    square = redirect_stdout(SquareMonopoleExample.run_example_13_6, devnull)
    peak = maximum(abs, square.total)
    @test abs(square.total[begin]) < 0.02peak
    @test abs(square.total[end]) < 0.02peak

    disk = redirect_stdout(DiskMonopoleExample.run_example_13_7, devnull)
    for theta_deg in (40.25, 60.25, 75.25, 105.25, 120.25, 140.25)
        theta = deg2rad(theta_deg)
        optics = theta_deg < 90 ? cos(π / 2 * cos(theta)) / sin(theta) : 0.0
        diffracted = disk.total[findfirst(==(theta_deg), disk.theta_deg)] - optics
        @test diffracted ≈ DiskMonopoleExample.rim_integral(theta, 2π, 2.032) rtol=0.1
    end
end
