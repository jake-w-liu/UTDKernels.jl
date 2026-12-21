# Run with julia --startup-file=no --project=. --threads=1 tools/benchmark_real_transition.jl
# On versions predating F_utd!, the same file measures only map!.
using UTDKernels, Random, Statistics

scalar!(out, x) = map!(F_utd, out, x)

function measure!(f::F, out, x) where F
    run = @timed f(out, x)
    iszero(run.bytes) || error("transition evaluation allocated $(run.bytes) bytes")
    return 1e9 * run.time / length(x)
end

function compare(x, label, methods)
    ref = F_utd.(x)
    out = similar(ref)
    for f in methods
        f(out, x) == ref || error("inconsistent transition values for $label")
        measure!(f, out, x)
    end
    # Alternate evaluation order to spread short clock-rate changes over
    # both methods. Report medians after the untimed compilation pass.
    samples = zeros(45, length(methods))
    for trial in axes(samples, 1), j in eachindex(methods)
        i = mod1(j + trial, length(methods))
        samples[trial, i] = measure!(methods[i], out, x)
    end
    for i in eachindex(methods)
        method = i == 1 ? "map!" : "F_utd!"
        println(eltype(x), " ", label, " ", method, " ",
            round(median(samples[:, i]); digits=3), " ns/value, 0 bytes")
    end
end

function main()
    println("Julia ", VERSION, ", ", Sys.CPU_NAME, ", UTDKernels ", pkgversion(UTDKernels))
    methods = isdefined(UTDKernels, :F_utd!) ? (scalar!, UTDKernels.F_utd!) : (scalar!,)
    # Use the same binary32 arguments in both precisions. Sample 32
    # points per decade, and repeat to amortize clock overhead.
    sweep = Float32.(exp10.(-20:1/32:8))
    for T in (Float32, Float64)
        x = repeat(T.(sweep), 128)
        compare(x, "ordered", methods)
        compare(shuffle!(Xoshiro(1), x), "shuffled", methods)
        compare(exp10.(range(T(-2), T(3); length=length(x))), "central", methods)
        compare(rand(Xoshiro(4), T, length(x)), "unit", methods)
    end
end

main()
