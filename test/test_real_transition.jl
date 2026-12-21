module RealTransitionTests
using Test, UTDKernels, ForwardDiff
include("support/passive_transition_oracle.jl")

@testset "Both components of the real transition on the positive axis" begin
    for T in (Float32, Float64)
        for x in (nextfloat(zero(T)), floatmin(T), T(0.001), T(0.25),
                T(75000000), T(1e30), floatmax(T))
            value = F_utd(x)
            @test value isa ComplexF64
            @test isfinite(value)
            if x > 1e20
                # The first imaginary term is 1/(2x), even when Re F rounds to 1.
                @test real(value) == 1
                @test imag(value) ≈ 0.5/Float64(x) rtol=8eps(Float64)
            else
                ref = first(passive_transition_oracle(x))
                @test real(value) ≈ real(ref) rtol=8eps(Float64)
                @test imag(value) ≈ imag(ref) rtol=8eps(Float64)
            end
        end
        for seam in T.((2.0^-12, 1, 4, 16, 2^10, 2^28)),
                x in (prevfloat(seam), seam, nextfloat(seam))
            reference = first(passive_transition_oracle(x))
            @test real(F_utd(x)) ≈ real(reference) rtol=8eps(Float64)
            @test imag(F_utd(x)) ≈ imag(reference) rtol=8eps(Float64)
        end
        for x in T.((2^28, 1e16, floatmax(T)))
            @test F_utd(x) === complex(1.0, 0.5/Float64(x))
        end
        @test F_utd(T(Inf)) === one(Complex{T})
        for x in (zero(T), -zero(T), T(Inf))
            d = F_utd(ForwardDiff.Dual(x, zero(T)))
            @test complex(ForwardDiff.value(real(d)), ForwardDiff.value(imag(d))) === F_utd(x)
            @test F_utd(x) === UTDKernels._F_utd_erfcx(x)
        end
        @test iszero(F_utd(-zero(T)))
        @test_throws DomainError F_utd(T(NaN))
        @test_throws DomainError F_utd(-T(Inf))
    end
    # At a cotangent pole the wedge kernel needs H(0), even though F(0) = 0.
    a = Float64(sqrt(big(π)/2))
    @test UTDKernels._real_transition_ratio(0.0) === complex(a, a)
    for r in (0.01f0, 0.99f0)
        @test UTDKernels._real_transition_ratio(r) === UTDKernels._real_transition_ratio(Float64(r))
    end
    for r in (nextfloat(0.0), floatmin(Float64), 1e-155)
        @test UTDKernels._real_transition_ratio(r) === complex(a, a)
    end
    for x in exp2.(range(-30, 50; length=257))
        ref = first(passive_transition_oracle(x))
        @test real(F_utd(x)) ≈ real(ref) rtol=8eps(Float64)
        @test imag(F_utd(x)) ≈ imag(ref) rtol=8eps(Float64)
    end
end

@testset "Positive axis values agree exactly through ForwardDiff" begin
    for x in (1, 1//2, Float16(0.5))
        d = F_utd(ForwardDiff.Dual(x, one(x)))
        @test complex(ForwardDiff.value(real(d)), ForwardDiff.value(imag(d))) === F_utd(x)
    end
    for T in (Float32,Float64), x in T.((1e-8,1e-5,2.0^-12,0.25,1.,2.,3.99,4.,7.,65.,2^10,2^20,2^28))
        v = F_utd(x)
        d = F_utd(ForwardDiff.Dual(x,one(x)))
        @test complex(ForwardDiff.value(real(d)), ForwardDiff.value(imag(d))) == v
        tangent = complex(ForwardDiff.partials(real(d),1), ForwardDiff.partials(imag(d),1))
        @test tangent ≈ F_utd_prime(x) rtol=8eps(Float64)
    end
end

@testset "Real transition arrays share the scalar evaluation" begin
    for T in (Float32, Float64)
        seams = T.((2.0^-12, 1, 4, 16, 2^10, 2^28))
        for a in seams, v in (prevfloat(a), a, nextfloat(a))
            x = fill(v, 9, 11)
            dest = similar(x, ComplexF64)
            @test F_utd!(dest, x) === dest
            @test dest == F_utd.(x)
        end
        # A homogeneous SIMD block and a short tail must round alike.
        for a in (4.335794f-6, 0.0001799874f0, 3.557809f0, 5.024511f0, 597.6386f0)
            args = fill(T(a), 33)
            out = similar(args, ComplexF64)
            @test F_utd!(out, args) == fill(F_utd(first(args)), length(args))
            @test F_utd!(view(out, 1:31), view(args, 1:31)) == fill(F_utd(first(args)), 31)
        end
        # Long runs in each interval exercise vectorized recurrences
        # even if a shorter sweep falls back to the mixed-block path.
        for n in (0, 1, 31, 32, 33, 127, 1024, 8192, 1<<17)
            x = exp2.(range(T(-18), T(31); length=max(n,2)))[1:n]
            dest = similar(x, ComplexF64)
            @test F_utd!(dest, x) == F_utd.(x)
        end
        x = repeat(T[nextfloat(zero(T)), floatmin(T), 0, -0.0, Inf, -1, floatmax(T)], 16)
        dest = similar(x, ComplexF64)
        @test isequal(F_utd!(dest, x), ComplexF64.(F_utd.(x)))
        fill!(dest, 0)
        odd = 1:2:length(x)
        @test F_utd!(view(dest, odd), view(x, odd)) == F_utd.(x[odd])
        @test all(iszero, dest[2:2:end])
        @test_throws DimensionMismatch F_utd!(reshape(dest, 2, :), x)
        for bad in T[NaN, -Inf]
            # An interior invalid value must never enter a polynomial loop.
            fill!(x, T(0.25))
            x[17] = bad
            @test_throws DomainError F_utd!(dest, x)
        end
    end
    shared = ones(ComplexF64, 64)
    @test_throws ArgumentError F_utd!(shared, view(reinterpret(Float64, shared), 1:64))
    perm = PermutedDimsArray(reshape(shared, 8, 8), (2, 1))
    x = reshape(view(reinterpret(Float64, shared), 1:64), 8, 8)
    @test_throws ArgumentError F_utd!(perm, x)
    pool = ones(128)
    GC.@preserve pool begin
        for storage in (Array, Memory)
            shifted = unsafe_wrap(storage, pointer(pool, 3), 64)
            @test_throws ArgumentError F_utd!(reinterpret(ComplexF64, pool), shifted)
        end
    end
    @test all(isone, pool) && all(isone, shared)
end
end
