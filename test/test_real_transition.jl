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
        for seam in T.((1, 4, 16)), x in (prevfloat(seam), seam, nextfloat(seam))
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
    for T in (Float32,Float64), x in T.((1e-8,1e-5,0.25,1.,2.,3.99,4.,7.,65.))
        v = F_utd(x)
        d = F_utd(ForwardDiff.Dual(x,one(x)))
        @test complex(ForwardDiff.value(real(d)), ForwardDiff.value(imag(d))) == v
        tangent = complex(ForwardDiff.partials(real(d),1), ForwardDiff.partials(imag(d),1))
        @test tangent ≈ F_utd_prime(x) rtol=8eps(Float64)
    end
end
end
