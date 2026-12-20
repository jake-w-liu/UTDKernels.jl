using Test, UTDKernels

@noinline function half_plane_term_bytes(φ, φp, n)
    UTDKernels.kp_four_terms(φ, φp, n)
    return @allocated UTDKernels.kp_four_terms(φ, φp, n)
end

@testset "Half-plane image orders at odd multiples of π" begin
    setprecision(BigFloat, 256) do
        # The fast comparisons must agree with rounding the exact quotient,
        # even for the floats immediately adjacent to each transition.
        for T in (Float16, Float32, Float64), s in (-1, 1)
            for m in -5:5
                center = T(m * big(π))
                for β in (prevfloat(center), center, nextfloat(center))
                    reference = round(Int, (BigFloat(β) / big(π) + s) / 4)
                    @test UTDKernels.kp_Nj(β, s, T(2)) == reference
                end
            end
            for n in (prevfloat(T(2)), nextfloat(T(2)))
                for β in (-T(π), T(π), T(3π))
                    reference = round(Int, (BigFloat(β)/big(π) + s) / (2BigFloat(n)))
                    @test UTDKernels.kp_Nj(β, s, n) == reference
                end
            end
        end
    end
    if Base.JLOptions().compile_enabled != 3
        @test half_plane_term_bytes(Float64(π), 0., 2.) == 0
        @test half_plane_term_bytes(2π, Float64(π), 2.) == 0
    end
end

@testset "Nearest wedge images do not follow the MPFR rounding mode" begin
    a = RayAngles(BigFloat(1), BigFloat(0.25))
    w = Wedge(3π/2)
    # For both β = 3/4 and β = 5/4, |(β ± π)/(3π)| < 1/2.
    # Every image is zero and X = 2cos²(β/2) at kL = 1.
    for mode in (RoundNearest, RoundDown, RoundUp, RoundToZero, RoundFromZero)
        setrounding(BigFloat, mode) do
            t = wedge_transition_args(w, a, 1., 1.)
            @test t.regime == (:lit, :lit, :lit, :lit)
            for (x, β) in zip(t.Xj, (0.75, 0.75, 1.25, 1.25))
                @test x ≈ 1 + cos(BigFloat(β)) rtol=8eps(BigFloat)
            end
            @test UTDKernels.kp_Nj(BigFloat(0), 1, BigFloat(1)) == 0
            @test UTDKernels.kp_Nj(BigFloat(0), -1, BigFloat(1)) == 0
            @test rounding(BigFloat) == mode
        end
    end
    # Stored openings immediately below one put 1/(2n) above the tie.
    n = prevfloat(BigFloat(1; precision=256))
    setprecision(BigFloat, 53) do
        for h in (n, 1 - 1//(1<<60))
            @test UTDKernels.kp_four_terms(0., 0., h).Nj == (1, -1, 1, -1)
        end
    end
    @test UTDKernels.kp_Nj(0., 1, 1//3) == 2
    @test UTDKernels.kp_Nj(0., -1, 1//5) == -2
end

@testset "Grazing field next to a nondiffracting opening" begin
    for mode in (RoundDown, RoundUp)
        setprecision(BigFloat, 128) do
            setrounding(BigFloat, mode) do
                w = Wedge(nextfloat(BigFloat(π), 2))
                a = RayAngles(BigFloat(0.75), BigFloat(1/256))
                n = wedge_n(w)
                # Evaluate the original cotangent sum with enough bits to
                # resolve cancellation between nearly opposite terms.
                ref = setprecision(BigFloat, 512) do
                    m, p = BigFloat(n), big(π)
                    pair(β) = cot((p + β)/(2m)) + cot((p - β)/(2m))
                    -cis(-p/4)/(2m*sqrt(2p)) * (pair(a.phi-a.phip)-pair(a.phi+a.phip))
                end
                ds, _ = pec_wedge_DsDh_grazing(w, a, 1., Inf; allow_infinite_L=true)
                @test !iszero(ref)
                @test ds ≈ ref rtol=16eps(Float64) atol=0
            end
        end
    end
end

@testset "Stored wedge precision across a lower-precision call" begin
    # A pi/2 opening would cancel the pair exactly. Rounding n to 1/2
    # artificially removes a finite field very close to the boundary.
    w, β, n, ν = setprecision(BigFloat, 256) do
        w = Wedge(prevfloat(BigFloat(π)/2, 256))
        w, ldexp(BigFloat(1), -128), wedge_n(w), wedge_nu(w)
    end
    reference = setprecision(BigFloat, 768) do
        p = big(π)
        cot((p+β)/(2n)) + cot((p-β)/(2n))
    end
    @test n < 1//2
    for bits in (24, 53, 256)
        setprecision(BigFloat, bits) do
            @test wedge_n(w) == n
            @test wedge_nu(w) == ν
            @test two_term_kernel(β, w, 1., Inf) ≈ reference rtol=16eps(BigFloat) atol=0
            @test precision(BigFloat) == bits
        end
    end
end

@testset "Rational image endpoints and coincident orders" begin
    for mode in (RoundDown, RoundUp, RoundNearest), sign in (-1, 1)
        setrounding(BigFloat, mode) do
            t = nextfloat(0.)
            # At n=1/3 the endpoint β=0 is exact, even when the working
            # representation cannot store the opening exactly.
            @test UTDKernels.kp_Nj(-t, sign, 1//3) == (3sign-1)÷2
            @test UTDKernels.kp_Nj( t, sign, 1//3) == (3sign+1)÷2
            # For n=1/6 the third image is centered at β=0.
            @test iszero(UTDKernels.kp_aj(0., 3sign, 1//6))
            @test UTDKernels.kp_aj(1e-100, 3sign, 1//6) ≈ 5e-201 rtol=8eps() atol=0
        end
    end
end

@testset "Distances at a reciprocal opening" begin
    for s in (-1, 1)
        β = s // typemax(Int)
        @test UTDKernels.kp_aj(β, s, 1//2) ≈ Float64(2sin(BigFloat(β)/2)^2) rtol=8eps()
        n = (2^62 + 1) // typemax(Int)
        a = setprecision(BigFloat, 256) do
            1 + cos(2big(π)*BigFloat(n))
        end
        @test UTDKernels.kp_aj(0., s, n) ≈ a rtol=8eps() atol=0
        @test isfinite(UTDKernels.cotangent_arg(0., s, n))
    end
    # β resolves a distance from the second image that vanishes if
    # its rational numerator is rounded to the ambient precision.
    d = big(1) << 96
    n = (d-1) // (4d)
    q = setprecision(BigFloat, 768) do
        BigInt(ldexp(big(π), 766))
    end
    β = -q // (d * (big(1) << 766))
    ref = setprecision(BigFloat, 3072) do
        1 + cos(4big(π)*BigFloat(n)-BigFloat(β))
    end
    @test ref > 0
    setprecision(BigFloat, 24) do
        @test UTDKernels.kp_aj(β, 2, n) ≈ ref rtol=8eps(BigFloat) atol=0
    end
    for side in (-1, 1)
        w, a, L, n, b = setprecision(BigFloat, 256) do
            w = Wedge(nextfloat(big(π)/2, side*256))
            w, RayAngles(BigFloat(.25),BigFloat(.25)), ldexp(big(1.),496), wedge_n(w), ldexp(big(1.),-128)
        end
        x, g = setprecision(BigFloat, 1024) do
            p = big(π)
            L*(1+cos(2p*n)), cot((p+b)/(2n)) + cot((p-b)/(2n))
        end
        @test x > 0 && !iszero(g)
        setprecision(BigFloat, 53) do
            @test wedge_transition_args(w, a, 1., L).Xj[1] ≈ x rtol=16eps(BigFloat) atol=0
            @test two_term_kernel(b, w, 1., Inf) ≈ g rtol=16eps(BigFloat) atol=0
        end
    end
end
