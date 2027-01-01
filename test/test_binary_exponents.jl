using Test
using UTDKernels
using LinearAlgebra
using ForwardDiff

@testset "Binary exponents at MPFR limits" begin
    o = one(BigFloat)
    # Keep both directions and both square roots exact. The argument
    # below can have five times the exponent of an input value.
    K = 4 * ((exponent(floatmax(BigFloat)) - 7) ÷ 4)
    R = ldexp(o, K)
    r = inv(R)
    @test isfinite(R) && R * r == o
    unit = fill(o, 1, 1)
    for x in (R, r)
        limit = x > 1 ? BigFloat(Inf) : zero(o)
        # H = 1, g = 1/x gives k*delta^2*x^2/2 = x^5/2.
        @test hessian_transition_argument(x, x, unit, [inv(x)]) == limit
        @test hessian_transition_argument(x, -x, unit, [inv(x)]) == limit
        @test hessian_transition_coordinate(x, fill(x, 1, 1), [inv(x)]) == limit
        @test isequal(hessian_transition_coordinate(-x, fill(x, 1, 1), [inv(x)]), -limit)
        @test hessian_transition_argument(x, inv(x), fill(x, 1, 1), [o]) == o/2
        @test hessian_transition_coordinate(x, unit, [x]) == o
        @test UTDKernels._scaled_sqrt_product(x, x, x) == limit
        @test UTDKernels._scaled_sqrt_product(x, inv(x), x) == sqrt(x)

        # The angular phase is -1. Spreading cancels part of a
        # product x^(5/4) outside the exponent range in both directions.
        y = sqrt(sqrt(x))
        a, b = pec_wedge_apply_sh(x, -x, y, y, inv(x), x, Inf)
        expected = (y * sqrt(x)) * cis(-o)
        @test a ≈ expected rtol=8eps(o)
        @test b ≈ -expected rtol=8eps(o)
    end
    # With the finite source distance r, spreading alone underflows.
    # Multiplying by R leaves sqrt(r)/sqrt(1+r^2), rounded to sqrt(r).
    a, b = pec_wedge_apply_sh(R, -R, o, o, r, R, r)
    @test a ≈ sqrt(r)*cis(-o) rtol=8eps(o)
    @test b ≈ -sqrt(r)*cis(-o) rtol=8eps(o)
    @test_throws DomainError WedgeFaceMaterial(o, R, r)
    @test iszero(imag(WedgeFaceMaterial(o, r, R).eps_r))
    # On Windows frexp(BigFloat) supplies a 32-bit C long.
    @test UTDKernels._scaled_field_product(cis(o), o, complex(o), o/2, Int32(1)) == cis(o)
    @test UTDKernels.ShadowSensitivity.carrier_action_exact(o,o) ≈
          (2/sqrt(big(π))) * cis(big(π)/4 - o) rtol=16eps(o)

    # A mixed input must retain the range of each output channel.
    for sign in (-1, 1)
        y = exp(-360.0sign)
        k = complex(1f0, 750f0sign)
        a, b = pec_wedge_apply_sh(y, o, y, o, k, 1f0, Float32(Inf))
        @test a isa ComplexF64
        @test b isa Complex{BigFloat}
        @test a ≈ exp(30.0sign)*cis(-1.) rtol=8eps()
        @test b ≈ exp(750o*sign)*cis(-o) rtol=8eps(o)
        a, _ = pec_wedge_apply_sh(o, o, o, o, complex(1., 6000.0sign), 1., Inf)
        @test a ≈ exp(6000o*sign)*cis(-o) rtol=8eps(o)
    end

    # xi and eta are representable only after including the boundary.
    for T in (Float16, Float32, Float64, BigFloat)
        d = T === BigFloat ? r : floatmin(T)
        ratio = one(T) - ldexp(one(T), -min(precision(T)-4,40))
        result = bivariate_transition_hessian(d, ratio*d, d, inv(d), -inv(d); k=d)
        expected = sqrt((1-ratio)*(1+ratio))
        @test result.rho == -ratio
        @test result.xi ≈ expected rtol=4eps(T)
        @test result.eta ≈ -expected rtol=4eps(T)

        # ac - b^2 stays positive even if b / sqrt(ac) rounds to one.
        u = one(T)
        a, c = nextfloat(u), prevfloat(u)
        det = (eps(T)/2) * (1-eps(T))
        close = bivariate_transition_hessian(a, u, c, u, -u; k=u)
        @test all(v -> v isa T, close)
        @test close.xi ≈ sqrt(det/c) rtol=4eps(T)
        @test close.eta ≈ -sqrt(det/a) rtol=4eps(T)
    end
end

@testset "Adjacent eigenvalues and extreme scales" begin
    # Correlation 1/sqrt(1+eps) rounds inside the open interval even
    # though sqrt(1+eps) itself rounds to one. Include the native k type.
    for T in (Float16, Float32, Float64, BigFloat)
        u = one(T)
        for b in (-u, u)
            h = bivariate_transition_hessian(u, b, nextfloat(u), u, -u; k=u)
            @test h.rho == -copysign(prevfloat(u), b)
            @test all(v -> v isa T, h)
        end
        for n in (2,3,4)
            r = floatmin(T)
            H = Matrix{T}(I,n,n)
            g = zeros(T,n)
            H[1,1], H[2,2] = inv(4r), r
            g[1], g[2] = T(4), r
            # g[2]/4 can round to zero before the second pivot restores it.
            @test hessian_metric_q2(H,g)/r ≈ T(65) rtol=4eps(T)
            @test hessian_transition_argument(u,sqrt(r),H,g) ≈ u/130 rtol=4eps(T)
            g[1], g[2] = u, zero(T)
            H[1,1] = H[2,2] = H[1,2] = H[2,1] = u
            @test_throws DomainError hessian_metric_q2(H,g)
            H[2,2] = prevfloat(u)
            @test_throws DomainError hessian_metric_q2(H,g)
            H[1,1] = nextfloat(u)
            det = (eps(T)/2) * (1-eps(T))
            @test hessian_metric_q2(H,g) ≈ H[2,2]/det rtol=4eps(T)
        end
    end

    # ac-b² = 1. The normalized determinant is subnormal in Float16.
    h = bivariate_transition_hessian(Float16(1861), Float16(1922), Float16(1985),
                                    Float16(1), Float16(-1); k=Float16(1))
    @test h.xi === Float16(inv(sqrt(1985.0)))
    @test h.eta === -Float16(inv(sqrt(1861.0)))
    @test_throws DomainError bivariate_transition_hessian(
        floatmax(Float16),Float16(0),Float16(1),floatmax(Float16),Float16(1); k=Float16(1),
    )

    r = floatmin(BigFloat)
    o = one(BigFloat)
    @test pec_wedge_apply_sh(o, o, o, o, r, o/16, Inf) == (4o, 4o)
    @test UTDKernels._cis_product(r, o/16, inv(4r)) ≈ cis(o/64) rtol=4eps(o)

    # Here the roundoff in a Cholesky pivot exceeds the pivot itself.
    a, c = nextfloat(1.), prevfloat(1.)
    H = [a 1.; 1. c]
    d = (eps()/2)*(1-eps())
    @test ForwardDiff.derivative(x -> hessian_metric_q2(H, [x, 0.]), 1.) ≈ 2c/d rtol=4eps()
    @test ForwardDiff.derivative(x -> hessian_metric_q2([x 1.; 1. c], [1., 0.]), a) ≈ -(c/d)^2 rtol=8eps()
end
