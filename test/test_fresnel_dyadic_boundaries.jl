using Test
using UTDKernels
using ForwardDiff

@testset "Fresnel reflection at material and angular limits" begin
    function reference(psi, epsilon)
        setprecision(BigFloat, 384) do
            angle = big(psi)
            if psi isa Real
                halfpi = oftype(float(psi), π) / 2
                if abs(psi) == halfpi || abs(psi) == 3halfpi
                    angle = round(Int, psi / halfpi) * big(π) / 2
                end
            end
            s, c = sincos(angle)
            material = Complex{BigFloat}(epsilon)
            radicand = material - c^2
            root = isreal(radicand) && real(radicand) < 0 ?
                   -im * sqrt(-real(radicand)) : sqrt(radicand)
            return ((s - root) / (s + root),
                    (material * s - root) / (material * s + root))
        end
    end

    for T in (Float32, Float64), angle in T.((0.55, π / 4, π / 2, 2.6)),
        epsilon in (prevfloat(one(T)), nextfloat(one(T)), complex(one(T), -eps(T)),
                    one(T) - T(1e-4))
        expected = reference(angle, epsilon)
        for (i, coefficient) in enumerate((fresnel_te, fresnel_tm))
            @test coefficient(angle, epsilon) ≈ Complex{T}(expected[i]) rtol=16eps(T) atol=0
        end
    end

    for (angle, epsilon) in ((0.23, UInt(0)), (0.51, typemin(Int)), (0.23, complex(UInt(0))),
                             (0.41, 3.7 - 0.2im), (0.67, -3.1), (0.67, -3.1 + 1e-6im),
                             (1e16, 0.2), (1e18, 0.2), (1.2 + 0.1im, 2.3 - 0.2im))
        expected = reference(angle, epsilon)
        for (i, coefficient) in enumerate((fresnel_te, fresnel_tm))
            @test coefficient(angle, epsilon) ≈ ComplexF64(expected[i]) rtol=16eps() atol=0
        end
    end

    for epsilon in (0.6, 1.2, 4.0, 12.0)
        brewster = atan(inv(sqrt(epsilon)))
        for angle in (prevfloat(brewster), brewster, nextfloat(brewster))
            @test fresnel_tm(angle, epsilon) ≈ ComplexF64(last(reference(angle, epsilon))) rtol=16eps() atol=0
        end
    end

    for angle in (0.55, π / 4, π / 2)
        s = sin(big(angle))
        for (coefficient, derivative) in ((fresnel_te, -1 / (4s^2)),
                                          (fresnel_tm, -cos(2big(angle)) / (4s^2)))
            @test ForwardDiff.derivative(e -> real(coefficient(angle, e)), 1.0) ≈
                  Float64(derivative) rtol=12eps() atol=0
        end
    end
    @test fresnel_te(0.0, 1.0) == fresnel_tm(0.0, 1.0) == 0
    @test_throws DomainError fresnel_tm(π / 2, 0.0)
end

@testset "PEC dyadic phase and complex propagation range" begin
    function reference(D, E, k, s, sp)
        setprecision(BigFloat, 256) do
            b, p = big(s), big(sp)
            scale = isinf(sp) ? inv(sqrt(b)) : sqrt(p / (b * (b + p)))
            return ComplexF64(big(D) * big(E) * scale * exp(-im * big(k) * b))
        end
    end

    for (k, s, sp, D, E) in (
        (6.3, 2.7, Inf, 1.5 - 0.4im, -0.2 + 2.0im),
        (100000001.0, 100000001.0, Inf, 1.0, 1.0),
        (100000001.0 + 0im, 100000001.0, 2.0, 1.0, 1.0),
        (1e155, 1e155, Inf, 1.0, 1.0),
        (1.0 + 0im, 1e200, 1e-200, 1e200, 1e200),
        (1e-200 - 1e-200im, 1e200, 1e-200, 1e200, 1e200),
        (0.7 - 1000im, 1.0, Inf, 1e200, 1e200),
        (0.7 + 1000im, 1.0, Inf, 1e-200, 1e-200),
        (1.0 - 1e308im, 10.0, Inf, 1e200, 1e200),
    )
        es, eh = pec_wedge_apply_sh(D, -D, E, E, k, s, sp)
        expected = reference(D, E, k, s, sp)
        @test es ≈ expected rtol=16eps() atol=0
        @test eh ≈ -expected rtol=16eps() atol=0
    end

    k = s = 100000001.0
    val = reference(1.0, 1.0, k, s, Inf)
    for part in (real, imag)
        @test ForwardDiff.derivative(q -> part(first(pec_wedge_apply_sh(
            1.0, 1.0, 1.0, 1.0, q, s, Inf))), k) ≈ part(-im * s * val) rtol=16eps()
    end
    @test_throws DomainError pec_wedge_apply_sh(1., 1., 1., 1., 1 + 1e308im, 10., Inf)
    @test pec_wedge_apply_sh(0., 1., 1., 0., 1 + 1e308im, 10., Inf) == (0im, 0im)
end

@testset "Signed KP diagnostic coordinates at a represented boundary" begin
    for T in (Float32, Float64)
        w = Wedge(T(3π / 2))
        source = T(0.5)
        k = T(3.0)
        for delta in T.((0.0, -2.0^-10, 2.0^-10))
            phi = T(π) + source + delta
            report = wedge_transition_args(w, RayAngles(phi, source), k, T(2); tol=8eps(T))
            offset = big(phi) - big(source) - big(T(π))
            g = -sin(offset / 2)
            @test report.gj[2] ≈ T(g) rtol=4eps(T) atol=0
            @test report.Xj[2] ≈ T(2big(k) * T(2) * g^2) rtol=4eps(T) atol=0
            @test report.regime[2] == (iszero(g) ? :transition : g > 0 ? :lit : :shadow)
        end
    end

    w = Wedge(3π / 2)
    source = 0.5
    for delta in (0.0, 2.0^-25, -2.0^-22)
        phi = Float64(π) + source + delta
        for (k, L) in ((1e32, 1.0), (1e200, 1e120),
                        (1e200 - 2e199im, 1e120), (1e200, 1e120 + 1e119im))
            report = wedge_transition_args(w, RayAngles(phi, source), k, L)
            d = big(phi) - big(source) - big(Float64(π))
            oracle = 2big(k) * big(L) * sin(d / 2)^2
            @test report.Xj[2] ≈ convert(typeof(report.Xj[2]), oracle) rtol=8eps() atol=0
        end
    end
    @test wedge_transition_args(w, RayAngles(π + source, source), 3., Inf).Xj[2] == 0
    @test wedge_transition_args(w, RayAngles(π + source + 1e-4, source), 3. + 0im, Inf).Xj[2] ==
          complex(Inf, 0.)
    @test wedge_transition_args(w, RayAngles(π + source + 1e-4, source), 3. - 0.2im, Inf).Xj[2] ==
          complex(Inf, -Inf)
    @test ForwardDiff.derivative(p -> ForwardDiff.derivative(q -> wedge_transition_args(
        w, RayAngles(q, source), 3., 2.).Xj[2], p), π + source) ≈ 6.0
    @test all(iszero, wedge_transition_args(Wedge(2π), RayAngles(1.6π, 1.4π), 2., 3.).gj[3:4])
    output = mktemp() do _, io
        redirect_stdout(io) do
            inspect_kp_terms(w, RayAngles(π + source, source), 1e32, 1.0)
        end
        flush(io)
        seekstart(io)
        read(io, String)
    end
    term = only(filter(line -> startswith(line, "Term 2:"), split(output, '\n')))
    @test occursin("a=0.0, X=0.0, F=$(round(F_utd(0.0); digits=6))", term)
end
