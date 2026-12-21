using Test, UTDKernels, ForwardDiff, QuadGK

@testset "Fresnel values and jets near the origin" begin
    sine_integral(x) = last(finite_edge_fresnel_cs(x))
    sine_first(x) = ForwardDiff.derivative(sine_integral, x)
    sine_second(x) = ForwardDiff.derivative(sine_first, x)
    @test ForwardDiff.derivative(sine_second, 0.0) ≈ π
    for T in (Float32, Float64, BigFloat), raw in (-0.25, -1e-8, 1e-16, 0.25)
        setprecision(BigFloat, 192) do
            x = T(raw)
            C, S = finite_edge_fresnel_cs(x)
            point = BigFloat(x)
            expected_c, _ = quadgk(t -> cospi(t^2/2), zero(point), point; rtol=big"1e-48")
            expected_s, _ = quadgk(t -> sinpi(t^2/2), zero(point), point; rtol=big"1e-48")
            tolerance = T === BigFloat ? big"1e-45" : 8eps(T)
            @test C isa T && S isa T
            @test C ≈ T(expected_c) rtol=tolerance
            @test S ≈ T(expected_s) rtol=tolerance
        end
    end
    @test finite_edge_fresnel_cs(1e200) == (0.5, 0.5)
end

@testset "Finite-edge moments on short or low-phase intervals" begin
    for (a,b,k) in ((0.1,0.7,1e-4), (0.1,0.7,1e-8), (0.1,0.7,1e-12),
                    (-1e-8,2e-8,200.0), (1.0,nextfloat(1.0),30.0),
                    (1.0,1.00000001,300.0), (1.434,nextfloat(1.434),1e14), (-0.25,0.25,0.4),
                    (0.1f0,0.7f0,1f-6), (1f0,nextfloat(1f0),30f0))
        actual = finite_edge_fresnel_moments(a,b,k)
        reversed = finite_edge_fresnel_moments(b,a,k)
        expected = setprecision(BigFloat, 256) do
            low, high, wave = BigFloat.((a,b,k))
            ntuple(3) do j
                j == 2 && low == -high && return zero(Complex{BigFloat})
                return first(quadgk(t -> t^(j-1)*cis(-wave*t^2), low, high;
                                    rtol=big"1e-55", atol=big"1e-75"))
            end
        end
        for j in eachindex(actual)
            @test actual[j] isa Complex{typeof(k)}
            @test actual[j] ≈ expected[j] rtol=16eps(typeof(k))
            @test reversed[j] ≈ -expected[j] rtol=16eps(typeof(k))
        end
    end
    for (a,b,k) in ((0.2,0.2,0.05), (0.2,0.6,0.05), (1.434,nextfloat(1.434),1e14))
        for order in 0:2
            moments(x) = finite_edge_fresnel_moments(a,x,k)[order+1]
            derivative = complex(ForwardDiff.derivative(x -> real(moments(x)), b),
                                 ForwardDiff.derivative(x -> imag(moments(x)), b))
            expected = setprecision(BigFloat, 192) do
                t = BigFloat(b)
                ComplexF64(t^order * cis(-BigFloat(k)*t^2))
            end
            @test derivative ≈ expected rtol=16eps(Float64)
        end
    end
end

@testset "Finite-edge coordinates near the stationary point and at grazing" begin
    setprecision(BigFloat, 256) do
        for T in (Float32, Float64)
            for (rho, axial, offset) in ((1, 0, 1e-4), (300, 0, 0.03),
                                         (1, 1e5, 0.4), (1, 1e9, 0.4))
                g = FiniteEdgeGeometry(T(rho), T(rho), -T(axial), T(axial))
                x = T(offset)
                a, z, u = BigFloat.((T(rho), T(axial), x))
                # Independent direct paths and their axial derivatives.
                rs, rp = hypot(a, u+z), hypot(a, u-z)
                t = sqrt(rs + rp - 2hypot(a, z))
                slope = ((u+z)/rs + (u-z)/rp) / (2t)
                for s in (-x, x)
                    for threshold in (0, 1e-5, 1)
                        y = finite_edge_phase_coordinate(s, g; cancellation_threshold=threshold)
                        @test y isa T
                        @test y ≈ sign(s)*T(t) rtol=8eps(T)
                    end
                    @test finite_edge_coordinate_derivative(s, g) ≈ T(slope) rtol=8eps(T)
                    grad = ForwardDiff.derivative(v -> finite_edge_phase_coordinate(v, g), s)
                    @test grad ≈ T(slope) rtol=16eps(T)
                end
            end
        end
    end
end

@testset "Fresnel phase reduction and derivative at many turns" begin
    setprecision(BigFloat, 256) do
        for z in (4096f0, 100000.375f0, 2.0^27, 1e7+0.3)
            T = typeof(z)
            x = BigFloat(z)
            carrier = cispi(x*x/2)
            # Three integrations by parts in the tail leave a remainder
            # at most 3/(π³x⁵), below one ulp for these arguments.
            v = inv(im*big(π)*x*x)
            ref = (1+im)/2 + carrier/(im*big(π)*x) * (1 + v + 3v^2)
            for s in (z, -z)
                @test complex(finite_edge_fresnel_cs(s)...) ≈ sign(s)*Complex{T}(ref) atol=4eps(T)
                dc = ForwardDiff.derivative(u -> first(finite_edge_fresnel_cs(u)), s)
                ds = ForwardDiff.derivative(u -> last(finite_edge_fresnel_cs(u)), s)
                @test complex(dc, ds) ≈ Complex{T}(carrier) atol=8eps(T)
            end
        end
    end
end

@testset "Finite-edge moments away from the origin" begin
    setprecision(BigFloat, 256) do
        for (a,b,k) in ((3173.31f0, nextfloat(3173.31f0), 1.37f0),
                        (82000000.23, nextfloat(82000000.23), 1.37),
                        (10f0, 10.0001f0, 1200f0), (10.0, 10.0001, 1200.0),
                        (-0.09, 0.12, 91.0), (0.0, 0.25, 40.0))
            T = typeof(k)
            lo, hi, wave = BigFloat.((a,b,k))
            direct = finite_edge_fresnel_moments(a,b,k)
            reflected = finite_edge_fresnel_moments(-b,-a,k)
            for n in 0:2
                expected, err = quadgk(t -> t^n * cis(-wave*t*t), lo, hi;
                                        rtol=big"1e-35", order=16)
                @test err <= big"1e-33" * abs(expected)
                @test direct[n+1] ≈ Complex{T}(expected) rtol=16eps(T)
                @test reflected[n+1] ≈ (-1)^n*Complex{T}(expected) rtol=16eps(T)
                moment(x) = finite_edge_fresnel_moments(a,x,k)[n+1]
                derivative = complex(ForwardDiff.derivative(x -> real(moment(x)), b),
                                     ForwardDiff.derivative(x -> imag(moment(x)), b))
                @test derivative ≈ Complex{T}(hi^n * cis(-wave*hi^2)) rtol=32eps(T)
            end
        end
    end
end

@testset "Finite-edge propagation preserves the stationary phase shift" begin
    for T in (Float32, Float64)
        k = ldexp(one(T), precision(T)+2)
        g = FiniteEdgeGeometry(T(0.75), T(2.625), zero(T), zero(T))
        # Exact stationary range 27/8. Here a change of π/4 in the
        # phase is smaller than the spacing of adjacent carrier phases.
        ref = setprecision(BigFloat, 256) do
            h = inv(big"0.75") + inv(big"2.625")
            cis(-BigFloat(k)*27/8 - big(π)/4) * sqrt(2big(π)/(k*h))
        end
        @test finite_edge_stationary_phase(k,g,one(T)) ≈ Complex{T}(ref) rtol=8eps(T)
    end
end

@testset "Finite-edge source reversal and grazing slopes" begin
    for T in (Float32,Float64)
        # The stationary point is -m/(m+1), even though m+1 rounds to m.
        m = ldexp(one(T), precision(T)+1)
        fwd = FiniteEdgeGeometry(m, one(T), -m, zero(T))
        rev = FiniteEdgeGeometry(one(T), m, zero(T), -m)
        for g in (fwd,rev)
            @test finite_edge_phase_data(g).s0 ≈ -one(T) rtol=eps(T)
            expected = setprecision(BigFloat, 256) do
                r = BigFloat(m)
                sqrt(hypot(r,r) + 1 - hypot(r+1,r))
            end
            @test finite_edge_phase_coordinate(zero(T), g) ≈ T(expected) rtol=8eps(T)
        end

        for raw in ((1,1,-1e9,1e9), (1,2,-10000,20000))
            g = FiniteEdgeGeometry(T.(raw)...)
            x = T(0.4)
            slope = setprecision(BigFloat, 256) do
                a,b,z,w = BigFloat.(raw)
                u,v = BigFloat(x)-z, BigFloat(x)-w
                u/hypot(a,u) + v/hypot(b,v)
            end
            @test finite_edge_phase_derivative(x,g) ≈ T(slope) rtol=16eps(T)
            @test only(finite_edge_phase_derivative([x],g)) ≈ T(slope) rtol=16eps(T)
            @test ForwardDiff.derivative(t -> finite_edge_phase(t,g), x) ≈ T(slope) rtol=16eps(T)
            grad = ForwardDiff.derivative(t -> only(finite_edge_phase([t],g)), x)
            @test grad ≈ T(slope) rtol=16eps(T)
        end
    end
end
