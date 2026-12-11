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
