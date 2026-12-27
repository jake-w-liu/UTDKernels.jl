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
            mixed = ForwardDiff.derivative(t -> last(finite_edge_phase(Real[zero(T),t],g)), x)
            @test mixed ≈ T(slope) rtol=16eps(T)
        end
    end
end

@testset "Finite-edge coordinates with abstract element types" begin
    # A Float64 coordinate widens all stationary data, including when
    # the vector's declared element type is abstract. At r=1/32,
    # the unpromoted fourth phase derivative overflows Float16.
    for r in (1.0, 1/32)
        g = FiniteEdgeGeometry(Float16.((r,2r,-r/4,r/4))...)
        xs = Real[0.05r,0.45r]
        t = map(xs) do s
            a,b,x = BigFloat.((r,2r,s))
            Float64(sqrt(hypot(a,x+a/4) + hypot(b,x-a/4) - hypot(a+b,a/2)))
        end
        @test finite_edge_phase_coordinate(Float64.(xs), g) ≈ t rtol=8eps()
        @test finite_edge_phase_coordinate(xs, g) ≈ t rtol=8eps()
    end
    g = FiniteEdgeGeometry(1f0,2f0,-0.25f0,0.25f0)
    xs = Union{Float32,Float64}[0.05f0,0.45]
    @test finite_edge_phase_coordinate(xs, g) == finite_edge_phase_coordinate.(xs, Ref(g))
    d = ForwardDiff.derivative(x -> only(finite_edge_phase_coordinate(Real[x], g)), 0.05)
    @test d ≈ finite_edge_coordinate_derivative(0.05,g) rtol=8eps()
end

@testset "Finite-edge translated, mixed and axial geometry" begin
    for T in (Float32, Float64)
        # s₀ = m + 3/2 rounds to s, although all inputs are exact.
        m = ldexp(one(T), precision(T))
        s = m + 2
        p = 2/sqrt(big"5.0") - big"4.0"/5
        t = sqrt(sqrt(big"5.0") + 5 - sqrt(big"52.0"))
        for g in (FiniteEdgeGeometry(one(T), T(3), m, m+6),
                  FiniteEdgeGeometry(T(3), one(T), m+6, m))
            @test finite_edge_phase_coordinate(s, g) ≈ T(t) rtol=16eps(T)
            @test finite_edge_phase_derivative(s, g) ≈ T(p) rtol=16eps(T)
            @test finite_edge_coordinate_derivative(s, g) ≈ T(p/(2t)) rtol=16eps(T)
            @test ForwardDiff.derivative(x -> finite_edge_phase(x,g), s) ≈ T(p) rtol=16eps(T)
        end
        g = FiniteEdgeGeometry(one(T), one(T), zero(T), zero(T))
        z = T(1e9)
        slope(x) = ForwardDiff.derivative(y -> finite_edge_phase(y,g), x)
        curvature = T(2/hypot(BigFloat(z), 1)^3)
        @test ForwardDiff.derivative(slope, z) ≈ curvature rtol=8eps(T)
        @test ForwardDiff.derivative(x -> only(finite_edge_phase_derivative([x],g)), z) ≈ curvature rtol=8eps(T)
    end
    # The two representable Float64 neighbours straddle 1/3.
    g = FiniteEdgeGeometry(1f0, 2f0, 0f0, 1f0)
    for x in (1/3, nextfloat(1/3))
        t = setprecision(BigFloat, 256) do
            u = BigFloat(x)
            sign(3u-1)*sqrt(hypot(1,u) + hypot(2,u-1) - sqrt(big"10.0"))
        end
        @test only(finite_edge_phase_coordinate([x],g)) ≈ Float64(t) rtol=8eps()
    end
end

@testset "Inverse-phase coefficients on long grazing links" begin
    for T in (Float32, Float64), z in T[1e5,1e9]
        g = FiniteEdgeGeometry(one(T), one(T), -z, z)
        amp = FiniteEdgeAmplitude(one(T), zero(T), zero(T))
        h = finite_edge_transform_data(finite_edge_phase_data(g),amp)
        # Symmetry gives β=0, α=C^(3/2) and γ=(1−4z²)√C/8.
        r = hypot(one(BigFloat), BigFloat(z))
        @test h.G0 ≈ T(r*sqrt(r)) rtol=8eps(T)
        @test iszero(h.G1)
        @test h.G2 ≈ T(3*(1-4*BigFloat(z)^2)*sqrt(r)/8) rtol=16eps(T)
        @test finite_edge_endpoint_derivative(zero(T),one(T),g,amp) ≈
              Complex{T}(cis(-BigFloat(T(2r)))) rtol=8eps(T)
    end
end

@testset "Edges longer than the range of the fourth phase derivative" begin
    # All lengths times s and k over s multiply the integral by s. A power of
    # two keeps the data exact.
    for (T, s) in ((Float32, 2f0^46), (Float64, 2.0^350), (Float64, 2.0^480)),
        z in T[0.3, 0.9, 1, 4]
        geometry(u) = FiniteEdgeGeometry(u, T(1.4)*u, -T(0.2)*u, z*u)
        amplitude(u) = FiniteEdgeAmplitude(one(T), T(0.3)/u, -T(0.2)/u/u)
        field(u) = finite_edge_epm(-T(0.5)*u, T(0.7)*u, T(20)/u, geometry(u), amplitude(u))/u
        slope(u) = finite_edge_endpoint_derivative(T(0.7)*u, T(20)/u, geometry(u), amplitude(u))
        @test field(s) ≈ field(one(T)) rtol=64eps(T)
        @test slope(s) ≈ slope(one(T)) rtol=64eps(T)
    end
end

@testset "Mixed propagation derivatives use promoted distances" begin
    k, s, sp = 3.25, 1.75f0, 2.625f0
    soft(q, r) = first(pec_wedge_apply_sh(1, 1, 1, 1, q, r, sp))
    d(f,x) = complex(ForwardDiff.derivative(u -> real(f(u)), x),
                     ForwardDiff.derivative(u -> imag(f(u)), x))
    r, p = Float64(s), Float64(sp)
    field = sqrt(p/(r*(r+p))) * cis(-k*r)
    @test d(u -> soft(u,s), k) ≈ -im*r*field rtol=8eps()
    @test d(u -> soft(k,u), s) ≈ (-im*k - inv(2r) - inv(2(r+p)))*field rtol=8eps()
end

@testset "Joint finite-edge derivatives at grazing" begin
    for T in (Float32, Float64)
        z = T(1e9)
        v = T[0.4, 1, 1, -z, z]
        geometry(x) = FiniteEdgeGeometry(x[2], x[3], x[4], x[5])
        u, w = BigFloat(v[1])+z, BigFloat(v[1])-z
        slope = T(u/hypot(1,u) + w/hypot(1,w))
        for phase in (x -> finite_edge_phase(x[1],geometry(x)),
                      x -> only(finite_edge_phase([x[1]],geometry(x))))
            @test first(ForwardDiff.gradient(phase, v)) ≈ slope rtol=16eps(T)
        end
        stationary(x) = finite_edge_phase_data(geometry(x)).phi0
        @test ForwardDiff.gradient(stationary,v)[2] ≈ inv(hypot(one(T), z)) rtol=8eps(T)
        v = T[z, 1, 1, 0, 0]
        p(x) = finite_edge_phase_derivative(x[1],geometry(x))
        t(x) = finite_edge_phase_coordinate(x[1],geometry(x))
        r = hypot(one(BigFloat), BigFloat(z))
        @test ForwardDiff.gradient(p,v)[4] ≈ T(-inv(r^3)) rtol=8eps(T)
        @test ForwardDiff.gradient(t,v)[4] ≈ T(-z/(2r*sqrt(2r-2))) rtol=8eps(T)
    end
end

@testset "Finite-edge odd moments, nulls and endpoint derivatives" begin
    setprecision(BigFloat, 256) do
        for T in (Float32,Float64)
            a, b = one(T), nextfloat(one(T))
            cycle = T(2big(π)/(BigFloat(b)^2-1))
            for (x,y,k) in ((-a,b,T(0.17)), (-a,b,T(11)), (a,b,cycle),
                            (T(0.5),T(1.5),T(π)), (-T(1.25),T(1e-9),T(2.7)))
                l, r, w = BigFloat.((x,y,k))
                values = finite_edge_fresnel_moments(x,y,k)
                # One differentiated call supplies both endpoints and k.
                dual = ForwardDiff.Dual
                jets = finite_edge_fresnel_moments(
                    dual(x,a,zero(T),zero(T)), dual(y,zero(T),a,zero(T)),
                    dual(k,zero(T),zero(T),a))
                for n in 0:2
                    m = jets[n+1]
                    d(i) = complex(ForwardDiff.partials(real(m),i), ForwardDiff.partials(imag(m),i))
                    j, ej = quadgk(t -> t^n * cis(-w*t*t), l,r; rtol=big"1e-28",order=20)
                    dk, ek = quadgk(t -> -im*t^(n+2) * cis(-w*t*t), l,r; rtol=big"1e-28",order=20)
                    @test ej <= big"1e-26"*abs(j) && ek <= big"1e-26"*abs(dk)
                    @test values[n+1] ≈ Complex{T}(j) rtol=16eps(T)
                    @test d(1) ≈ Complex{T}(-l^n * cis(-w*l*l)) rtol=8eps(T)
                    @test d(2) ≈ Complex{T}(r^n * cis(-w*r*r)) rtol=8eps(T)
                    @test d(3) ≈ Complex{T}(dk) rtol=32eps(T)
                end
            end
            # The second derivative integrates -t⁴, even for very small k.
            x, k = T(1e-4), T(1e-6)
            f(u) = first(finite_edge_fresnel_moments(-x,x,u))
            dd(g) = ForwardDiff.derivative(u -> ForwardDiff.derivative(g,u), k)
            ref = first(quadgk(t -> -t^4*cis(-BigFloat(k)*t^2), -BigFloat(x), BigFloat(x)))
            @test complex(dd(real ∘ f), dd(imag ∘ f)) ≈ Complex{T}(ref) rtol=16eps(T)
            # The denominator 2k overflows, though J₁ is representable.
            wave = BigFloat(floatmax(T))
            ref1 = (cis(-wave)-cis(-4wave))/(2im*wave)
            @test finite_edge_fresnel_moments(a,2a,floatmax(T))[2] ≈ Complex{T}(ref1) atol=2nextfloat(zero(T))
            s(u) = last(finite_edge_fresnel_cs(u))
            ds(u) = ForwardDiff.derivative(s,u)
            tiny = nextfloat(zero(T))
            @test ds(sqrt(tiny)) == T(sinpi(BigFloat(sqrt(tiny))^2/2))
            @test ForwardDiff.derivative(ds,tiny) == T(big(π)*tiny)
        end
    end
    g = FiniteEdgeGeometry(1.,1.,0.,0.)
    amp = FiniteEdgeAmplitude(1.,0.,0.)
    for k in (345678,1800f0)
        x = 3.23
        @test finite_edge_endpoint_derivative(x,k,g,amp) ≈
              finite_edge_endpoint_derivative(x,Float64(k),g,amp) rtol=8eps(Float64)
    end
end

@testset "Moving a grazing finite edge" begin
    for T in (Float32, Float64)
        o, n, z = one(T), zero(T), T(1e9)
        h = o/2
        amp = FiniteEdgeAmplitude(o,n,n)
        # On this symmetric segment the two radial derivatives agree.
        # Vary both ranges in an independent integral and divide by two.
        ref = setprecision(BigFloat, 384) do
            q = BigFloat(z)
            function field(rho)
                r = hypot(rho,q)
                t = sqrt(hypot(rho,q+h)+hypot(rho,q-h)-2r)
                g0 = r*sqrt(r)/rho
                g2 = 3g0*(rho^2-4q^2)/(8r*rho^2)
                j, err = quadgk(u -> (g0+g2*u^2)*cis(-u^2), -t, t; rtol=big"1e-60")
                @test err <= big"1e-58"
                # Keep the same represented centre as the native carrier.
                j*cis(-(2q+2(r-hypot(1,q))))
            end
            d = big"1e-20"
            (field(1+d)-field(1-d))/(4d)
        end
        # Radial motion, rigid translation, and their sum in one call.
        dr = ForwardDiff.Dual(n,o,n,o)
        dx = ForwardDiff.Dual(n,n,o,o)
        g = FiniteEdgeGeometry(o+dr,o,-z+dx,z+dx)
        y = finite_edge_epm(-h+dx,h+dx,o,g,amp)
        dy(j) = complex(ForwardDiff.partials(real(y),j),ForwardDiff.partials(imag(y),j))
        @test dy(1) ≈ Complex{T}(ref) rtol=8eps(T)
        @test iszero(dy(2))
        @test dy(3) == dy(1)
    end
end

@testset "Short physical segments away from the stationary point" begin
    setprecision(BigFloat,256) do
        for T in (Float32,Float64), h in T[-32,32]
            a, k, r = zero(T), T(2), T(1024)
            g = FiniteEdgeGeometry(r,r,-h,-h)
            amp = FiniteEdgeAmplitude(one(T),T(1/128),zero(T))
            # The exact inverse is s+h=t*sqrt(r+t²/4). Compose its
            # derivative with 1+(s+h)/128 through quadratic order.
            function integrands(x)
                u = x+h
                R = hypot(BigFloat(r), u)
                t = sign(u)*sqrt(2*(R-r))
                G = 32 + 8t + 3t^2/256
                field = G*cis(-2k*R)
                return field*(u/(R*t)), field
            end
            for b in (8eps(T), T(3.2e-5))
                l, u = BigFloat(a), BigFloat(b)
                ref, err = quadgk(x -> first(integrands(x)), l,u; rtol=big"1e-42")
                @test err <= big"1e-40"*abs(ref)
                motion, parameter = integrands(u) .- integrands(l)
                value = finite_edge_epm(a,b,k,g,amp)
                @test value ≈ Complex{T}(ref) rtol=16eps(T)
                @test finite_edge_epm(b,a,k,g,amp) == -value
                y = ForwardDiff.derivative(x -> finite_edge_epm(a+x,b+x,k,g,amp), a)
                @test y ≈ Complex{T}(motion) rtol=32eps(T)
                z = finite_edge_parameter_derivative(a,b,k,g,amp,(a,a,a),a,one(T),one(T))
                @test z ≈ Complex{T}(parameter) rtol=32eps(T)
            end
        end
    end
end

@testset "Radial and axial finite-edge phase curvature" begin
    for T in (Float32,Float64), (u,v) in ((-1e9,1e9), (-1e-9,1e-9), (-1e9,1.), (-1.,1e9))
        x = T[0,1,1,u,v]
        geometry(y) = FiniteEdgeGeometry(y[2],y[3],y[4],y[5])
        phase(y) = finite_edge_phase(y[1],geometry(y))
        observer(y) = finite_edge_phase_observer_derivative(y[1],geometry(y))
        array(y) = only(finite_edge_phase_observer_derivative([y[1]],geometry(y)))
        # For one range the Hessian is the outer product of the
        # perpendicular direction divided by range. Assemble both legs.
        a,b = BigFloat.(x[4:5])
        p,q = [1,a,0,-1,0], [1,0,b,0,-1]
        reference = T.(p*p'/hypot(1,a)^3 + q*q'/hypot(1,b)^3)
        H = ForwardDiff.hessian(phase,x)
        @test all(isapprox.(H,reference;rtol=8eps(T)))
        @test all(isapprox.(ForwardDiff.gradient(observer,x),reference[5,:];rtol=8eps(T)))
        @test ForwardDiff.gradient(array,x) == ForwardDiff.gradient(observer,x)
        g = geometry(x)
        @test ForwardDiff.derivative(z -> only(finite_edge_phase_observer_derivative([z],g)),x[1]) ≈
            reference[5,1] rtol=8eps(T)
    end
end

@testset "Leg and stationary range Hessians" begin
    for T in (Float32,Float64), z in T[1,1e-9,1e9]
        o, n = one(T), zero(T)
        geometry(x) = FiniteEdgeGeometry(o,x[1],-z,x[2])
        leg(x) = last(finite_edge_distances(n,geometry(x)))
        row(x) = only(last(finite_edge_distances([n],geometry(x))))
        centre(x) = finite_edge_phase_data(geometry(x)).phi0
        # Both legs are parallel to their stationary directions and
        # Φ₀ has twice the length of one leg. Its Hessian is half as large.
        x = T[o,z]
        h = BigFloat(z)
        H = T.([h*h -h; -h 1]/hypot(1,h)^3)
        @test all(isapprox.(ForwardDiff.hessian(leg,x),H;rtol=8eps(T)))
        @test ForwardDiff.hessian(row,x) == ForwardDiff.hessian(leg,x)
        @test all(isapprox.(2 * ForwardDiff.hessian(centre,x),H;rtol=8eps(T)))
        tilt(q) = finite_edge_phase_data(FiniteEdgeGeometry(o,o,-q,q)).c
        @test ForwardDiff.derivative(q -> ForwardDiff.derivative(tilt,q),z) ≈ H[2,2] rtol=8eps(T)
    end
end

@testset "Signed coordinate curvature near the stationary point" begin
    for T in (Float32,Float64), z in T[1e5,1e9], x in T[-0.125,0.125]
        g = FiniteEdgeGeometry(one(T),one(T),-z,z)
        # t²=Φ−Φ₀ gives 2tt″=Φ″−2(t′)² away from zero.
        reference = setprecision(BigFloat,384) do
            q,u = BigFloat(z),BigFloat(x)
            r,p = hypot(1,u+q),hypot(1,u-q)
            t = sign(u)*sqrt(r+p-2hypot(1,q))
            d = ((u+q)/r+(u-q)/p)/(2t)
            (inv(r^3)+inv(p^3)-2d^2)/(2t)
        end
        slope(u) = ForwardDiff.derivative(s -> finite_edge_phase_coordinate(s,g),u)
        @test ForwardDiff.derivative(slope,x) ≈ T(reference) rtol=16eps(T)
        @test ForwardDiff.derivative(s -> finite_edge_coordinate_derivative(s,g),x) ≈
            T(reference) rtol=16eps(T)
    end
end

@testset "Stationary partials and the inner coordinate boundary" begin
    for T in (Float32,Float64), q in T[0,1,1e5,1e9]
        g = FiniteEdgeGeometry(one(T), T(2), -q, 2q)
        t(s) = finite_edge_phase_coordinate(s,g)
        # Here s₀ = 0 and dt at s₀ is t′(ds−ds₀).
        p = BigFloat(q)
        slope = sqrt(3/(4hypot(1,p)^3))
        v = T[0,1,2,-q,2q]
        active(x) = finite_edge_phase_coordinate(x[1],FiniteEdgeGeometry(x[2],x[3],x[4],x[5]))
        expected = T.(slope .* [1,-2p/3,p/3,-big"2.0"/3,-big"1.0"/3])
        @test all(isapprox.(ForwardDiff.gradient(active,v),expected;rtol=12eps(T)))
        limit = hypot(one(T),q)/4
        for s in (prevfloat(limit),limit,nextfloat(limit))
            u = BigFloat(s)
            r,h = hypot(1,u+p),hypot(2,u-2p)
            ref = sqrt(r+h-3hypot(1,p))
            d = ((u+p)/r+(u-2p)/h)/(2ref)
            @test t(s) ≈ T(ref) rtol=8eps(T)
            @test finite_edge_coordinate_derivative(s,g) ≈ T(d) rtol=8eps(T)
        end
    end
end

@testset "Adjacent endpoints at a sub-grid stationary point" begin
    # The two remote axial positions have a common offset of -64.
    # Their weighted mean is exact, although the short step from it
    # disappears when either range is formed in single precision.
    for f in (1f0, 2f0^-27)
        g = FiniteEdgeGeometry(1.375f0,2.125f0,-1375000064f0*f,2124999936f0*f)
        z = -64f0*f
        @test finite_edge_phase_data(g).s0 == z
        amp = FiniteEdgeAmplitude(1f0,0f0,0f0)
        for b in (nextfloat(z),prevfloat(z))
            @test UTDKernels._finite_edge_offset(b,g) == b-z
            @test ForwardDiff.derivative(x -> UTDKernels._finite_edge_offset(x,g),b) == 1f0
            # Across one step at stationarity the phase change is quadratic.
            field = finite_edge_epm(z,b,1f0,g,amp)
            @test abs(field) ≈ abs(b-z) rtol=4eps(Float32)
            @test finite_edge_epm(b,z,1f0,g,amp) == -field
        end
    end
end

@testset "Inverse phase with unequal, very long transverse ranges" begin
    # Solve the constant-path ellipse at Φ=Φ₀+t² independently of
    # the phase derivatives. Compare at unit length, then change units.
    function inverse_reference(b,h)
        setprecision(BigFloat,384) do
            p,z = BigFloat(b),BigFloat(h)
            center = z/(1+p)
            function s(t)
                R = hypot(1+p,z)+t*t
                w = (R-z)*(R+z)
                u = (w+1-p*p)/2
                (z*u + sign(t)*R*sqrt(u*u-w))/w
            end
            t = BigFloat(2)^(-40)
            A(v) = (s(v)-s(-v))/(2v)
            beta = (s(t)+s(-t)-2center)/(2t*t)
            gamma = 4(A(t)-A(t/2))/(3t*t)
            return A(t),beta,gamma
        end
    end
    for (b,z) in ((2,3),(0.5,-2),(1,1),(1,-2),(8,-3))
        ref = inverse_reference(b,z)
        for (T,powers) in ((Float16,(0,10,12)), (Float32,(0,42,63,73,78,112)),
                           (Float64,(0,340,511,536,540,900))), n in powers
            r = ldexp(one(T), n)
            g = FiniteEdgeGeometry(r,T(b)*r,zero(T),T(z)*r)
            d = finite_edge_phase_data(g)
            amp = FiniteEdgeAmplitude(one(T),zero(T),zero(T))
            c = finite_edge_transform_data(d,amp)
            @test c.alpha/sqrt(r) ≈ T(ref[1]) rtol=16eps(T)
            @test c.beta ≈ T(ref[2]) rtol=16eps(T) atol=eps(T)
            @test c.gamma*sqrt(r) ≈ T(ref[3]) rtol=16eps(T) atol=eps(T)
            @test c.G1 ≈ T(2ref[2]) rtol=16eps(T) atol=eps(T)
            @test c.G2*sqrt(r) ≈ T(3ref[3]) rtol=16eps(T) atol=eps(T)
        end
    end
    g = FiniteEdgeGeometry(1.,2.,0.,3.)
    d = finite_edge_phase_data(g)
    fields = (d.q,d.c,d.s0,d.phi0,d.phi2,d.phi3,d.phi4)
    amp = FiniteEdgeAmplitude(1.,0.,0.)
    for legacy in (FiniteEdgePhaseData(fields...),FiniteEdgePhaseData{Float64}(fields...))
        @test finite_edge_transform_data(legacy,amp).beta ≈ sqrt(2)/3 rtol=8eps()
    end
    # When one range dominates, the quotient p/(1+p) rounds to one,
    # but its derivative with respect to p remains representable.
    for (T,power) in ((Float32,27),(Float64,65))
        p = ldexp(one(T),power)
        for flip in (false,true)
            function leading(x)
                a,b = flip ? (x,one(T)) : (one(T),x)
                g = FiniteEdgeGeometry(a,b,zero(T),zero(T))
                return finite_edge_transform_data(finite_edge_phase_data(g),amp).alpha
            end
            x = BigFloat(p)
            reference = sqrt(2x/(1+x))/(2x*(1+x))
            @test ForwardDiff.derivative(leading,p) ≈ T(reference) rtol=8eps(T)
        end
    end
end

@testset "Finite-edge fields and derivatives under a change of units" begin
    for (T,powers) in ((Float32,(39,63,76,112)), (Float64,(300,511,540,900)))
        o,n = one(T),zero(T)
        amp = FiniteEdgeAmplitude(o,n,n)
        data(r,x) = finite_edge_phase_data(FiniteEdgeGeometry(r,r*x,n,3r))
        beta(r,x) = finite_edge_transform_data(data(r,x),amp).beta
        g(r) = FiniteEdgeGeometry(r,2r,n,3r)
        for power in powers
            r = ldexp(o,power)
            # Equal ranges have β=0 and a nonzero radial derivative.
            for x in (o,2o)
                @test ForwardDiff.derivative(p->beta(r,p),x) ≈
                    ForwardDiff.derivative(p->beta(o,p),x) rtol=32eps(T)
            end
            if power <= (T === Float32 ? 76 : 540)
                gamma(s,x) = finite_edge_transform_data(
                    finite_edge_phase_data(FiniteEdgeGeometry(s,x,n,3s)),amp).gamma
                @test ForwardDiff.derivative(p->gamma(r,p),2r)*r*sqrt(r) ≈
                    ForwardDiff.derivative(p->gamma(o,p),2o) rtol=32eps(T)
            end
            # The second derivative of the stationary point is finite
            # even when an unscaled quotient-rule numerator overflows.
            axis(p) = finite_edge_phase_data(FiniteEdgeGeometry(r,r*p,n,-3r)).s0
            slope(p) = ForwardDiff.derivative(axis,p)
            @test ForwardDiff.derivative(slope,T(1/8))/r ≈ T(-6/(1+1/8)^3) rtol=16eps(T)
            @test finite_edge_stationary_phase(2/r,g(r),o)/r ≈
                  finite_edge_stationary_phase(2o,g(o),o) rtol=16eps(T)
            @test finite_edge_endpoint_derivative(2r,2/r,g(r),amp) ≈
                  finite_edge_endpoint_derivative(2o,2o,g(o),amp) rtol=32eps(T)
            for order in 0:2
                field(s) = finite_edge_epm(s/2,2s,2/s,g(s),amp;order)/s
                @test field(r) ≈ field(o) rtol=32eps(T)
                # A known variation dA=A makes dI=I, including order two.
                c = finite_edge_transform_data(data(r,2o),amp)
                dp = finite_edge_parameter_derivative(r/2,2r,2/r,g(r),amp,
                    (c.G0,c.G1,c.G2),n,n,n;order)
                @test dp/r ≈ field(o) rtol=32eps(T)
            end
            # A local segment exercises t near stationarity. Seed a
            # physical displacement so the final answer is independent of r.
            local_field(s,p) = finite_edge_epm(17s/16,5s/4,2/s,
                FiniteEdgeGeometry(s,p,n,3s),amp)
            @test ForwardDiff.derivative(p->local_field(r,p),2r) ≈
                  ForwardDiff.derivative(p->local_field(o,p),2o) rtol=64eps(T)
        end
    end
end

@testset "Short intervals with large, unequal moment scales" begin
    for (T,powers) in ((Float32,(61,62,76,112)),(Float64,(509,510,540,680,720,900)))
        o,n=one(T),zero(T)
        for power in powers
            r=ldexp(o,power)
            k=inv(r)
            g=FiniteEdgeGeometry(r,r,n,n)
            for (d1,d2) in ((o,n),(n,o)), b in (o/2,o)
                amp=FiniteEdgeAmplitude(o,d1,d2)
                ref=cis(T(-2))*(b+d1*b^2/2+d2*b^3/6)
                @test finite_edge_epm(n,b,k,g,amp) ≈ ref rtol=12eps(T)
                endpoint=cis(T(-2))*(o+d1*b+d2*b^2/2)
                @test finite_edge_endpoint_derivative(b,k,g,amp) ≈ endpoint rtol=12eps(T)
                if power == last(powers) && b==o
                    @test ForwardDiff.derivative(v->finite_edge_epm(n,v,k,g,amp),b) ≈ endpoint rtol=12eps(T)
                    db=finite_edge_coordinate_derivative(b,g)
                    @test finite_edge_parameter_derivative(n,b,k,g,amp,(n,n,n),n,n,db) ≈ endpoint rtol=12eps(T)
                end
            end
        end
    end
end

@testset "Rapid phase oscillations on a short finite edge" begin
    # For equal ranges r and k=hr the residual phase is hs²+O(h/r²).
    # Keep the (much larger) constant phase in the comparison.
    for h in (10,100)
        ref,err = quadgk(s -> (1+s^2/2)*cis(-h*s^2),BigFloat(0),BigFloat(1);rtol=big"1e-32")
        @test err <= big"1e-30"*abs(ref)
        for (T,p) in ((Float32,103),(Float64,720))
            o,n = one(T),zero(T)
            r = ldexp(o,p)
            k = T(h)*r
            g = FiniteEdgeGeometry(r,r,n,n)
            amp = FiniteEdgeAmplitude(o,n,o)
            carrier = cis(-2BigFloat(k)*r)
            @test finite_edge_epm(n,o,k,g,amp) ≈ Complex{T}(carrier*ref) rtol=12eps(T)
        end
    end
end

@testset "Finite-edge stationary derivatives with small curvature" begin
    # For equal transverse ranges and zero offsets dt/ds at zero is
    # r^(-1/2). Its derivative can remain normal after dΦ₂/dr vanishes.
    for (T,p) in ((Float16,13),(Float32,76),(Float64,540))
        r = ldexp(one(T),p)
        n = zero(T)
        scene(a) = FiniteEdgeGeometry(a,a,n,n)
        slope(a) = finite_edge_coordinate_derivative(n,scene(a))
        via_ad(a) = ForwardDiff.derivative(x -> finite_edge_phase_coordinate(x,scene(a)),n)
        expected = T(-big"0.5"/sqrt(BigFloat(r))^3)
        @test !iszero(expected)
        @test ForwardDiff.derivative(slope,r) ≈ expected rtol=8eps(T)
        @test ForwardDiff.derivative(via_ad,r) ≈ expected rtol=8eps(T)
    end

    # A positive subnormal Φ₂ can round to zero when divided by two.
    for h in (24,28,30,31)
        g = FiniteEdgeGeometry(Float16(1024),Float16(1024),Float16(-1024h),Float16(1024h))
        r,z = BigFloat(1024),BigFloat(1024h)
        @test finite_edge_coordinate_derivative(Float16(0),g) ≈
              Float16(r/hypot(r,z)^(3//2)) rtol=4eps(Float16)
        for s in Float16[0.5,1,2]
            x = BigFloat(s)
            a,b = hypot(r,x+z),hypot(r,x-z)
            t = sqrt(a+b-2hypot(r,z))
            local_slope = ((x+z)/a + (x-z)/b)/(2t)
            @test finite_edge_phase_coordinate(s,g) ≈ Float16(t) rtol=4eps(Float16)
            @test finite_edge_coordinate_derivative(s,g) ≈ Float16(local_slope) rtol=4eps(Float16)
        end
    end
end

@testset "Finite-edge displacements and sums at large radii" begin
    for (T,p) in ((Float16,9),(Float32,68),(Float64,525))
        # The two opposite axial directions cancel exactly. Products
        # forming their weighted mean need not fit in the original type.
        r = ldexp(one(T),p)
        n = zero(T)
        for (a,b) in ((r,5r),(2r,3r),(5r,r))
            g = FiniteEdgeGeometry(a,b,-a,b)
            @test iszero(finite_edge_phase_data(g).s0)
            @test iszero(finite_edge_phase_coordinate(n,g))
            @test iszero(finite_edge_phase_derivative(n,g))
        end

        # Both legs fit but the longer leg plus its projection does not.
        scale = ldexp(one(T),exponent(floatmax(T))-1)
        ratio = T(2.5)
        geometry(b) = FiniteEdgeGeometry(scale,b,n,n)
        g = geometry(ratio*scale)
        for h in (T(0.375),T(0.5),one(T))
            x = h*scale
            a,b = BigFloat(h),BigFloat(ratio)
            v,w = hypot(1,a),hypot(b,a)
            t = sqrt(v+w-1-b)
            ds = a*(inv(v)+inv(w))/(2t)
            db = (b/w-1)/(2t)
            radial = ForwardDiff.derivative(y -> finite_edge_phase_coordinate(x,geometry(y)),
                                            ratio*scale)
            @test finite_edge_phase_coordinate(x,g)/sqrt(scale) ≈ T(t) rtol=10eps(T)
            @test finite_edge_coordinate_derivative(x,g)*sqrt(scale) ≈ T(ds) rtol=10eps(T)
            @test radial*sqrt(scale) ≈ T(db) rtol=10eps(T)
        end

        # A short segment with one remote leg tends to its endpoint
        # integrand, including when the divided difference needs scaling.
        mixed = FiniteEdgeGeometry(one(T),ratio*scale,n,n)
        amp = FiniteEdgeAmplitude(one(T),n,n)
        for x in T[0.5,1,4]
            y = nextfloat(x)
            value = finite_edge_epm(x,y,inv(scale),mixed,amp)/(y-x)
            @test value ≈ finite_edge_endpoint_derivative(x,inv(scale),mixed,amp) rtol=8eps(T)
        end
    end
end
