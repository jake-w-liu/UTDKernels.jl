using Test, UTDKernels, ForwardDiff
isdefined(@__MODULE__, :passive_wedge_oracle) ||
    include(joinpath(@__DIR__, "support", "passive_transition_oracle.jl"))

# Differentiate independently on each side of a pole. In high precision we
# can form the cotangent and the transition separately without losing the
# cancellation that the working-precision code has to perform analytically.
function pole_reference(n, phi, phip, k)
    setprecision(BigFloat, 384) do
        h = big"1e-20"
        field(t) = passive_wedge_oracle(big(π) * BigFloat(n), BigFloat(phi) + t,
                                        phip, k, 1; digits=105)
        lo, mid, hi = field(-h), field(0), field(h)
        return (hi .- lo) ./ (2h), (hi .+ lo .- 2 .* mid) ./ h^2
    end
end

function pole_sensitivities(wedge, phi, phip, k, component)
    value(t) = pec_wedge_DsDh(wedge, RayAngles(t, phip), k, one(phip))[component]
    slope(t) = ForwardDiff.derivative(value, t)
    return slope(phi), ForwardDiff.derivative(slope, phi)
end

@testset "PEC angular derivatives on the two sides of a reflection pole" begin
    for T in (Float32, Float64)
        phip = T(3π/8)
        offset = T === Float32 ? T(8e-4) : T(1e-7)
        tol = T === Float32 ? 32eps(T) : 256eps(T)
        for n in (T(0.75), T(1.25)), side in (-1, 1), k in (T(10), complex(T(10), T(-0.2)))
            phi = (2n - 1) * T(π) - phip + side * offset
            expected = pole_reference(n, phi, phip, k)
            w = Wedge(n * T(π))
            for i in 1:2
                actual = pole_sensitivities(w, phi, phip, k, i)
                for order in 1:2
                    @test actual[order] ≈ expected[order][i] atol=tol rtol=tol
                end
            end
        end
    end
end

function check_pec_storage(w, a, k, L)
    single = @inferred pec_wedge_DsDh(w, a, k, L)
    faces = @inferred pec_wedge_DsDh(w, a, k, L, 2L, 3L)
    @test single isa Tuple{ComplexF64, ComplexF64}
    @test faces isa Tuple{ComplexF64, ComplexF64}
    @test all(isfinite, single) && all(isfinite, faces)
    if Base.JLOptions().compile_enabled != 3
        @test @allocated(pec_wedge_DsDh(w, a, k, L)) == 0
        @test @allocated(pec_wedge_DsDh(w, a, k, L, 2L, 3L)) == 0
    end
end

@testset "PEC coefficient storage for ordinary and reduced images" begin
    for T in (Float32, Float64), U in (Float32, Float64), α in T.((3π/2, 0.4))
        w = Wedge(α)
        a = RayAngles(α/3, α/4)
        terms = UTDKernels.kp_four_terms(a.phi, a.phip, UTDKernels.wedge_n(w))
        A = α > 1 ? T : Float64
        @test terms.aj isa NTuple{4,A}
        check_pec_storage(w, a, U(10), U(5))
    end
end

@testset "Long propagation resolves the angular sum before the KP subtraction" begin
    # The path variable multiplies a small phase residual by kL. Explicit
    # addition of the two azimuths first can lose significant low bits.
    for (n, a, b) in ((0.75, 103, 15), (1.0, 30.1, 150), (1.25, 224.5, 45),
                      (1.5, 235, 120), (1.75, 303, 150), (2.0, 359.75, 180))
        phi, phip = deg2rad(Float64(a)), deg2rad(Float64(b))
        expected = passive_wedge_oracle(big(π)*n, phi, phip, 2π, 50.0)
        actual = pec_wedge_DsDh(Wedge(n*π), RayAngles(phi, phip), 2π, 50.0)
        @test maximum(abs.(actual .- expected)) <= 32eps()
    end
end

@testset "Wider rays retain the side of a narrow-opening image" begin
    w = Wedge(Float32(1.25π))
    n = wedge_n(w)
    wide = Wedge(Float64(n)*π)
    # Between the true and binary32-rounded image periods.
    q = 1.2
    p = Float64(2n*π) - π - q - 1.25sqrt(eps())
    a = RayAngles(p,q)
    @test n === 1.25f0
    @test wedge_transition_args(w,a,10.,1.; tol=0.) ==
          wedge_transition_args(wide,a,10.,1.; tol=0.)
    mat = WedgeFaceMaterial(5.31 - 0.3im)
    for k in (10., 10. - 0.2im)
        ref = passive_wedge_oracle(big(π)*n, p, q, k, 1.)
        for result in (pec_wedge_DsDh(w,a,k,1.), pec_wedge_DsDh(w,a,k,1.,1.,1.),
                       wedge_DsDh(w,a,k,1.))
            @test maximum(abs.(result .- ref)) < 32eps()
        end
        # The Fresnel factors also depend on the stored face angle.
        mixed = impedance_wedge_DsDh(ImpedanceWedge(w.alpha,mat),a,k,1.)
        full = impedance_wedge_DsDh(ImpedanceWedge(wide.alpha,mat),a,k,1.)
        @test maximum(abs.(mixed .- full)) < 8eps(Float32)
    end
    for m in (0.75, 1.25, 1.5, 2.0)
        edge = Wedge(Float32(m*π))
        phi = (2m-1)*π/2
        rays = RayAngles(phi,phi)
        @test pec_wedge_DsDh(edge,rays,10.,1.) == pec_wedge_DsDh(Wedge(m*π),rays,10.,1.)
        @test_throws DomainError pec_wedge_DsDh(edge,rays,10.,Inf)
    end
    inside = Wedge(Float32(0.75π))
    @test_throws DomainError wedge_DsDh(inside,RayAngles(π/2-1e-8,1e-8),10.,Inf)
end

@testset "The two-term kernel and slope use the same angular offset" begin
    for m in (0.75, 1.25), side in (-1,1)
        edge = Wedge(Float32(m*π))
        beta = (2m-1)*π + side*1e-8
        # At zero incidence the hard coefficient is exactly 2C G(β).
        c = -cis(-big(π)/4)/(2m*sqrt(20big(π)))
        val = passive_wedge_oracle(m*big(π),beta,0.,10.,1.)[2] / (2c)
        slope = first(pole_reference(m,beta,0.,10.))[2] / (2c)
        @test two_term_kernel(beta,edge,10.,1.) ≈ val rtol=128eps()
        @test two_term_kernel_derivative(beta,edge,10.,1.) ≈ slope rtol=128eps()
    end
end

@testset "One-sided curvature of a half-plane reflection" begin
    # G(β)=2sec(β/2)F(2k cos²(β/2)). At p=q=3π/2 the difference
    # term is regular and the positive-side sum contributes ∓ik/2.
    q = 3π/2
    for T in (Float32, Float64), k in (1., 7., 20.)
        f, _, fp, _ = passive_transition_oracle(2k)
        C = -cis(-big(π)/4)/(4sqrt(2k*big(π)))
        direct = C*(f/2 - 2k*fp)
        for i in 1:2
            expected = direct + (i == 1 ? im : -im)*k/2
            _, curvature = pole_sensitivities(Wedge(T(2π)),q,q,k,i)
            @test curvature ≈ expected rtol=128eps() atol=128eps()
            if T === Float64
                edge(t) = UTDKernels.FaceEdge.wedge_coefficients(t,q,2.,k,1.)[i]
                slope(t) = ForwardDiff.derivative(edge,t)
                @test ForwardDiff.derivative(slope,q) ≈ expected rtol=128eps() atol=128eps()
            end
        end
    end
end

@testset "Grazing intervals ending exactly on a far-field pole" begin
    for (T,m) in ((Float32,0.647), (Float64,0.637))
        w = Wedge(T(m*π))
        beta = 2Float64(wedge_n(w))*π - π
        h = 2.0^-16
        for sign in (-1,1)
            p = beta + sign*h
            a = RayAngles(p,h)
            @test_throws DomainError pec_wedge_DsDh(w,a,10.,Inf)
            @test_throws DomainError wedge_DsDh(w,a,10.,Inf)
            for seed in (-1.,1.)
                probe = RayAngles(ForwardDiff.Dual(p,seed),h)
                @test_throws DomainError wedge_DsDh(w,probe,10.,Inf)
            end
            @test all(isfinite, wedge_DsDh(w, RayAngles(p + sign*h,h),10.,Inf))
        end
    end
end

@testset "Coincident flat-plane reflections give one physical reflection" begin
    p, q = 3π/4, π/4
    n, k, s = 1., 2π, 50.
    for (pol,R) in ((:soft,-1), (:hard,1))
        # Both lit GO images meet exactly on the tie. Their diffraction
        # removes one copy. Nearby, one image is lit and its pair cancels.
        edge = UTDKernels.FaceEdge
        inc, r0, rn = edge.wedge_go_terms(p,q,n,k,s,pol)
        @test r0 == rn != 0
        for delta in (-1e-6, 0., 1e-6)
            x = p + delta
            expected = cis(k*s*cos(x-q)) + R*cis(k*s*cos(x+q))
            @test edge.wedge_total_field(x,q,n,k,s,pol) ≈ expected atol=1e-12
        end
    end
end

@testset "A mixed-width n-face mirror must preserve the original image" begin
    for T in (Float16,Float32), m in (0.625,1.25)
        w = Wedge(T(m*π))
        n = Float64(wedge_n(w))
        q = Float64(w.alpha) - 2.0^-16
        p = (n < 1 ? Float64(π) : 2n*π - π) - q
        @test_throws DomainError wedge_DsDh(w,RayAngles(p,q),10.,Inf)
        for side in (-1,1)
            x = p + side*2.0^-26
            a = RayAngles(x,q)
            ref = passive_wedge_oracle(n*big(π),x,q,10.,1.)
            @test maximum(abs.(wedge_DsDh(w,a,10.,1.) .- ref)) < 64eps()
            gtd = setprecision(BigFloat,384) do
                C = -cis(-big(π)/4)/(2n*sqrt(20big(π)))
                G(b) = cot((big(π)+b)/(2n)) + cot((big(π)-b)/(2n))
                u, v = G(big(x)-q), G(big(x)+q)
                C*(u-v), C*(u+v)
            end
            @test maximum(abs.((wedge_DsDh(w,a,10.,Inf) .- gtd) ./ gtd)) < 4sqrt(eps())
        end
    end
end

@testset "Reciprocity across the mixed-precision mirror seam" begin
    for m in (0.625, 1.25)
        w = Wedge(Float32(m*π))
        n = Float64(wedge_n(w))
        for h in (2.0^-26, 2.0^-28, 0.)
            q = Float64(w.alpha) - h
            p = (n < 1 ? Float64(π) : 2n*π - π) - q - 2.0^-26
            a, b = RayAngles(p,q), RayAngles(q,p)
            ref = iszero(h) ? pec_wedge_DsDh(w,RayAngles(w.alpha-p,0.),10.,1.) :
                              passive_wedge_oracle(n*big(π),p,q,10.,1.)
            for f in (pec_wedge_DsDh,wedge_DsDh)
                @test maximum(abs.(f(w,a,10.,1.) .- ref)) < 64eps()
                @test maximum(abs.(f(w,b,10.,1.) .- ref)) < 64eps()
            end
        end
    end
end

@testset "The GO switch and diffraction use the same crossing side" begin
    edge = UTDKernels.FaceEdge
    # The binary32 sum or difference alone crosses a primary boundary.
    for (p,q,n) in ((3f0, Float32(π-3-1.55e-8), 1.5),
                    (3.25f0, Float32(3.25-π+1.55e-8), 1.5),
                    (3.6106412f0, 0.7090487f0, 1.1875))
        for (a,b) in ((p,q),(q,p))
            visible = edge.wedge_go_visibility(a,b,n)
            @test visible == edge.wedge_go_visibility(Float64(a),Float64(b),n)
            angular = UTDKernels.kp_four_terms(a,b,n)
            offsets = ntuple(j -> UTDKernels._kp_transition_detuning(j,angular,n), 4)
            @test edge.wedge_go_visibility(a,b,n;detunings=offsets) != visible
            for pol in (:soft,:hard)
                val = edge.wedge_total_field(a,b,n,1.,1.,pol)
                ref = edge.wedge_total_field(Float64(a),Float64(b),n,1.,1.,pol)
                @test val ≈ ref atol=32eps()
            end
        end
    end
end
