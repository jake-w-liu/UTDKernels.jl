module CanonicalNullBaselineTests
using Test,ForwardDiff,UTDKernels
const NU=UTDKernels.NullUniform
const RT=4e-12
@testset "Coalescing poles, branch tips and signed seeds" begin
    k, i = 6.25f0, 2f0^-13
    p = i/2
    for pol in (:soft, :hard)
        # Distinct rays can map to the same Float32 node.
        model = NU.wedge_canonical_model(k,p,i,2,pol)
        @test model.poles[1] == model.poles[2]
        @test isfinite(NU.wedge_term_scale(model, 2))
        ref(x) = NU.wedge_diffracted(Float64(k),x,Float64(i),2,pol)
        field(x) = NU.wedge_diffracted_model(k,x,i,2,pol)
        @test field(p) ≈ ref(Float64(p)) atol=4eps(Float32)
        @test ForwardDiff.derivative(field,p) ≈
              ForwardDiff.derivative(ref,Float64(p)) atol=4eps(Float32)
        @test NU.wedge_diffracted_model(k,p,i,2,pol;kind=:quadrature) ≈
              ref(Float64(p)) atol=4eps(Float32)
        # At a branch tip a quadratic map halves the residue.
        a = 1.375f0
        m = NU.wedge_canonical_model(k,a,a,2,pol)
        j = argmax(abs.(m.poles))
        @test m.pole_limits[j] ≈ (m.poles[j]-m.poles[3-j])/2 rtol=4eps(Float32)
        q = a+Float32(π)
        f(x) = NU.wedge_diffracted_model(k,x,a,2,pol;pv_tol=.025f0)
        plus, minus = f(ForwardDiff.Dual(q,1f0)), f(ForwardDiff.Dual(q,-1f0))
        @test ForwardDiff.value.(reim(plus)) == ForwardDiff.value.(reim(minus)) == reim(f(q))
        @test ForwardDiff.partials.(reim(plus),1) == .-ForwardDiff.partials.(reim(minus),1)
    end
    # The hard linear term is 1−sin(φ/2)cos(i/2), evaluated before rounding.
    q = Float32(π)-i
    m = NU.wedge_canonical_model(k,q,p,2,:hard)
    @test m.coefficients[2] ≈ 1-sin(Float64(q)/2)*cos(Float64(p)/2) rtol=4eps(Float32)
end
# Sommerfeld's exact half-plane field, with its slopes in φ and kρ.
function sommerfeld(k, p, i, pol)
    k, p, i = Float64.((k, p, i))
    c, tip = complex(sqrt(k), -sqrt(k)), -im*cis(-k)/sqrt(π)
    function ray(θ)
        z = -c*cos(θ/2)
        u = cis(k*cos(θ))*NU.erfc(im*z)/2
        return u, -im*k*sin(θ)*u + tip*c*sin(θ/2)/2, im*cos(θ)*u + tip*z/2k
    end
    return ray(p-i) .+ (pol === :hard ? 1 : -1) .* ray(p+i)
end
@testset "Half-plane boundaries and wedge opening" begin
    for T in (Float32, Float64)
        k, t = T(6.25), T(π)
        @test eltype(NU.wedge_kernel_zeros(T(2))) === T
        for i in (T(1.375), T(4.25)), pol in (:soft, :hard)
            p = i < t ? i+t : i-t
            go(x) = NU.wedge_go(k, x, i, 2, pol; half_weight=true)
            @test go(p) isa Complex{T}
            @test go(p) ≈ cis(-k)/2 atol=8eps(T)
            for x in (prevfloat(p), p, nextfloat(p))
                total = go(x) + NU.wedge_diffracted_model(k, x, i, 2, pol; pv_tol=zero(T))
                @test total ≈ sommerfeld(k, x, i, pol)[1] atol=64eps(T)
            end
            # The soft separated slopes cancel between opposite saddles.
            kind = pol === :soft ? :slope_separated : :pole_extraction
            field(q) = NU.wedge_go(k, q, i, 2, pol) +
                       NU.wedge_diffracted_model(k, q, i, 2, pol; kind)
            q = p + T(.00001)
            @test ForwardDiff.derivative(field, q) ≈ sommerfeld(k, q, i, pol)[2] atol=64eps(T)
        end
        # The small difference π−i can lie many ULPs from the result
        # obtained with a wider π. GO and diffraction share one decision.
        for i in (T(3),T(3.25)), x in (prevfloat(abs(t-i)),nextfloat(abs(t-i)))
            for tol in (nothing, T(.025))
                pair(q) = NU.wedge_go(q,x,i,2.0,:hard;pv_tol=tol) +
                          NU.wedge_diffracted_model(q,x,i,2.0,:hard;pv_tol=tol)
                u, _, slope = sommerfeld(k,x,i,:hard)
                @test pair(k) ≈ u atol=64eps(T)
                @test ForwardDiff.derivative(pair,k) ≈ slope atol=64eps(T)
            end
        end
        x, band = T(.005), T(.025)
        total = NU.wedge_go(k,x,t,2,:hard;pv_tol=band) +
                NU.wedge_diffracted_model(k,x,t,2,:hard;pv_tol=band)
        @test total ≈ sommerfeld(k,x,t,:hard)[1] atol=64eps(T)
        for n in (T(1.37109375), T(2))
            f(z) = NU.wedge_eigenfunction(k, T(1.625), T(.75), z, :hard)
            h, a = 2.0^-16, Float64(n)
            slope = ForwardDiff.derivative(f, n)
            @test slope isa Complex{T}
            @test slope ≈ (f(a+h) - f(a-h))/(2h) atol=2e-8
        end
    end
    # A receiver on a face has the limit of the exterior field.
    for T in (Float32, Float64), (p, i) in ((zero(T), T(.75)), (zero(T), T(4)), (2T(π), T(5)), (2T(π), T(1))),
        pol in (:soft, :hard), tol in (nothing, T(.025))
        k = T(6.25)
        total = NU.wedge_go(k, p, i, 2, pol; pv_tol=tol) +
                NU.wedge_diffracted_model(k, p, i, 2, pol; pv_tol=tol)
        @test total ≈ sommerfeld(k, p, i, pol)[1] atol=64eps(T)
    end
    # The azimuth of a face can round beyond it.
    for n in (1.2, 1.5), (p, q) in ((0.0, 1e-9), (-eps(), 1e-9), (n*π, n*π-1e-9), (nextfloat(n*π), n*π-1e-9)),
        i in (0.6, 2.3), pol in (:soft, :hard)
        @test NU.wedge_diffracted(6.25, p, i, n, pol) ≈ NU.wedge_diffracted(6.25, q, i, n, pol) atol=1e-7
    end
    # Reflecting the wedge in its bisector exchanges the faces. More than
    # half a turn from the source neither face sends a direct ray.
    for n in (1.25, 1.5, 1.9), p in (0.2, 1.3, 2.9), i in (0.4, 2.2, 3.7), pol in (:soft, :hard)
        go = NU.wedge_go(6.25, p, i, n, pol)
        @test go ≈ NU.wedge_go(6.25, n*π-p, n*π-i, n, pol) atol=64eps()
        abs(p-i) > π && @test iszero(go)
    end
    # A source on either soft face coincides with its own image.
    for n in (1.5, 2), (p, i) in ((1, 0), (1, -eps()), (n*π-1, n*π), (n*π-1, nextfloat(n*π)))
        @test abs(NU.wedge_go(6.25, p, i, n, :soft)) < 64eps()
    end
    @test all(isfinite, NU.moment_int_plane(-40im, 2))
end

@testset "Reference tangents" begin
    z = .5f0 + 1.25f0im
    # W₀′ = −2W₁. The oracle and real-contour integral are independent.
    slope = -2NU.hp_moment(z, 1; precision=160)
    @test ForwardDiff.derivative(t -> NU.direct_moment(z+t,0),0f0) ≈ slope rtol=2e-12
    @test ForwardDiff.derivative(t -> NU.faddeeva_hp(z+t;precision=160),0f0) ≈ slope rtol=1e-35
    # Equal log spacing makes the middle observation irrelevant to the slope.
    fit(t) = NU.fitted_log_slope([1f0,2f0,4f0], [1+t,4f0,16f0])
    @test ForwardDiff.derivative(fit,0f0) ≈ -1/log(4) rtol=2eps(Float32)
end

@testset "Null coefficients and normalized residual precision" begin
    @test eltype(NU.joint_null_coefficients(4f0, .5f0)) === ComplexF32
    @test eltype(NU.factored_null_coefficients(4f0, .5f0)) === ComplexF32
    @test eltype(NU.factored_null_coefficients(4f0, .5f0; b=(.5,))) === ComplexF64
    m = floatmax(Float32)
    for T in (Float32, Float64)
        v = T(.75)*floatmax(T)
        for a in (v, complex(v,v))
            @test NU.scale_normalized_error(a,-a,a) === T(2)
            @test UTDKernels.ShadowSensitivity.relative_error(a,-a) === T(2)
        end
    end
    residual(x) = NU.scale_normalized_error(x*m, -.75f0*m, .625f0*m)
    @test residual(.75f0) === 2.4f0
    @test ForwardDiff.derivative(residual, .75f0) ≈ 1.6f0
    @test NU.scale_normalized_error(.75f0, .25f0, 0f0) === Float32(.5/(10eps(Float64)))
end
@testset "classical divided difference and continuous jet" begin
 for k in (1e-300,nextfloat(0.),1.,1e16,1e308), z in (.5+.3im,2.0+.8im,-.2+.4im)
  expected=NU.faddeeva_moments(z,1)[2]/sqrt(k)
  @test isapprox(NU.classical_pole_term(k,z,t->t),expected;rtol=RT,atol=0.)
  @test isapprox(NU.linearized_pole_term(k,z,0.,1.),expected;rtol=RT,atol=0.)
 end
 for k in (1.,1e16,1e30), z in (.5+.3im,-2.0+.8im,1e-12+.2e-12im)
  c=(.2+.3im,-.7+.2im,.3-.5im)
  a=t->c[1]+c[2]*t+c[3]*t*t
  w=NU.faddeeva_moments(z,2)
  expected=c[1]*w[1]+c[2]*w[2]/sqrt(k)+c[3]*w[3]/k
  @test isapprox(NU.classical_pole_term(k,z,a),expected;rtol=RT,atol=1e-30)
 end
 @test NU.classical_pole_term(1.,0.,t->im+t)==im*(1-1/sqrt(pi))
 @test ForwardDiff.derivative(x->real(NU.classical_pole_term(1.,x,t->t+t*t)),0.)≈1.
 @test ForwardDiff.derivative(x->imag(NU.classical_pole_term(1.,x,t->t+t*t)),0.)≈-1/sqrt(pi)
 for degree in 1:4
  a=t->sum(t^j for j in 0:degree)
  # At k=1 the pole extraction is a(z)w(z)-i*sum(z^(j-1))/sqrt(pi).
  ref=x->a(x)*NU.faddeeva_moments(complex(x),0)[1]-im*sum(x^(j-1) for j in 1:degree)/sqrt(pi)
  for part in (real,imag)
   @test ForwardDiff.derivative(x->part(NU.classical_pole_term(1.,x,a)),0.)≈ForwardDiff.derivative(x->part(ref(x)),0.)
   @test ForwardDiff.derivative(x->ForwardDiff.derivative(y->part(NU.classical_pole_term(1.,y,a)),x),0.)≈ForwardDiff.derivative(x->ForwardDiff.derivative(y->part(ref(y)),x),0.)
  end
 end
 @test NU.classical_pole_term(1.,0.,t->inv(1-1000t))≈1-1000im/sqrt(pi)
 for a in (one,t->im*one(t)), k in (1.,1e-300,nextfloat(0.)), z in (0.,.5+.3im)
  @test NU.classical_pole_term(k,z,a)≈a(z)*NU.faddeeva_moments(complex(z),0)[1]
 end
 for a in (t->1.,t->1im,one), k in (1e-300,1e-200)
  @test ForwardDiff.derivative(x->real(NU.classical_pole_term(x,.5+.3im,a)),k)==0
  @test ForwardDiff.derivative(x->imag(NU.classical_pole_term(x,.5+.3im,a)),k)==0
 end
 for k in (1e-300,nextfloat(0.))
  @test ForwardDiff.derivative(x->real(NU.linearized_pole_term(x,.5+.3im,1.,0.)),k)==0
  @test ForwardDiff.derivative(x->imag(NU.linearized_pole_term(x,.5+.3im,1.,0.)),k)==0
 end
 # A zero primal coefficient with a live seed must not take the zero-slope route.
 @test ForwardDiff.derivative(b->real(NU.linearized_pole_term(1.,.5+.3im,1.,b)),0.)≈real(NU.faddeeva_moments(.5+.3im,1)[2])
 @test ForwardDiff.derivative(b->imag(NU.linearized_pole_term(1.,.5+.3im,1.,b)),0.)≈imag(NU.faddeeva_moments(.5+.3im,1)[2])
 @test_throws ArgumentError NU.classical_pole_term(1.,0.,t->ComplexF64((1+im)*(1+t)))
 @test_throws ArgumentError NU.classical_pole_term(1.,0.,t->ComplexF64(im+t))
 @test_throws ArgumentError NU.classical_pole_term(1.,0.,t->real(t))
end
@testset "separated scaled denominator and singular jet" begin
 k=nextfloat(0.);z=1e200+.3im
 v=NU.slope_separated_term(k,z,0.,1.)
 expected=setprecision(BigFloat,256) do
  ComplexF64(im/(2sqrt(BigFloat(pi))*sqrt(BigFloat(k))*Complex{BigFloat}(z)^2))
 end
 @test isapprox(v,expected;rtol=RT,atol=0.)
 @test_throws ArgumentError ForwardDiff.derivative(x->real(NU.slope_separated_term(1.,x,0.,1.)),0.)
 for k in (1e-300,nextfloat(0.))
  @test ForwardDiff.derivative(x->real(NU.slope_separated_term(x,.5+.3im,1.,0.)),k)==0
 end
 @test ForwardDiff.derivative(b->imag(NU.slope_separated_term(1.,.5+.3im,0.,b)),0.)≈imag(im/(2sqrt(pi)*(.5+.3im)^2))
end

@testset "Canonical comparator held-out boundaries" begin
    for scale in (1e200,1e308)
        @test NU.classical_pole_term(1.,0.,t->inv(one(t)-scale*t))≈1-im*scale/sqrt(pi) rtol=4e-12
        @test NU.classical_pole_term(1.,0.,t->inv(one(t)-im*scale*t))≈1+scale/sqrt(pi) rtol=4e-12
    end
    @test NU.classical_pole_term(1.,0.,t->t^3)==0
    @test NU.classical_pole_term(1.,0.,t->im*t+t^3)≈inv(sqrt(pi)) rtol=4e-12
    @test NU.classical_pole_term(1.,0.,t->t^5)==0
    @test NU.classical_pole_term(1.,0.,t->(1+im)*one(t))==1+im
    for a in (t->1.,t->1im,t->ComplexF64((1+im)*(1+.01t)))
        @test_throws ArgumentError NU.classical_pole_term(1.,0.,a)
        @test isfinite(NU.classical_pole_term(1.,.5+.3im,a))
    end
    for k in (Float32(1),floatmax(Float32))
        z=ComplexF32(.5,.3)
        @test NU.classical_pole_term(k,z,t->t) isa ComplexF32
        @test NU.linearized_pole_term(k,z,0f0,1f0) isa ComplexF32
        @test NU.slope_separated_term(k,z,0f0,1f0) isa ComplexF32
        @test NU.linearized_pole_term(k,z,0f0,1f0)≈NU.faddeeva_moments(z,1)[2]/sqrt(k) rtol=3e-5
    end
    z=.5+.3im;k=1e-300
    expected=NU.faddeeva_moments(z,1)[2]/sqrt(k)
    actual=ForwardDiff.derivative(x->NU.linearized_pole_term(x,z,1.,x-k),k)
    @test actual≈expected rtol=4e-12
    @test NU.classical_pole_term(1e308,nextfloat(0.),t->t)≈-im/(sqrt(pi)*1e154) rtol=4e-12
    for radius in (15.,40.,1e3,1e20,1e100)
        z=radius+.3im;expected=NU.faddeeva_moments(z,1)[2]
        for actual in (NU.classical_pole_term(1.,z,t->t),NU.linearized_pole_term(1.,z,0.,1.))
            @test all(isapprox(part(actual),part(expected);rtol=4e-12,atol=0) for part in (real,imag))
        end
        @test ForwardDiff.derivative(b->imag(NU.linearized_pole_term(1.,z,1.,b)),0.)≈imag(expected) rtol=4e-12 atol=0
    end
    k=nextfloat(0.);z=.5+.3im
    scaled_reference=((NU.faddeeva_moments(z,1)[2]/sqrt(k))/1e200)/1e200
    @test NU.classical_pole_term(k,z,t->(t/1e200)/1e200)≈scaled_reference rtol=4e-12 atol=0
end

@testset "Full-amplitude and completed-square range" begin
    z=1e100+.3im
    expected=NU.faddeeva_moments(z,1)[2]*1e300
    @test NU.classical_pole_term(1.,z,t->1e300*t)≈expected rtol=4e-12 atol=0
    for beta in (1e154,6e155)
        k=1e308;z=.8+.35im;lambda=.3
        shift,scale=setprecision(BigFloat,256) do
            kw=BigFloat(k);sw=BigFloat(beta)/(2sqrt(kw))
            Float64(sw),Float64(exp(sw*sw-log(kw)/2))
        end
        # Independent Hermite integration of the shifted defining integral,
        # without evaluating either Faddeeva moment in the closed form.
        expected=scale*NU.canonical_quadrature(1.,z-shift,t->t+shift+lambda;n=2000)
        @test NU.nonpolynomial_closed_form(k,z,lambda,beta)≈expected rtol=4e-12 atol=0
    end
    f(k)=real(NU.nonpolynomial_amplitude(k,0.,0.)(.5))
    @test ForwardDiff.derivative(f,1e-300)==0
    @test ForwardDiff.derivative(x->ForwardDiff.derivative(f,x),1e-300)==0
    @test_throws ArgumentError NU.nonpolynomial_amplitude(1.,0.,ForwardDiff.Dual(0.,Inf))
    @test_throws ArgumentError NU.nonpolynomial_closed_form(1.,.5+.3im,0.,ForwardDiff.Dual(0.,Inf))
    @test_throws DomainError NU.nonpolynomial_closed_form(1.,.5+.3im,0.,1e308)
    k=400.;z=.8+.35im;lambda=.3;beta=.7
    amplitude=NU.nonpolynomial_amplitude(k,lambda,beta)
    beta_reference=NU.canonical_quadrature(k,z,t->t*amplitude(t);n=2000)
    beta_second_reference=NU.canonical_quadrature(k,z,t->t*t*amplitude(t);n=2000)
    k_reference=NU.canonical_quadrature(k,z,t->-amplitude(t)*(1+beta*t)/(2k);n=2000)
    @test ForwardDiff.derivative(b->NU.nonpolynomial_closed_form(k,z,lambda,b),beta)≈beta_reference rtol=4e-11 atol=1e-15
    @test ForwardDiff.derivative(x->ForwardDiff.derivative(b->NU.nonpolynomial_closed_form(k,z,lambda,b),x),beta)≈beta_second_reference rtol=4e-10 atol=1e-15
    @test ForwardDiff.derivative(kk->NU.nonpolynomial_closed_form(kk,z,lambda,beta),k)≈k_reference rtol=4e-11 atol=1e-15
    z=1e300+.3im;A=1e300;c=1e-300
    aq=A/(c+z)
    inverse_reference=aq*NU.faddeeva_moments(z,0)[1]+im*A/(sqrt(pi)*(c*(c+z)))
    inverse_actual=NU.classical_pole_term(1.,z,t->A/(c+t))
    @test all(isapprox(part(inverse_actual),part(inverse_reference);rtol=4e-12,atol=0) for part in (real,imag))
end

@testset "Every-coefficient precision stabilization" begin
    UK=UTDKernels
    a=ForwardDiff.Dual(1.,1.);b=ForwardDiff.Dual(1.,2.)
    @test !UK._number_isequal_all(a,b)
    @test !UK._number_isequal_all(complex(a),complex(b))
    @test !UK._number_isequal_all([a],[b])
    @test !UK._number_isequal_all((x=a,),(x=b,))
    C=typeof(a);calls=Int[]
    @test_throws ArgumentError UK._shadow_stable_wide_value(C,192,"unresolved derivative probe") do
        bits=precision(BigFloat);push!(calls,bits)
        ForwardDiff.Dual(BigFloat(1),BigFloat(1)+inv(BigFloat(bits)))
    end
    @test calls==[192,384,8192]
    calls=Int[]
    stable=UK._shadow_stable_wide_value(C,192,"resolved derivative probe") do
        bits=precision(BigFloat);push!(calls,bits)
        ForwardDiff.Dual(BigFloat(1),bits<8192 ? BigFloat(2) : BigFloat(3))
    end
    @test calls==[192,384]
    @test ForwardDiff.partials(stable)[1]==2
end
end
