module CartesianStudyGeometryTests
using Test,ForwardDiff,UTDKernels
using SpecialFunctions: erfc
const F=UTDKernels.FaceEdge
@testset "Canonical Cartesian geometry contracts" begin
    for scale in (1e-200,1.,1e200)
        @test F.orientation2((scale,0.),(0.,scale))==1
        @test F.orientation2((0.,scale),(scale,0.))==-1
        @test F.orientation2((scale,scale),(scale,scale))==0
        @test F.signed_angle2((scale,0.),(scale,scale))≈pi/4 rtol=3eps()
        @test F.crossing_fraction2((scale,0.),(0.,scale),(0.,scale),(scale,0.))≈.5 rtol=3eps()
        hit=F.ray_segment_intersection((0.,0.),(1.,0.),(scale,-scale),(scale,scale))
        @test hit.inside && hit.forward
        @test hit.t≈scale rtol=3eps()
        @test hit.tau≈.5 rtol=3eps()
        @test all(isapprox.(F.unit_direction2((0.,0.),(scale,scale)),(inv(sqrt(2.)),inv(sqrt(2.)));rtol=3eps()))
    end
    hit=F.ray_segment_intersection((-1e308,0.),(2.,0.),(1e308,-1.),(1e308,1.))
    @test hit.inside && hit.forward && hit.t==1e308 && hit.tau==.5
    # A long segment with the point close to one end: the digits of t must not
    # depend on the endpoint that is given first.
    point,direction,near=(1e-3,2e-3),(.3,-1.),(0.,0.)
    for len in (1e2,1e6,1e10), far in ((len,.3len),(-.2len,len))
        p,d,f=(Rational{BigInt}.(v) for v in (point,direction,far))
        t=Float64((p[2]*f[1]-p[1]*f[2])/(d[1]*f[2]-d[2]*f[1]))
        for ends in ((near,far),(far,near))
            hit=F.ray_segment_intersection(point,direction,ends...)
            @test hit.t≈t rtol=8eps()
            @test hit.forward==(t>0)
        end
    end
    for h in (-1e-10,0.,1e-10),source_scale in (1e-200,1.,1e200),observer_scale in (1e-200,1.,1e200)
        n=1.2;phip=.4;phi=pi-phip+h
        source=source_scale.*(cos(phip),sin(phip))
        observer=observer_scale.*(-cos(phip-h),sin(phip-h))
        d=F.wedge_cartesian_detunings(phi,phip,n,(1.,0.),(cos(n*pi),sin(n*pi)),observer,source)
        @test d[4]≈-h/(2n) atol=8e-16
    end
    for seed in (-1.,1.)
        origin=(ForwardDiff.Dual(0.,seed),ForwardDiff.Dual(0.,0.))
        hit=F.ray_segment_intersection(origin,(1.,0.),(0.,-1.),(0.,1.))
        @test !hit.forward && hit.inside
        @test ForwardDiff.partials(hit.t)[1]==-seed
    end
    d=nextfloat(0.)
    endpoint=F.ray_segment_intersection((0.,0.),(d,d),(d,d),(1.,nextfloat(1.)))
    @test endpoint!==nothing && endpoint.t==1 && endpoint.tau==0 && endpoint.forward && endpoint.inside
    for seed in (-1.,1.)
        offsets=(.1,.1,.1,ForwardDiff.Dual(0.,seed))
        @test F.wedge_go_visibility(pi-.4,.4,1.2;detunings=offsets).reflection0
    end
    for scale in (1e-200,1.,1e200)
        g(y)=UTDKernels._study_distance2((0.,0.),(scale,y))
        @test ForwardDiff.derivative(y->ForwardDiff.derivative(g,y),0.)≈inv(scale) rtol=3e-14
        direction(y)=F.unit_direction2((0.,0.),(scale,y))[1]
        @test ForwardDiff.derivative(direction,scale)≈-inv(scale)/(2sqrt(2.)) rtol=3e-14
        angle(y)=F.signed_angle2((scale,0.),(scale,y))
        @test ForwardDiff.derivative(angle,0.)≈inv(scale) rtol=3e-14
    end
    fraction(x)=F.crossing_fraction2((x,0.),(0.,x),(0.,x),(x,0.))
    @test fraction(1.)==.5
    @test ForwardDiff.derivative(fraction,1.)==0
    @test ForwardDiff.derivative(x->ForwardDiff.derivative(fraction,x),1.)==0
    triangle=[1e308 0.;-1e308 1e308;-1e308 -1e308]
    @test sum(UTDKernels.CurvatureMeasure.polygon_turning_angles(triangle))≈2pi rtol=3eps()
    star=[(cos(4pi*j/5),sin(4pi*j/5)) for j in 0:4]
    @test_throws ArgumentError F.PolygonScatterer(star)
    @test_throws ArgumentError UTDKernels.CurvatureMeasure.polygon_turning_angles(hcat(first.(star),last.(star)))
    @test_throws ArgumentError F.signed_angle2((0.,0.),(1.,0.))
    @test_throws ArgumentError F.orientation2((1.,0.,0.),(0.,1.))
    @test_throws ArgumentError F.orientation2((Inf,0.),(0.,1.))
    @test_throws DomainError F.crossing_fraction2((1.,0.),(0.,1.),(1.,0.),(0.,1.))
end

@testset "Arbitrary-precision Cartesian projection retains values and jets" begin
    for bits in (128,256)
        setprecision(BigFloat,bits) do
            point=BigFloat("0.3")
            bearing=(BigFloat("0.5"),BigFloat("0.8"))
            angle(x)=F.signed_angle2((one(x),x),bearing)
            expected,first,second=setprecision(BigFloat,2bits) do
                x=BigFloat(point)
                atan(bearing[2],bearing[1])-atan(x),
                    -inv(1+x*x),2x/(1+x*x)^2
            end
            actual=angle(point)
            derivative=ForwardDiff.derivative(angle,point)
            curvature=ForwardDiff.derivative(x->ForwardDiff.derivative(angle,x),point)
            @test precision(actual)==bits
            @test precision(derivative)==bits
            @test precision(curvature)==bits
            @test actual≈expected rtol=8eps(BigFloat)
            @test derivative≈first rtol=32eps(BigFloat)
            @test curvature≈second rtol=64eps(BigFloat)

            # Exercise the complex projection owner as well as the real angle.
            projected=UTDKernels._shadow_stable_wide_value(Complex{BigFloat},2bits,"complex projection") do
                exp(im*sqrt(BigFloat(2)))
            end
            reference=setprecision(BigFloat,2bits) do
                argument=sqrt(BigFloat(2))
                Complex(cos(argument),sin(argument))
            end
            @test precision(real(projected))==bits && precision(imag(projected))==bits
            @test abs(projected-reference)<=8eps(BigFloat)
        end
    end
end

@testset "A widened wedge retains its original angular carriers" begin
    for R in (Float32,Float64),reflection in (3,4)
        n,p=R(1.2),reflection==3 ? R(1) : R(.4)
        q=reflection==3 ? 2n*R(pi)-R(pi)-p : R(pi)-p
        q+=R(1e-10)
        face0=(one(R),zero(R));facen=(cos(n*R(pi)),sin(n*R(pi)))
        source=(cos(p),sin(p));observer=(cos(q),sin(q))
        reference=F._wedge_detuning_reference(q,p,n,face0,facen,observer,source)
        @test reference.detunings==F.wedge_cartesian_detunings(q,p,n,face0,facen,observer,source)
        @test reference.cartesian[reflection]
        @test all(value->!UTDKernels._number_contains_ad(value),reference.detunings)
        setprecision(BigFloat,512) do
            work=F._wedge_detunings_in_workspace(reference,BigFloat(q),BigFloat(p),BigFloat(n),
                BigFloat.(face0),BigFloat.(facen),BigFloat.(observer),BigFloat.(source))
            @test R.(work.detunings)==reference.detunings
            @test R.(work.parent_detunings)==reference.parent_detunings
        end
    end

    # The two centers differ by native angular rounding. Preserve the actual
    # pre-division values; multiplying an offset by 2n is not their definition.
    n,p=1.2,.4
    q=pi-p+1e-10
    face0=(1.,0.);facen=(cos(n*pi),sin(n*pi))
    source=(cos(p),sin(p));observer=(-cos(p-1e-10),sin(p-1e-10))
    reference=F._wedge_detuning_reference(q,p,n,face0,facen,observer,source)
    @test reference.cartesian[4] && reference.Nj[4]==0
    setprecision(BigFloat,256) do
        nb=BigFloat(n)
        values=(BigFloat(q),BigFloat(p),BigFloat.(face0),BigFloat.(facen),
                BigFloat.(observer),BigFloat.(source))
        work(index)=F._wedge_detunings_in_workspace(reference,values[1],values[2],index,
            values[3],values[4],values[5],values[6])
        local_angle=-BigFloat(reference.deviations[4])
        parent_numerator=BigFloat(reference.parent_numerators[4])
        for (name,numerator) in ((:detunings,local_angle),(:parent_detunings,parent_numerator))
            offset(index)=getproperty(work(index),name)[4]
            @test ForwardDiff.derivative(offset,nb)≈-numerator/(2nb^2) rtol=64eps(BigFloat)
            @test ForwardDiff.derivative(x->ForwardDiff.derivative(offset,x),nb)≈
                  numerator/nb^3 rtol=128eps(BigFloat)

            # A cached binary geometry jet would lose this mixed coefficient
            # before the completed field's scale restores it.
            seed,scale=BigFloat(1e-320),BigFloat(1e300)
            restored(t,u)=scale*offset(nb+t+seed*u)
            mixed=ForwardDiff.derivative(BigFloat(0)) do t
                ForwardDiff.derivative(u->restored(t,u),BigFloat(0))
            end
            expected=scale*seed*numerator/nb^3
            @test abs(expected)>big"1e-35"
            @test mixed≈expected rtol=256eps(BigFloat)
        end
    end
end

function reflection_oracle(f,s,o)
    # Reflect the propagation vector in the line through f with an
    # exact rational projection before measuring the signed angle.
    a,b=Rational{BigInt}.(f)
    u,v=Rational{BigInt}.((-s[1],-s[2]))
    x,y=Rational{BigInt}.(o)
    q=2*(a*u+b*v)
    h=a*a+b*b
    i,j=q*a-h*u,q*b-h*v
    return atan(BigFloat(i*y-j*x),BigFloat(i*x+j*y))
end

@testset "Reflected Cartesian wedge rays at the pole and on each side" begin
    for T in (Float16,Float32,Float64)
        n=T(1.25)
        x,z=one(T),zero(T)
        for a in (x,inv(sqrt(T(2)))),h in (z,eps(T)/T(8),-eps(T)/T(8))
            # Reflection in the diagonal exchanges components exactly.
            d=F.wedge_cartesian_detunings(T(pi/2),T(pi),n,(x,z),(-a,-a),(h,x),(-x,z))
            @test d[3] isa T && d[3]==-atan(h)/(2n)
            d=F.wedge_cartesian_detunings(T(3pi/4),T(pi/4),n,(a,a),(z,-x),(-x,h),(z,x))
            @test d[4] isa T && d[4]==atan(h)/(2n)
        end

        # Rotating the chart by an integer complex multiplier preserves
        # the exact reflected ray. Scale each input independently.
        lo,hi=floatmin(T),T(2)^((exponent(floatmax(T)) - 4))
        for (u,v) in ((2,1),(-3,1),(1,-2)), (b,c,e) in ((x,x,x),(lo,hi,lo),(hi,lo,hi))
            f0=(b*u,b*v)
            fn=(b*(v-u),-b*(u+v))
            s=(-c*u,-c*v)
            for shift in (prevfloat,identity,nextfloat)
                o=(shift(-e*v),e*u)
                angle=reflection_oracle(fn,s,o)
                d=F.wedge_cartesian_detunings(T(pi/2),T(pi),n,f0,fn,o,s)[3]
                @test d≈T(angle)/(2n) rtol=4eps(T) atol=0
                @test sign(d)==sign(angle)
            end
        end
    end
end

@testset "Reflected Cartesian wedge rotations and mixed derivatives" begin
    for scale in (0x1p-720,1e-220,1.,1e220,0x1p720)
        function reflected(u,v,t)
            f=(scale*(-1+u),scale*(-3+v))
            o=(-1+t,2.)
            return F.wedge_cartesian_detunings(pi/2,Float64(pi),1.25,(2.,1.),f,o,(-2.,-1.))[3]
        end
        # At f=(-1,-3), the angular differential is d arg(o) - 2 d arg(f).
        # Decimal rescaling can change the represented slope by one ulp.
        expected=reflection_oracle((-scale,-3scale),(-2.,-1.),(-1.,2.))
        @test reflected(0.,0.,0.)==Float64(expected)/2.5
        @test ForwardDiff.derivative(u->reflected(u,0.,0.),0.)≈-0.6/2.5 rtol=8eps()
        @test ForwardDiff.derivative(u->ForwardDiff.derivative(
            v->reflected(u,v,0.),0.),0.)≈-0.16/2.5 rtol=8eps()
        @test iszero(ForwardDiff.derivative(u->ForwardDiff.derivative(
            t->reflected(u,0.,t),0.),0.))
    end
end

@testset "Oblique rays with rounded rotations and independent scales" begin
    for angle in (0.217,1.743),h in (-1e-10,0.,1e-10)
        ray(t)=(cos(angle+t),sin(angle+t))
        f0,fn=ray(0.),ray(5pi/4)
        p,q=3.,3pi/2-3+h
        s,o=ray(p),ray(q)
        expected=reflection_oracle(fn,s,o)
        d=F.wedge_cartesian_detunings(q,p,1.25,f0,fn,o,s)[3]
        @test d≈Float64(expected)/2.5 rtol=4eps() atol=0
        @test sign(d)==sign(expected)
    end
    setprecision(BigFloat,192) do
        a,b=ldexp(BigFloat(1),7000),ldexp(BigFloat(1),-7000)
        q,p,n=BigFloat(pi)/2,BigFloat(pi),BigFloat(1.25)
        f0,fn=(2a,a),(-a,-3a)
        s,o=(-2b,-b),(-a,2a)
        d=F.wedge_cartesian_detunings(q,p,n,f0,fn,o,s)[3]
        @test precision(d)==192 && iszero(d)
        ref=F._wedge_detuning_reference(q,p,n,f0,fn,o,s)
        @test ref.cartesian[3] && ref.detunings[3]==d
        # Mixed face coefficients restored only in the caller's workspace.
        seed,scale=BigFloat(1e-320),BigFloat(1e300)
        function work(u,v)
            f=(a*(-1+u),a*(-3+seed*v))
            return scale*F._wedge_detunings_in_workspace(ref,q,p,n,f0,f,o,s).detunings[3]
        end
        mixed=ForwardDiff.derivative(zero(a)) do u
            ForwardDiff.derivative(v->work(u,v),zero(a))
        end
        @test mixed≈(-16*scale*seed)/(100*2n) rtol=64eps(BigFloat) atol=0
    end
end

@testset "Polygon reflection at the two ends of a diagonal facet" begin
    for T in (Float16,Float32,Float64), power in (-exponent(floatmax(T))+1,0,exponent(floatmax(T))-4)
        z=zero(T)
        a=ldexp(one(T),power)
        # The reflected propagation is exactly (0,-1). Only the closed
        # interval [0,a] reaches the first facet for a receiver at y=-a.
        p=F.PolygonScatterer([(z,z),(a,a),(z,2a)])
        reflected(x,y)=any(ray->ray.facet==1,F.polygon_go_rays(p,(x,y),z).reflections)
        for x in (prevfloat(z),z,nextfloat(z),prevfloat(a),a,nextfloat(a))
            @test reflected(x,-a)==(z<=x<=a)
        end
        # A receiver on the facet sees the direct and the reflected ray.
        @test reflected(a/2,a/2)
        @test !reflected(a/2,a)
    end
    # Keep nested source derivatives on a fixed visibility branch.
    p=F.PolygonScatterer([(0.,0.),(1.,1.),(0.,2.)])
    bearing(t)=only(F.polygon_go_rays(p,(.5,-1.),t).reflections).source_bearing
    @test ForwardDiff.derivative(t->bearing(t)[1],0.)≈1. rtol=4eps()
    @test ForwardDiff.derivative(t->ForwardDiff.derivative(u->bearing(u)[2],t),0.)≈-1. rtol=4eps()
end

@testset "Polygon field on and along its facets" begin
    corners=[(0.,0.),(1.,0.),(1.,1.),(0.,1.)]
    square=F.PolygonScatterer(corners)
    total(x,y,beta,pol;modes=:full)=F.polygon_total(square,(x,y),beta,40.,pol;modes)
    # The soft field vanishes on the conductor.
    for x in (.25,.5,.75)
        @test abs(total(x,1.,1.2,:soft))<1e-12
        @test total(x,1.,1.2,:hard)≈total(x,1+1e-9,1.2,:hard) atol=1e-6
    end
    # The wave runs along two facets. The field is symmetric about the center
    # line. Where the shadow of a lower corner begins, the jumps of the direct
    # ray and of the ray from this corner cancel.
    for (x,y) in ((.8,-1.),(1.3,-.5),(1.6,.4),(1.,.4),(1.,-1.)), pol in (:soft,:hard)
        @test total(x,y,pi/2,pol)≈total(1-x,y,pi/2,pol) atol=1e-10
    end
    # Both lower corners are reached along a facet, and a point on a facet sees
    # both of its ends.
    @test all(j->F.vertex_lit(square,j,pi/2),1:4)
    @test [F.vertex_visible(square,j,(0.,.4)) for j in 1:4]==[true,false,false,true]
    @test [F.vertex_visible(square,j,(1.,.4)) for j in 1:4]==[false,true,true,false]
    lower=[:full,:full,:delete,:delete]
    for y in (-1.,-4.), x in (0.,1.)
        @test total(x+1e-10,y,pi/2,:hard;modes=lower)≈total(x-1e-10,y,pi/2,:hard;modes=lower) atol=1e-7
        # In line with a side, the ray from the upper corner cancels the soft
        # direct ray. The hard field has the limit from the lit side.
        @test abs(total(x,y,pi/2,:soft))<1e-12
        @test total(x,y,pi/2,:hard)≈total(x+(2x-1)*1e-10,y,pi/2,:hard) atol=1e-7
    end
    # A ray that passes the other end of a facet has the mean of both sides.
    for x in (0.,1.), pol in (:soft,:hard)
        sides=[total(x+h,2.5,-1.4,pol) for h in (-1e-10,1e-10)]
        @test total(x,2.5,-1.4,pol)≈sum(sides)/2 atol=1e-7
    end
    # Turning and moving the square rounds the coordinates and the bearing.
    # No ray may appear or vanish.
    for (x,source) in (((.5,1.),(3.,7.)),((.5,0.),(0.,1.)),((1.,.25),(0.,1.)),((0.,.25),(0.,1.)),
                       ((1.3,-.5),(0.,1.)),((1.,-1.),(0.,1.)),((0.,-1.),(0.,1.)),((1.,2.5),(1.,-9.)))
        beta=atan(source[2],source[1])
        for (angle,shift) in ((.3,(0.,0.)),(2.1,(0.,0.)),(4.4,(3.,-7.)),(5.6,(90.,-40.)),(1.1,(-25.,60.))), pol in (:soft,:hard)
            c,s=cos(angle),sin(angle)
            move(v)=(c*v[1]-s*v[2]+shift[1],s*v[1]+c*v[2]+shift[2])
            phase=cis(40*(cos(beta+angle)*shift[1]+sin(beta+angle)*shift[2]))
            moved=F.polygon_total(F.PolygonScatterer(move.(corners)),move(x),beta+angle,40.,pol)
            @test moved≈phase*total(x...,beta,pol) atol=1e-8
        end
    end
    # An integer receiver is the same point as its float. The vertices of a
    # turned square are rounded, so no exact side of a facet exists.
    for angle in .05:.6:6.2, m in ((.5,1.),(1.,.3),(.2,0.),(0.,.7)), pol in (:soft,:hard)
        c,s=cos(angle),sin(angle)
        turned=F.PolygonScatterer([(c*(v[1]-m[1])-s*(v[2]-m[2]),s*(v[1]-m[1])+c*(v[2]-m[2])) for v in corners])
        beta=atan(m[2]-.5,m[1]-.5)+angle+.4
        @test F.polygon_total(turned,(0,0),beta,40.,pol)==F.polygon_total(turned,(0.,0.),beta,40.,pol)
        @test abs(F.polygon_total(turned,(0,0),beta,40.,:soft))<1e-12
    end
end

# One vertex needs its two facets. Its cost must not grow with the polygon.
_lit_bytes(p)=@allocated UTDKernels.FaceEdge.vertex_lit(p,1,.3)
_visible_bytes(p)=@allocated UTDKernels.FaceEdge.vertex_visible(p,1,(2.,.1))
@testset "The cost of one vertex does not depend on the number of sides" begin
    small,large=UTDKernels.FaceEdge.regular_polygon.((8,512),1.)
    for bytes in (_lit_bytes,_visible_bytes)
        bytes(small)
        @test bytes(large)<=bytes(small)
    end
end

@testset "Reflected endpoints retain the original point differences" begin
    firstfacet(p,x)=any(r->r.facet==1,F.polygon_go_rays(p,x,0.).reflections)
    # The first facet reflects vertically down from the origin. At r=1
    # the displacement from the distant endpoint rounds onto the line.
    a=2.0^54
    p=F.PolygonScatterer([(-a,-a),(0.,0.),(-a,a)])
    @test firstfacet(p,(0.,-1.))
    @test !firstfacet(p,(0.,1.))
    for pol in (:soft,:hard), modes in (:full,[:delete,:full,:delete])
        total(r)=F.polygon_total(p,(0.,-r),0.,30.,pol;modes)
        @test abs(total(nextfloat(1.))-total(1.))<64eps()
    end
    # At the remote vertex the ray nearly grazes the 7π/4 face. A one-ulp
    # step in the rounded range alone would turn its phase by 120 radians.
    for k in (10.,30.,120.), r in (prevfloat(1.),1.,nextfloat(1.))
        s=hypot(BigFloat(a),BigFloat(a)-r)
        c=F.wedge_coefficients(7pi/4,3pi/2,7/4,k,Float64(s))
        target=c.Dh*ComplexF64(cis(-k*(s+a)))/sqrt(Float64(s))
        point=(0.,-r)
        total=F.polygon_total(p,point,0.,k,:hard;modes=[:full,:delete,:delete])
        @test abs(total-F.polygon_go(p,point,0.,k,:hard)-target)<4eps()
    end

    # The ray reflected by (1,2) travels along (3,−4). Perturbing x
    # leaves the rounded displacement from either endpoint equal to (3,−4).
    for (j,v) in ((1,[(-3.,0.),(-2.,2.),(-4.,2.)]),(2,[(-4.,-2.),(-3.,0.),(-4.,2.)]))
        q=F.PolygonScatterer(v)
        for h in (-2.0^-55,prevfloat(0.),0.,nextfloat(0.),2.0^-55)
            x=(h,-4.)
            d=F.polygon_transition_detunings(q,j,x,0.)[j+2]
            lit=j==1 ? h>=0 : h<=0
            @test firstfacet(q,x)==lit
            @test signbit(d)==!lit
            @test abs(d)≈(4abs(h)/25)/(2F.vertex_wedge(q,j).n) rtol=8eps()
        end
    end

    # Rotating the facet by moving its first endpoint changes twice its
    # bearing. The signed numerator is π/2−2atan(1−h), n=7/4 at h=0.
    tilted(h)=F.PolygonScatterer([(0.,h),(1.,1.),(0.,2.)])
    offset(h)=F.polygon_transition_detunings(tilted(h),1,(0.,-1.),0.)[3]
    for h in (-2.0^-55,2.0^-55)
        @test firstfacet(tilted(h),(0.,-1.))==(h>0)
        @test offset(h)≈2h/7 rtol=8eps()
        @test ForwardDiff.derivative(offset,h)≈2/7 rtol=8eps()
        @test ForwardDiff.derivative(t->ForwardDiff.derivative(offset,t),h)≈
              2/7+8/(49π) rtol=8eps()
    end
end

@testset "Signed Cartesian reflection below the detuning range" begin
    for j in (3,4), h in (prevfloat(0.),0.,nextfloat(0.))
        q,p,n=j==3 ? (pi/2,Float64(pi),1.25) : (3pi/4,pi/4,1.25)
        rays(x)=j==3 ? ((1.,0.),(-1.,-1.),(x,2.),(-1.,0.)) :
                        ((1.,1.),(0.,-1.),(-2.,x),(0.,1.))
        offsets(x)=F.wedge_cartesian_detunings(q,p,n,rays(x)...)
        dark=j==3 ? h>0 : h<0
        d=offsets(h)
        @test iszero(d[j]) && signbit(d[j])==dark
        @test ForwardDiff.derivative(x->offsets(x)[j],h)==(j==3 ? -0.2 : 0.2)
        go=F.wedge_go_visibility(q,p,n;detunings=d)
        @test (j==3 ? go.reflectionn : go.reflection0)==!dark
        ref=F._wedge_detuning_reference(q,p,n,rays(h)...)
        @test isequal(d[j],ref.detunings[j])
        setprecision(BigFloat,512) do
            wide=map(v->BigFloat.(v),rays(h))
            work=F._wedge_detunings_in_workspace(ref,BigFloat(q),BigFloat(p),BigFloat(n),wide...)
            @test iszero(work.detunings[j]) && signbit(work.detunings[j])==dark
        end
    end
    # The first reflected pole has an exact zero and two nonzero offsets
    # that round to zero. Each GO jump must cancel its diffraction jump.
    p=F.PolygonScatterer([(0.,0.),(1.,1.),(0.,2.)])
    for pol in (:soft,:hard)
        total(x)=F.polygon_total(p,(x,-1.),0.,2pi,pol)
        for x in (prevfloat(0.),nextfloat(0.))
            @test abs(total(x)-total(0.))<64eps()
        end
    end
end

@testset "Direct incident pole on each side below the offset range" begin
    for j in (1,2), h in (prevfloat(0.),0.,nextfloat(0.))
        q,p,n=j==1 ? (pi/4,5pi/4,1.5) : (5pi/4,pi/4,1.5)
        # The local o face points down and right. The incident propagation
        # is ±x, so projection onto the normal to the shadow ray is exact.
        rays(x)=((1.,-1.),(-1.,-1.),(j==1 ? 2. : -2.,x),(j==1 ? -1. : 1.,0.))
        offsets(x)=F.wedge_cartesian_detunings(q,p,n,rays(x)...)
        d=offsets(h)
        go(x)=F.wedge_go_visibility(q,p,n;detunings=offsets(x)).incident
        dif(x)=F.wedge_pair_terms(q,p,n,4.,1.;detunings=offsets(x))[1]
        @test iszero(d[j]) && signbit(d[j])==(h<0)
        @test go(h)==(h>=0)
        @test dif(h) ≈ dif(1e-17*sign(h)) rtol=64eps()
        @test ForwardDiff.derivative(x->offsets(x)[j],h)≈1/6
        ref=F._wedge_detuning_reference(q,p,n,rays(h)...)
        @test isequal(d[j],ref.detunings[j])
        setprecision(BigFloat,512) do
            wide=map(v->BigFloat.(v),rays(h))
            work=F._wedge_detunings_in_workspace(ref,BigFloat(q),BigFloat(p),BigFloat(n),wide...)
            @test iszero(work.detunings[j]) && signbit(work.detunings[j])==(h<0)
        end
    end
end

@testset "Angular precision governs GO, KP and the far-field pole together" begin
    # The four boundary rays in order are +x, -x, +y and -x.
    for T in (Float16,Float32,Float64), j in 1:4
        x,z=one(T),zero(T)
        q,p,n=T.(((pi/4,5pi/4,1.5),(5pi/4,pi/4,1.5),
                  (pi/2,pi,1.25),(3pi/4,pi/4,1.25))[j])
        rays(h)=j<=2 ? ((x,-x),(-x,-x),(j==1 ? 2x : -2x,h),(j==1 ? -x : x,z)) :
                j==3 ? ((x,z),(-x,-x),(h,2x),(-x,z)) :
                       ((x,x),(z,-x),(-2x,h),(z,x))
        offsets(h)=F.wedge_cartesian_detunings(q,p,n,rays(h)...)
        dark=j==3 ? nextfloat(z) : prevfloat(z)
        d0,d1=offsets(z),offsets(dark)
        @test isequal(d0[j],z) && isequal(d1[j],-z)
        for pol in (:hard,:soft)
            function fields(d)
                go=sum(F.wedge_go_terms(q,p,n,4x,x,pol;detunings=d))
                c=F.wedge_coefficients(q,p,n,4x,x;detunings=d)
                return go,(pol===:hard ? c.Dh : c.Ds)*cis(-4x)
            end
            a,b=fields(d0),fields(d1)
            @test abs(a[1]-b[1])≈1 rtol=8eps(T)
            @test abs(sum(a)-sum(b))<8eps(T)
        end
        @test_throws DomainError F.wedge_pair_terms(q,p,n,4.,Inf;detunings=d0)
        # The regular partner cancels in the difference of the two sides.
        pair(h,L)=F.wedge_pair_terms(q,p,n,4.,L;detunings=offsets(h))[j<=2 ? 1 : 2]
        side=j==3 ? -1 : 1
        h=eps(T)
        expected=cot(side*atan(Float64(h),2.)/(2Float64(n)))
        @test real(pair(h,Inf)-pair(-h,Inf))≈expected rtol=8eps(T)
        # dδ/dh = side/(4n). The scaled pole derivative is -4i*n²*sqrt(k)*L.
        @test ForwardDiff.derivative(t->imag(pair(t,1.)),dark)≈-2side*n rtol=8eps(T)
    end
    # Widening a Cartesian offset or only one angle must not change its side.
    for (q,p,n) in ((Float32(pi/2),Float32(pi),1.25f0),
                     (Float32(pi/2),Float64(pi),1.25),
                     (pi/2,Float32(pi),1.25))
        rays=((1.,0.),(-1.,-1.),(nextfloat(0.),2.),(-1.,0.))
        d=F.wedge_cartesian_detunings(q,p,n,rays...)
        ref=F._wedge_detuning_reference(q,p,n,rays...)
        @test isequal(d[3],-0.) && isequal(d[3],ref.detunings[3])
        @test !F.wedge_go_visibility(q,p,n;detunings=d).reflectionn
        @test_throws DomainError F.wedge_pair_terms(q,p,n,4.,Inf;detunings=d)
    end
    for T in (Float16,Float32), pol in (:soft,:hard)
        z,x=zero(T),one(T)
        polygon=F.PolygonScatterer([(z,z),(x,x),(z,2x)])
        total(h)=F.polygon_total(polygon,(h,-x),z,4x,pol)
        @test abs(total(prevfloat(z))-total(z))<8eps(T)
    end
end

@testset "Both images of a screen boundary take the same side" begin
    # Sommerfeld's branch U(b)=exp(iK*cos(b))*erfc(-exp(i*pi/4)*sqrt(2K)*cos(b/2))/2
    # and its second derivative. The total field is smooth across a boundary.
    function curvature(b,K)
        A=cispi(.25)*cis(-K)*sqrt(K/2)/sqrt(pi)
        u=cis(K*cos(b))*erfc(-cispi(.25)*sqrt(2K)*cos(b/2))/2
        slope=-im*K*sin(b)*u-A*sin(b/2)
        return -im*K*(cos(b)*u+sin(b)*slope)-A*cos(b/2)/2
    end
    for K in (3.,40.), q in (.4,1.1,2.6,4.,5.2), center in (q+pi,q-pi,pi-q,3pi-q), h in (-1e-15,0.,1e-15), pol in (:soft,:hard)
        .05<center<2pi-.05 || continue
        p=center+h
        function total(t)
            d=F.wedge_cartesian_detunings(p+t,q,2.,(1.,0.),(1.,0.),(cos(p+t),sin(p+t)),(cos(q),sin(q)))
            c=F.wedge_coefficients(p+t,q,2.,K,1.;detunings=d)
            return sum(F.wedge_go_terms(p+t,q,2.,K,1.,pol;detunings=d))+(pol===:soft ? c.Ds : c.Dh)*cis(-K)
        end
        second=ForwardDiff.derivative(t->ForwardDiff.derivative(total,t),0.)
        @test second≈curvature(p-q,K)+(pol===:soft ? -1 : 1)*curvature(p+q,K) atol=1e-12K^2
    end
end

@testset "Adjacent KP images at a flat wedge" begin
    # The direct angles are π-3t apart. The two local offsets therefore
    # contain 3t/(2n) and (π(1−n)−3t/2)/n in either order.
    t=1e-9
    a,b=(cos(t),sin(t)),(-cos(2t),sin(2t))
    f0=(1.,0.)
    fn(n)=(-cospi(n-1),-sinpi(n-1))
    for j in 1:2
        q,p,o,s=j==1 ? (t,pi-2t,a,b) : (pi-2t,t,b,a)
        offsets(n)=F.wedge_cartesian_detunings(q,p,n,f0,fn(n),o,s)
        for n in (1-1e-10,1.,1+1e-10)
            d=offsets(n)
            @test F.wedge_go_visibility(q,p,n;detunings=d).incident
            @test d[j]≈1.5t/n rtol=4eps()
            @test d[3-j]≈(pi*(1-n)-1.5t)/n rtol=4eps()
            @test ForwardDiff.derivative(x->sum(offsets(x)[1:2]),n)≈-pi/n^2 rtol=4eps()
            ref=F._wedge_detuning_reference(q,p,n,f0,fn(n),o,s)
            work(x)=F._wedge_detunings_in_workspace(ref,BigFloat(q),BigFloat(p),x,
                    BigFloat.(f0),fn(x),BigFloat.(o),BigFloat.(s)).detunings
            @test ForwardDiff.derivative(x->sum(work(x)[1:2]),BigFloat(n))≈
                  -big(pi)/BigFloat(n)^2 rtol=4eps(BigFloat)
        end
    end
    # The neighboring image must not reverse the direct GO switch.
    n=1+t
    for h in (-t/1024,0.,t/1024)
        q,p=t+h,pi+t
        d=F.wedge_cartesian_detunings(q,p,n,f0,fn(n),(cos(q),sin(q)),(-a[1],-a[2]))
        @test F.wedge_go_visibility(q,p,n;detunings=d).incident==(h>=0)
        @test d[2]<0
    end
    # Round a Cartesian slope at the neighboring image, where subtraction
    # of two rounded angles would incorrectly create an exact pole.
    n=1-t
    x=1-n
    y=Float64(tan(2big(pi)*BigFloat(x)-atan(BigFloat(x))))
    for v in (prevfloat(y),y,nextfloat(y))
        d=F.wedge_cartesian_detunings(atan(x),atan(v,-1.),n,f0,fn(n),(1.,x),(-1.,v))
        exact=(2big(pi)*BigFloat(x)-atan(BigFloat(x))-atan(BigFloat(v)))/(2BigFloat(n))
        @test d[2]==Float64(exact)
    end
end

@testset "Stored precision of a widened angular chart" begin
    q,p,n=setprecision(BigFloat,64) do
        BigFloat(pi)/2,BigFloat(pi),BigFloat(1.25)
    end
    d=F.wedge_cartesian_detunings(q,p,n,(1.,0.),(-1.,-1.),(1e-100,2.),(-1.,0.))
    @test d[3]<0 && !F.wedge_go_visibility(q,p,n;detunings=d).reflectionn
end

@testset "Open incident interval at a nearly parallel edge" begin
    # For this CCW triangle, a line nearly parallel to the lower face
    # either misses the corner or crosses the strict interior. Direct
    # half-plane clipping on the exact binary inputs gives these signs.
    for (lastpoint,y,d,blocked) in (
        ((-1.,5.),1.500000000000001,(-0.7071067811865468,-0.7071067811865482),true),
        ((-2.,1.),1.5000000000000004,(-0.7071067811865471,-0.7071067811865479),false))
        for scale in (0x1p-550,1.,0x1p550)
            p=F.PolygonScatterer([(0.,0.),(scale,scale),scale.*lastpoint])
            @test F.incident_blocked(p,scale.*(1.5,y),d)==blocked
            @test !F.incident_blocked(p,scale.*(1.5,1.5),(-1.,-1.))
        end
    end
    for (P,T) in ((Float16,Float32),(Float32,Float64))
        h=eps(P)/8
        p=F.PolygonScatterer([(P(0),P(0)),(P(1),P(1)),(P(0),P(2))])
        @test !F.incident_blocked(p,(-h,-2h),(one(T),one(T)+T(h)/2))
        @test F.incident_blocked(p,(-h,-2h),(one(T),one(T)+2T(h)))
    end
end

@testset "Exact incident queries retain strict sides" begin
    a=Int64(1)<<53
    p=F.PolygonScatterer([(0,a),(2,a),(2,a+4),(0,a+4)])
    # Integers a+1 and a+3 round to the two horizontal facets.
    for j in 0:4
        x=(-1,a+j)
        @test F.incident_blocked(p,x,(1,0))==(0<j<4)
        @test F.polygon_go_rays(p,x,0.).direct==!(0<j<4)
    end
    q=F.PolygonScatterer([(0,0),(1,0),(1,1),(0,1)])
    for j in -1:1
        # At x=0 this line has height a/(a+j). Equality is tangent.
        @test F.incident_blocked(q,(-1,0),(a+j,a))==(j>0)
        @test F.incident_blocked(q,(-1.,0.),((a+j)//a,1.))==(j>0)
        for b in (2a,3a+1)
            @test F.incident_blocked(q,(-1,(b+j)//b),(1.,0.))==(j<0)
        end
    end
end

@testset "Rational polygon endpoints align with their pole offsets" begin
    a=Int64(1)<<54
    square=F.PolygonScatterer([(0,0),(1,0),(1,1),(0,1)])
    mirror=F.PolygonScatterer([(-1,0),(0,0),(0,1),(-1,1)])
    for j in -1:1
        y=(a+j)//a
        @test F.polygon_go_rays(square,(-1,y),0.).direct==(j>=0)
        reflected=F.polygon_go_rays(mirror,(1,y),0.).reflections
        @test any(r->r.facet==2,reflected)==(j<=0)
        direct=F.polygon_transition_detunings(square,4,(-1,y),0.)[2]
        image=F.polygon_transition_detunings(mirror,3,(1,y),0.)[4]
        @test direct≈atan(j/a)/3 rtol=4eps()
        @test image≈-atan(j/a)/3 rtol=4eps()
        @test signbit(direct)==(j<0) && signbit(image)==(j>0)
    end
    # The first facet reflects along (3,-4). All three x coordinates
    # round to the same number. The middle ray is exactly on the endpoint.
    p=F.PolygonScatterer([(-3,0),(-2,2),(-4,2)])
    n=F.vertex_wedge(p,1).n
    for j in -1:1
        x=((-18a+j)//(7a),-4//7)
        reflected=F.polygon_go_rays(p,x,0.).reflections
        @test any(r->r.facet==1,reflected)==(j>=0)
        d=F.polygon_transition_detunings(p,1,x,0.)[3]
        @test d≈atan(4j,25a+3j)/(2n) rtol=4eps()
        @test signbit(d)==(j<0)
    end
end

@testset "Exact queries use the same displacement at each precision" begin
    for T in (Float16,Float32,Float64)
        p=F.PolygonScatterer(Tuple{T,T}[(0,0),(1,0),(1,1),(0,1)])
        n=F.vertex_wedge(p,4).n
        for b in (Int64(1)<<30,Int64(1)<<54), j in (-1,1)
            y=(b+j)//b
            d=F.polygon_transition_detunings(p,4,(-1,y),zero(T))[2]
            @test d≈atan(j/b)/(2n) rtol=4eps()
            close=F.polygon_transition_detunings(p,3,(y,1),zero(T))
            far=F.polygon_transition_detunings(p,3,(1+j/2,1.),zero(T))
            @test close==far
        end
    end
end

@testset "Isolated higher images use their actual pole side" begin
    # For the incident pair β = ±π/2 at v=1. For the two reflected
    # images the sums are π/2 and π/4. In each chart, atan(v,2) is
    # the only varying angle. Its derivative at v=1 is 2/5.
    function rays(j,v,n)
        a=(2.,v)
        b=j<=2 ? (-1.,2.) : j==3 ? (1.,2.) : (3.,1.)
        o,s=j==1 ? (b,a) : (a,b)
        (atan(o[2],o[1]),atan(s[2],s[1]),n,(1.,0.),(cospi(n),sinpi(n)),o,s)
    end
    for j in 1:4
        n=j<=2 ? 0.75 : 0.375
        side=j==3 ? 1 : -1
        coeff=map((prevfloat(1.),1.,nextfloat(1.))) do v
            g=rays(j,v,n)
            d=F.wedge_cartesian_detunings(g...)
            endpoint(L)=F.wedge_coefficients(g[1:3]...,3.,L;detunings=d)
            if v==1
                @test isequal(d[j],0.)
                @test_throws DomainError endpoint(Inf)
            else
                @test d[j]≈side*atan(2(v-1),4+v)/(2n) rtol=4eps()
                @test isfinite(endpoint(Inf).Dh)
            end
            j<=2 ? endpoint(2.).De : endpoint(2.).Df
        end
        @test coeff[3]-coeff[1]≈-side*sqrt(2.) rtol=24eps()
        @test coeff[2]≈coeff[2+side] rtol=24eps()
        delta(v)=F.wedge_cartesian_detunings(rays(j,v,n)...)[j]
        @test ForwardDiff.derivative(delta,1.)≈side/(5n) rtol=4eps()
    end
end

@testset "KP orders beyond the phase resolution of ψ" begin
    for (T,b) in ((Float16,7),(Float32,14),(Float64,29))
        n=ldexp(one(T),-b)
        p=n*T(pi)/2
        o=(cos(p),sin(p))
        d=F.wedge_cartesian_detunings(p,p,n,(one(T),zero(T)),(cospi(n),sinpi(n)),o,o)
        @test isequal(d[1:2],(zero(T),zero(T)))
        @test first(F.wedge_pair_terms(p,p,n,4.,1.;detunings=d))≈2n*sqrt(pi)*(1+im)
        @test_throws DomainError F.wedge_pair_terms(p,p,n,4.,Inf;detunings=d)
    end
    for (T,b) in ((Float16,14),(Float32,26),(Float64,55))
        # 1/(2n)=2^b/3 has residue ±1/3. Neither the order nor the
        # squared distance to the transition need fit in type T.
        n=ldexp(T(1.5),-b)
        p=n*T(pi)/2
        r=iseven(b) ? 1 : -1
        @test UTDKernels.kp_Nj(zero(T),1,n)==div((1<<b)-r,3)
        @test first(F.wedge_pair_terms(p,p,n,4.,Inf))≈r/sqrt(3.) rtol=4eps(T)
        @test abs(F.wedge_coefficients(p,p,n,4.,1.).De)≈pi/(3sqrt(3.)) rtol=4eps(T)+8n
    end
    w=UTDKernels.Wedge(pi*ldexp(1.5,-55))
    n=UTDKernels.wedge_n(w)
    b=w.alpha/8
    pair(x)=UTDKernels.two_term_kernel(x,w,4.,Inf)
    # Independent 512-bit unreduced arguments check both the kernel
    # and its β derivative, including the sign of the image product.
    g,dg=setprecision(512) do
        a(s)=(big(pi)+s*BigFloat(b))/(2BigFloat(n))
        sum(cot(a(s)) for s in (-1,1)),sum(-s*csc(a(s))^2/(2BigFloat(n)) for s in (-1,1))
    end
    @test pair(b)≈g rtol=8eps()
    @test UTDKernels.two_term_kernel_derivative(b,w,4.,Inf)≈dg rtol=8eps()
end

@testset "Angular periods, exchange symmetry and grazing scales" begin
    # At a binary submultiple of π the two opposite images meet on
    # both faces. On the adjacent samples they cancel instead.
    for T in (Float16,Float32,Float64), b in (1,2,7,17)
        n=ldexp(one(T),-b)
        a=n*T(pi)
        direct,reflected=F.wedge_pair_terms(a,a,n,4.,1.)
        @test direct≈2n*sqrt(pi)*(1+im)
        @test reflected==direct
        # prevfloat(a)+a can round straight back to 2a.
        other=prevfloat(2a)-a
        @test other+a==prevfloat(2a)
        @test iszero(last(F.wedge_pair_terms(other,a,n,4.,Inf)))
    end
    # The axis period is represented at the seam only. A subnormal
    # α rounded up to 13 ulps must not shift a ray at 14 ulps.
    nsub=ldexp(Float16(1),-22)
    subray=14nextfloat(zero(nsub))
    subterms=UTDKernels.kp_four_terms(subray,zero(nsub),nsub)
    for j in 1:2
        @test UTDKernels._kp_transition_detuning(j,subterms,nsub)≈(-1)^(j-1)*(1.75-pi) rtol=8eps()
    end
    @test UTDKernels.kp_Nj(nextfloat(pi/2),1,1.5)==1
    w=UTDKernels.Wedge(0.18pi)
    b=nextfloat(6w.alpha-pi)
    # A rounded α/π shifts an isolated pole. The binary opening itself
    # defines the grazing kernel, including the exchange of the rays.
    ref=setprecision(384) do
        n=BigFloat(w.alpha)/big(pi)
        sum(-s*csc((big(pi)+s*BigFloat(b))/(2n))^2/(2n) for s in (-1,1))
    end
    @test UTDKernels.two_term_kernel_derivative(b,w,4.,Inf)≈ref rtol=8eps()
    for L in (1.,Inf)
        g(x)=UTDKernels.two_term_kernel(x,w,4.,L)
        slope(x)=UTDKernels.two_term_kernel_derivative(x,w,4.,L)
        @test g(-b)==g(b) && slope(-b)==-slope(b)
        @test ForwardDiff.derivative(x->real(g(x)),b)≈real(slope(b)) rtol=64eps()
    end
    n=ldexp(Float16(3),-19)
    w16=UTDKernels.Wedge(n*Float16(pi))
    h=nextfloat(zero(n))
    @test !UTDKernels.grazing_interval_report(w16,UTDKernels.RayAngles(n/2,h),
        Float16(512),Float16(512);allow_interior=true,x_margin=1e-4).valid
    for f in (UTDKernels.two_term_kernel,UTDKernels.two_term_kernel_derivative)
        @test f(n/2,w16,Float16(512),Float16(512))≈f(n/2,w16,512.,512.) rtol=8eps()
        @test iszero(f(4e-168,UTDKernels.Wedge(pi/4),1e168,1e168))
    end
end

@testset "Radial motion keeps its zero angular derivative" begin
    # The angle between two rays does not depend on their lengths. The radial
    # coefficient cancels, so two workspaces share none of its digits.
    for T in (Float64,BigFloat), t in (T(.05),T(.3),T(1.2)), side in (-1,1)
        a=(cos(t),sin(t));b=(-a[1],-a[2]*(1+12side*eps(T)))
        angle(r)=F.signed_angle2(a,(r*b[1],r*b[2]))
        @test sign(angle(one(T)))==-side
        @test abs(ForwardDiff.derivative(angle,one(T)))<1e-60
        @test abs(ForwardDiff.derivative(r->ForwardDiff.derivative(angle,r),one(T)))<1e-60
        @test ForwardDiff.derivative(x->F.signed_angle2((x*a[1],a[2]),b),one(T))≈a[1]*a[2] rtol=64eps(T)
    end
    for n in (1.2,1.5,2.), q in (.1,.4,1.1), e in (-4e-16,4e-16)
        p=q+pi+e
        p<n*pi || continue
        offset(r)=F.wedge_cartesian_detunings(p,q,n,(1.,0.),(cospi(n),sinpi(n)),
            (r*cos(p),r*sin(p)),(cos(q),sin(q)))[2]
        @test abs(ForwardDiff.derivative(offset,1.))<1e-60
        @test abs(ForwardDiff.derivative(r->ForwardDiff.derivative(offset,r),1.))<1e-60
    end
    # Turning all rays together does not change an offset either.
    for n in (1.2,1.5,2.), q in (.1,.4,1.1), (j,center) in ((2,q+pi),(4,pi-q)), e in (-8e-16,8e-16)
        p=center+e
        p<n*pi || continue
        ray(t,w)=(cos(t+w),sin(t+w))
        turned(w)=F.wedge_cartesian_detunings(p,q,n,ray(0.,w),ray(n*pi,w),ray(p,w),ray(q,w))[j]
        @test abs(ForwardDiff.derivative(turned,0.))<1e-60
    end
end
end
