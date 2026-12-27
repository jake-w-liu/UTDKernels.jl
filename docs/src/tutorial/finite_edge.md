# [Finite-Edge Endpoint Transitions](@id finite_edge)

An infinite straight-edge ray assumes that the axial propagation stationary
point lies on the edge. A finite segment introduces another transition: the
stationary point can cross either endpoint as the source, observer, or segment
moves. Discarding the ray with a binary segment test creates a discontinuity,
although the finite line integral is continuous.

UTDKernels evaluates the smooth scalar or componentwise integral

```math
I(a,b)=\int_a^b A(s)\exp[-i k\Phi(s)]\,d s,
\qquad
\Phi(s)=R_s(s)+R_p(s),
```

with the package's ``\exp(+i\omega t)`` convention. The formulation assumes a
straight edge, one nondegenerate propagation stationary point, and an amplitude
that is smooth on the stationary endpoint scale.

## Geometry and exact phase coordinate

Construct the source and observer geometry from their positive transverse
ranges and axial coordinates:

```julia
geometry = FiniteEdgeGeometry(
    1.0,   # source transverse range
    1.4,   # observer transverse range
   -0.6,   # source axial coordinate
    0.9,   # observer axial coordinate
)
```

`finite_edge_phase_data(geometry)` returns the stationary coordinate ``s_0``,
stationary phase ``\Phi_0``, and phase derivatives through fourth order. The
signed coordinate returned by `finite_edge_phase_coordinate` satisfies

```math
\Phi(s)=\Phi_0+t(s)^2.
```

Subtracting ``\Phi_0`` from the sum of two rounded ranges can erase a
small displacement from the stationary point. To see how to retain it,
let ``x=s-s_0`` and project each leg onto its direction at ``s_0``. Call
the projections ``p_j`` and the ranges ``R_j``. The transverse component
of the stationary unit direction is ``\eta=(\rho_s+\rho_p)/\Phi_0`` for
both legs. The projections sum to ``\Phi_0``, and Pythagoras gives

```math
R_j-p_j=x^2 B_j^2,\qquad B_j=\frac{\eta}{\sqrt{R_j+p_j}},\qquad
t=x\sqrt{B_s^2+B_p^2}.
```

For a negative projection the solver uses
``B_j=\sqrt{R_j-p_j}/|x|`` to avoid cancellation in the denominator.
The derivative follows from
``(R_j-p_j)'=x B_j^2(1+R_j(s_0)/R_j)``. This form also works for a
nearly axial link, where the two signed range derivatives can round
to opposite unit values.

The inverse series is ``s=s_0+\alpha t+\beta t^2+\gamma t^3+O(t^4)``.
At large ranges, the third and fourth phase derivatives can round to
zero while these coefficients are still significant. Keep the object
returned by `finite_edge_phase_data(geometry)`. It retains the two
transverse ranges so that the inverse series can use their ratio.
With ``D=(\rho_p-\rho_s)/(\rho_p+\rho_s)``,
``q=(z_p-z_s)/(\rho_s+\rho_p)`` and ``c=\sqrt{1+q^2}``, matching the
powers through fourth order in ``\Phi(s)-\Phi_0=t^2`` gives

```math
\alpha^2=\frac{2c^3\rho_s\rho_p}{\rho_s+\rho_p},\quad
\beta=qcD,\qquad
8\alpha\gamma=c^2\left[1+3D^2+4q^2(2D^2-1)\right].
```

The seven-argument `FiniteEdgePhaseData` constructor still accepts
precomputed derivatives. Such inputs cannot recover the sign of a
third derivative already rounded to zero.

## Local amplitude data

Supply the physical amplitude value and its first two axial derivatives at
``s_0``:

```julia
amplitude = FiniteEdgeAmplitude(A0, A1, A2)
```

The amplitude coefficients may be real or complex but must be finite. A vector
or dyadic amplitude is evaluated componentwise with the same geometry and
Fresnel moments.

## Endpoint-uniform evaluation

For physical endpoints `a` and `b`, evaluate the quadratic approximation with

```julia
value = finite_edge_epm(a, b, k, geometry, amplitude; order=2)
```

`order=0`, `1`, or `2` retains the corresponding transformed-amplitude terms.
The evaluator uses closed moments

```math
J_n=\int_{t_a}^{t_b} t^n\exp(-i k t^2)\,d t,
\qquad n=0,1,2.
```

When both endpoints lie on the same side of zero, the constant in
the Fresnel primitive cancels. Subtracting the two tails directly
retains the small difference. The solver evaluates the oscillatory
carrier with the original ``k`` and ``t``. In normalized Fresnel
coordinates it reduces the square in half turns before introducing
``\pi``. For small phase changes the solver integrates over the short interval
directly. The signed width matters here. Two distinct physical endpoints
can round to the same `t`, so `finite_edge_epm` also uses the physical
length and a divided difference of the two ranges.

Reversing the endpoints changes the sign of the result. Equal endpoints return
zero. As ``\sqrt{k}\,t_a\to -\infty`` and ``\sqrt{k}\,t_b\to +\infty``,
the order-zero term approaches `finite_edge_stationary_phase`.

## Endpoint and scene derivatives

The derivative with respect to a moving upper endpoint is

```julia
dI_db = finite_edge_endpoint_derivative(b, k, geometry, amplitude)
```

Negate this value for a moving lower endpoint. The endpoint derivative retains
its finite stationary limit. The complete evaluator is ForwardDiff-compatible,
so a caller can differentiate source/observer geometry while rebuilding local
amplitude data from the same differentiable parameters.

A common translation of the axial coordinates leaves the integral unchanged.
The solver forms endpoint displacements from the original coordinates to
preserve this symmetry. The carrier uses the represented stationary distance
``\Phi_0``. If its rounding error times ``k`` is significant, supply the
geometry in higher precision before computing the stationary data.

When derivatives of the transformed amplitude, stationary phase, and endpoint
coordinates are already available, `finite_edge_parameter_derivative`
assembles the same derivative without differentiating through the evaluator.
For a short segment near grazing, both endpoint derivatives can round to
the same value even though their difference determines the response.
Differentiate `finite_edge_epm` directly for such motions, or compute and
supply the endpoint derivatives in higher precision.

## Scope and routing

This API is a local smooth-propagation kernel. It does not supply a complete
incremental diffraction coefficient or a full electromagnetic field model.
Do not polynomially expand a singular shadow-boundary factor across the
stationary endpoint layer. Keep that factor in its appropriate canonical
uniformization or route the contribution to a quadrature that resolves it.

Curved edges, vertices, multiple stationary points, and electrically remote
tails require additional canonical or nonstationary treatment.

The unit of length is free, but the third phase derivative falls with the
square of the lengths. Beyond about ``10^{150}`` units in binary64 and
``10^{18}`` units in binary32 it leaves the range of the type.
