# API Reference

## Types

```@docs
EXP_IWT
PhasorConvention
Wedge
RayAngles
Distances
GrazingIntervalReport
GrazingEvalInfo
GrazingDomainError
FaceEdgeDomainError
PassiveSheetError
FiniteEdgeGeometry
FiniteEdgePhaseData
FiniteEdgeAmplitude
FiniteEdgeTransformData
```

## Wedge parameters

```@docs
wedge_n
wedge_nu
effective_L
```

## Angle utilities

```@docs
wrap_angle
```

## Transition function

```@docs
F_utd
F_utd!
F_utd_prime
F_utd_minus_one
F_utd_second
is_passive_transition_argument
passive_wavenumber
```

For positive real binary inputs from 4, `F_utd_prime` and `F_utd_second` share
Gaussian rational quadrature on `[4,64)` and the 32-term inverse-power series
from 64. Below 4, `F_utd_prime` retains its differential identity and
`F_utd_second` retains its passive small/direct backend. Real
`F_utd` AD uses the same first derivative at every positive argument.
Its Float32 and Float64 primal values use the scaled polynomials of the
scalar method. The derivative keyword accepts `64` or the historical alias
`35`; both choose the current binary policy. The existing BigFloat
`F_utd_prime` route remains a fixed-series approximation for `x≥35`, without
an arbitrary-precision accuracy claim; smaller finite BigFloat arguments and
BigFloat `F_utd`/`F_utd_second` remain unsupported.

`is_passive_transition_argument` uses the original coordinate signs when
`axis_rtol=0`. If floating division erases a nonzero component outside the
sector, the predicate recomputes the normalized coordinates from the original
coordinates and positive tolerance in a bounded floating workspace. This
recovery preserves the stored precision of floating inputs. During recovery, an input whose
stored floating precision exceeds the workspace limit raises `ArgumentError`;
inputs or normalized coordinates that remain unrepresentable raise
`DomainError`.

## Correlation-aware bivariate transition

```@docs
bivariate_fresnel_transition
bivariate_mechanism_weights
bivariate_transition_hessian
```

The bivariate API supplies a canonical correlated switching factor and its
normalized quadratic-phase map. It is not a complete electromagnetic
double-diffraction coefficient.

## Curvature-measure seam limits

```@docs
intrinsic_seam_coefficient
curvature_measure_sum
debiased_curvature_measure_sum
curvature_continuum_harmonic
```

The sums are normalized local seam-consistency diagnostics. They do not replace
creeping waves or supply a complete field for a faceted body.

## Clustered-pole multipole transitions

```@docs
MultipoleEvaluationInfo
faddeeva_divided_difference
faddeeva_divided_difference_with_condition
multipole_transition
multipole_transition_with_info
```

These functions evaluate a scalar Gaussian saddle--pole canonical factor.
Residues, pole sheets, boundary conditions, and complete mechanism matching
remain caller responsibilities.

## Coordinate-invariant Hessian metrics

```@docs
hessian_metric_q2
hessian_effective_L
hessian_transition_coordinate
hessian_transition_argument
directional_effective_L
```

The metric supplies an astigmatic canonical coordinate and UTD argument. It
does not construct geometry-specific residues, spreading, or diffraction
amplitudes.

## Null-uniform Faddeeva moments

```@docs
faddeeva_moments
null_uniform_transition
shifted_null_transition
```

The hierarchy accepts caller-supplied scalar amplitude coefficients. Vector
transport, physical matching, pole sheets, and complete diffraction assembly
remain caller responsibilities.

## Continuous-order saddle--endpoint transitions

```@docs
continuous_order_transition
scaled_continuous_order_transition
continuous_order_moment
```

These functions evaluate one scalar canonical endpoint--saddle neighborhood
after the local order, signed coordinate, and analytic amplitude coefficients
are known. Geometry reduction, vector transport, boundary conditions, and the
nonstationary complement remain caller responsibilities.

## Distributional shadow-boundary sensitivity

```@docs
shadow_switch
shadow_sensitivity_kernel
shadow_sensitivity_multiplier
shadow_sensitivity_pullback
```

The distributional interpretation applies to a retained phase-demodulated
real simple-pole branch acting on smooth or bandwidth-controlled quantities.
These functions do not differentiate discrete path topology or estimate the
error of a complete physical field.

## Finite-edge endpoint-uniform integral

```@docs
finite_edge_distances
finite_edge_phase
finite_edge_phase_derivative
finite_edge_phase_observer_derivative
finite_edge_phase_data
finite_edge_transform_data
finite_edge_phase_coordinate
finite_edge_coordinate_derivative
finite_edge_fresnel_cs
finite_edge_fresnel_moments
finite_edge_epm
finite_edge_endpoint_derivative
finite_edge_parameter_derivative
finite_edge_stationary_phase
```

The finite-edge API evaluates the smooth scalar or componentwise propagation
integral on a straight segment. The caller supplies local amplitude derivatives
through `FiniteEdgeAmplitude`; singular shadow-boundary factors must remain in
their own canonical uniformization.

## Diffraction coefficients

```@docs
wedge_DsDh
pec_wedge_DsDh
pec_wedge_face_edge
pec_wedge_intrinsic_score
pec_wedge_DsDh_grazing
pec_wedge_DsDh_grazing_info
pec_wedge_Ds_linear
grazing_interval_report
grazing_local_angles
two_term_kernel
two_term_kernel_derivative
pec_wedge_apply_sh
spreading_factor
```

`wedge_DsDh` is the recommended entry point. It returns the four-term result away
from grazing. Near a face it uses either an algebraic difference in the
zero-image sector or the certified continuation. Reciprocity allows either
ray to approach the face. The router covers both faces of interior and exterior
wedges and uses a closed form for `L = Inf`. Plane-wave
incidence alone has `sp = Inf` and gives `L = s`, generally finite. The router also
dispatches the three-distance PEC form and impedance wedges to their evaluators.
For the standard PEC signs, a three-distance call whose three distances are
exactly equal delegates to the common-distance router and retains the certified
grazing continuation.

For interior wedges, the four-term pairing uses the
[Hutchins--Kouyoumjian arbitrary-angle nearest-integer construction](https://doi.org/10.21236/AD0699228)
in KP transition-function form.

`pec_wedge_DsDh` provides both:
- a single-`L` API for standard KP usage, and
- a three-distance (`Li`, `Lro`, `Lrn`) API for separated incident/reflection transition distances.

`pec_wedge_face_edge` is restricted to the midpoint slice
`phi+phip=wedge.alpha`. It forms
the intrinsic incident-pair residual before the face contribution is added,
so it should be used for the local diagnostic decomposition rather than
recovering `edge` from `(Dh + Ds)/2`. The checked five-argument overload carries
an independently known `epsilon = wedge.alpha/pi - 1` when rounding the wedge
angle would otherwise discard significant defect digits.

The continuation `pec_wedge_DsDh_grazing` accepts `allow_interior` and
`allow_infinite_L` for interior wedges and the infinite-distance limit; the latter is an
exact closed form that is accurate up to a genuine cotangent pole.
Its Gauss–Legendre `order` defaults to 8 and is bounded to `1:256`. The `face`
keyword is `:auto`, `:o`, or `:n`. For finite `L`, `order` is the starting rule;
the evaluator refines it until the highest-order estimate agrees with two
lower-order checks at `quadrature_rtol=1e-11` and `quadrature_atol=0`, or reaches
`max_order=256`.
`grazing_interval_report` certifies the analytic domain, while this refinement
checks numerical integration accuracy. Use `on_fail=:four_term` when an
uncertified interval or unconverged quadrature should fall back to the original
pairing instead of raising `GrazingDomainError`.

### Practical constraints and edge cases

- `Wedge(alpha)` requires `0 < alpha <= 2π`; the inclusive endpoint is
  rounded in the active floating-point type and `BigFloat` precision.
- `pec_wedge_DsDh(wedge, ang, k, Li, Lro, Lrn)` requires positive finite
  distances or `Inf`; zero, negative, and `NaN` distances are rejected.
- The single-`L` API supports finite positive `L` and `L = Inf` (the local `F → 1`/GTD coefficient limit).
- For advanced analytic-continuation workflows (e.g., complex-source beams), the single-`L` API also accepts finite nonzero complex `L`.
- At exact transition-boundary samples:
  - finite `L` uses an analytic regularized positive one-sided limit,
  - `L = Inf` is rejected because `F → 1` leaves a genuine divergent
    cotangent pole. Nonzero detunings use stable local cotangent arithmetic.
- Angles are periodically normalized while exact n-face samples remain distinct
  from the o-face. Grazing uses the signed local face offset, including its AD
  coefficients, so the seam is value-continuous and ForwardDiff returns the
  physical interior-side derivative.
- `WedgeFaceMaterial` requires finite relative permittivity and conductivity;
  conductivity must be nonnegative, and frequency-dependent material evaluation
  requires a finite positive frequency.
- `fresnel_te` and `fresnel_tm` require finite angle and permittivity inputs. A
  singular finite request raises `DomainError` rather than returning a
  non-finite coefficient.
- Fresnel and Maliuzhinets material roots use the passive
  ``\operatorname{Im}(\varepsilon_r)\to0^-`` limit at exactly negative-real
  radicands. Mathematical transition-function roots remain principal-branch.
- Matched media (`ε_r = 1`, zero conductivity) return exactly zero TE and TM
  Fresnel reflection, including at grazing incidence.

See also:
- [Wedge Geometry and Geometrical Optics](@ref wedge)
- [Numerical Methods](@ref numerical)

## Regime detection

```@docs
wedge_transition_args
```

## Diagnostics

```@docs
inspect_kp_terms
```

## Fresnel reflection coefficients

```@docs
WedgeFaceMaterial
fresnel_te
fresnel_tm
```

`WedgeFaceMaterial` can be constructed in two ways:
- From a complex permittivity: `WedgeFaceMaterial(eps_r)` where `eps_r` may be complex.
- From real permittivity + conductivity + frequency: `WedgeFaceMaterial(eps_r_real, sigma, freq)`.
  The effective permittivity is ``\varepsilon_{r,\text{eff}} = \varepsilon_r - i\sigma/(\omega\varepsilon_0)`` under the ``\exp(+i\omega t)`` convention.

The Fresnel coefficients use **grazing angle** ``\psi`` measured from the surface (not the normal).
The relation to the conventional incidence angle is ``\psi = \pi/2 - \theta_i``.

## Impedance wedge diffraction (Holm heuristic)

```@docs
ImpedanceWedge
impedance_wedge_DsDh
```

`impedance_wedge_DsDh` provides both:
- a single-`L` API for standard usage, and
- a three-distance (`Li`, `Lro`, `Lrn`) API for separated incident/reflection transition distances.

The Holm (2000) heuristic modifies the PEC four-term KP structure with
face-specific Fresnel reflection coefficients on terms 3 and 4, the fixed
incident weights ``M_1=R_0R_n`` and ``M_2=1``, and Holm's
observation/source minimum-angle prescription for both faces. At exact
face-grazing incidence, the standard single-``L`` API also applies Holm's
factor ``G=1/2``. The separate-distance API uses the one-sided continuous
extension at that isolated point. The coefficient is ForwardDiff-compatible
and approaches the PEC result at fixed non-grazing incidence as
``|\varepsilon_r| \to \infty``.

See also:
- [Impedance Wedge Diffraction](@ref impedance) for derivation and examples.

## Maliuzhinets exact solution

```@docs
psi_Phi
maliuzhinets_DsDh
```

The Maliuzhinets spectral function method provides the **exact** impedance-wedge
diffraction coefficients for normal incidence with uniform (but not identical)
surface impedances on each face.  It serves as a validation reference for the
Holm heuristic.

`psi_Phi(w, Phi)` evaluates the Maliuzhinets function ``\psi_\Phi(w)`` via
adaptive Gauss--Kronrod quadrature within the convergence strip, extended
beyond via the functional relation.

`maliuzhinets_DsDh` computes the exact ``D_s`` and ``D_h`` from the spectral
function approach of Kotelnikov et al. (2013).  It accepts raw angles and
permittivities (not wrapped in struct types) for flexibility.

### Practical constraints

- `maliuzhinets_DsDh` requires `alpha ∈ (π, 2π)` (exterior wedge only).
- Both face permittivities must be finite and nonzero; `k` and `rtol` must be
  finite and positive, and both ray angles must lie in `[0, alpha]`.
- Computation involves adaptive quadrature and is significantly slower than `impedance_wedge_DsDh`.
- The soft coefficient ``D_s`` is validated only for finite impedance; for PEC, use `pec_wedge_DsDh`.
- The hard coefficient ``D_h`` approaches the PEC coefficient as
  ``|\varepsilon_r| \to \infty``.

See also:
- [Maliuzhinets Exact Solution](@ref maliuzhinets) for theory and examples.
