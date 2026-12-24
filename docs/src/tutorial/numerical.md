# [Numerical Methods](@id numerical)

This chapter describes five numerical challenges that arise when evaluating UTD diffraction coefficients in IEEE 754 floating-point arithmetic, and the solutions implemented in UTDKernels.jl.

## Challenge 1: Overflow in the transition function

### The problem

The erfc representation of the transition function is

```math
F(x) = \sqrt{\pi x}\;e^{+i(\pi/4 + x)}\;\operatorname{erfc}\!\bigl(e^{+i\pi/4}\sqrt{x}\bigr).
```

For large real ``x``, let ``z = e^{+i\pi/4}\sqrt{x}``. Then ``|z| = \sqrt{x}`` grows without bound, and the large-``z`` asymptotic of ``\operatorname{erfc}`` is

```math
\operatorname{erfc}(z) \sim \frac{e^{-z^2}}{\sqrt{\pi}\,z}
= \frac{e^{-ix}}{\sqrt{\pi}\,e^{+i\pi/4}\sqrt{x}}
\qquad (x \to +\infty,\; z=e^{+i\pi/4}\sqrt{x}).
```

So for this argument ray, ``\operatorname{erfc}(z)`` does **not** decay like ``e^{-x}`` in magnitude; the leading magnitude is ``O(x^{-1/2})``.
The numerical difficulty in the direct erfc form is instead a **conditioning/cancellation** issue:
``e^{+ix}`` in the prefactor cancels the ``e^{-ix}`` hidden inside ``\operatorname{erfc}(z)``.
At large ``x``, this cancellation can lose relative accuracy, while the true result should approach ``F(x)\to 1``.

In IEEE 754 double precision, this manifests as loss of relative accuracy in the direct representation:

```math
\underbrace{e^{+ix}}_{\text{rapid phase}} \times
\underbrace{\operatorname{erfc}(z)}_{\text{contains }e^{-ix}\text{ factor}}
\;\;\Rightarrow\;\; \text{cancellation-sensitive evaluation}.
```

### The solution: erfcx

The **scaled complementary error function**

```math
\operatorname{erfcx}(z) = e^{z^2}\operatorname{erfc}(z)
```

absorbs the exponential decay into the scaling factor. As shown in [The UTD Transition Function](@ref transition), the erfc and erfcx forms are related by the identity ``z^2 = +ix``, which leads to the cancellation

```math
e^{+i(\pi/4+x)} \cdot \operatorname{erfc}(z) = e^{+i\pi/4} \cdot \operatorname{erfcx}(z),
```

giving the numerically stable form:

```math
F(x) = \sqrt{\pi x}\;e^{+i\pi/4}\;\operatorname{erfcx}\!\bigl(e^{+i\pi/4}\sqrt{x}\bigr).
```

The function ``\operatorname{erfcx}(z)`` is bounded for ``\operatorname{Re}(z) \ge 0``:

```math
|\operatorname{erfcx}(z)| \le \max\!\left(1,\;\frac{1}{\sqrt{\pi}\,\operatorname{Re}(z)}\right).
```

The scaled representation avoids large exponential factors. For positive
`Float32` and `Float64` arguments, `F_utd` evaluates the real and imaginary
parts separately. This preserves the small imaginary part as the real part
approaches one. See [The UTD Transition Function](@ref transition).

```@example numerical
using UTDKernels
# Inspect the imaginary tail as the real part rounds to one.
for x in [1e2, 1e4, 1e8, 1e12]
    println("F($x) = $(F_utd(x)),  |F| = $(abs(F_utd(x)))")
end
```

## Challenge 2: The cotangent--transition-function singularity

### The problem

The diffraction coefficient contains the product ``\cot(\psi_j) \cdot F(X_j)``. At every shadow or reflection boundary:

- ``\sin(\psi_j) \to 0``, so ``\cot(\psi_j) = \cos(\psi_j)/\sin(\psi_j) \to \pm\infty``.
- ``a_j \to 0``, so ``X_j = kLa_j \to 0``, and ``F(X_j) \to 0``.

The diffracted term has two finite one-sided limits for a finite, positive
distance. Direct evaluation can nevertheless produce `NaN`. Even when the
value looks accurate, its angular derivative can lose most of its digits.
The derivative of each factor contributes a term of order ``1/|d|``, where
``d`` is the signed angle to the pole. These terms cancel only if both
factors use the same angle.

### Use one signed angle

Let ``\psi_j=m\pi+d`` for the [selected KP image](@ref kp). Then
``\cot\psi_j=\cot d`` and ``a_j=2\sin^2(nd)``. For positive real ``kL``,
put ``r=\sqrt{2kL}\,|\sin(nd)|``. Close to the pole the exact product is

```math
\cot(\psi_j)F(kLa_j)
= \operatorname{sgn}(d)\,n\sqrt{2kL}\,\cos d
  \frac{\operatorname{sinc}(nd)}{\operatorname{sinc}(d)}
  \frac{F(r^2)}{r},
\qquad \operatorname{sinc}(t)=\frac{\sin t}{t}.
```

Here ``\operatorname{sinc}(0)=1``. This definition uses radians directly.
The last ratio has the regular continuation

```math
\frac{F(r^2)}{r}
=\sqrt{\pi}\,e^{i\pi/4}\operatorname{erfcx}(e^{i\pi/4}r).
```

The signed angle comes from the angular numerator before division by
``2n``. This avoids subtracting an integer multiple of ``\pi`` from an
already rounded cotangent argument. For small positive real arguments the
polynomial for the ratio can be evaluated directly. A dual-valued root
retains the analytic continuation and its derivatives.

### At the boundary

For finite positive ``kL`` the two limits are

```math
\lim_{d\to 0^\pm}\cot(\psi_j)F(kLa_j)
= \pm n\sqrt{2\pi kL}\,e^{i\pi/4}.
```

The parity of ``m`` drops out because both the sine and cosine in the
cotangent change sign together. At zero detuning the PEC coefficient uses
the positive side. The derivative there describes that side. A derivative
of the complete field must also account for the corresponding incident
or reflected ray.

At a half-plane, the second image of the same ray pair shares the
transition zero. Its cotangent is ``\tan d`` when the first is ``\cot d``.
Multiplying the first product by ``\tan^2 d`` with the second image's own
distance gives both terms the same one-sided square root. This matters
for second derivatives even though the second term vanishes at the boundary.

For ``L=\infty`` taken first, the transition factor is one away from
the pole. The remaining cotangent diverges at the pole, where the
evaluator raises `DomainError`.

```@example numerical
# Demonstrate: regularised implementation gives finite values at the ISB
w = Wedge(2π)
phip = π/4
isb = π + phip  # 225° = incident shadow boundary

for offset in [0.1, 1e-3, 1e-6, 1e-10, 0.0, -1e-10, -1e-6, -1e-3, -0.1]
    phi = isb + offset
    Ds, _ = pec_wedge_DsDh(w, RayAngles(phi, phip), 10.0, 1.0)
    println("φ = ISB + $(lpad(offset, 8)):  |Ds| = $(round(abs(Ds), digits=6)),  finite = $(isfinite(abs(Ds)))")
end
```

## Challenge 3: Branch-cut consistency

### The problem

The transition function contains ``\sqrt{x}`` in two places:

1. The prefactor ``\sqrt{\pi x}``,
2. The erfcx argument ``z = e^{+i\pi/4}\sqrt{x}``.

If these two square roots are evaluated on different branches, the result
acquires spurious sign flips. Material propagation requires an additional
choice: under the package's ``\exp(+i\omega t)`` convention, a passive lossy
medium has ``\operatorname{Im}\varepsilon_r<0`` and a decaying factor
``\exp(-ik_z z)`` requires ``\operatorname{Im}k_z\leq0``.

### The solution: separate mathematical and material roots

Mathematical kernels use `safe_sqrt`, which applies the principal branch:

```julia
safe_sqrt(x::Real) = sqrt(complex(x))
safe_sqrt(x::Complex) = sqrt(x)
```

```math
\sqrt{z} : \quad \arg(z) \in (-\pi, \pi], \quad \operatorname{Re}(\sqrt{z}) \ge 0.
```

The explicit conversion `Complex(x)` ensures that real negative inputs return a
complex value instead of raising `DomainError`. Transition-function roots use
this policy consistently.

Fresnel longitudinal roots and Maliuzhinets impedance roots instead use
`radiation_sqrt`. It equals the principal root away from the negative-real cut.
At ``z=-a`` with ``a>0``, it selects the passive limiting-absorption value

```math
\sqrt{-a-i0}=-i\sqrt{a}.
```

This makes an exactly lossless negative-real material continuous with the
package's passive lossy convention. It does not change positive-real materials,
ordinary passive lossy materials, or mathematical transition-function roots.

### Why this matters for AD

Forward-mode AD (ForwardDiff.jl) propagates dual numbers through the selected
sheet. Derivatives are meaningful within a smooth sheet, but not across its
branch point or a discrete sheet change. The implementation therefore uses
primal values only for the sheet decision while retaining dual arithmetic in
the selected root.

For typical PEC UTD inputs, transition arguments are positive real and stay
away from the principal-branch cut. Material derivatives are valid away from
the branch point and agree with finite differences along the selected sheet.

## Challenge 4: Grazing-incidence seam aliasing

### The problem

The kernel wraps `phi` and `phip` into ``[0,\alpha)``. For a half-plane this is the physical period ``2\pi``. For any other wedge, an angle outside of this interval is no direction in the exterior region, and the wrapped value is only a convention. At grazing incidence (``\phi' \approx 0`` or ``\phi' \approx \alpha``), the angular difference ``\beta^- = \phi - \phi'`` can map two equivalent directions to opposite sides of the interval seam (``0 \leftrightarrow \alpha``), causing artificial jumps in intermediate diffraction terms.

### The solution: use a differentiable face-local angle at grazing

The kernel computes effective angles with a grazing-specific rule:

1. Wrap `phi` and `phip` into `[0,\alpha)` using `wrap_angle`.
2. If `phip` is within `DEFAULT_TRANSITION_TOL` of a face, express it as a
   signed local offset from that face. At the o-face this is `phip`; at the
   n-face the mirrored coordinates are `alpha - phi` and `alpha - phip`.
   The source-angle value is zero at exact grazing, while its ForwardDiff
   partial is retained with the correct local sign.

This removes the value ambiguity without replacing the physical one-sided
source-angle sensitivity by zero. Standard ``[0, \alpha)`` wrapping is
essential: the sign of ``\sin(\psi_2)`` must flip as ``\phi`` crosses ``\pi``
to produce the compensating discontinuity in the diffraction coefficient. A
centered wrap ``(-\alpha/2, \alpha/2]`` would place its branch cut at the ISB
for the half-plane (``\alpha = 2\pi``), destroying this compensation and
breaking total-field continuity.

For ordinary real values, `wrap_angle` delegates the primal remainder to
Julia's `mod`. This remains finite and accurate even when `abs(phi/alpha)` is
too large for the algebraic expression `phi - fld(phi, alpha)*alpha`. Its AD
path combines the same primal remainder with the local periodic-translation
derivative, including at an exact seam.

## Challenge 5: Soft-coefficient cancellation at face grazing

### The problem

For a PEC wedge with a source offset ``h`` from a face, the soft four-term
pairing can be written as

```math
D_s = C\,[G(\phi-h)-G(\phi+h)].
```

The physical coefficient is ``O(h)``. When ``h`` approaches machine precision,
the two ``O(1)`` kernel values coalesce and their subtraction can lose every
significant digit even though each term is evaluated accurately.

### Domain-certified, quadrature-checked continuation

On an interval that does not cross a KP integer branch, cotangent pole, or
vanishing transition argument, the package uses the identity

```math
D_s = -C h\int_{-1}^{1}G'(\phi+h\xi)\,d\xi.
```

`grazing_interval_report` checks those conditions analytically. Its `valid`
field is a domain certificate; it does not claim that a fixed quadrature order
is accurate. For finite `L`, the production evaluator refines the
Gauss–Legendre order and returns only after the highest-order estimate agrees
with two lower-order checks at the requested tolerance.

When both rays graze the same face, a second cancellation occurs. The paired
kernel is even, so its slope vanishes at zero. The soft coefficient then
scales with the product of the two offsets. For example, at two offsets of
`5e-8` rad, this product is just `2.5e-15`. The integration interval can also
reach zero, outside the certificate above.

For an exterior wedge with all four KP image indices zero, the two cotangents
at ``\beta`` share a transition argument. Their sum is
``\sin(\pi/n)/P(\beta)``, where
``P(\beta)=\sin^2(\pi/2n)-\sin^2(\beta/2n)``. With
``\beta_\pm=\phi\pm h`` and ``a(\beta)=1+\cos\beta``, the two small
differences have the exact forms

```math
P(\beta_+)-P(\beta_-)=-\sin(\phi/n)\sin(h/n),\qquad
a(\beta_-)-a(\beta_+)=2\sin\phi\sin h.
```

Below `grazing_switch` (default `1e-2` rad), `wedge_DsDh` uses these products
and a divided difference of the transition function near the common face.
For a fixed half-plane the same formula applies on opposite faces after
reversing the hard coefficient's sign. If a KP index changes in the grazing
pair, the router evaluates the two images separately at higher precision.
The same treatment protects products that would underflow before the
distance factor restores their scale. Elsewhere the router tries the
certified continuation and falls back to the four-term expression if the
certificate or the quadrature check fails. For `L=Inf` it uses a closed form
in place of quadrature.

```@example numerical
w = Wedge(1.5π)
ang = RayAngles(1.7, 1e-16)
k = 100.0
L = 1.0

report = grazing_interval_report(w, ang, k, L)
println("certified = $(report.valid), face = $(report.face)")

Ds_auto, Dh_auto = wedge_DsDh(w, ang, k, L)
Ds_direct, Dh_direct = pec_wedge_DsDh_grazing(w, ang, k, L; order=8)
Ds_linear = pec_wedge_Ds_linear(w, ang, k, L)
Ds_four, _ = pec_wedge_DsDh(w, ang, k, L)

println("router agrees with direct continuation: $(Ds_auto == Ds_direct && Dh_auto == Dh_direct)")
println("relative error vs leading term (router): $(abs(Ds_auto-Ds_linear)/abs(Ds_linear))")
println("relative error vs leading term (four-term): $(abs(Ds_four-Ds_linear)/abs(Ds_linear))")
```

The starting Gauss–Legendre order defaults to 8. Refinement uses
`quadrature_rtol=1e-11`, `quadrature_atol=0`, and `max_order=256`; the starting
order must be in `1:256` and cannot exceed `max_order`. Use
`pec_wedge_DsDh_grazing(...; on_fail=:four_term)` for an explicit fallback, or
inspect the report's margin and `reason` fields before requesting the direct
continuation.
