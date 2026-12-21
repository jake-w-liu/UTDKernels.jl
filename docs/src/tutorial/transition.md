# [The UTD Transition Function](@id transition)

The transition function ``F(x)`` regularizes diffraction coefficients near
geometrical shadow and reflection boundaries and approaches the GTD limit
far from those boundaries. The nonnegative real argument measures distance
from a boundary; it does not distinguish the lit and shadow sides. This
chapter derives three equivalent representations from the Fresnel integral.

## Physical motivation

In the geometrical theory of diffraction (GTD), the diffracted field is proportional to ``\cot(\psi_j)`` --- a function that diverges at shadow and reflection boundaries. GTD therefore fails at precisely the locations where the diffracted field is most important.

UTD fixes this by multiplying each cotangent term by a transition function ``F(X_j)``, where ``X_j = k L a_j`` measures the **optical path difference** between the direct and diffracted rays in units of the wavelength. When the observer is:

- **Far from a boundary** (``X_j \gg 1``): ``F(X_j) \to 1``, recovering the GTD result.
- **Near a boundary** (``X_j \ll 1``): ``F(X_j) \to 0``, taming the cotangent singularity.

The smooth transition between these limits is what makes the total field (GO + diffracted) continuous.

## Definition: the Fresnel integral form

For the ``\exp(+i\omega t)`` convention, the UTD transition function is defined by

```math
F(x) \equiv 2i\sqrt{x}\,e^{+ix} \int_{\sqrt{x}}^{\infty} e^{-it^2}\,dt,
```

where ``\sqrt{\cdot}`` is evaluated on the **principal branch** (branch cut along the negative real axis, ``\arg(x) \in (-\pi, \pi]``, ``\operatorname{Re}(\sqrt{x}) \ge 0``), and the integral is defined by analytic continuation for complex ``x``.

The integral ``\int_{\sqrt{x}}^{\infty} e^{-it^2}\,dt`` is an **upper incomplete Fresnel integral**.
For real positive ``x``, this improper oscillatory integral converges. The
integrand has unit magnitude and an increasing phase derivative.

## Step-by-step derivation: Fresnel integral to erfc

We now transform the Fresnel integral into the complementary error function. This requires a careful change of variables.

### Step 1: Substitution ``t = e^{-i\pi/4}\,\tau``

Define the substitution

```math
t = e^{-i\pi/4}\,\tau, \qquad dt = e^{-i\pi/4}\,d\tau.
```

Compute ``-it^2``:

```math
-it^2 = -i \cdot \bigl(e^{-i\pi/4}\bigr)^2 \cdot \tau^2 = -i \cdot e^{-i\pi/2} \cdot \tau^2 = -i \cdot (-i) \cdot \tau^2 = -\tau^2.
```

So ``e^{-it^2} = e^{-\tau^2}``, converting the oscillatory Fresnel integrand into a decaying Gaussian.

### Step 2: Transform the integration limits

When ``t = \sqrt{x}``:

```math
\tau = e^{+i\pi/4}\,\sqrt{x}.
```

When ``t \to \infty``: ``\tau \to \infty`` along a ray at angle ``+\pi/4`` in the complex plane.

### Step 3: Apply the substitution

```math
\int_{\sqrt{x}}^{\infty} e^{-it^2}\,dt
= e^{-i\pi/4} \int_{e^{+i\pi/4}\sqrt{x}}^{\infty} e^{-\tau^2}\,d\tau.
```

### Step 4: Relate to erfc

The complementary error function is defined as

```math
\operatorname{erfc}(z) = \frac{2}{\sqrt{\pi}} \int_{z}^{\infty} e^{-\tau^2}\,d\tau,
```

so

```math
\int_{z}^{\infty} e^{-\tau^2}\,d\tau = \frac{\sqrt{\pi}}{2}\,\operatorname{erfc}(z).
```

With ``z = e^{+i\pi/4}\sqrt{x}``:

```math
\int_{\sqrt{x}}^{\infty} e^{-it^2}\,dt = e^{-i\pi/4} \cdot \frac{\sqrt{\pi}}{2}\,\operatorname{erfc}\!\bigl(e^{+i\pi/4}\sqrt{x}\bigr).
```

### Step 5: Substitute back into ``F(x)``

```math
F(x) = 2i\sqrt{x}\,e^{+ix} \cdot e^{-i\pi/4} \cdot \frac{\sqrt{\pi}}{2}\,\operatorname{erfc}\!\bigl(e^{+i\pi/4}\sqrt{x}\bigr).
```

Simplify the prefactor:

```math
2i\sqrt{x} \cdot \frac{\sqrt{\pi}}{2} = i\sqrt{\pi x}.
```

So:

```math
F(x) = i\sqrt{\pi x}\,e^{+ix}\,e^{-i\pi/4}\,\operatorname{erfc}\!\bigl(e^{+i\pi/4}\sqrt{x}\bigr).
```

### Step 6: Simplify ``i \cdot e^{-i\pi/4}``

Express ``i`` in exponential form:

```math
i = e^{+i\pi/2}.
```

Therefore:

```math
i \cdot e^{-i\pi/4} = e^{+i\pi/2} \cdot e^{-i\pi/4} = e^{+i\pi/2 - i\pi/4} = e^{+i\pi/4}.
```

### Step 7: The erfc form

Combining Steps 5 and 6:

```math
\boxed{F(x) = \sqrt{\pi x}\;e^{+i(\pi/4 + x)}\;\operatorname{erfc}\!\bigl(e^{+i\pi/4}\sqrt{x}\bigr).}
```

This identity is exact for all complex ``x`` on the principal branch.

For finite positive `Float32` and `Float64` arguments, `F_utd` evaluates scaled
polynomials in double precision. For ``0 < x \leq 1``, set ``r=\sqrt x``
and evaluate ``H(r)=F(r^2)/r``. This function is regular at zero, so the
same evaluator also gives the finite limit of the product with a cotangent
pole. Differentiation gives ``H'=2irH-2i``. The coefficients of
``H(r)=\sum_m c_m r^m`` therefore satisfy

```math
c_0=(1+i)\sqrt{\pi/2}, \qquad c_1=-2i,\qquad
c_{m+1}=\frac{2i}{m+1}c_{m-1}\quad (m\ge 1).
```

For ``r\le 1/64`` the first two omitted terms after degree eight have
magnitudes ``(32/945)r^9`` and ``(\sqrt{\pi}/120)r^{10}``.
In each parity the ratio of successive terms is at most ``2r^2/11``.
Summing the two geometric bounds gives an absolute truncation error below
``2\times10^{-18}`` in ``H``. For ``1/64<r\le 1`` the evaluator
interpolates ``H``. It multiplies the result by ``r`` to recover ``F``.

For ``1 < x < 2^{10}`` set ``t=1/\sqrt x`` and interpolate
the two bounded functions

```math
x^2(\operatorname{Re} F(x)-1),\qquad x\,\operatorname{Im}F(x).
```

Their limits are ``-3/4`` and ``1/2``. This keeps the imaginary tail
when the real part rounds to one. The three reciprocal intervals meet at
``x=4`` and ``x=16``. The generator in `tools/real_transition_coefficients.jl`
uses Chebyshev nodes and the independent high-precision test evaluator.
Evaluating the even and odd powers separately lets the two Horner
recurrences run concurrently. Each Horner step uses an explicit fused
multiply-add. This fixes the rounding point so that a sample has the
same value in a vectorized block as it has in isolation.

For ``x\ge 2^{10}`` use Gaussian moments. With
``u=t^2`` and Gaussian weight ``e^{-t^2}/\sqrt{\pi}``, the integrand
``(1-iu/x)^{-1}`` has real and imaginary parts
``1/(1+(u/x)^2)`` and ``(u/x)/(1+(u/x)^2)``. Expand each denominator
by finite geometric division and use ``\mathbb{E}[u^m]=(2m-1)!!/2^m``.
With ``h=1/(2x)``, retaining powers through ``h^7`` gives

```math
F(x) = 1-3h^2+105h^4-10395h^6
     + ih(1-15h^2+945h^4-135135h^6) + R.
```

The exact remainder retains the denominator ``1+(u/x)^2\ge 1``,
so ``|\operatorname{Re}R|\le 15!!\,h^8`` and
``|\operatorname{Im}R|\le 17!!\,h^9``. For ``x\ge 2^{28}``
the leading terms ``1+i/(2x)`` suffice. Their errors are bounded by ``3/(4x^2)`` and ``15/(8x^3)``, respectively,
from the second and third moments of ``u``. The implementation evaluates
`0.5/x` directly to retain subnormal imaginary parts.
Other real types require complex `erfcx` support.

### Evaluating arrays

For a sweep over real arguments, reuse a complex output array.

```julia
x = exp10.(range(-20, 8, length=897))
values = similar(x, ComplexF64)
F_utd!(values, x)
```

For plain `Array` inputs and outputs with at least 32 elements, the
evaluator scans blocks of `Float32` or `Float64` arguments. If the
smallest and largest arguments lie in the same positive interval, a
single loop evaluates the corresponding formula throughout the block.
This allows vectorization without sorting or copying the inputs.
Blocks that cross an interval boundary use the scalar path. For randomly
ordered data, `map!(F_utd, values, x)` skips the block scan.

## Step-by-step derivation: erfc to erfcx

The erfc form is mathematically clean but numerically delicate at large real ``x``: the prefactor contains ``e^{+ix}``, while ``\operatorname{erfc}(z)`` carries a matching ``e^{-ix}`` factor asymptotically (for ``z=e^{+i\pi/4}\sqrt{x}``). Their cancellation is exact analytically but can lose relative accuracy numerically. The **scaled complementary error function** ``\operatorname{erfcx}`` absorbs this cancellation.

### Step 1: Definition of erfcx

```math
\operatorname{erfcx}(z) \equiv e^{z^2}\,\operatorname{erfc}(z).
```

Equivalently:

```math
\operatorname{erfc}(z) = \operatorname{erfcx}(z) \cdot e^{-z^2}.
```

The key property is that ``\operatorname{erfcx}(z)`` is **bounded** for all ``z`` with ``\operatorname{Re}(z) \ge 0``.

### Step 2: Compute ``z^2``

With ``z = e^{+i\pi/4}\sqrt{x}``:

```math
z^2 = \bigl(e^{+i\pi/4}\bigr)^2 \cdot x = e^{+i\pi/2} \cdot x = ix.
```

### Step 3: Compute ``e^{-z^2}``

```math
e^{-z^2} = e^{-(ix)} = e^{-ix}.
```

### Step 4: Substitute into the erfc form

Starting from the erfc representation:

```math
F(x) = \sqrt{\pi x}\;e^{+i(\pi/4 + x)}\;\operatorname{erfc}(z).
```

Replace ``\operatorname{erfc}(z) = \operatorname{erfcx}(z) \cdot e^{-z^2} = \operatorname{erfcx}(z) \cdot e^{-ix}``:

```math
F(x) = \sqrt{\pi x}\;e^{+i(\pi/4 + x)} \cdot \operatorname{erfcx}(z) \cdot e^{-ix}.
```

### Step 5: Cancel the exponentials

```math
e^{+i(\pi/4 + x)} \cdot e^{-ix} = e^{+i\pi/4} \cdot e^{+ix} \cdot e^{-ix} = e^{+i\pi/4}.
```

### Step 6: The erfcx form

```math
\boxed{F(x) = \sqrt{\pi x}\;e^{+i\pi/4}\;\operatorname{erfcx}\!\bigl(e^{+i\pi/4}\sqrt{x}\bigr).}
```

The general evaluation uses this scaled form to avoid multiplying an
exponentially large factor by an exponentially small one. For positive
`Float32` and `Float64` arguments, the piecewise formulas above evaluate
the same function.

## Limiting behaviour

### ``F(x) \to 0`` as ``x \to 0``

From the erfcx form, using ``\operatorname{erfcx}(0) = \operatorname{erfc}(0) = 1``:

```math
\lim_{x \to 0} F(x) = \sqrt{\pi \cdot 0}\;e^{+i\pi/4} \cdot 1 = 0.
```

More precisely, for small ``x``:

```math
F(x) \approx \sqrt{\pi x}\;e^{+i\pi/4} \qquad (x \to 0),
```

showing that ``F`` vanishes as ``\sqrt{x}`` near the origin.

### ``F(x) \to 1`` as ``x \to +\infty`` (real ``x``)

For large ``|z|`` with ``\operatorname{Re}(z) > 0``, the asymptotic expansion of erfcx is

```math
\operatorname{erfcx}(z) \sim \frac{1}{\sqrt{\pi}\,z} \qquad (|z| \to \infty).
```

With ``z = e^{+i\pi/4}\sqrt{x}``:

```math
\operatorname{erfcx}(z) \sim \frac{1}{\sqrt{\pi}\,e^{+i\pi/4}\,\sqrt{x}}.
```

Substituting:

```math
F(x) \sim \sqrt{\pi x}\;e^{+i\pi/4} \cdot \frac{1}{\sqrt{\pi}\,e^{+i\pi/4}\,\sqrt{x}} = \frac{\sqrt{\pi x}}{\sqrt{\pi}\,\sqrt{x}} = 1.
```

This is the **GTD recovery**: far from any shadow boundary, the transition function equals unity and UTD reduces to GTD.

### Phase behaviour

For small real ``x``, ``\arg F(x) \approx +\pi/4`` (from the ``e^{+i\pi/4}`` prefactor). As ``x \to +\infty``, ``\arg F(x) \to 0`` (since ``F \to 1``).

The following figure summarises both the magnitude and phase behaviour of ``F(x)`` across the full range from the transition region to the GTD limit.

```@example transition
using UTDKernels, CairoMakie

xs = 10 .^ range(-3, 4, length = 500)
Fvals = F_utd.(xs)

fig = Figure(size = (750, 320))

# Left panel: |F(x)|
ax1 = Axis(fig[1, 1], xlabel = "x", ylabel = "|F(x)|",
    title = "Magnitude", xscale = log10,
    xticks = ([1e-3, 1e-1, 10, 1e3], ["10⁻³", "10⁻¹", "10", "10³"]))
lines!(ax1, xs, abs.(Fvals), color = :royalblue, linewidth = 2)
hlines!(ax1, [1.0], color = :gray60, linestyle = :dash, linewidth = 1)
text!(ax1, 1e3, 0.92, text = "GTD limit |F| = 1", fontsize = 11, color = :gray50)
# √(πx) envelope
lines!(ax1, xs[1:200], sqrt.(π .* xs[1:200]), color = :red3, linewidth = 1, linestyle = :dot)
text!(ax1, 0.03, 0.22, text = "√(πx)", fontsize = 11, color = :red3)
ylims!(ax1, 0, 1.15)

# Right panel: arg(F(x))
ax2 = Axis(fig[1, 2], xlabel = "x", ylabel = "arg F(x)  [rad]",
    title = "Phase", xscale = log10,
    xticks = ([1e-3, 1e-1, 10, 1e3], ["10⁻³", "10⁻¹", "10", "10³"]),
    yticks = ([0, π/8, π/4], ["0", "+π/8", "+π/4"]))
lines!(ax2, xs, angle.(Fvals), color = :royalblue, linewidth = 2)
hlines!(ax2, [π/4], color = :gray60, linestyle = :dash, linewidth = 1)
hlines!(ax2, [0.0], color = :gray60, linestyle = :dash, linewidth = 1)
text!(ax2, 1e-2, 0.68, text = "+π/4", fontsize = 11, color = :gray50)
ylims!(ax2, -0.15, 1.0)

fig # hide
```

## Numerical demonstration

```@example transition
using UTDKernels

# F(x) at representative values
for x in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1e4]
    F = F_utd(x)
    println("F($x) = $(round(real(F), sigdigits=5)) + $(round(imag(F), sigdigits=5))i,  " *
            "|F| = $(round(abs(F), sigdigits=5))")
end
```

```@example transition
# Verify the limiting behaviours
println("F(0):    |F| = $(abs(F_utd(0.0)))")
println("F(1e8):  |F| = $(abs(F_utd(1e8)))")
println("F(1e12): |F| = $(abs(F_utd(1e12)))")
```

```@example transition
# Verify the erfc identity (both representations agree to machine precision)
using SpecialFunctions: erfc, erfcx
x = 5.0
sqx = sqrt(Complex(x))
z = exp(+im*π/4) * sqx
F_erfc  = sqrt(π * Complex(x)) * exp(+im*(π/4 + x)) * erfc(z)
F_erfcx = sqrt(π) * z * erfcx(z)
println("F_utd:      $(F_utd(x))")
println("erfc form:  $F_erfc")
println("erfcx form: $F_erfcx")
println("difference: $(abs(F_erfc - F_erfcx))")
```

## Connection to other representations

Different authors define the UTD transition function with different sign conventions. The two forms arise from two equally valid orientations of the steepest descent contour through the saddle point, which produce Fresnel integrands ``e^{+i\tau^2}`` and ``e^{-i\tau^2}`` respectively.

The representation used in **this package** is the standard Kouyoumjian--Pathak (KP) form with ``\operatorname{Im}(F(x)) > 0`` for real positive ``x``:

```math
F(x) = \sqrt{\pi x}\;e^{+i\pi/4}\;\operatorname{erfcx}\!\bigl(e^{+i\pi/4}\sqrt{x}\bigr).
```

The complex conjugate form ``F^*(x)`` appears in some references, with ``\operatorname{Im}(F^*) < 0``:

```math
F^*(x) = \sqrt{\pi x}\;e^{-i\pi/4}\;\operatorname{erfcx}\!\bigl(e^{-i\pi/4}\sqrt{x}\bigr).
```

Both forms share identical magnitude ``|F| = |F^*|`` and the same limiting behaviour (``F \to 1`` as ``x \to +\infty``). They produce the **same total physical field** ``u^{\text{GO}} + u^d`` because the conjugation is consistently absorbed throughout the diffraction coefficient prefactor. See [KP Coefficients](@ref kp) for the full derivation and convention comparison.
