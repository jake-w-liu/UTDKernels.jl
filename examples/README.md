# Balanis GTD Examples (13-3 to 13-7)

This folder reproduces the canonical edge-diffraction examples from `balanis_gtd.pdf`:

- Example 13-3: Plane wave on PEC half-plane
- Example 13-4: Line source above finite-width strip
- Example 13-5: Monostatic 2D scattering width of strip
- Example 13-6: `λ/4` monopole on finite square ground plane
- Example 13-7: `λ/4` monopole on circular ground plane

Each script compares:

- `UTDKernels` package evaluation
- a direct "textbook equation" reconstruction from the published formulas

Each command prints the numerical comparisons. The `--save-png` option also writes figures in `examples/figs/`.

In Example 13-3 the columns show soft and hard polarization, respectively.
The top row gives field magnitude and the bottom row gives total phase in degrees.
Run `julia --project=examples examples/check_panel_titles.jl` to check this layout without a renderer.

## Run all examples

```bash
julia --project=examples examples/run_all.jl
```

## Run one example

```bash
julia --project=examples -e 'using Pkg; Pkg.instantiate(); include("examples/example_13_5.jl"); run_example_13_5()'
```

## Save figures

The figure commands load PlotlySupply from a separate Julia environment. To reproduce the original layouts, install version 1.9.4 in the shared `paperplots` environment once.

```bash
julia -e 'using Pkg; Pkg.activate("paperplots"; shared=true); Pkg.add(PackageSpec(name="PlotlySupply", version=v"1.9.4"))'
```

To save all five figures or a single figure, run the corresponding command from the package root.

```bash
JULIA_LOAD_PATH="@:@paperplots:@stdlib" julia --project=examples examples/run_all.jl --save-png
JULIA_LOAD_PATH="@:@paperplots:@stdlib" julia --project=examples examples/example_13_5.jl --save-png
```

In a Julia session started with the same load path, pass `save_png=true` to the example function.

## Outputs

- `examples/figs/example13_3_halfplane_components.png`
- `examples/figs/example13_4_strip_line_source.png`
- `examples/figs/example13_5_monostatic_strip_sw.png`
- `examples/figs/example13_6_monopole_square_ground.png`
- `examples/figs/example13_7_monopole_circular_ground.png`

Notes:

- Example 13-7 uses the textbook two-point curved-edge approximation in the range `10° ≤ θ ≤ 170°`.
- For all examples, the comparison is pattern-level and uses the same phasor convention as `UTDKernels` (`exp(+iωt)`).
- In Examples 13-4/13-6/13-7, the "Textbook Eq." curves are evaluated from standalone textbook equations (no calls to `pec_wedge_DsDh` for those traces), with observation angles from 0 to 2π measured from the illuminated face.
- In Examples 13-6/13-7 the ray of the far edge changes its sign at θ = 90°. Double diffraction, which would remove this jump, is not included.

## Scalar normalization check

The separate `null_uniform_normalization.jl` example compares the null-uniform
hierarchy and classical pole extraction with independent Gaussian quadrature.
It checks the analytic quartic remainder and rejects sign, factor and order
mutations. Run it from the package root:

```sh
julia --project=examples -e 'using Pkg; Pkg.instantiate()'
julia --project=examples examples/null_uniform_normalization.jl
```

The generated `validation/data/null_uniform_normalization.csv` records the
errors, comparison budgets, and hashes of the source, script and active
environment manifest. It does not generate plots.
