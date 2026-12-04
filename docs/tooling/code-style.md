# Code style — the Python and notebook conventions

Coding conventions for this repository (the `Modules/` package, the standalone scripts, and the
notebooks). The goal is one boring, uniform style so review is about content, not formatting.
`AGENTS.md` §Code style states the mandated formatters and the pre-commit hook; this doc is the
detailed rule set. These are the **teaching-family** conventions — the same stack `mmt`/`fti`/`pdm`
run — so a merge into the research sibling `juart` is a convention rename, not a rewrite
(`docs/tooling/repo-alignment.md`).

## Formatters: ruff (Python), mdformat (markdown)

Python code — `.py` files in `Modules/`, `scripts/`, `tests/` and the standalone scripts — is linted
**and** formatted with [Ruff](https://docs.astral.sh/ruff/), using the config in `pyproject.toml`
(line-length 88, `lint.select = ["I"]`). Ruff replaced the black + isort pair: `ruff format` is
black-compatible, and ruff's `I` rules sort imports with the isort profile. One tool, one config,
one run. The teaching-family port gate is `I` + format; the wider research lint (`E`, `F`, `W`, `B`,
`E501`) is `juart`'s and not applied here until the merge.

```bash
ruff check --fix Modules scripts tests   # lint (safe fixes: import order)
ruff format Modules scripts tests        # format
```

Ruff formats `.py` files only — the hook deliberately restricts *linting* to `.py`: ruff's
*notebook* mode analyzes each cell in isolation, so its `--fix` would delete setup-cell imports that
later cells use (cells share one kernel state). Notebook **code cells** carry the same formatting as
the package code: `scripts/nbformat.py` feeds each cell through `ruff format` (hook + a manual
`python scripts/nbformat.py <notebook>` pass), so long multi-argument calls stay **vertically
stacked** (one argument per line, trailing comma), which is how the package's own vertical
signatures are written. Only the *formatter* runs on cells, never the linter's `--fix`. Committed
notebook cells that define functions follow the docstring/signature rules in §Signatures.

Markdown is formatted with [mdformat](https://facelessuser.github.io/mdformat/) (config in
`.mdformat.toml`: `wrap = 100`, ordered lists stay numbered, GFM pipe tables kept intact via the
`mdformat-gfm` `tables` extension — the plugin must be installed wherever mdformat runs).

Run the formatters before committing. The pre-commit hook (`.pre-commit-config.yaml`, installed by
`./scripts/setup-git.sh` once per worktree) runs `ruff` + `ruff-format` on staged `.py`, `mdformat`
on staged `.md`, strips notebook outputs in place (`scripts/nbstrip.py`), and runs the import smoke
test (`tests/test_import.py`) when `Modules/` or `tests/` is staged — **blocking the commit on
failure**. mri has no CI backstop for the hook, so `git commit --no-verify` is the only escape
hatch; use it only for deliberate WIP checkpoints. The formatters are necessary but not sufficient —
see below.

**Grandfathered code:** the existing pipeline code predates this hook and does not yet pass
`ruff format --check` on every file (hand-aligned comments in `Modules/fast_iso.py`, for example).
New code follows the rules below; touched code adopts them as a side effect (the hook reformats it);
do **not** reformat an untouched file in a feature commit — the diff would swamp the change.

## Imports

Standard library, then third-party, then local (`Modules.*`), each group separated by a blank line.
`ruff check --fix` (the `I` rules) enforces this automatically.

**Imports always at top level.** No function-level / lazy imports. In a notebook, **all** imports go
in the **first code cell** (the setup cell, right after the `sys.path` bootstrap that locates the
`Modules/` package — see §Notebooks). A later cell that needs a new name is a bug in the setup cell,
not a place to add an import.

**The `Modules` package is bootstrapped, not installed.** Every entry point (notebook and script)
locates the repo root by walking up from the working directory to the folder that contains
`Modules`, and puts it on `sys.path` (the `_find_repo_root` helper). There is no `pip install -e .`
and no `src/` layout — that is the teaching-family notebook-pipeline shape, in contrast to `juart`'s
installable `src/juart` package.

## Naming

- `snake_case` for variables and functions, `PascalCase` for classes.
- English identifiers throughout — keeps identifiers greppable regardless of who's reading.
- **Two registers.** *Math tier* — operators, solvers, and notebook cells sitting next to the
  equation — keeps paper symbols: `x` (image), `k` (k-space position), `A`/`b` (linear system),
  `rho` (ADMM penalty), `phi`, `gamma`. *Prose tier* — everywhere a value is stored, returned in a
  dict, or reused later — uses descriptive `snake_case` names. A math-tier name crosses into prose
  only as a positional call argument.
- **The protocol object is the source of truth.** Geometry and timing live in
  `Modules/bssfp_params.py` as the frozen `BSSFPParams` dataclass (`PARAMS`). Sequence, simulation,
  KWIC, training and inference all read from it, so they cannot disagree on grid / readout / timing.
  New code reads `PARAMS.<field>`; it does not re-define a constant the dataclass already owns.
- **Recurring pipeline quantities keep their established names** (the existing code is the
  registry): the coil maps `coil_c64` / `coil_den`, the per-frame k-space `dat`, the per-frame
  k-count `nKf`, the frame set `F_ALL`. A genuinely new concept gets a full descriptive word,
  `snake_case`, and (if it becomes recurring) a line in this table in the same commit.

### Scalars: counts and indices

- **Counts/sizes: `n_<axis>`** — `n_x`, `n_y`, `n_z`, `n_coils`, `n_readout`, `n_spokes`, `n_adc`,
  `n_partitions`. `N` is *notation* (the paper's $n\_{\\mathrm{readout}}$), not an abbreviation —
  but the existing `PARAMS` fields keep their established names (`N_readout`, `N_channels`,
  `N_segments`); do not rename them (see §Grandfathered code).
- **Indices: `<axis>_index` at API and prose level** — `frame_index`, `slice_index`. Math-tier loops
  may use `i_f`, `i_s` (the same paper-mirror exemption as `x`). In a complex-valued codebase `i` is
  the imaginary unit in prose, so bare `i` is prose-reserved to loops.

## Comments and docstrings

Comments, prose, identifiers, and error messages are English throughout.

Functions are documented with a **numpydoc docstring**: one-line summary, then `Parameters` (with
types) and `Returns` sections. This is the convention for `Modules/`, `scripts/`, `tests/`, and
notebook code cells that define functions. No `#`-comment blocks as function documentation. A module
docstring (the `"""..."""` at the top of a file) carries the "why" — e.g. `fast_iso.py` documents
why the reference simulator is slow and how the vectorized version fixes it.

## Signatures & type hints

**Signatures are fully annotated and vertical.** Every function parameter *and* the return type is
annotated (`def f(x: torch.Tensor, n: int) -> torch.Tensor:`). Function defs with **two or more
arguments get a trailing comma** — ruff-format's magic-trailing-comma keeps them one-per-line:

```python
def reconstruct(
    k_space: torch.Tensor,
    n_iter: int,
    eps: float,
) -> torch.Tensor:
    ...
```

Single-argument defs stay on one line. Local variables generally don't need hints — infer them from
the assignment.

## The readability rule the formatter can't enforce for you

`ruff format` fixes line length, nothing else. Given a dense expression that mixes broadcasting
indexing with several operators, it just wraps the *same* expression across more lines.

**Rule of thumb:** if an expression combines broadcasting indexing (`[:, None]`, `[None, :]`) *and*
more than one arithmetic/comparison operator, break it into named intermediate steps instead of
letting the formatter wrap it. Two things make this easy to apply consistently:

1. **Broadcast once, name it, reuse it.** If `tensor[:, None]` appears more than once for the same
   tensor in a function, assign it to a name at the top instead of repeating the indexing at every
   use site.
2. **Name an intermediate when it has physical/mathematical meaning**, not just to shorten a line.
   `t_a` = "the ray parameter at which it crosses this edge" documents a derivation step that a
   wrapped one-liner hides.

This tends to remove duplicate computation for free, too: caching `cos_phi = torch.cos(phi)` once
instead of calling `torch.cos(phi)` at every use site is simultaneously more readable and cheaper.

**Axis insertion is numpy-style `None` indexing or `reshape`, never `unsqueeze`/`squeeze`** — a
chained `x.unsqueeze(0).unsqueeze(3)` is opaque axis arithmetic (which axis lands where?), while
`x[None, :, :, None]` shows the target layout in its own shape and `x.reshape(1, n_x, n_y, n_z)`
states it outright. Dropping singleton axes is a `reshape`, never a `squeeze` (which silently drops
*any* size-1 axis, including real data of length 1).

## Tensor-math ground truth: verify by property, not golden values

Numerical kernels are verified by **mathematical property**, never by matching a saved reference
output. The model is the `Modules/fast_iso.py` benchmark
(`Benchmark & Reports/fast_iso_benchmark.md`), which rests on three independent arguments:

1. **Reference equivalence** — relative L2 error ~10⁻⁷ against the reference implementation (the
   complex64 re-ordering floor).
2. **Independent re-implementation** — agreement (~10⁻⁶) with a separately written naive per-event
   Bloch loop.
3. **Closed-form physics** — a prediction neither implementation was tuned to (the IR null lands at
   exactly `TI = T1·ln 2`).

When adding or touching a kernel (an NUFFT pair, an operator, a solver), pin it the same way: an
adjoint pair by the adjoint identity (`<Ax, y> == <x, Aᵀy>` below a relative tolerance), a transform
by its reduction to the known analytic case, a physics model by a closed-form limit. Pinning to a
saved `.pt` output ties the kernel to one backend and one seed; pinning to its mathematics ties it
to the algorithm. `tests/` currently holds the import smoke test only; property tests are a
`TODO.md` entry to be added as kernels are added.

## Notebooks

- **One logical step per cell; a markdown cell explaining *why* precedes the code that does it.**
- **The setup cell is the only place for imports and bootstrap.** It (a) locates the repo root via
  `_find_repo_root` and puts it on `sys.path`, (b) purges any cached `Modules*` from `sys.modules`
  so a re-run picks up edits without a kernel restart, and (c) does **all** imports. The notebook's
  CWD is its own folder, so `Modules/` (one level up) is not importable without the bootstrap —
  never hardcode an absolute path.
- **Notebook outputs are stripped by the pre-commit hook** (`scripts/nbstrip.py`, in-place mode) —
  committed notebooks are reproducible from their source cells. `scripts/setup-git.sh` wires the
  same stripper as the `diff.textconv`, so `git diff` on `.ipynb` shows source cells only.
- **Long cells show progress.** A multi-minute cell (the Bloch simulation, the ADMM training loop)
  shows its progress bar (`print_progress=True`, `tqdm`) so it visibly advances; a short cell stays
  quiet.
- **The two training scripts stay in sync.** `Training & Inference/train_noprior.py` (the reference)
  and `train_hankel.py` (plus the block-Hankel frame-axis prior) implement the same pipeline; a
  change to the training loop updates both in the same commit unless it is deliberately
  prior-specific.
