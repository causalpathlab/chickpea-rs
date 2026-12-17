# Chickpea

**CH**romatin **I**nteractions **C**aptured by **K**nitting **P**eaks with
**E**xpression **A**nchors.

Peak-to-gene cis-regulatory linkage from paired single-cell RNA + ATAC, two
ways: `chickpea embed-peak-to-gene` learns a joint gene, peak and cell
embedding and reads links off it (which cis peaks co-vary with a gene);
`chickpea peak-to-gene <method>` links them by one of its methods: `natto`
fine-maps each gene's cis peaks causally, on cells (which cis peaks drive
it), and `scarlink`, `snapatac`, `ols`, `corr`, `corr-bg` and `abc` score every cis pair
(see [Peak-to-gene](#peak-to-gene-links-by-method)). `chickpea link` runs
`peak-to-gene natto`, then the embedding over its causal links.

RNA genes and ATAC peaks share one multiome feature axis, embedded like
`senna bge --multiome`: a modality of at least `--module-only-min-rows` rows
(wide ATAC, as a rule) is module-only, so each peak's row is its module's row;
a narrower ATAC keeps a row per peak, and RNA that wide goes module-only too.
Inside the phase-1 fit, each gene's score mixes in the
predicted accessibility of its cis peaks, pooled through ReLU gates on
distance, and an alignment term pulls the gene's own profile toward it, so
genes and peaks share one feature space.
Each link is scored by its gate times the data's evidence. The design is in
[`docs/embed_peak_to_gene.md`](docs/embed_peak_to_gene.md).

## Model

```text
λ_u,m = ⟨e_u, μ_m⟩ + b_m + β_u,k(m)                       # module score, β per-unit modality intercept
ρ_ug  = ⟨e_u, μ_{m(g)} + r_g⟩ + b_g                       # the gene's own score
w_gp  = abc_gp · max(0, θ₀ + θ₁ z(log contact_gp))        # the gate: a distance prior
w̃_gp  = w_gp / Σ_q w_gq                                   # the gene's share of each pair
ã_ug  = Σ_p w̃_gp λ_u,m(p)                                 # ATAC-guided gene activity
η_ug  = (1 − α) ρ_ug + α ã_ug                             # the gene's likelihood score, α = --mix
gap   = mean_g var_u(ρ_ug − ã_ug)                         # added to phase 1 × --align-weight

corr_gp  = corr_u(⟨e_u, μ_{m(p)}⟩, ⟨e_u, ρ_g⟩)             # after training: the evidence
score_gp = w̃_gp · corr_gp                                 # the link score
```

`θ` is shared by every gene. The mixture routes part of each cis gene's
likelihood through its peaks, and the written gene rows carry it; the
alignment moves gene rows, peak-module rows and the gates, never the units.
The two need each other: the mixture alone leaves the peaks apart from the
genes, the alignment alone squeezes the cell embedding. `w` is unit-free, and cell context comes in through
`e_u`. `β` keeps each unit's ATAC:RNA count split out of the embedding. The
variance and the correlation run across pseudobulk units.

## Pipeline

`chickpea embed-peak-to-gene` (alias `embed-p2g`):

1. **Cis candidates.** Peaks whose midpoint lies within `--cis-window` of a
   gene's TSS, at most `--max-cis` per gene, nearest first. Each pair carries
   the ABC contact `(d + c)^-γ`, normalised over the gene's candidates. A peak
   near several genes is a candidate for each.
2. **Multiome embedding.** RNA genes and ATAC peaks on one axis, trained with
   the shared two-phase engine: an exact two-level softmax over multilevel
   pseudobulks, then one cell encoder over the joint axis. Modules are
   modality-pure, with a budget per modality (`--feature-modules` for RNA,
   `--peak-modules` for ATAC). Flat features (one rate explains their counts)
   form each modality's background and go module-only; on RNA, singleton
   genes join them. ATAC modules are never set aside by size, so a single
   active peak keeps its own module, and they never cross a 10 Mb genomic
   window.
3. **Gates.** After the partition, pairs of module-only genes and pairs to the
   ATAC background are dropped. The gate scalars train inside phase 1,
   through the alignment term. Afterwards each pair is scored: its gate times
   the correlation across pseudobulks of the peak module's score and the
   gene's.
4. **Per-cluster links.** Cells are clustered (Leiden), and each gene's gate
   shares are re-weighted by each cluster's peak accessibility. Fixed ABC shares
   are reported alongside as the baseline.

Cell QC (on by default, driven by the RNA counts) leaves failed cells in the
embedding but out of clustering, accessibility rates and every cell table.

Covariates (on by default, `--covariate all`) are modelled as a second axis
of batch, the same way and with the same flags as senna and pinto. Each
cell's cell cycle, mito and ribo shares, sex, dissociation stress, hypoxia
and interferon programmes are scored on its RNA rows alone (its peaks
neither dilute a share nor join the control pool). The covariates with
groups of their own are binned together, and each cell's batch becomes
`batch|cvK`, so the fit's per-gene batch fold absorbs them too. Every
loaded cell is binned, QC-failed ones too, since they are in the fit.
`--covariate none` keeps the batches as given.

## Usage

```bash
chickpea embed-peak-to-gene \
  --rna sim.rna.zarr.zip \
  --atac sim.atac.zarr.zip \
  --gene-coords sim.gene_coords.tsv \
  -o out
```

Gene TSS positions come from `--gene-coords` (a table with a header naming its
`gene`, `chr` (or `chromosome`) and `tss` columns: TSV, CSV or parquet, as the
simulator writes it) or `--gff-file` (GFF/GTF); one is required, and at least
one RNA gene must get a position.

Key options (see `chickpea embed-peak-to-gene --help` for all):

| Flag | Default | Meaning |
|------|---------|---------|
| `--rna`, `--atac` | — | paired matrices (zarr/h5) for the same barcodes, one file each per sample (paired by position); with several samples a cell is `{barcode}@{sample}` and each sample is a batch |
| `--data` | — | the count files in any order, in place of `--rna`/`--atac`: each told RNA, ATAC or both (genes and peaks as rows of one file, a 10x multiome matrix) by its rows, and RNA and ATAC files paired by the words of their names |
| `--batch` | — | batch labels, one per barcode |
| `--covariate` | all | per-cell covariates binned as a second axis of batch: `all`, `none`, or a list (`cycle`, `mito`, `ribo`, `sex`, `stress`, `hypoxia`, `interferon`) |
| `--covariate-genes` | — | gene sets of your own (`covariate`, `set`, `kind`, `symbol`), adding or replacing covariates |
| `--covariate-criterion`, `--covariate-bins-max` | icl, 10 | what chooses the number of bins, and the most it may choose (`--covariate-bins` fixes it) |
| `--cis-window` | 500000 | max peak-midpoint distance (bp) to a TSS |
| `--max-cis` | 200 | cap on candidate peaks per gene (nearest) |
| `--contact-gamma`, `--contact-pseudocount` | 1, 5000 | ABC contact `(d + c)^-γ` |
| `--links`, `--min-pip` | —, 0.1 | a peak-to-gene run (its prefix or `causal_links` table): each gene pools only its cis pairs with PIP ≥ `--min-pip`, its prior (`abc`) each pair's share of the gene's PIP, in place of the ABC contact |
| `--mix` | 0.5 | share of each gene's score taken from its cis peaks (0 = exact likelihood) |
| `--align-weight` | 0.1 | weight of the gene-to-cis-peak alignment per unit (0 = off) |
| `--weight-decay` | 1e-4 | L2 decay on the gene and peak embedding rows, never the pseudobulks (0 = off) |
| `--embedding-dim` | 128 | embedding dimension |
| `--epochs` | 1000 | embedding epochs |
| `--feature-modules` | 1024 | RNA gene modules |
| `--peak-modules` | 10000 | ATAC peak modules when ATAC is module-only (each peak's row is its module's); unused below `--module-only-min-rows` peaks |
| `--module-only-min-rows` | 100000 | a modality goes module-only at this many rows: ATAC at this many peaks, RNA too at this many genes (0 = off) |
| `--device`, `--device-no` | cpu, 0 | compute device (`cpu`, `cuda`, `metal`) |
| `--n-clusters` | Leiden | target number of cell clusters |
| `--groups` | Leiden | cell groups for the per-group tables: a lupin round (`.json`), its argmax table, or a cell, group table |
| `-o`, `--out` | — | output prefix |

Outputs, all `{out}.*.parquet`, and the run's record `{out}.run.json`:

| File | Contents |
|------|----------|
| `links` | one row per kept cis pair: `gene`, `peak`, `distance`, `abc`, `gate` (the trained `w`; `0` for a closed pair), `corr` (the evidence), `score` (`gate × corr`; rank links by this), `gene_idx`, `peak_idx`; with `--links`, `pip` too |
| `links_by_cluster` | `gene_idx`, `peak_idx`, `cluster`, `gate`, `abc`: shares within each cell group (indices into the RNA / peak axes) |
| `groups`, `peak_rates` | each group's `cluster` number, name and cells; each peak's accessibility in all cells and in each group |
| `genes` | `gene`, `chromosome`, `tss` |
| `gene_embedding` | RNA gene rows |
| `peak_embedding`, `peaks` | each peak's row (its module's when ATAC is module-only); `peak`, `chromosome`, `start`, `end` |
| `cell_embedding`, `cell_clusters` | per-cell rows; `cell`, `cluster`, `group` |
| `covariates`, `covariate_effect` | when cells are binned: each cell's covariate scores and `batch_label`; each RNA gene's fold per bin, centred over the bins. The fitted model is `{out}.covariate_model.json` |

### Regroup, run and view

`chickpea regroup --run out/embed_p2g --groups lupin/X.L2.json -o out/embed_p2g.L2`
redoes a finished run's per-group tables for other cell groups (a lupin
round's cell types, say) without training again, and writes
`{out}.regroup.json` naming the run whose links it uses. It reads each
sample's ATAC from the run's record, `{out}.run.json` (the samples' files,
groups and flags, relative to the record and in full), or for a regrouped
run, from its `{out}.regroup.json`, which keeps the samples as it read
them; `--atac` gives a file that has moved, matched to its sample by name.

`chickpea run` sets up a step on a terminal screen and runs it with its log
on screen: the count files on a data pane, a row per sample, picked in a file
browser (space marks several; each is told RNA, ATAC or both and paired by
name), and the other flags as a form, with the mouse as well as the keys.
`chickpea view out/embed_p2g` ranks genes by their links, genome-wide, and draws a
gene's locus (arcs over each group's accessibility); `--pdf`, `--png` and
`--text` write either figure without the screen. `--with out/natto,out/ols`
puts peak-to-gene runs beside it: each method a row of the locus above the
groups', its links marginal, over all the cells (natto's from PIP 0.1, a z
from the gene's Bonferroni cutoff); a peak-to-gene run opens alone too.
A positive link's arc rises from its row and a negative one's hangs down
(natto's sign is its θ's).
Gene names show as their symbols (`ENSG…_TGFB1` as `TGFB1`),
and `--gene` takes a symbol, an Ensembl id or the whole name.

By natto or ols, `--genome --summary effect` draws each gene at its TSS
at the effect size of its lead link (its highest PIP or |z|):
the calls (PIP at least `--call-cutoff`, 0.5; a z past the gene's Bonferroni cutoff)
with bars `--bar-se` standard errors each side (1, or 1.96 for a 95% interval)
and a tick at the foot, the rest as gray dots.
`--by-chr` draws the genome-wide view chromosome by chromosome:
a PDF page each, a PNG each (`genome.chr19.png`), or each in turn as text.
`--width-in` and `--height-in` set an exported figure's size,
and `--text-rows` the text figure's height.
Both run as detachable sessions (`chickpea attach`, `sessions`, `kill`, `rename`).

### Agents (MCP)

`chickpea mcp` serves chickpea's tools to an agent over the Model Context
Protocol on stdio:

| Tool | What it does |
|------|--------------|
| `embed_p2g_flags` | embed-peak-to-gene's flags, read from the command line (help, default, choices) |
| `embed_p2g_run` | runs embed-peak-to-gene as a child `chickpea`, checked first, as a background job by default (follow it with `job_status` / `job_wait`); never writes over a run |
| `embed_p2g_links` | a run's links, highest `score` first, for all genes or the ones named |
| `embed_p2g_regroup` | a finished run's per-group tables for other cell groups, as `chickpea regroup` |
| `p2g_{method}_flags`, `p2g_{method}_run` | the same for each peak-to-gene method (`natto`, `scarlink`, `snapatac`, `ols`, `corr`, `corr_bg`, `abc`) |
| `p2g_links` | a peak-to-gene run's links, the best first: natto's by `pip`, the others' by `\|z\|` (`snapatac`: positive `z`; `abc`, `scarlink`: `\|score\|`); the method from the file given, or `method` |
| `p2g_join` | the jobs of a split run (the flag `job`: `--job K/N`) joined into one run, or which have not finished |
| `link_flags`, `link_run` | the same for `chickpea link` (read its links with `p2g_links` and `embed_p2g_links`) |
| `view_open` | opens a run to look at: its genes, peaks and cell groups |
| `view_genome` | the genes ranked genome-wide, as a figure (PNG or text) and a table; `summary: effect` for natto's or ols's effect sizes, `width` and `height` for the figure's size |
| `view_locus` | one gene's locus, as a figure (PNG or text) and its candidates, with their PIP when the run took causal links |
| `view_export` | the locus or genome-wide figure as PDF and/or PNG, `width_in` by `height_in`; `by_chr` for one page per chromosome |

Outputs the agent does not name go to `results/<today>/` under the project (the
working directory, or `LEGUME_MCP_PROJECT`), beside a driver script that
repeats the work and a lab notebook.

```bash
claude mcp add chickpea -e LEGUME_MCP_PROJECT="$PWD" -- chickpea mcp
```

### Simulation

`chickpea simulate` draws paired RNA and ATAC from one real multiome
(genes and peaks as rows of one matrix, as 10x writes it), so the cells
keep the reference's cell types, depths and sparsity, and plants the
causal links:

```bash
chickpea simulate --reference multiome.zarr.zip \
  --gene-coords gene_coords.tsv.gz --chromosomes chr17,chr19,chr20,chr22 \
  -o ./results/sim
```

- **Fit.** Each feature's counts in each cell group (k-means on the
  reference, `--groups`), from data-beans' copula fit, each coupled to its
  own modality's depth; the two depths correlate as the reference's do.
  Each cell group's counts are kept exactly: within a group, how features
  co-vary is set by the latent design below. The reference's own links do
  not survive the fit, so the planted links are the only ones.
- **Latent variance within cell groups.** Each feature's depth-free latent
  variance is shared out, the shares summing to 1:
  confounders that move peaks and genes alike (`--confounder-pve`, default
  0.1), factors that move peaks only (`--atac-only-pve`, 0.1) or genes only
  (`--rna-only-pve`, 0.1), a linked gene's causal peaks (`--link-pve`, 0.1,
  split over its links), and the feature's own noise. Cell groups and depths
  confound too, so a method must adjust for the groups, the depths and the
  confounders: adjusting for groups and depths alone leaves 16–22% of null
  cis pairs at |z| > 1.96, and adding the true confounders, or PCs and LSI
  over the other chromosomes, brings that to 6–7%. The peak-only factors
  bias no null gene, so adjusting for them there costs only power (a
  planted link's z falls from 4.2 to 3.9); but through a linked gene's
  causal peaks they tie it to the other peaks they move, as linkage
  disequilibrium does. Adjusting for the gene-only factors gains a little.
  A gene's link share is less than `--link-pve` where its other shares
  leave no room, and `--link-pve 0` plants no links.
- **Covariate confounders.** With `--covariate-pve` (default 0: none, and
  every other draw as without it), each gene set of
  `--covariate-confounders` (default cycle, mito, ribo, stress: the
  built-in sets `peak-to-gene natto --covariate` scores, one factor per
  set, so cycle S and G2/M apart) gets a per-cell factor carrying that
  share of the latent variance of its genes and of every peak within
  `--covariate-peak-window` (100 kb) of one's TSS. It confounds those
  genes' cis pairs as a cell-cycle or stress programme would: a run that
  bins the covariates recovers it as well as the set's scores measure it.
  In a five-chromosome simulation at `--covariate-pve 0.3`, the covariate
  axis halved natto's false calls among those pairs (41 to 20 at BH 0.1),
  which the expression PCs and LSI alone left; what remains is the scores'
  noise (sets of 14 to 48 genes there, a score correlating 0.4 to 0.85 with
  its factor). Sets with no gene among the simulated chromosomes (mito
  without chrM) are left out; `simulation.json` lists the factors.
- **Links.** A share of the genes with cis peaks (`--linked-fraction`) get
  `--causal-per-gene` causal peaks, at distances drawn from ENCODE-rE2G's
  enhancer–gene links, each raising expression or (`--positive-share`)
  lowering it. A link acts within the cell groups, on the gene's latent
  through the peak's depth-free latent, with one coefficient `beta` in every
  cell and cell type.
- **Outputs.** `{out}.rna.zarr.zip`, `{out}.atac.zarr.zip`, `{out}.gene_coords.tsv`,
  `{out}.planted_links.parquet` (the truth: `beta` is the link's
  coefficient on the peak's depth-free latent), `{out}.true_confounders.parquet`
  (each cell's group, depth coordinates, confounders `conf_*`, and the
  one-modality factors `atac_only_*` and `rna_only_*`, and the covariate
  factors `covariate_<set>`: given the group, depths, confounders and
  covariate factors, a null gene is independent of every peak) and `{out}.simulation.json` (with each kind of feature's
  mean variance shares). Simulate at least two chromosomes for
  `peak-to-gene natto`: its confounders come from the other chromosomes.

## Peak-to-gene: links by method

`chickpea peak-to-gene <method>` (alias `p2g`) links each gene to its cis
peaks by one method; each takes the same inputs, cell QC, cis window
(`--cis-window`: every peak within it), `--region` and `--block-genes`, and reads the
same cells and pairs, so a difference between two methods' links is their
estimator's alone. Every method obeys one rule on which pairs it scores,
`--min-arm-cells` (default 50): the peak is open in at least that many
cells that pass QC and closed in as many, and the gene is not zero in every
cell; the other pairs are in no method's table, and a gene with none is in
no table either (no pair at all is an error). Every method also reads a gene
on one scale, `--expression`: `log-cp10k` (the default: `log1p` of counts
per 10^4 of the cell's RNA counts), `scaled-counts` (raw counts over their
standard deviation across the cells), or `counts`. scarlink alone keeps its
published input, counts per 10^4, for its Poisson model.

| Method | Links | Writes |
|--------|-------|--------|
| `natto` | causal: PIPs and credible sets, fine-mapped on cells | `{out}.causal_*.parquet` |
| `scarlink` | SCARlink's gene model (Mitra et al., *Nat Genet* 2024) | `{out}.scarlink_links.parquet` |
| `snapatac` | SnapATAC's logistic regression of each binarized peak on expression (Fang et al., *Nat Commun* 2021) | `{out}.snapatac_links.parquet` |
| `ols` | least squares on each peak (`--adjust`: and natto's confounders) | `{out}.ols_links.parquet` |
| `corr` | Pearson correlation over cells | `{out}.corr_links.parquet` |
| `corr-bg` | that against matched background peaks, as Signac's `LinkPeaks` | `{out}.corr_bg_links.parquet` |
| `abc` | the ABC contact share: distance alone | `{out}.abc_links.parquet` |

Each also writes its record, `{out}.causal.run.json` for natto and
`{out}.{method}.run.json` (`corr_bg` for `corr-bg`) for the others, so one
prefix can hold every method's run and the embedding's.

### Causal links: natto

`chickpea peak-to-gene natto` treats each cis peak's accessibility
as a treatment of its gene's expression, cell by cell: within a cell state,
a peak's accessibility varies from cell to cell, and that tells a causal
peak from its neighbours (pseudobulks would average it away).

- **Effects.** A peak's count is cut into binary exposures at its break
  points (`--break-points`; default 1: open or not). Each exposure's effect
  is an overlap-weighted contrast (partialling out): over the cells in the overlap,
  `theta = Σ (A − e)(y − m) / Σ (A − e)²`, with cross-fitted ridge-logistic
  propensities `e` and one expected outcome `m = E[Y | confounders]` for
  both arms (a ridge regression on a natural spline basis of the
  confounders, `--outcome-knots` knots each, penalty `--outcome-ridge`; the
  lead peaks of a round's other effects enter as factors). It weights each cell by
  `e (1 − e)`, so it never divides by a propensity, and estimates the
  effect averaged with those weights. Under no effect `m` is each arm's
  expected outcome, so a poor propensity does not inflate the null z. Its
  variance is the one under no effect,
  from expression's cross-fitted variance about each round's own `m`,
  so it follows where the overlap puts the weight.
  A variance from each cell's own residual (the
  sandwich) ties the error to the estimate when a peak is open in few
  cells and expression is mostly zero, and the null z then skews negative.
  The variance under no effect leans it positive there instead: zeros hurt
  most, as the effect averages mostly zeros and a few large values over
  the few exposed cells.
- **Test.** z is skewed there, so it is reported, not tested. Each
  effect is tested by permutation: redraw every cell's exposure from its
  propensity, keep its residual `y − m`, and see how often `Σ (A − e)(y
  − m)` gets as far out on its side; twice that is the `pvalue` in
  `causal_links`, and `z_test` the z of that p-value. Redrawing exposures from `e` keeps the confounding and
  breaks only the peak's own link. No draw is made: a saddlepoint
  approximation gives the tail of all the redraws. Where a peak's
  openness varies more about `e` than `e` says, as about a poor
  propensity, the sum is scaled down to match, so a right `m` still
  protects the test.
- **Merging.** A peak's break points are merged by ABF weights into one
  effect, with one joint Wald z. The peak's p-value is the smallest of
  its break points', times how many distinct ones were tested. As a
  check on the propensity, the peaks in a credible set with a PIP of at
  least 0.1 also get the same overlap-weighted effect from an expected
  outcome per arm (`arm_theta`, `arm_se` in `causal_links`): a gap
  between it and `theta` points at a poor propensity. A peak with no
  break point to test (see Overlap), or none with a usable variance, has
  `theta`, `se`, `z`, `z_test` and `pvalue` empty (NaN).
- **Expression.** The outcome is the gene on the run's scale
  (`--expression`, shared by every method; RNA depth is left to the
  confounders, log RNA depth always one). With scaled counts, `theta` is a
  difference in the gene's standard deviations; z and the PIPs are those
  of raw counts, since natto is linear in the outcome.
- **Overlap** (`--trim`). natto tests a break point when at least
  `--min-arm-cells` cells are at or above it and as many below it (the
  run's one rule; at the default break point, open or closed), and each
  arm keeps a cell in every training fold. The *overlap* is the cells
  whose propensity is in `[--trim, 1 - --trim]` (default 0.01), where both
  arms are possible: a contrast leaves the other cells out, not clipped. A
  break point whose arm has no cell in the overlap of some training fold
  has no contrast (listed with no effect); no other threshold sets one
  aside. `causal_break_points` reports each break point's
  `fewest_in_overlap`, `fewest_effective` (effective cells of the thinner
  arm under the overlap weights), `outside_overlap`, `left_overlap` (the
  share of all cells in round 1's overlap and outside this round's,
  fqtl-rs NATTO's `max_trimmed`) and `smd`, the largest weighted
  standardized mean difference of a confounder between its arms. Since
  `--min-arm-cells` counts cells before the trim, a larger value does not
  bound the cells in the overlap: watch `fewest_in_overlap` and
  `fewest_effective`.
- **Selection.** Effects are selected one at a time: each round weighs
  the peaks by Wakefield's approximate Bayes factor of their effect, at
  the z of its permutation p-value (prior sd of an effect 0.2 of the
  gene's sd: past the cutoff, a noisy peak counts for less than a
  precise one with the same p-value), each with prior weight
  `(1 − π₀)/p`, beside `π₀` for no effect on any peak (`--null-weight`, 0.98).
  `π₀` is the null prior: a larger one is sparser, with fewer calls,
  each surer, so fewer pairs reach `--min-pip`. A sparser prior does not
  remove a confounded pair with overwhelming evidence; the confounders
  do that, not the prior. The PIPs then shrink by the evidence a round
  leaves for none, and the credible set (`--coverage`) is where the
  effect is given that there is one. A round whose credible set holds no
  peak past the cutoff adds no effect. An effect's lead peak, the one of
  its largest `alpha` past the cutoff, then enters every other peak's
  propensities and expected outcome by its own exposures (a factor: open
  or not at the default break point), and the next round looks for an
  effect beyond it, until no peak passes the cutoff (its permutation
  p-value, Bonferroni at 0.05 over the gene's peaks, or `--cutoff`).
  Only the lead is not selected again: a second causal peak in the same
  credible set can still be found, so credible sets can overlap.
  Backfitting then redoes each effect with the others held fixed, which
  corrects a lead chosen before the others were known, sweep by sweep
  until no lead changes (at most `--backfit-sweeps`, 5). Each peak gets
  a PIP.
- **Confounders** (`natto`, and `ols --adjust`), per cell, never the embedding: log RNA and ATAC depth;
  batch; covariate shares (mito, ribo: `ln(1 + 10⁴ · share)` of the cell's
  whole expression); and, leaving the tested gene's chromosome out,
  covariate module scores (cycle, stress, ...), expression PCs
  (`--num-pcs` over the `--pc-genes-per-chr` most variable genes of each
  chromosome, standardized log1p) and accessibility LSI (`--num-lsi` over
  TF-IDF of the `--lsi-peaks-per-chr` peaks of each chromosome open in the
  most cells). Every column is standardized in the propensity fits.
- **Blocks.** Genes are fine-mapped in blocks of `--block-genes` consecutive
  genes, sharing their cis peaks' first propensities, and counts stay
  sparse, so memory does not grow with the genes taken. `--region chr` or
  `chr:start-end` (one LD block) takes only the genes there; `--job K/N`
  splits a genome into jobs ([On a cluster](#on-a-cluster)).

```bash
chickpea peak-to-gene natto \
  --rna sim.rna.zarr.zip --atac sim.atac.zarr.zip \
  --gene-coords sim.gene_coords.tsv \
  -o out/p2g
```

Inputs, cell QC and `--covariate` are as for `embed-peak-to-gene`. Outputs,
all `{out}.causal_*.parquet`, and the run's record `{out}.causal.run.json`:

| File | Contents |
|------|----------|
| `causal_links` | per gene and cis peak: `distance`, `theta` and `se` (the overlap-weighted effect, adjusted for the lead peak of every selected effect but one it leads itself, so another peak of a credible set has its effect beyond the lead's, with the expected outcome shared by the arms; `se` is its standard error under no effect, the scale of the test, not an interval's; NaN when untested), joint Wald `z`, `z_test` (the permutation test's z, with `theta`'s sign: what the cutoff and the PIPs read), `pvalue` (the same test's, two-sided; 0 when too small to write, so rank by `z_test`), `pip`, `effect` (the credible set holding it, the one of its largest `alpha` when several do, -1 for none), and `arm_theta`, `arm_se` (a diagnostic, not the reported effect: the same effect from an expected outcome per arm, `arm_se` its sandwich standard error; peaks in a credible set with PIP ≥ 0.1, NaN elsewhere) |
| `causal_effects` | each effect's credible set, with `alpha` (a peak can be in several; the null's share taken out: the set covers `--coverage` of `alpha` over its sum), and `lead` (1 for the effect's lead peak, the one the gene's other peaks are adjusted for, else 0) |
| `causal_break_points` | each peak's break points `tau`, with `theta`, `se`, `z`, `z_test`, `pvalue`, ABF `weight`, `fewest_effective` (effective cells of the thinner arm under the overlap weights), `outside_overlap` (share of cells outside the overlap), `left_overlap` (share of all cells in round 1's overlap and outside this one), `fewest_in_overlap` (fewest cells in the overlap in an arm of a training fold; no effect at 0), and `smd` (largest standardized mean difference of a confounder between the arms under the overlap weights) |
| `causal_genes` | per gene: `chr`, `n_peaks`, `n_effects`, `n_rounds` (every round run, backfitting's included), `backfit_sweeps` (0 with fewer than two effects), `backfit_settled` (1 when the last sweep changed no lead peak or there was nothing to backfit, 0 when the sweeps ran out first or the gene was skipped), `cutoff` (a peak passes when its \|`z_test`\| is at least this), and why it was `skipped` |
| `causal_rounds` | with `--write-rounds`: every round's estimates |

### Scored links: scarlink, snapatac, ols, corr, corr-bg, abc

The other methods score every cis pair whose peak is open in some cell.
Their table, `{out}.{method}_links.parquet`, has per pair `gene`, `peak`,
`distance`, `score` and `z`, and for `scarlink` the gene's `fit`:

| Method | `score` | `z` |
|--------|---------|-----|
| `abc` | the pair's ABC contact share among the gene's cis candidates (distance alone, no data): ABC's power law `(max(d, 5 kb) + 1)^-1.024` | — |
| `corr` | Pearson correlation of expression (`--expression`, `log1p` per 10⁴ by default) with the peak's counts | Fisher's `atanh(r)·sqrt(n−3)` |
| `corr-bg` | the same correlation | against `--background-peaks` (200) peaks on other chromosomes drawn as Signac's `LinkPeaks` draws them, matched on total count and width (Signac also matches GC content) |
| `ols` | least-squares effect of the peak open or not, with an intercept; with `--adjust`, also on natto's confounders | its Wald z |
| `scarlink` | SCARlink's model (Mitra et al., *Nat Genet* 2024): mean absolute Shapley value of the peak | standardized over the gene's peaks |
| `snapatac` | SnapATAC's model (Fang et al., *Nat Commun* 2021): logistic coefficient of expression (`--expression`, `log1p` per 10⁴ by default, as SnapATAC's) on the peak binarized | its Wald z |

`scarlink` follows SCARlink's gene model over the gene's cis peaks in place
of its 500 bp tiles. A quarter of the cells is held out, and a gene zero in
more than 90% of the rest is skipped, as SCARlink skips it. On the rest, a
Poisson regression of counts per 10⁴ on the peaks' accessibility (over the
cell's ATAC depth, each peak scaled by its largest value) with
non-negative coefficients and an L2 penalty, fitted by FISTA to
convergence (SCARlink runs Adam for 20 epochs). For each penalty of
SCARlink's grid a model is fitted on each of 5 folds; the penalty is the
smallest with the best mean Spearman correlation on the folds left out,
and the gene's model is its 5 folds' models at that penalty, averaged, as
SCARlink keeps it. Its `fit` is that model's Spearman correlation on the
held-out cells (SCARlink keeps genes above 0.1). SCARlink's Shapley
values are signed means within each cell type, with a per-tile test;
without cell types a signed mean over all cells is 0, so the score is the
mean absolute Shapley value over the training cells. For the paper's own
comparison, run the original package on the same data.

`corr-bg` follows Signac's `LinkPeaks` (`pvalue_cutoff` and
`score_cutoff` aside: every pair is written). Only peaks and genes nonzero
in more than `--min-cells` (10) cells are tested, and a gene with fewer
than two such cis peaks is not; their pairs keep their correlation with
no z. Each tested pair draws its own `--background-peaks` (200) background peaks, without
replacement, from the tested peaks on other chromosomes, weighted as
Signac's `MatchRegionStats` weights them: for total count and for width,
R's `density` (bandwidth 1) of the tested peak's value over that of every
candidate's. Signac matches GC content too; here there is no sequence. A
draw costs the peaks within 3 of the tested peak's count or width, not the
whole pool. Signac's p-value, `pnorm(-|z|)`, is one-tailed.

`abc` is the ABC model's contact share without its activity term: ABC's
power law `(max(d, 5 kb) + 1)^-1.024`, flat below 5 kb, normalised over the
gene's cis candidates (ABC normalises over every candidate within 5 Mb;
here, over the shared window).

`snapatac` follows SnapATAC 1.0.0's `predictGenePeakPair`. Each peak is
binarized as `makeBinary` does: counts above the 99.9th percentile of the
nonzero counts of every peak (at least 1) are set to 0, the rest to 1. Then
`glm(peak ~ expression, binomial)` is fitted over the cells, and the pair
gets the coefficient of expression and its Wald z. SnapATAC reports
`Pr(>|z|)` for a positive z and 1 otherwise, so only a positive pair is a
link: `p2g_links` and `view` call its links by the positive z alone, while
the effect-size page shows every coefficient. A peak open in no cell or in
every cell, once binarized, gets 0 and z 0, as R's `glm` tends to, and
a pair whose expression separates the open cells from the closed gets
z 0. A gene expressed alike in every cell has no score (SnapATAC stops on
it). Its tutorial imputes expression into ATAC-only cells; here each cell's
own expression is used.

```bash
chickpea p2g scarlink --rna sim.rna.zarr.zip --atac sim.atac.zarr.zip \
  --gene-coords sim.gene_coords.tsv -o out/p2g
chickpea p2g corr-bg ... --background-peaks 200 -o out/p2g
```

### Causal links as the embedding's prior

`embed-peak-to-gene --links out/p2g` takes a peak-to-gene natto run's links in
place of the ABC contact: each gene pools only its cis pairs with PIP of at
least `--min-pip` (0.1), its prior each pair's share of the gene's PIP
(written as `abc`, and the PIP as `pip`); a gene with no such pair pools
nothing. The causal step
never reads the embedding, so nothing goes round in a circle.
`chickpea link` runs both under one prefix, natto's flags and the
embedding's together (`chickpea link --help`), each step writing its own
tables and record:

```bash
chickpea link \
  --rna sim.rna.zarr.zip --atac sim.atac.zarr.zip \
  --gene-coords sim.gene_coords.tsv \
  -o out/link
```

`chickpea view out/link` shows natto's links as a row of each locus, above
the embedding's rows by group.

### On a cluster

Any method's run splits into jobs that need nothing of each other: `--job
K/N` takes the `K`th of `N` shares of the genes, consecutive along the
genome and about even in cis pairs. Every job gets the same command and
the same `-o`, and writes its own files, `{out}.job{K}of{N}.*`. As a Slurm
array:

```bash
#!/bin/bash
#SBATCH --job-name=p2g
#SBATCH --array=1-50
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=%x.%A_%a.log

export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK RUST_LOG=info
chickpea peak-to-gene natto \
  --rna sim.rna.zarr.zip --atac sim.atac.zarr.zip \
  --gene-coords sim.gene_coords.tsv \
  -o out/p2g --job "$SLURM_ARRAY_TASK_ID/50"
```

Then `join` writes the tables and the record one whole run would have
written, the same rows in the same order, for `--links`, `view` and the
MCP tools to read:

```bash
jobs=$(sbatch --parsable p2g.sh)
sbatch --dependency=afterok:$jobs --wrap "chickpea peak-to-gene join -o out/p2g"
```

- The 50 in `--job` is the array's size, written out: with
  `$SLURM_ARRAY_TASK_COUNT` in its place, tasks submitted again on their
  own would split the genes otherwise (`join` refuses such a mix).
- If a job failed, `join` names the ones to run again as `--array` takes
  them: `sbatch --array=7,12-14 p2g.sh`, then `join`.
- `join` compares the jobs' flags, their version of chickpea and the data
  they read (names, gene positions and every count, as a hash in each
  record), not where the files were: jobs can read copies on each node's
  own disk. Jobs from before and after a change to the data do not join.
- With `--qc-report`, the first job alone writes it. The MCP tools and
  `chickpea run` do not write over a report: to run that job again there,
  remove it first.
- Every job reads all the cells and prepares them first, so past some
  point more jobs only repeat that. Each job's log says how many genes it
  took (`RUST_LOG=info`).
- To embed over the links afterwards, as `chickpea link` does in one go,
  give `embed-peak-to-gene` the joined prefix: `--links out/p2g`.

## Installation

```bash
cargo install chickpea-rs
# or from this repo:
cargo install --path .
```

Binary name remains `chickpea`. GPU / HDF5:

```bash
cargo install chickpea-rs --features metal   # macOS
cargo install chickpea-rs --features cuda    # Linux with CUDA
cargo install chickpea-rs --features hdf5
```

The terminal screens and their sessions (`run`, `view`, `attach`,
`sessions`, `kill`, `rename`) and the `view_*` MCP tools are the default
`tui` feature; `--no-default-features` builds without them (`chickpea mcp`
then serves the `embed_p2g_*` and job tools without the `view_*` ones, and a
`embed_p2g_run` job has no screen to watch).
