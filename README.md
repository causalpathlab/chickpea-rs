# Chickpea

**CH**romatin **I**nteractions **C**aptured by **K**nitting **P**eaks with
**E**xpression **A**nchors.

Peak-to-gene cis-regulatory linkage from paired single-cell RNA + ATAC, two
ways: `chickpea embed-peak-to-gene` learns a joint gene, peak and cell
embedding and reads links off it (which cis peaks co-vary with a gene);
`chickpea peak-to-gene <method>` links them by one of its methods: `natto`
fine-maps each gene's cis peaks causally, on cells (which cis peaks drive
it), and `scarlink`, `snapatac`, `snapatac2`, `archr`, `ols`, `corr`, `corr-bg` and `abc` score every cis pair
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
| `p2g_{method}_flags`, `p2g_{method}_run` | the same for each peak-to-gene method (`natto`, `scarlink`, `snapatac`, `snapatac2`, `archr`, `ols`, `corr`, `corr_bg`, `abc`) |
| `p2g_links` | a peak-to-gene run's links, the best first: natto's by `pip`, the others' by `\|z\|` (`snapatac`: positive `z`; `archr`: positive `score`; `abc`, `scarlink`, `snapatac2`: `\|score\|`); the method from the file given, or `method` |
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
chickpea simulate --reference pbmc_3k_multiome.zarr.zip \
  --gene-coords gene_coords.tsv.gz --chromosomes chr17,chr19,chr20,chr22 \
  -o ./results/pbmc_sim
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
  one-modality factors `atac_only_*` and `rna_only_*`: given the group,
  depths and confounders, a null gene is independent of every peak) and `{out}.simulation.json` (with each kind of feature's
  mean variance shares). Simulate at least two chromosomes for
  `peak-to-gene natto`: its confounders come from the other chromosomes.

## Peak-to-gene: links by method

`chickpea peak-to-gene <method>` (alias `p2g`) links each gene to its cis
peaks by one method; each takes the same inputs, cell QC, cis window
(`--cis-window`, `--max-cis`), `--region` and `--block-genes`, and reads the
same cells and pairs, so a difference between two methods' links is their
estimator's alone:

| Method | Links | Writes |
|--------|-------|--------|
| `natto` | causal: PIPs and credible sets, fine-mapped on cells | `{out}.causal_*.parquet` |
| `scarlink` | SCARlink's gene model (Mitra et al., *Nat Genet* 2024) | `{out}.scarlink_links.parquet` |
| `snapatac` | SnapATAC's logistic regression of each binarized peak on expression (Fang et al., *Nat Commun* 2021) | `{out}.snapatac_links.parquet` |
| `snapatac2` | SnapATAC2's elastic net of expression on every cis peak at once (Zhang et al., *Nat Methods* 2024) | `{out}.snapatac2_links.parquet` |
| `archr` | ArchR's correlation over kNN groups of cells in its IterativeLSI (Granja et al., *Nat Genet* 2021) | `{out}.archr_links.parquet` |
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
  confounders, `--outcome-knots` knots each, penalty `--outcome-ridge`; a
  round's other effects enter as factors). It weights each cell by
  `e (1 − e)`, so it never divides by a propensity, and estimates the
  effect averaged with those weights. Under no effect `m` is each arm's
  expected outcome, so a poor propensity does not inflate the null z. Its
  variance is the one under no effect, from expression's cross-fitted
  variance about `m`: a variance from each cell's own residual (the
  sandwich) ties the error to the estimate when a peak is open in few
  cells and expression is mostly zero, and the null z then skews negative.
  The variance under no effect leans it positive there instead: zeros hurt
  most, as the effect averages mostly zeros and a few large values over
  the few exposed cells (see Overlap).
  A peak's break points are merged by ABF weights into one effect and one
  Wald z. As a check on the propensity, the peaks in a credible set with a
  PIP of at least 0.1 also get the same overlap-weighted effect from an
  expected outcome per arm (`arm_theta`, `arm_se` in `causal_links`): a
  gap between it and `theta` points at a poor propensity. A peak with no break point to test (see Overlap),
  or none with a usable variance, has `theta`, `se` and `z` empty (NaN).
- **Expression.** The outcome is a gene's `log1p` counts per 10^4 of the
  cell's RNA counts (`--expression log-cp10k`, the default), or its raw
  counts (`--expression counts`), with RNA depth left to the confounders
  (log RNA depth is always one); `theta` is then a difference in counts.
- **Overlap** (the flags under that heading). A break point with fewer
  than `--min-arm` cells on a side of some training fold gets no
  propensity. For the rest, the *overlap* is the cells whose propensity
  is in `[--trim, 1 - --trim]` (default 0.01), where both arms are
  possible: a contrast leaves the other cells out, not clipped. A break
  point is set aside (listed with no effect) for the first of these that
  applies:
  1. an arm has fewer than `--min-in-overlap` cells in the overlap
     (default 50) in some training fold;
  2. an arm has fewer than `--min-effective` effective cells under the
     overlap weights (default 20);
  3. only when asked, in a later round, more than `--max-left-overlap` of
     all cells *left the overlap*: they were in round 1's overlap and are
     outside this round's (fqtl-rs NATTO's `max_trimmed`, 0.05 there).
     They leave once the selected effects enter the propensity, as for a
     proxy of a selected peak; cells outside round 1's overlap never
     count. By default (1) none is set aside for it and the share is only
     reported: the overlap weights already give cells near the trim little
     weight, and at 0.05, on a 2,000-cell simulation, the rule changed no
     selection but took the effect size from 20 of 222 links at
     PIP ≥ 0.5, 8 of them planted, each with at least 51 cells in the
     overlap in its thinnest arm.

  The run's log counts the break points set aside for each reason, and
  `causal_break_points` lists each break point's `fewest_in_overlap`,
  `fewest_effective`, `outside_overlap` and `left_overlap`, with `smd`,
  the largest weighted standardized mean difference of a confounder
  between its arms. In pure-null simulations of an 800-cell PBMC
  multiome, break points with at most 150 cells in the overlap had about
  three null z above 3 for each one below −3, most in genes with 95% or
  more of their cells zero, and those with more were symmetric. A larger
  `--min-in-overlap` gives up some power for a more symmetric null z,
  which matters before a z-based FDR step (ashr, locfdr).
- **Selection.** Effects are selected one at a time, SuSiE-like: each
  round's softmax over the peaks' z gives an effect's credible set
  (`--coverage`), and the selected effects enter every other peak's
  propensities, until no peak passes the cutoff (Bonferroni at 0.05 over
  the gene's peaks, or `--cutoff`). Each peak gets a PIP.
- **Confounders** (`natto`, and `ols --adjust`), per cell, never the embedding: log RNA and ATAC depth;
  batch; covariate shares (mito, ribo: `ln(1 + 10⁴ · share)` of the cell's
  whole expression); and, leaving the tested gene's chromosome out,
  covariate module scores (cycle, stress, ...), expression PCs
  (`--num-pcs` over the `--pc-genes-per-chr` most variable genes of each
  chromosome, standardized log1p) and accessibility LSI (`--num-lsi` over
  TF-IDF of the `--lsi-peaks-per-chr` peaks of each chromosome open in the
  most cells). Every column is standardized in the propensity fits.
- **Jobs.** Genes are fine-mapped in blocks of `--block-genes` consecutive
  genes, sharing their cis peaks' first propensities; counts stay sparse,
  so `--region chr` or `chr:start-end` (one LD block) splits a genome into
  jobs.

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
| `causal_links` | per gene and cis peak: `distance`, `theta` and `se` (the overlap-weighted effect, adjusted for every selected effect, with the expected outcome shared by the arms; `se` is its standard error under no effect, the scale of the test, not an interval's; NaN when untested), joint Wald `z`, `pip`, `effect` (the credible set holding it, -1 for none), and `arm_theta`, `arm_se` (a diagnostic, not the reported effect: the same effect from an expected outcome per arm, `arm_se` its sandwich standard error; peaks in a credible set with PIP ≥ 0.1, NaN elsewhere) |
| `causal_effects` | each effect's credible set, with `alpha` |
| `causal_break_points` | each peak's break points `tau`, with `theta`, `se`, `z`, ABF `weight`, `fewest_effective` (effective cells of the thinner arm under the overlap weights; no effect below `--min-effective`), `outside_overlap` (share of cells outside the overlap), `left_overlap` (share of all cells in round 1's overlap and outside this one; no effect above `--max-left-overlap`), `fewest_in_overlap` (fewest cells in the overlap in an arm of a training fold; no effect below `--min-in-overlap`), and `smd` (largest standardized mean difference of a confounder between the arms under the overlap weights) |
| `causal_genes` | per gene: `chr`, `n_peaks`, `n_effects`, `n_rounds`, `cutoff`, and why it was `skipped` |
| `causal_rounds` | with `--write-rounds`: every round's estimates |

### Scored links: scarlink, snapatac, snapatac2, archr, ols, corr, corr-bg, abc

The other methods score every cis pair whose peak is open in some cell.
Their table, `{out}.{method}_links.parquet`, has per pair `gene`, `peak`,
`distance`, `score` and `z`, for `scarlink` and `snapatac2` the gene's
`fit`, and for `archr` its `fdr`, `var_q_atac`, `var_q_rna` and `called`:

| Method | `score` | `z` |
|--------|---------|-----|
| `abc` | the pair's ABC contact share among the gene's cis candidates (distance alone, no data): ABC's power law `(max(d, 5 kb) + 1)^-1.024` | — |
| `corr` | Pearson correlation of expression (`log1p` per 10⁴) with the peak's counts | Fisher's `atanh(r)·sqrt(n−3)` |
| `corr-bg` | the same correlation | against `--background-peaks` (200) peaks on other chromosomes drawn as Signac's `LinkPeaks` draws them, matched on total count and width (Signac also matches GC content) |
| `ols` | least-squares effect of the peak open or not, with an intercept; with `--adjust`, also on natto's confounders | its Wald z |
| `scarlink` | SCARlink's model (Mitra et al., *Nat Genet* 2024): mean absolute Shapley value of the peak | standardized over the gene's peaks |
| `snapatac` | SnapATAC's model (Fang et al., *Nat Commun* 2021): logistic coefficient of expression (`log1p` per 10⁴) on the peak binarized | its Wald z |
| `snapatac2` | SnapATAC2's model (Zhang et al., *Nat Methods* 2024): the peak's elastic-net coefficient, the gene's expression on all its cis peaks' counts | — |
| `archr` | ArchR's model (Granja et al., *Nat Genet* 2021): Pearson correlation of the gene's and the peak's normalized counts over kNN groups of cells | its t test's, as a signed normal score |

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

`snapatac2` follows SnapATAC2's `add_regr_scores` with its default
`method="elastic_net"`: scikit-learn's `ElasticNet(alpha=1, l1_ratio=0.5)`
of the gene's expression on all its cis peaks' counts at once, with an
intercept and neither side scaled, fitted by FISTA. Each pair gets its
peak's coefficient, and the gene's `fit` is the model's R² on the same
cells. There is no test, so no z; its links rank by the coefficient's size
within the gene. SnapATAC2 leaves the matrices to the caller: here
expression is `log1p` per 10⁴, as its multiome tutorial normalizes RNA,
and the peaks are raw counts, as its peak matrix holds them. A gene
expressed alike in every cell gets coefficients of 0 and an R² of 1, as
scikit-learn gives it. The fit runs to convergence, where scikit-learn's
default tolerance can stop short (by up to 0.003 in a coefficient). Its
`add_cor_scores` (Spearman correlation) is close to `corr` and is not a
separate method.

`archr` follows ArchR's `addPeak2GeneLinks` and `getPeak2GeneLinks` with
their defaults (ArchR master, 6feec35). The cells are first reduced as
`addIterativeLSI` reduces them, in two rounds. Round 1 takes the 25,000
peaks with the most counts, after the 2,500 with the most when more than
56,250 peaks have a count. Their LSI binarizes the counts, scales each cell
to its open peaks and each peak by the inverse of its share of cells open,
takes `log(10^4 x + 1)`, and keeps 30 singular vectors (legume-numeric's
randomized SVD, where ArchR runs `irlba`). Cells at the 2% and 98%
quantiles of open peaks or past them are projected onto the fit, not
fitted. Each cell is z-scored across its 30 coordinates, and the dimensions
correlated with `log10(depth + 1)` past 0.75 are left out. The cells are
clustered as Seurat clusters them: a shared-nearest-neighbour graph of 20
neighbours, pruned below 1/15, and Louvain at resolution 2, best of 10
starts. Then clusters of cells with depth bias are reassigned, clusters
under 5 cells are reassigned, and clusters over 6 are merged by complete
linkage. Round 2 takes the 25,000 peaks most variable across the clusters'
normalized summed counts, of the 500,000 with the most counts, and its LSI
gives every cell's dimensions. Over 10,000 cells, round 1 runs on 10,000
drawn across the samples in proportion; under 500, no cell is drawn, left
out as an outlier, or tested for bias, as ArchR.

Then, as `addPeak2GeneLinks`: 500 cells are drawn as seeds, each with its
100 nearest cells (itself first), and a group sharing more than 80 cells
with an earlier kept group is dropped. Each group's summed counts of every
gene and every peak are scaled to 10⁴ of the group's total, and
`log2(x + 1)`. A pair's `score` is the Pearson correlation of its gene and
its peak over the groups, and `z` its two-sided t test's p on `groups − 2`
degrees of freedom, as a signed normal score. Over every pair, `fdr` is
the Benjamini–Hochberg FDR. `var_q_atac` and `var_q_rna` are the quantiles
of the peak's and the gene's variance over the groups among every peak's
and every gene's. `called` is 1 for ArchR's default link: correlation at
least 0.45, `fdr` at most 10⁻⁴, and both quantiles over 0.25. Its links
rank by the correlation where positive, as ArchR calls only those. ArchR links peaks within
250 kb of the gene's start; here, the shared cis pairs. Depth here is the
cell's counts in peaks, where ArchR counts fragments. ArchR's groups need
cells: with 100-cell groups overlapping in at most 80 cells, a few hundred
cells leave too few groups to correlate over, and the run stops.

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
