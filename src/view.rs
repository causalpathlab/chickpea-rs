//! `chickpea view`: look at a finished run's links, genome-wide and at a
//! gene's locus: an embed-peak-to-gene run's, by group, and any
//! peak-to-gene runs' (natto, the pair scores) beside them, marginal.
//!
//! [`data`] reads a run; [`State`] is what is being looked at (the run, the
//! gene, the measure, how genes are summarised), kept between calls by the
//! MCP tools as the screen ([`crate::tui::view`]) keeps it between keys;
//! [`figure`] and [`text`] draw it.

pub mod data;
pub mod figure;
pub mod mcp;
pub mod text;

use data::{Measure, Run, Summary};
use legume_numeric::matrix::common_io::mkdir_parent;
use legume_tui::map::raster::Frame;
use legume_tui::map::text::Font;

#[derive(clap::Args, Debug)]
pub struct ViewArgs {
    /// A run's out prefix, or one of its tables ({out}.links.parquet): an
    /// embed-peak-to-gene run, a peak-to-gene run, or a prefix holding both
    pub run: Option<String>,

    /// Peak-to-gene runs to show beside it, comma-separated (out prefixes,
    /// or one method's table): each method a row of the locus, its links
    /// over all the cells, above the embedding's rows by group
    #[arg(long = "with", value_delimiter = ',')]
    pub with: Vec<String>,

    /// Open at this gene's locus
    #[arg(long)]
    pub gene: Option<String>,

    /// Draw the genome-wide view instead of a gene's locus (with --pdf,
    /// --png or --text)
    #[arg(long)]
    pub genome: bool,

    /// How the genome-wide view sums up a gene's links: its best, how many
    /// reach --count-cutoff, or the effect size of its lead link (natto or
    /// ols), the calls with bars (--bar-se) and the rest in gray
    #[arg(long, default_value = "best", value_parser = ["best", "count", "effect"])]
    pub summary: String,

    /// With --summary count: the least value a link counts at
    #[arg(long, default_value_t = data::COUNT_CUTOFF)]
    pub count_cutoff: f32,

    /// With --summary effect: the least PIP a gene's lead link is a call at
    /// (a z needs the gene's Bonferroni cutoff as well)
    #[arg(long, default_value_t = data::CALL_CUTOFF)]
    pub call_cutoff: f32,

    /// With --summary effect: how many standard errors each side a call's
    /// bars reach (1.96 for a 95% interval)
    #[arg(long, default_value_t = data::BAR_SE)]
    pub bar_se: f32,

    /// Show only this chromosome of the genome-wide view
    #[arg(long)]
    pub chr: Option<String>,

    /// Draw the genome-wide view chromosome by chromosome: a PDF page
    /// each, a PNG each ({stem}.{chr}.png), or each in turn as text
    #[arg(long, conflicts_with = "chr")]
    pub by_chr: bool,

    /// What a link is measured by: the embedding's score, gate, corr or abc,
    /// or a method shown (natto, ols, …) [default: score, or without an
    /// embedding the first method]
    #[arg(long)]
    pub measure: Option<String>,

    /// bp each side of the TSS the locus shows, at least 1 kb [default: its
    /// farthest link and a tenth more, at least 20 kb]
    #[arg(long)]
    pub half_window: Option<i64>,

    /// Links weaker than this share of their row's strongest are left out
    #[arg(long, default_value_t = 0.05)]
    pub cutoff: f32,

    /// How a picture of the locus draws its links: arcs from the gene's
    /// TSS, or a bipartite graph, straight lines from the peaks along each
    /// row's top to the TSS at its foot (text is a grid of peaks by group
    /// either way)
    #[arg(long, value_enum, default_value_t)]
    pub layout: figure::Layout,

    /// A position (bp) to mark with a dashed line; again for more
    #[arg(long = "mark")]
    pub marks: Vec<i64>,

    /// Rows to show, comma-separated: methods by name (natto, ols), `all`
    /// (all the cells) and groups by name (C0, or the run's cell types), or
    /// rows by number as the locus lists them, the methods first [default:
    /// all of them]
    #[arg(long, value_delimiter = ',')]
    pub rows: Vec<String>,

    /// Write the figure as a PDF here and exit: the locus (needs --gene), or
    /// the genome-wide view with --genome
    #[arg(long)]
    pub pdf: Option<std::path::PathBuf>,

    /// Write the figure as a PNG here and exit, as --pdf does
    #[arg(long)]
    pub png: Option<std::path::PathBuf>,

    /// Print the figure as text this many columns wide and exit, as --pdf
    /// does
    #[arg(long, value_name = "COLUMNS")]
    pub text: Option<u16>,

    /// Width of an exported figure, in inches
    #[arg(long, default_value_t = 7.0)]
    pub width_in: f32,

    /// Height of an exported figure, in inches [default: the figure's
    /// own share of its width]
    #[arg(long)]
    pub height_in: Option<f32>,

    /// Rows of the genome-wide view printed as text (--text)
    #[arg(long, default_value_t = 24)]
    pub text_rows: u16,

    /// Resolution of an exported figure
    #[arg(long, default_value_t = 300)]
    pub dpi: u32,

    #[command(flatten)]
    pub session: legume_tui::cli::SessionArgs,
}

/// What is being looked at: a run, and how.
pub struct State {
    pub run: Run,
    pub settings: Settings,
}

/// How a run is looked at: everything a call or a key may change.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// The gene whose locus is shown.
    pub gene: Option<usize>,
    pub measure: Measure,
    pub summary: Summary,
    /// bp each side of the TSS; none: the gene's farthest link.
    pub half_window: Option<i64>,
    pub style: figure::Style,
    /// The part of the genome the genome-wide view shows.
    pub genome_view: figure::GenomeView,
    /// How many standard errors each side a call's bars reach.
    pub bar_se: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            gene: None,
            measure: Measure::Score,
            summary: Summary::Best,
            half_window: None,
            style: figure::Style::default(),
            genome_view: figure::GenomeView::default(),
            bar_se: data::BAR_SE,
        }
    }
}

impl State {
    pub fn new(run: Run) -> Self {
        let settings = Settings {
            measure: run.first_measure(),
            ..Settings::default()
        };
        Self { run, settings }
    }

    /// Measure links by `m`; a genome-wide view of effects by a measure
    /// without them goes back to each gene's best link.
    pub fn set_measure(&mut self, m: Measure) {
        self.settings.measure = m;
        if self.settings.summary.is_effect() && !self.run.has_effect(m) {
            self.settings.summary = Summary::Best;
        }
    }

    /// Sum up each gene's links by `how`: [`Summary::Effect`] needs a
    /// measure with effect sizes (natto, ols).
    pub fn set_summary(&mut self, how: Summary) -> anyhow::Result<()> {
        if how.is_effect() {
            let m = self.settings.measure;
            anyhow::ensure!(
                self.run.has_effect(m),
                "{} has no effect sizes: summary effect takes natto or ols (--measure)",
                self.run.measure_name(m)
            );
        }
        self.settings.summary = how;
        Ok(())
    }

    /// Draw a call's bars `k` standard errors each side.
    pub fn set_bar_se(&mut self, k: f32) -> anyhow::Result<()> {
        anyhow::ensure!(
            k.is_finite() && k >= 0.0,
            "bar se {k}: a number of standard errors, 0 or more"
        );
        self.settings.bar_se = k;
        Ok(())
    }

    /// Show `name`'s locus.
    pub fn set_gene(&mut self, name: &str) -> anyhow::Result<()> {
        self.settings.gene = Some(self.run.gene(name).ok_or_else(|| {
            let like = self.run.genes_like(name, 5);
            if like.is_empty() {
                anyhow::anyhow!("{name}: no links in this run")
            } else {
                anyhow::anyhow!(
                    "{name}: no links in this run (closest: {})",
                    like.join(", ")
                )
            }
        })?);
        Ok(())
    }

    /// The genome-wide view, as it is set.
    #[must_use]
    pub fn genome(&self) -> data::Genome {
        let mut g = self
            .run
            .genome(self.settings.measure, self.settings.summary);
        g.bar_se = self.settings.bar_se;
        g
    }

    /// Show only chromosome `chr` of the genome-wide view; `""` all of it.
    pub fn show_chr(&mut self, chr: &str) -> anyhow::Result<()> {
        let (from, span) = if chr.is_empty() {
            (0.0, 1.0)
        } else {
            self.genome()
                .span_of(chr)
                .ok_or_else(|| anyhow::anyhow!("{chr}: no linked gene on it"))?
        };
        self.settings.genome_view.from = from;
        self.settings.genome_view.span = span;
        Ok(())
    }

    /// The locus shown, as it is set.
    #[must_use]
    pub fn locus(&self) -> Option<data::Locus> {
        self.run.locus(
            self.settings.gene?,
            self.settings.measure,
            self.settings.half_window,
        )
    }

    /// The genome-wide figure, or the locus one (none without a placed
    /// gene), as it is set.
    #[must_use]
    pub fn figure(&self, genome: bool) -> Option<Figure> {
        Some(if genome {
            Figure::Genome(self.genome())
        } else {
            Figure::Locus(self.locus()?)
        })
    }

    /// `fig`'s height over its width.
    #[must_use]
    pub fn aspect(&self, fig: &Figure) -> f32 {
        match fig {
            Figure::Genome(_) => figure::GENOME_ASPECT,
            Figure::Locus(l) => figure::aspect(self.settings.style.rows_of(l).len()),
        }
    }

    /// `fig` as a PNG `w` pixels wide and `h` high (by default its own
    /// share of its width).
    pub fn png(&self, fig: &Figure, w: usize, h: Option<usize>) -> anyhow::Result<Vec<u8>> {
        let h = h.unwrap_or((w as f32 * self.aspect(fig)) as usize);
        figure::png_bytes((w, h), w as f32 / 46.0, |f, font, bold| {
            self.draw(fig, f, font, bold);
        })
    }

    /// Draw `fig` on `frame`, as it is set.
    pub fn draw(&self, fig: &Figure, frame: &mut Frame, font: Font, bold: Font) {
        match fig {
            Figure::Genome(g) => {
                figure::draw_genome(
                    frame,
                    font,
                    bold,
                    g,
                    &self.run.genes,
                    &self.settings.genome_view,
                );
            }
            Figure::Locus(l) => figure::draw_locus(frame, font, bold, l, &self.settings.style),
        }
    }
}

/// A figure's data: the genome-wide view or one gene's locus.
pub enum Figure {
    Genome(data::Genome),
    Locus(data::Locus),
}

/// Run the screen, or with `--pdf` or `--png`, write the figure and exit.
pub fn run_view(args: &ViewArgs) -> anyhow::Result<()> {
    let path = args
        .run
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("give a run: chickpea view <out>"))?;
    let paths: Vec<String> = std::iter::once(path.to_string())
        .chain(args.with.iter().cloned())
        .collect();
    let mut state = State::new(Run::open(&paths)?);
    if let Some(g) = &args.gene {
        state.set_gene(g)?;
    }
    if let Some(m) = &args.measure {
        let m = state.run.measure(m)?;
        state.set_measure(m);
    }
    state.set_summary(match args.summary.as_str() {
        "count" => Summary::Count(args.count_cutoff),
        "effect" => Summary::Effect(args.call_cutoff),
        _ => Summary::Best,
    })?;
    state.set_bar_se(args.bar_se)?;
    anyhow::ensure!(
        !args.by_chr || args.genome,
        "--by-chr draws the genome-wide view: add --genome"
    );
    anyhow::ensure!(
        !args.by_chr || args.text.is_some() || args.pdf.is_some() || args.png.is_some(),
        "--by-chr writes the figures: add --pdf, --png or --text"
    );
    if let Some(h) = args.height_in {
        anyhow::ensure!(
            h.is_finite() && h > 0.0,
            "--height-in {h}: a height in inches, above 0"
        );
    }
    if let Some(c) = &args.chr {
        state.show_chr(c)?;
    }
    state.settings.genome_view.focus = state.settings.gene;
    state.settings.half_window = args.half_window;
    state.settings.style = figure::Style {
        cutoff: args.cutoff,
        marks: args.marks.clone(),
        layout: args.layout,
        rows: args
            .rows
            .iter()
            .map(|r| state.run.row_of(r))
            .collect::<anyhow::Result<_>>()?,
    };
    if args.genome {
        if let Some(width) = args.text {
            let g = state.genome();
            let pages: Vec<String> = genome_views(&state, &g, args.by_chr)
                .into_iter()
                .map(|(_, view)| {
                    text::genome_to_string(
                        &g,
                        &state.run.genes,
                        &view,
                        width.max(40),
                        args.text_rows.max(8),
                    )
                })
                .collect();
            println!("{}", pages.join("\n\n"));
            return Ok(());
        }
        if args.pdf.is_some() || args.png.is_some() {
            return export(&state, args);
        }
    }
    if let Some(width) = args.text {
        anyhow::ensure!(
            args.gene.is_some(),
            "--text draws a gene's locus: give --gene"
        );
        let locus = state
            .locus()
            .ok_or_else(|| anyhow::anyhow!("the gene has no place on the genome in this run"))?;
        println!(
            "{}",
            text::to_string(&locus, &state.settings.style, width.max(40))
        );
        return Ok(());
    }
    if args.pdf.is_some() || args.png.is_some() {
        anyhow::ensure!(
            args.gene.is_some(),
            "--pdf and --png draw a gene's locus: give --gene"
        );
        return export(&state, args);
    }
    legume_tui::view::need_terminal(
        "add --text COLUMNS to print the figure, or --png FILE / --pdf FILE to write it",
    )?;
    crate::tui::view::run(state, &args.session.options(true))
}

/// Write the figure `state` shows (genome-wide with `--genome`, else the
/// locus) to `--pdf` and `--png`.
fn export(state: &State, args: &ViewArgs) -> anyhow::Result<()> {
    let fig = state
        .figure(args.genome)
        .ok_or_else(|| anyhow::anyhow!("the gene has no place on the genome in this run"))?;
    // A page each: the one figure, or with --by-chr each chromosome's view.
    let views = match &fig {
        Figure::Genome(g) => genome_views(state, g, args.by_chr),
        Figure::Locus(_) => Vec::new(),
    };
    let pngs = args
        .png
        .as_deref()
        .map_or_else(Vec::new, |p| png_paths(p, &views, args.by_chr));
    for p in args.pdf.iter().chain(&pngs) {
        anyhow::ensure!(
            !p.exists(),
            "{} exists: a figure is not written over",
            p.display()
        );
        mkdir_parent(&p.to_string_lossy())?;
    }
    let page = legume_tui::export::PageSize {
        width_in: args.width_in,
        dpi: args.dpi,
    };
    let tall = args
        .height_in
        .map_or(state.aspect(&fig), |h| h / args.width_in);
    let pages = if args.by_chr { views.len() } else { 1 };
    figure::save_pages(
        args.pdf.as_deref(),
        &pngs,
        page,
        tall,
        pages,
        |k, frame, font, bold| match &fig {
            Figure::Genome(g) if args.by_chr => {
                figure::draw_genome(frame, font, bold, g, &state.run.genes, &views[k].1);
            }
            _ => state.draw(&fig, frame, font, bold),
        },
    )?;
    for p in args.pdf.iter().chain(&pngs) {
        log::info!("Wrote {}", p.display());
    }
    Ok(())
}

/// The PNGs an export writes for `png`: it, or with `by_chr` one for each
/// of `views`' chromosomes ([`chr_path`]).
pub(crate) fn png_paths(
    png: &std::path::Path,
    views: &[(String, figure::GenomeView)],
    by_chr: bool,
) -> Vec<std::path::PathBuf> {
    if by_chr {
        views.iter().map(|(c, _)| chr_path(png, c)).collect()
    } else {
        vec![png.to_path_buf()]
    }
}

/// The genome-wide views to draw: the one set, or with `by_chr` one for
/// each chromosome of `genome`, by its name, ringing the same gene.
pub(crate) fn genome_views(
    state: &State,
    genome: &data::Genome,
    by_chr: bool,
) -> Vec<(String, figure::GenomeView)> {
    let set = &state.settings.genome_view;
    if !by_chr {
        return vec![(String::new(), set.clone())];
    }
    genome
        .chroms
        .iter()
        .filter_map(|(name, _, _)| {
            let (from, span) = genome.span_of(name)?;
            Some((
                name.to_string(),
                figure::GenomeView {
                    from,
                    span,
                    focus: set.focus,
                },
            ))
        })
        .collect()
}

/// `path` for chromosome `chr`: `genome.png` → `genome.chr19.png`.
pub(crate) fn chr_path(path: &std::path::Path, chr: &str) -> std::path::PathBuf {
    let chr = format!("chr{}", genomic_data::coordinates::chr_stripped(chr));
    let stem = path
        .file_stem()
        .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
    let name = match path.extension() {
        Some(ext) => format!("{stem}.{chr}.{}", ext.to_string_lossy()),
        None => format!("{stem}.{chr}"),
    };
    path.with_file_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chromosome_page_is_named_after_its_chromosome() {
        let p = std::path::Path::new("out/genome.png");
        assert_eq!(
            chr_path(p, "19"),
            std::path::Path::new("out/genome.chr19.png")
        );
        assert_eq!(
            chr_path(p, "chrX"),
            std::path::Path::new("out/genome.chrX.png")
        );
        assert_eq!(
            chr_path(std::path::Path::new("genome"), "2"),
            std::path::Path::new("genome.chr2")
        );
    }
}
