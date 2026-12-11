use chickpea::prelude::*;
use chickpea::{embed_peak_to_gene, mcp, peak_to_gene, steps};
use colored::Colorize;

const LOGO: &str = include_str!("../logo.txt");
const ENV_HELP: &str = "Environment variables:\n  RUST_LOG=info  Enable logging to stderr";

fn colorize_logo_line(line: &str) -> String {
    line.replace(':', &":".truecolor(210, 180, 120).to_string())
        .replace('*', &"*".truecolor(240, 210, 140).to_string())
        .replace('o', &"o".truecolor(160, 120, 60).to_string())
        .replace('.', &".".truecolor(180, 160, 110).to_string())
        .replace('^', &"^".truecolor(180, 160, 110).to_string())
        .replace('\'', &"'".truecolor(180, 160, 110).to_string())
        .replace('/', &"/".truecolor(139, 90, 43).to_string())
        .replace('\\', &"\\".truecolor(139, 90, 43).to_string())
        .replace('_', &"_".truecolor(139, 90, 43).to_string())
        .replace('=', &"=".green().to_string())
        .replace('>', &">".bright_green().to_string())
        .replace('-', &"-".green().to_string())
        .replace('|', &"|".green().to_string())
        .replace('▀', &"▀".truecolor(100, 180, 100).to_string())
}

fn print_logo() {
    for line in LOGO.lines() {
        println!("  {}", colorize_logo_line(line));
    }
    println!(" {}", "Multi-Omic Linkage Analysis".bold());
    println!();
}

#[derive(Parser, Debug)]
#[command(
    version,
    about = "chickpea: peak-to-gene cis-regulatory linkage for paired single-cell RNA + ATAC",
    long_about = "chickpea: peak-to-gene cis-regulatory linkage\n\
                  \n\
                  Links ATAC peaks to RNA genes in paired single-cell RNA + ATAC data.\n\
                  Peaks become gene features: each gene gets an ATAC track,\n\
                  embedded next to its RNA track against shared pseudobulks.\n\
                  Each gene then attends over its cis peaks, and the shares are the links.\n\
                  \n\
                  Usage:\n\
                  data-beans-sim multiome -o sim && chickpea embed-peak-to-gene --rna sim.rna.zarr \\\n\
                  --atac sim.atac.zarr --gene-coords sim.gene_coords.tsv.gz -o out",
    term_width = 80
)]
struct Cli {
    #[arg(
        short = 'v',
        long,
        global = true,
        help = "Enable verbose logging",
        long_help = "Enable verbose logging to stderr. Equivalent to setting RUST_LOG=info."
    )]
    verbose: bool,

    #[command(subcommand)]
    commands: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Embed genes and peaks together; link cis peaks over the embedding (bge-style)
    #[command(
        long_about = "Embed RNA genes and ATAC peaks together; link cis peaks over the embedding.\n\
                      \n\
                      RNA genes and ATAC peaks are embedded on one multiome axis\n\
                      (ATAC module-only, like senna bge --multiome). Each gene's\n\
                      score mixes in the accessibility of its cis peaks, pooled\n\
                      through ReLU gates on distance (--mix), and its profile is\n\
                      pulled toward it (--align-weight), so genes and peaks share\n\
                      one feature space.\n\
                      A link's score is its gate times the correlation across\n\
                      pseudobulks of the peak module's score and the gene's (so\n\
                      peaks of one ATAC module share a corr; --peak-modules sets\n\
                      how finely).\n\
                      \n\
                      {out}.links.parquet has gene, peak, distance, abc, gate,\n\
                      corr and score (gate × corr), and gene_idx and peak_idx.\n\
                      {out}.links_by_cluster.parquet has each pair's gate and abc\n\
                      shares in each cell group (Leiden clusters, or --groups).\n\
                      Gene, peak and cell embeddings and cell clusters are written too,\n\
                      and {out}.run.json records the samples' files, groups and flags.\n\
                      `chickpea view {out}` looks at them; `chickpea regroup` redoes\n\
                      the groups.",
        after_long_help = ENV_HELP,
        aliases = steps::EMBED_P2G_ALIASES
    )]
    EmbedPeakToGene(Box<embed_peak_to_gene::EmbedPeakToGeneArgs>),

    /// Peak-to-gene links by one of its methods: natto, scarlink, ols, corr, corr-bg, abc
    #[command(
        long_about = "Peak-to-gene links of each gene's cis peaks by one of its methods,\n\
                      each on the same cells (those that pass QC) and cis pairs:\n\
                      \n\
                      \x20 natto     causal links fine-mapped on cells (PIPs, credible sets)\n\
                      \x20 scarlink  SCARlink's non-negative Poisson model of each gene\n\
                      \x20 ols       least squares on each peak (--adjust: and the confounders)\n\
                      \x20 corr      Pearson correlation of expression and accessibility\n\
                      \x20 corr-bg   that against matched background peaks (as Signac)\n\
                      \x20 abc       the ABC contact share (distance alone)\n\
                      \n\
                      Example:\n\
                      \x20 chickpea p2g natto --rna s.rna.zarr --atac s.atac.zarr \\\n\
                      \x20     --gene-coords s.gene_coords.tsv.gz -o out/p2g",
        after_long_help = ENV_HELP,
        aliases = steps::P2G_ALIASES,
        subcommand_required = true,
        arg_required_else_help = true,
        subcommand_value_name = "METHOD",
        subcommand_help_heading = "Methods"
    )]
    PeakToGene {
        #[command(subcommand)]
        method: peak_to_gene::PeakToGeneMethod,
    },

    /// Paired RNA and ATAC drawn from a real multiome, with causal links planted
    #[command(
        long_about = "Paired RNA and ATAC counts drawn from a real multiome,\n\
                      with causal peak-to-gene links planted.\n\
                      \n\
                      Each feature's counts in each cell group (k-means on the reference) are kept exactly,\n\
                      each feature coupled to its modality's depth.\n\
                      Within the groups, each feature's latent variance is shared out, the shares summing to 1:\n\
                      confounders that move peaks and genes alike (--confounder-pve),\n\
                      factors that move peaks only (--atac-only-pve) or genes only (--rna-only-pve),\n\
                      a linked gene's causal peaks (--link-pve), and the feature's own noise.\n\
                      Cell groups, the correlated depths and the confounders confound peaks and genes.\n\
                      The reference's own links do not survive the fit.\n\
                      Each linked gene's causal peaks sit at distances drawn from ENCODE-rE2G's enhancer-gene links;\n\
                      a link's coefficient beta is one number in every cell and cell type,\n\
                      on the gene's latent through the peak's depth-free latent.\n\
                      \n\
                      Writes {out}.rna.zarr, {out}.atac.zarr and {out}.gene_coords.tsv;\n\
                      {out}.planted_links.parquet (gene, peak, gene_idx, peak_idx, distance, beta);\n\
                      {out}.true_confounders.parquet (cell, group, depth_rna, depth_atac, conf_*, atac_only_*, rna_only_*);\n\
                      and {out}.simulation.json. Simulate at least two chromosomes for `peak-to-gene natto`:\n\
                      its confounders come from the other chromosomes.\n\
                      \n\
                      Example:\n\
                      \x20 chickpea simulate --reference pbmc.zarr.zip \\\n\
                      \x20     --gene-coords gene_coords.tsv.gz --chromosomes chr19,chr20 -o sim/pbmc"
    )]
    Simulate(Box<chickpea::simulate::SimulateArgs>),

    /// Causal cis links, then the embedding with them as its gate prior
    #[command(
        long_about = "Causal cis links, then the embedding with them as its gate prior.\n\
                      \n\
                      Runs peak-to-gene natto, then embed-peak-to-gene --links on its\n\
                      causal links, under one output prefix: the embedding pools\n\
                      each gene's cis pairs with PIP at least --min-pip, its prior\n\
                      each pair's share of the gene's PIP, in place of the ABC\n\
                      contact. Both steps write their own tables and records\n\
                      ({out}.causal_*.parquet and {out}.causal.run.json, then\n\
                      {out}.*.parquet and {out}.run.json), and each stays runnable\n\
                      alone. The flags are both steps' (see their --help).\n\
                      \n\
                      Example:\n\
                      \x20 chickpea link --rna s.rna.zarr --atac s.atac.zarr \\\n\
                      \x20     --gene-coords s.gene_coords.tsv.gz -o out/link",
        after_long_help = ENV_HELP
    )]
    Link(Box<chickpea::link::LinkArgs>),

    /// A finished run's per-group tables again, for other cell groups
    #[command(
        long_about = "A finished run's per-group tables again, for other cell groups.\n\
                      \n\
                      A group's link shares need only the trained gates (in\n\
                      {run}.links.parquet) and the peaks' accessibility in its cells,\n\
                      so the run is not trained again: a lupin round's cell types\n\
                      take the place of the Leiden clusters in minutes. Each sample's\n\
                      ATAC is the file the run's record ({run}.run.json, or a\n\
                      regrouped run's {run}.regroup.json) names; --atac gives one\n\
                      that has moved.\n\
                      \n\
                      Writes {out}.groups, cell_clusters, peak_rates and\n\
                      links_by_cluster, and {out}.regroup.json, which names the run\n\
                      whose links it uses, so {out} opens as a run of its own\n\
                      (chickpea view {out}) without copying them.\n\
                      \n\
                      Example:\n\
                      \x20 chickpea regroup --run out/embed_p2g --groups lupin/X.L2.json \\\n\
                      \x20     -o out/embed_p2g.L2",
        after_long_help = ENV_HELP
    )]
    Regroup(embed_peak_to_gene::RegroupArgs),

    /// Server for agents (Model Context Protocol on stdio)
    #[command(
        long_about = "Serve chickpea's tools to an agent over the Model Context Protocol.\n\
                      \n\
                      stdin and stdout carry the protocol; logs go to stderr. The tools\n\
                      list embed-peak-to-gene's flags, run it in the background, read the\n\
                      links a run wrote, regroup a run by other cell groups, and look\n\
                      at it as `chickpea view` does, figures included. Outputs, a driver script and a lab notebook are\n\
                      kept under the project (the working directory, or\n\
                      LEGUME_MCP_PROJECT).\n\
                      \n\
                      Any MCP client runs it as the command `chickpea mcp`:\n\
                      \x20 claude mcp add chickpea -e LEGUME_MCP_PROJECT=\"$PWD\" -- chickpea mcp\n\
                      \x20 codex mcp add chickpea -- chickpea mcp"
    )]
    Mcp,

    /// Set up a step in the terminal and run it
    #[cfg(feature = "tui")]
    #[command(long_about = format!(
        "Set up a chickpea step in the terminal and run it.\n\n\
         The data pane holds the count files, a row per sample (its RNA and\n\
         ATAC): a opens a file browser where space marks several files, and\n\
         each is told RNA, ATAC or both (genes and peaks in one file) and\n\
         paired with its sample's by name.\n\
         Tab goes to the flags: each flag of the step is a row of the form,\n\
         with its help (those --help hides dim, at the end); enter changes\n\
         the row under the cursor (a file flag opens the browser, e types\n\
         it), d puts it back to its default.\n\
         The mouse works too: a click picks a row, a second click changes it,\n\
         the wheel scrolls, and the tabs at the top switch panes.\n\
         The command line the form stands for is shown at the foot, checked\n\
         as chickpea parses it. ctrl+r runs it, with its log and progress on\n\
         screen; a run is never written over an existing one. x stops it.\n\n\
         A step given after `--` runs at once:\n\
         \x20 chickpea run -- embed-peak-to-gene --rna r.zarr --atac a.zarr \\\n\
         \x20     --gene-coords g.tsv -o out/embed_p2g\n\
         This is how `embed_p2g_run` on `chickpea mcp` runs in the background.\n\n\
         {}",
        legume_tui::cli::session_help(
            &chickpea::tui::TOOL,
            legume_tui::cli::SessionHelp::new()
                .what_goes_on("the run goes on")
                .resume_hint(Some("`chickpea run` with no step"))
                .more("The keys in effect are listed at the foot of the screen.")
        )
    ))]
    Run(chickpea::tui::run::RunArgs),

    /// Look at a run's links, genome-wide and at a gene's locus
    #[cfg(feature = "tui")]
    #[command(long_about = format!(
        "Look at a finished embed-peak-to-gene run's links.\n\n\
         Genes are ranked by their links, one number each (their best link,\n\
         or how many reach a cutoff), by score, gate, corr or abc, and drawn\n\
         genome-wide at their TSS; a gene's locus shows its cis candidates,\n\
         as arcs over each cell group's accessibility, or as straight lines\n\
         from its peaks to its TSS (--layout bipartite). Either\n\
         figure is written as PDF or PNG (--pdf, --png) or printed as text\n\
         (--text), where a locus is a grid of its peaks by cell group.\n\
         On the screen, the wheel moves through the genes over their list and\n\
         zooms over the figure; a click on a gene goes to it, and a second\n\
         click to its locus.\n\n\
         Examples:\n\
         \x20 chickpea view out/embed_p2g\n\
         \x20 chickpea view out/embed_p2g.links.parquet --gene GENE1\n\
         \x20 chickpea view out/embed_p2g --gene GENE1 --pdf gene1.pdf\n\
         \x20 chickpea view out/embed_p2g --genome --summary count --text 120\n\n\
         {}",
        legume_tui::cli::session_help(
            &chickpea::tui::TOOL,
            legume_tui::cli::SessionHelp::new()
                .more("The keys in effect are listed at the foot of the screen.")
        )
    ))]
    View(Box<chickpea::view::ViewArgs>),

    #[cfg(feature = "tui")]
    #[command(
        about = "Return to a detached `chickpea run` or `chickpea view`",
        long_about = legume_tui::cli::about(&chickpea::tui::TOOL, "q in it").attach
    )]
    Attach(legume_tui::cli::AttachArgs),

    #[cfg(feature = "tui")]
    #[command(
        about = "List the live `chickpea run` and `chickpea view` sessions",
        long_about = legume_tui::cli::about(&chickpea::tui::TOOL, "q in it").sessions
    )]
    Sessions,

    #[cfg(feature = "tui")]
    #[command(
        about = "Stop a `chickpea run` or `chickpea view` session",
        long_about = format!(
            "{}\n\n`chickpea run` stops the run it is running first.",
            legume_tui::cli::about(&chickpea::tui::TOOL, "q in it").kill
        )
    )]
    Kill(legume_tui::cli::KillArgs),

    #[cfg(feature = "tui")]
    #[command(
        about = "Give a `chickpea run` or `chickpea view` session a label",
        long_about = legume_tui::cli::about(&chickpea::tui::TOOL, "q in it").rename
    )]
    Rename(legume_tui::cli::RenameArgs),
}

fn main() -> anyhow::Result<()> {
    // A session's host runs this binary again: it serves the session and
    // exits here, before any of chickpea's own work.
    #[cfg(feature = "tui")]
    legume_tui::serve_if_host();

    if std::env::args().any(|arg| arg == "--help" || arg == "-h") {
        print_logo();
    }

    let cli = Cli::parse();

    // The shared logger routes log lines above the progress bars (one
    // MultiProgress for the whole workspace), so they do not corrupt each other.
    data_beans::aux::logging::init_logger(cli.verbose);

    match &cli.commands {
        Commands::EmbedPeakToGene(args) => embed_peak_to_gene::run_embed_peak_to_gene(args),
        Commands::Regroup(args) => embed_peak_to_gene::run_regroup(args),
        Commands::PeakToGene { method } => peak_to_gene::run_peak_to_gene(method),
        Commands::Link(args) => chickpea::link::run_link(args),
        Commands::Simulate(args) => chickpea::simulate::run_simulate(args),
        Commands::Mcp => legume_mcp::serve_in_project(
            legume_mcp::ServerInfo {
                name: mcp::SERVER.into(),
                version: env!("CARGO_PKG_VERSION").into(),
                instructions: Some(mcp::INSTRUCTIONS.into()),
            },
            mcp::Server::default(),
        ),
        #[cfg(feature = "tui")]
        Commands::Run(args) => chickpea::tui::run::screen_state::run(args),
        #[cfg(feature = "tui")]
        Commands::View(args) => chickpea::view::run_view(args),
        #[cfg(feature = "tui")]
        Commands::Attach(args) => Ok(legume_tui::cli::attach(&chickpea::tui::TOOL, args)?),
        #[cfg(feature = "tui")]
        Commands::Sessions => Ok(legume_tui::cli::sessions(&chickpea::tui::TOOL)?),
        #[cfg(feature = "tui")]
        Commands::Kill(args) => Ok(legume_tui::cli::kill(&chickpea::tui::TOOL, args)?),
        #[cfg(feature = "tui")]
        Commands::Rename(args) => Ok(legume_tui::cli::rename(&chickpea::tui::TOOL, args)?),
    }
}
