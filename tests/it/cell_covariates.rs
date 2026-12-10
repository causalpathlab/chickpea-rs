//! `--covariate` on the planted fixture: cells with a planted mitochondrial
//! share get bins of their own, scored on the RNA rows alone.

use crate::common::{gene_positions, small_config, write_fixture_with, Fixture, N_CELLS};
use chickpea::embed_peak_to_gene::joint_embedding::{embed_joint, JointEmbeddingConfig};
use genomic_data::covariate::{files, CovariateArgs, CovariateModel};

/// The 13 mitochondrially encoded protein-coding genes (HGNC group 1974).
const MITO: [&str; 13] = [
    "MT-ND1", "MT-ND2", "MT-CO1", "MT-CO2", "MT-ATP8", "MT-ATP6", "MT-CO3", "MT-ND3", "MT-ND4L",
    "MT-ND4", "MT-ND5", "MT-ND6", "MT-CYB",
];

/// Every other run of three cells is high in mito, across both programs
/// (`c % 2`), so the share is no cell type of its own.
fn high_mito(c: usize) -> bool {
    (c / 3) % 2 == 1
}

/// [`try_embed`], unwrapped.
fn embed(dir: &std::path::Path, epochs: usize, covariate: CovariateArgs) -> (String, usize) {
    try_embed(dir, epochs, covariate).unwrap()
}

/// The fixture with [`MITO`] planted, embedded with `covariate`; the run's
/// output prefix and its cell rows.
fn try_embed(
    dir: &std::path::Path,
    epochs: usize,
    covariate: CovariateArgs,
) -> anyhow::Result<(String, usize)> {
    let files = write_fixture_with(dir, &MITO, |c| if high_mito(c) { 20.0 } else { 1.0 });
    let mut genes = gene_positions();
    genes.extend(MITO.iter().map(|_| None));
    let fixture = Fixture::new(dir, files, genes);
    let cfg = JointEmbeddingConfig {
        epochs,
        covariate,
        ..small_config()
    };
    let out = embed_joint(&fixture.input(), &cfg)?;
    Ok((fixture.work, out.cell_rows.nrows()))
}

#[test]
fn a_planted_mito_share_takes_bins_of_its_own() {
    let dir = tempfile::tempdir().unwrap();
    let all = CovariateArgs {
        covariates: vec!["all".into()],
        ..CovariateArgs::default()
    };
    let (work, n_cells) = embed(dir.path(), 20, all);
    assert_eq!(n_cells, N_CELLS);

    let model = CovariateModel::read(std::path::Path::new(&files::model(&work)))
        .unwrap()
        .expect("a covariate model is recorded");
    assert!(
        !model.rows.is_empty() && model.rows.iter().all(|r| r.ends_with("/rna")),
        "scored on the RNA rows only: {:?}",
        model.rows
    );
    let binned: Vec<&str> = model
        .bins
        .binned
        .iter()
        .map(|&j| model.functionals[j].label.as_ref())
        .collect();
    assert!(binned.contains(&"mito"), "binned {binned:?}");
    let sizes: Vec<usize> = model
        .levels
        .iter()
        .filter(|(l, _)| l.contains("|cv"))
        .map(|(_, &n)| n)
        .collect();
    // Two bins of about half each (60 planted high, 60 low); the like-cell
    // guard may leave a few cells plain, how many varying by machine.
    let plain = N_CELLS - sizes.iter().sum::<usize>();
    assert!(
        sizes.len() == 2
            && sizes
                .iter()
                .all(|&n| (40 * N_CELLS..=55 * N_CELLS).contains(&(n * 100)))
            && plain * 10 <= N_CELLS,
        "levels {:?}",
        model.levels
    );
    assert!(std::path::Path::new(&files::cells(&work)).is_file());
    assert!(std::path::Path::new(&files::effect(&work)).is_file());
}

#[test]
fn none_models_nothing_and_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let (work, _) = embed(dir.path(), 5, CovariateArgs::default());
    assert!(!std::path::Path::new(&files::model(&work)).exists());
}

#[test]
fn a_named_covariate_without_its_genes_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let stress = CovariateArgs {
        covariates: vec!["stress".into()],
        ..CovariateArgs::default()
    };
    let err = try_embed(dir.path(), 5, stress).unwrap_err().to_string();
    assert!(err.contains("stress"), "{err}");
}

#[test]
fn rows_left_out_are_not_scored() {
    use chickpea::cell_covariates::score_rna_rows;
    use chickpea::paired_counts::load_paired_counts;
    use chickpea::paired_samples::{same_rows, samples_of, Side};

    let dir = tempfile::tempdir().unwrap();
    let (rna, atac) =
        write_fixture_with(dir.path(), &MITO, |c| if high_mito(c) { 20.0 } else { 1.0 });
    let samples = samples_of(&[], &[rna.into()], &[atac.into()]).unwrap();
    let genes = same_rows(&samples, Side::Rna).unwrap();
    let peaks = same_rows(&samples, Side::Atac).unwrap();
    let cells = load_paired_counts(&samples, &genes, &peaks, None).unwrap();
    let data = cells.count_backend();
    let mito_rows: Vec<usize> = cells
        .feature_names
        .iter()
        .enumerate()
        .filter(|(_, n)| n.starts_with("MT-") && n.ends_with("/rna"))
        .map(|(r, _)| r)
        .collect();
    assert_eq!(mito_rows.len(), MITO.len());
    let all = CovariateArgs {
        covariates: vec!["all".into()],
        ..CovariateArgs::default()
    };
    let mito = |s: &genomic_data::covariate::Scored| {
        let k = s
            .functionals
            .iter()
            .position(|f| &*f.label == "mito")
            .expect("mito scored");
        s.scores.column(k).into_owned()
    };
    let full = score_rna_rows(data, &all, &[]).unwrap().expect("scored");
    // two mito genes left out: still scored, on the others
    let most = score_rna_rows(data, &all, &mito_rows[..2])
        .unwrap()
        .expect("scored");
    assert!(most.rows.iter().all(|r| !r.starts_with("MT-ND1/")));
    assert_ne!(mito(&full), mito(&most));
    // every mito gene left out: mito is not scored
    let none = score_rna_rows(data, &all, &mito_rows).unwrap();
    assert!(none.is_none_or(|s| s.functionals.iter().all(|f| &*f.label != "mito")));
}
