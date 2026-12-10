//! Gene positions from a table (`gene`, `chr`, `tss`, with a header), as
//! the multiome simulator writes them.

use crate::prelude::*;
use genomic_data::coordinates::{align_gene_tss, GeneTss};
use legume_numeric::matrix::table::TableReader;

/// Load gene TSS positions from a table with a header naming its `gene`,
/// `chr` and `tss` columns in any order and case (or `gene_name`,
/// `chrom`/`chromosome`, `pos` and the like), or, when it names none of
/// them, with those three first; tab, comma or whitespace delimited, `.gz`
/// fine, or parquet. Rows without a chr or tss are skipped. Produced by sim-link as
/// {out}.gene_coords.tsv.gz.
///
/// Matching uses [`align_gene_tss`] (`GeneIndexResolver`: ENSG / HGNC /
/// `ENSG…_SYMBOL`), same as the GFF path.
pub fn load_gene_coords_tsv(
    path: &str,
    gene_names: &[Box<str>],
) -> anyhow::Result<Vec<Option<GeneTss>>> {
    let t =
        TableReader::open(path).map_err(|e| anyhow::anyhow!("reading gene coords {path}: {e}"))?;
    // By name, any case; a header naming none of them (as older files
    // had) is read by place: gene, chr, tss.
    let find = |names: &[&str]| {
        t.header()
            .iter()
            .position(|h| names.iter().any(|n| h.eq_ignore_ascii_case(n)))
    };
    let named = [
        find(&["gene", "gene_name", "gene_id", "symbol"]),
        find(&["chr", "chrom", "chromosome", "seqname"]),
        find(&["tss", "pos", "position"]),
    ];
    let cols: Vec<usize> = match named {
        [Some(g), Some(c), Some(p)] => vec![g, c, p],
        [None, None, None] if t.header().len() >= 3 => vec![0, 1, 2],
        _ => anyhow::bail!(
            "{path}: give a header naming its gene, chr and tss columns, or none of them \
             with those three first (it has {})",
            t.header().join(", ")
        ),
    };
    let mut tss_map: rustc_hash::FxHashMap<Box<str>, GeneTss> = Default::default();
    for (i, row) in t.rows(&cols)?.enumerate() {
        // Data rows count from 1, the header not counted.
        let row = row.map_err(|e| anyhow::anyhow!("{path}: row {}: {e}", i + 1))?;
        let [gene, chr, tss] =
            <[Box<str>; 3]>::try_from(row).expect("a row of the three columns asked for");
        // A row short of a place is skipped, as it always was.
        if gene.is_empty() || chr.is_empty() || tss.is_empty() {
            continue;
        }
        // Whole bp; parquet may store them as doubles (`1234.0`).
        let tss: i64 = match tss.parse::<i64>() {
            Ok(v) => v,
            Err(e) => match tss.parse::<f64>() {
                Ok(v) if v.is_finite() && v.fract() == 0.0 => v as i64,
                _ => anyhow::bail!("{path}: row {} (gene {gene}): tss `{tss}`: {e}", i + 1),
            },
        };
        tss_map.insert(gene, GeneTss { chr, tss });
    }

    info!(
        "Loaded {} gene positions from {}, matching against {} genes",
        tss_map.len(),
        path,
        gene_names.len()
    );

    let result = align_gene_tss(gene_names, &tss_map);
    let matched = result.iter().filter(|x| x.is_some()).count();
    info!(
        "Matched {}/{} genes to coordinates",
        matched,
        gene_names.len()
    );

    Ok(result)
}

/// The TSS of each of `genes`, from a `gene_coords` table or else a `gff`
/// annotation; an error when none is placed (the names do not match).
pub fn load_positions(
    gene_coords: Option<&str>,
    gff: Option<&str>,
    genes: &[Box<str>],
) -> anyhow::Result<Vec<Option<GeneTss>>> {
    let positions = match (gene_coords, gff) {
        (Some(tsv), _) => load_gene_coords_tsv(tsv, genes)?,
        (None, Some(gff)) => genomic_data::coordinates::load_gene_tss(gff, genes)?,
        (None, None) => anyhow::bail!("gene positions need --gene-coords or --gff-file"),
    };
    let placed = positions.iter().filter(|p| p.is_some()).count();
    info!(
        "Gene positions: {placed} of {} RNA genes placed",
        genes.len()
    );
    anyhow::ensure!(
        placed > 0,
        "none of the {} RNA genes has a position in {}: do the gene names match?",
        genes.len(),
        gene_coords.or(gff).unwrap_or("the gene positions")
    );
    Ok(positions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columns_are_found_by_header_and_bad_rows_named() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("g.tsv");
        std::fs::write(&path, "tss\tchromosome\tgene\n100\tchr1\tA\n200\tchr2\tB\n").unwrap();
        let p = path.to_str().unwrap();
        let genes: Vec<Box<str>> = vec!["B".into(), "A".into(), "C".into()];
        let at = load_gene_coords_tsv(p, &genes).unwrap();
        assert_eq!(
            at[0].as_ref().map(|g| (&*g.chr, g.tss)),
            Some(("chr2", 200))
        );
        assert_eq!(at[1].as_ref().map(|g| g.tss), Some(100));
        assert!(at[2].is_none());

        std::fs::write(&path, "gene\tchr\ttss\nA\tchr1\t100\nB\tchr1\tx\n").unwrap();
        let err = load_gene_coords_tsv(p, &genes).unwrap_err().to_string();
        assert!(err.contains(p) && err.contains("row 2"), "{err}");
    }

    #[test]
    fn any_case_or_no_names_read_and_short_rows_skipped() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("g.tsv");
        let p = path.to_str().unwrap();
        let genes: Vec<Box<str>> = vec!["A".into(), "B".into()];
        for table in [
            "Gene\tChrom\tTSS\nA\tchr1\t100\nB\t\t\n",
            "id\tseq\tat\nA\tchr1\t100.0\nB\tchr2\t\n",
        ] {
            std::fs::write(&path, table).unwrap();
            let at = load_gene_coords_tsv(p, &genes).unwrap();
            assert_eq!(at[0].as_ref().map(|g| g.tss), Some(100), "{table}");
            assert!(at[1].is_none(), "{table}");
        }
    }
}
