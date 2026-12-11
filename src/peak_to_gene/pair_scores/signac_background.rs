//! `corr-bg`'s background peaks, drawn as Signac's `LinkPeaks` draws them
//! (Stuart et al., Nat Methods 2021; `MatchRegionStats` in Signac's
//! `utilities.R`).
//!
//! For each tested pair, Signac samples `n_sample` (200) peaks without
//! replacement from the peaks on other chromosomes open in more than
//! `min.cells` (10) cells. Each peak's weight is a product over the
//! features matched, here its total count and its width (Signac matches
//! GC content too; there is no sequence here). For each feature `f`, the
//! weight is `q_f(x) / m_f(x)`:
//!
//! - `q_f` is R's `density` (Gaussian, `bw = 1`) of the tested peak's value
//!   alone, read off by `approx` with `1e-6` outside its grid (the value
//!   ± 3);
//! - `m_f` is that density of every candidate's value;
//! - a weight that is not finite is 0.
//!
//! Outside ± 3 of the tested peak's count and width, then, a candidate's
//! weight is its base `b = (1e-6 / m_c)(1e-6 / m_w)`; within either window
//! it is raised by `q / 1e-6`. [`SignacBackground::draw`] takes the
//! successive sample (`sample.int` with `prob`) by those categories, so a
//! draw costs the windows' peaks, not the pool.

use super::super::peak_exposures::SparseCounts;
use rand::rngs::StdRng;
use rand::RngExt;
use rustc_hash::FxHashSet;

/// Signac's `min.cells`: a peak or gene is tested, and a peak drawn on,
/// only when nonzero in more cells than this.
pub const SIGNAC_MIN_CELLS: usize = 10;

/// Signac's `n_sample`: background peaks per tested pair.
pub const SIGNAC_BACKGROUND_PEAKS: usize = 200;

/// `MatchRegionStats`'s density bandwidth, in the features' raw units.
const SIGNAC_BANDWIDTH: f64 = 1.0;

/// `MatchRegionStats`'s `approx` value outside a density's grid.
const SIGNAC_OUTSIDE_DENSITY: f64 = 1e-6;

/// R's `density` grid size (`n = 512`).
const R_DENSITY_POINTS: usize = 512;

/// R's `density`: its grid reaches `cut` bandwidths past the data ...
const R_DENSITY_CUT: f64 = 3.0;

/// ... and its binning `ext` more.
const R_DENSITY_EXT: f64 = 4.0;

/// R's `density(x, kernel = "gaussian", bw)` with its defaults (`n = 512`,
/// `cut = 3`, `ext = 4`): its `y` on its grid `from..to`.
///
/// R bins `x` linearly onto 512 points from `lo` to `up` and convolves by
/// FFT with no wrap-around; here the convolution is the direct sum, the
/// same up to R's rounding.
pub struct RGaussianDensity {
    from: f64,
    to: f64,
    y: Vec<f64>,
}

impl RGaussianDensity {
    /// The density of `x` (finite, not empty) with bandwidth `bw`.
    #[must_use]
    pub fn new(x: &[f64], bw: f64) -> Self {
        let n = R_DENSITY_POINTS;
        let (min, max) = x
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
                (a.min(v), b.max(v))
            });
        let (from, to) = (min - R_DENSITY_CUT * bw, max + R_DENSITY_CUT * bw);
        let (lo, up) = (from - R_DENSITY_EXT * bw, to + R_DENSITY_EXT * bw);
        // C_BinDist: each point's weight 1/N split between its two bins
        let delta = (up - lo) / (n - 1) as f64;
        let w = 1.0 / x.len() as f64;
        let mut mass = vec![0.0; n];
        for &v in x {
            let pos = (v - lo) / delta;
            let ix = pos.floor();
            let fx = pos - ix;
            let ix = ix as isize;
            if (0..=n as isize - 2).contains(&ix) {
                mass[ix as usize] += w * (1.0 - fx);
                mass[ix as usize + 1] += w * fx;
            } else if ix == -1 {
                mass[0] += w * fx;
            } else if ix == n as isize - 1 {
                mass[n - 1] += w * (1.0 - fx);
            }
        }
        let binned: Vec<(usize, f64)> = mass
            .iter()
            .enumerate()
            .filter(|&(_, &m)| m != 0.0)
            .map(|(j, &m)| (j, m))
            .collect();
        let norm = 1.0 / (bw * (2.0 * std::f64::consts::PI).sqrt());
        // past 40 bandwidths the Gaussian is 0 in f64
        let reach = 40.0 * bw;
        let at_bins: Vec<f64> = (0..n)
            .map(|i| {
                binned
                    .iter()
                    .map(|&(j, m)| {
                        let d = (j as f64 - i as f64) * delta;
                        if d.abs() > reach {
                            0.0
                        } else {
                            m * norm * (-0.5 * (d / bw).powi(2)).exp()
                        }
                    })
                    .sum::<f64>()
                    .max(0.0)
            })
            .collect();
        // approx(xords, kords, seq(from, to, length.out = n))
        let step = (to - from) / (n - 1) as f64;
        let y = (0..n)
            .map(|k| {
                let x = from + k as f64 * step;
                linear(&at_bins, (x - lo) / delta)
            })
            .collect();
        Self { from, to, y }
    }

    /// `approx(x, y, xout, yleft = outside, yright = outside)` on its grid.
    #[must_use]
    pub fn at(&self, xout: f64, outside: f64) -> f64 {
        if !(self.from..=self.to).contains(&xout) {
            return outside;
        }
        let step = (self.to - self.from) / (self.y.len() - 1) as f64;
        linear(&self.y, (xout - self.from) / step)
    }
}

/// `y` read linearly at fractional index `pos` (clamped to the ends).
fn linear(y: &[f64], pos: f64) -> f64 {
    let last = y.len() - 1;
    if pos <= 0.0 {
        return y[0];
    }
    let i = (pos.floor() as usize).min(last);
    if i == last {
        return y[last];
    }
    let f = pos - i as f64;
    y[i] * (1.0 - f) + y[i + 1] * f
}

/// A peak `corr-bg` tests or draws on: its counts, their sum and sum of
/// squares, its chromosome, and the features Signac matches on.
pub struct SignacPeak {
    pub counts: SparseCounts,
    pub sums: (f64, f64),
    pub chr: Box<str>,
    /// Total count and width.
    pub features: [f64; 2],
}

/// A feature's candidates grouped by value: the distinct values,
/// increasing, and per value its candidates with their base weights'
/// running sum.
struct ValueGroups {
    values: Vec<f64>,
    members: Vec<Vec<u32>>,
    cumulative: Vec<Vec<f64>>,
}

impl ValueGroups {
    fn new(values_of: &[f64], base: &[f64]) -> Self {
        let mut order: Vec<u32> = (0..values_of.len() as u32).collect();
        order.sort_by(|&a, &b| values_of[a as usize].total_cmp(&values_of[b as usize]));
        let (mut values, mut members, mut cumulative) = (Vec::new(), Vec::new(), Vec::new());
        for i in order {
            let v = values_of[i as usize];
            if values.last() != Some(&v) {
                values.push(v);
                members.push(Vec::new());
                cumulative.push(Vec::new());
            }
            let c: &mut Vec<f64> = cumulative.last_mut().expect("pushed");
            c.push(c.last().copied().unwrap_or(0.0) + base[i as usize]);
            members.last_mut().expect("pushed").push(i);
        }
        Self {
            values,
            members,
            cumulative,
        }
    }

    /// The groups whose value `v` has `v - q` within ± [`R_DENSITY_CUT`]:
    /// the window of a tested value `q`, by the same arithmetic as its
    /// density's.
    fn near(&self, q: f64) -> std::ops::Range<usize> {
        self.values.partition_point(|&v| v - q < -R_DENSITY_CUT)
            ..self.values.partition_point(|&v| v - q <= R_DENSITY_CUT)
    }

    /// The group of value `v` (one of the values).
    fn group_of(&self, v: f64) -> usize {
        self.values
            .binary_search_by(|x| x.total_cmp(&v))
            .expect("a candidate's value")
    }

    fn total(&self, g: usize) -> f64 {
        self.cumulative[g].last().copied().unwrap_or(0.0)
    }
}

/// Index of the entry of the running sum `cumulative` that `u` (in
/// `[0, total)`) falls in.
fn pick(cumulative: &[f64], u: f64) -> usize {
    cumulative
        .partition_point(|&c| c <= u)
        .min(cumulative.len() - 1)
}

/// Draws past which a category's candidates are scanned rather than
/// rejection-sampled.
const MAX_REJECTIONS: usize = 256;

/// The background one chromosome's pairs are set against: Signac's
/// candidates, the tested peaks on the other chromosomes.
pub struct SignacBackground<'a> {
    peaks: Vec<&'a SignacPeak>,
    /// Background peaks per pair.
    k: usize,
    /// Per candidate: its base weight `(1e-6 / m_c)(1e-6 / m_w)`.
    base: Vec<f64>,
    cumulative: Vec<f64>,
    by_value: [ValueGroups; 2],
    /// R's density of a single value 0: that of a tested value `x`, read at
    /// `v`, is this read at `v - x` (R's grid is `x ± 7` either way).
    single_value_density: RGaussianDensity,
}

/// One category of a draw: its candidates' weight left, and how a
/// candidate is drawn from it.
#[derive(Clone, Copy)]
enum Category {
    /// In both windows: drawn from the explicit list.
    Both,
    /// In the window of feature `f` alone, with value group `g`.
    One { f: usize, g: usize, factor: f64 },
    /// In neither window.
    Neither,
}

impl<'a> SignacBackground<'a> {
    /// The background of the candidates `peaks`, `k` per pair (at most
    /// all of them).
    #[must_use]
    pub fn new(peaks: Vec<&'a SignacPeak>, k: usize) -> Self {
        let base: Vec<f64> = if peaks.is_empty() {
            Vec::new()
        } else {
            let per_feature: [Vec<f64>; 2] = [0, 1].map(|f| {
                let v: Vec<f64> = peaks.iter().map(|p| p.features[f]).collect();
                let m = RGaussianDensity::new(&v, SIGNAC_BANDWIDTH);
                v.iter()
                    .map(|&x| {
                        let w = SIGNAC_OUTSIDE_DENSITY / m.at(x, SIGNAC_OUTSIDE_DENSITY);
                        if w.is_finite() {
                            w
                        } else {
                            0.0
                        }
                    })
                    .collect()
            });
            per_feature[0]
                .iter()
                .zip(&per_feature[1])
                .map(|(a, b)| a * b)
                .collect()
        };
        let cumulative = base
            .iter()
            .scan(0.0, |s, &b| {
                *s += b;
                Some(*s)
            })
            .collect();
        let by_value = [0, 1].map(|f| {
            let v: Vec<f64> = peaks.iter().map(|p| p.features[f]).collect();
            ValueGroups::new(&v, &base)
        });
        Self {
            k: k.min(peaks.len()),
            peaks,
            base,
            cumulative,
            by_value,
            single_value_density: RGaussianDensity::new(&[0.0], SIGNAC_BANDWIDTH),
        }
    }

    /// The candidates.
    #[must_use]
    pub fn peaks(&self) -> &[&'a SignacPeak] {
        &self.peaks
    }

    /// Signac's `k` background peaks (indices into [`Self::peaks`]) for a
    /// tested peak with features `query`: a successive sample by Signac's
    /// weights, fewer only when fewer have positive weight.
    pub fn draw(&self, query: [f64; 2], rng: &mut StdRng) -> Vec<usize> {
        // q / 1e-6 within the tested value's window; 1 outside it
        let factor = |f: usize, v: f64| -> f64 {
            self.single_value_density
                .at(v - query[f], SIGNAC_OUTSIDE_DENSITY)
                / SIGNAC_OUTSIDE_DENSITY
        };
        // one test of the window for membership and for the density read
        let near = |f: usize, v: f64| (-R_DENSITY_CUT..=R_DENSITY_CUT).contains(&(v - query[f]));
        let in_window = |f: usize, i: usize| near(f, self.peaks[i].features[f]);
        let groups = [0, 1].map(|f| self.by_value[f].near(query[f]));
        // in both windows: scan the feature whose window holds fewer
        let size = |f: usize| -> usize {
            groups[f]
                .clone()
                .map(|g| self.by_value[f].members[g].len())
                .sum()
        };
        let scan = usize::from(size(1) < size(0));
        let both_members: Vec<usize> = groups[scan]
            .clone()
            .flat_map(|g| self.by_value[scan].members[g].iter())
            .map(|&i| i as usize)
            .filter(|&i| in_window(1 - scan, i))
            .collect();
        // per feature's window group, the base weight of its members in
        // both windows: they belong to `Both`, not to the group's category
        let mut in_both: [Vec<f64>; 2] = [0, 1].map(|f| vec![0.0; groups[f].len()]);
        for &i in &both_members {
            for f in 0..2 {
                let g = self.by_value[f].group_of(self.peaks[i].features[f]);
                in_both[f][g - groups[f].start] += self.base[i];
            }
        }
        let mut both: Vec<(usize, f64)> = both_members
            .iter()
            .map(|&i| {
                let v = self.peaks[i].features;
                (i, self.base[i] * factor(0, v[0]) * factor(1, v[1]))
            })
            .collect();
        let mut categories: Vec<(Category, f64)> = Vec::new();
        categories.push((Category::Both, both.iter().map(|&(_, w)| w).sum()));
        let mut neither = *self.cumulative.last().unwrap_or(&0.0);
        for f in 0..2 {
            let group = &self.by_value[f];
            for (g, in_both) in groups[f].clone().zip(&in_both[f]) {
                let factor = factor(f, group.values[g]);
                neither -= group.total(g);
                let own = (group.total(g) - in_both).max(0.0);
                categories.push((Category::One { f, g, factor }, factor * own));
            }
        }
        neither += both_members.iter().map(|&i| self.base[i]).sum::<f64>();
        categories.push((Category::Neither, neither.max(0.0)));

        let mut drawn: FxHashSet<usize> = FxHashSet::default();
        let mut out = Vec::with_capacity(self.k);
        while out.len() < self.k {
            let total: f64 = categories.iter().map(|&(_, m)| m).sum();
            if total <= 0.0 {
                break;
            }
            let mut u = rng.random::<f64>() * total;
            let mut c = categories.len() - 1;
            for (j, &(_, m)) in categories.iter().enumerate() {
                if u < m {
                    c = j;
                    break;
                }
                u -= m;
            }
            let (category, _) = categories[c];
            let eligible = |i: usize| -> bool {
                !drawn.contains(&i)
                    && match category {
                        Category::Both => true,
                        Category::One { f, .. } => !in_window(1 - f, i),
                        Category::Neither => !in_window(0, i) && !in_window(1, i),
                    }
            };
            let with_base = |i: usize| (i, self.base[i]);
            let got = match category {
                // a drawn one's weight is set to 0
                Category::Both => weighted_scan(both.iter().copied(), rng).map(|i| {
                    let entry = both.iter_mut().find(|e| e.0 == i).expect("drawn from it");
                    (i, std::mem::take(&mut entry.1))
                }),
                Category::One { f, g, factor } => {
                    let members = &self.by_value[f].members[g];
                    let peak_at = |j: usize| members[j] as usize;
                    rejection_pick(&self.by_value[f].cumulative[g], peak_at, &eligible, rng)
                        .or_else(|| {
                            let left = members.iter().map(|&i| i as usize).filter(|&i| eligible(i));
                            weighted_scan(left.map(with_base), rng)
                        })
                        .map(|i| (i, factor * self.base[i]))
                }
                Category::Neither => rejection_pick(&self.cumulative, |i| i, &eligible, rng)
                    .or_else(|| {
                        let left = (0..self.peaks.len()).filter(|&i| eligible(i));
                        weighted_scan(left.map(with_base), rng)
                    })
                    .map(with_base),
            };
            match got {
                Some((i, w)) => {
                    categories[c].1 = (categories[c].1 - w).max(0.0);
                    drawn.insert(i);
                    out.push(i);
                }
                // nothing left with weight: the category is spent
                None => categories[c].1 = 0.0,
            }
        }
        out
    }
}

/// A candidate drawn by the running sum `cumulative` (over positions that
/// `peak_at` maps to candidates) that is `eligible`, trying
/// [`MAX_REJECTIONS`] times; `None` if none came.
fn rejection_pick(
    cumulative: &[f64],
    peak_at: impl Fn(usize) -> usize,
    eligible: &impl Fn(usize) -> bool,
    rng: &mut StdRng,
) -> Option<usize> {
    let total = *cumulative.last()?;
    if total <= 0.0 {
        return None;
    }
    (0..MAX_REJECTIONS)
        .map(|_| peak_at(pick(cumulative, rng.random::<f64>() * total)))
        .find(|&i| eligible(i))
}

/// One of `weighted` (index, weight) drawn by weight; `None` when none
/// has any.
fn weighted_scan(
    weighted: impl Iterator<Item = (usize, f64)> + Clone,
    rng: &mut StdRng,
) -> Option<usize> {
    let total: f64 = weighted.clone().map(|(_, w)| w).sum();
    if total <= 0.0 {
        return None;
    }
    let mut u = rng.random::<f64>() * total;
    let mut last = None;
    for (i, w) in weighted.filter(|&(_, w)| w > 0.0) {
        if u < w {
            return Some(i);
        }
        u -= w;
        last = Some(i);
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    /// R 4.5.2: `d <- density(c(11, 12, 12, 30, 47), bw = 1)`, and
    /// `approx(d$x, d$y, xout = ...)$y`.
    #[test]
    fn the_density_is_r_s() {
        let d = RGaussianDensity::new(&[11.0, 12.0, 12.0, 30.0, 47.0], 1.0);
        for (x, want) in R_DENSITY_AT {
            let got = d.at(x, 1e-6);
            assert!(
                (got - want).abs() <= 1e-9 * want + 1e-16,
                "{x}: {got} vs {want}"
            );
        }
        assert_eq!(d.at(7.9, 1e-6), 1e-6);
        assert_eq!(d.at(50.1, 1e-6), 1e-6);
    }

    const R_DENSITY_AT: [(f64, f64); 11] = [
        (8.0, 0.000952919558058115),
        (9.37, 0.0263249156599317),
        (11.0, 0.176384882687428),
        (11.5, 0.210910654157788),
        (12.0, 0.207651785720932),
        (14.2, 0.0148089636748219),
        (20.0, 2.26912238998622e-15),
        (29.1, 0.0531927585222537),
        (30.0, 0.0796348212386681),
        (46.8, 0.0780223789163253),
        (50.0, 0.000898265140435698),
    ];

    /// R: `q <- density(21, bw = 1)`, a tested peak's own density.
    #[test]
    fn a_single_value_s_density_is_r_s() {
        let d = RGaussianDensity::new(&[21.0], 1.0);
        let want = [
            (18.0, 0.00443517519617255),
            (19.5, 0.12954421828857),
            (21.0, 0.39886743194445),
            (23.99, 0.00457316497649446),
            (24.0, 0.00443517519617252),
        ];
        for (x, w) in want {
            assert!((d.at(x, 1e-6) - w).abs() <= 1e-12, "{x}");
        }
    }

    fn peak(count: f64, width: f64) -> SignacPeak {
        SignacPeak {
            counts: SparseCounts::from_dense(&[1.0]).unwrap(),
            sums: (1.0, 1.0),
            chr: "2".into(),
            features: [count, width],
        }
    }

    /// The draw is Signac's successive sample: over many draws, each
    /// ordered pair of candidates comes first and second as often as
    /// Signac's weights say. The candidates fill every category: in both
    /// windows of `[21, 500]`, in the count's alone, the width's alone,
    /// and neither, with several per count.
    #[test]
    fn the_first_two_drawn_follow_signac_s_weights() {
        let peaks: Vec<SignacPeak> = [
            (20.0, 500.0),
            (21.0, 900.0),
            (21.0, 300.0),
            (60.0, 501.0),
            (61.0, 700.0),
            (200.0, 300.0),
            (22.0, 499.0),
            (21.0, 501.0),
        ]
        .iter()
        .map(|&(c, w)| peak(c, w))
        .collect();
        let m = peaks.len();
        let bg = SignacBackground::new(peaks.iter().collect(), 3);
        let query = [21.0, 500.0];
        // Signac's weights, computed whole
        let w: Vec<f64> = {
            let q = query.map(|q| RGaussianDensity::new(&[q], 1.0));
            let d = [0, 1].map(|f| {
                let v: Vec<f64> = peaks.iter().map(|p| p.features[f]).collect();
                RGaussianDensity::new(&v, 1.0)
            });
            peaks
                .iter()
                .map(|p| {
                    (0..2)
                        .map(|f| q[f].at(p.features[f], 1e-6) / d[f].at(p.features[f], 1e-6))
                        .product()
                })
                .collect()
        };
        let total: f64 = w.iter().sum();
        let mut rng = StdRng::seed_from_u64(1);
        let mut seen = vec![0usize; m * m];
        let n = 200_000;
        for _ in 0..n {
            let d = bg.draw(query, &mut rng);
            assert_eq!(d.len(), 3);
            assert_eq!(d.iter().collect::<FxHashSet<_>>().len(), 3);
            seen[d[0] * m + d[1]] += 1;
        }
        for a in 0..m {
            for b in (0..m).filter(|&b| b != a) {
                let want = w[a] / total * w[b] / (total - w[a]);
                let got = seen[a * m + b] as f64 / n as f64;
                let sd = (want * (1.0 - want) / n as f64).sqrt();
                assert!(
                    (got - want).abs() <= 5.0 * sd + 1e-9,
                    "({a}, {b}): {got} vs {want}"
                );
            }
        }
    }
}
