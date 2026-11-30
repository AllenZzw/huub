//! Instrumentation that records how every integer linear constraint reaching
//! lowering was classified, so that the population each shape covers can be
//! measured before an encoding is written for one.
//!
//! Observation only. Nothing here creates a literal, posts a clause, or changes
//! the formula: the description reads bounds and view scales and nothing else,
//! and every constraint reaches the same propagator it would otherwise. The
//! census is written only when `HUUB_CENSUS_CSV` names a file.
//!
//! The classification itself lives in `classify` in the `shape` submodule,
//! because the shapes it names are the ones an encoding is chosen against, and
//! `lower_normalized` there records each row once, under the one shape it
//! took. This module only names the columns and writes the file.
//!
//! Besides the arm, each row describes the terms two more ways that a rewrite
//! would be chosen against: the groups of Boolean terms that share a
//! coefficient or a common divisor, which a rewrite could collect into one sum
//! decision, and the injective ternary shape `xy = d·x + y`, which the
//! flattening of a multi-dimensional array lookup produces.
//!
//! Instrumentation; delete this module together with its call sites in
//! [`IntLinear::to_solver`](crate::constraints::int_linear::IntLinear), the
//! `shape` submodule, and [`Lowerer`](crate::lower::Lowerer).

use std::{
	cell::Cell,
	cmp::Reverse,
	collections::BTreeMap,
	env,
	fs::File,
	hash::{Hash, Hasher},
	io::{BufWriter, Write},
	sync::{LazyLock, Mutex},
};

use rustc_hash::FxHasher;

use crate::{
	IntVal,
	actions::IntInspectionActions,
	constraints::int_linear::LinComparator,
	lower::LoweringContext,
	solver::{self, view::integer::IntView},
};

/// The census file, or [`None`] when `HUUB_CENSUS_CSV` does not name one.
///
/// Instrumentation; delete with this module.
static CENSUS: LazyLock<Option<Mutex<Writer>>> = LazyLock::new(|| {
	let path = env::var("HUUB_CENSUS_CSV").ok()?;
	// A census that silently loses rows is worse than one that fails loudly,
	// and the file is named explicitly, so no default run can reach this.
	let file = File::create(&path)
		.unwrap_or_else(|e| panic!("unable to create the census file `{path}`: {e}"));
	let mut out = BufWriter::new(file);
	writeln!(
		out,
		"arm,origin,reif,cmp,n,types,max_domain,coef_min,coef_max,\
		 n_bool,bool_min,bool_max,int_scale,int_domain,\
		 coef_distinct,group_equal,group_hash,group_div_d,group_div,group_div_quot,\
		 inj_d,inj_span_y,inj_dom_xy,inj_dom_x"
	)
	.unwrap_or_else(|e| panic!("unable to write the census file `{path}`: {e}"));
	Some(Mutex::new(Writer { out, path, rows: 0 }))
});

/// The largest divisor sought by trial division when grouping coefficients.
///
/// Trial division runs up to the square root of a coefficient, so every
/// divisor of a coefficient below the square of this limit is found, and
/// above it only the divisors up to the limit and their cofactors are. The
/// pool's coefficients sit far below the square, and a census that spends its
/// time factoring a handful of wide weights is worse than one that misses a
/// large prime factor of them.
const DIVISOR_LIMIT: IntVal = 1 << 20;

/// How many rows are buffered before the census is flushed to disk.
const FLUSH_INTERVAL: u64 = 4096;

/// A constraint described the way the census reports it.
///
/// Instrumentation; delete with this module.
struct CensusRow {
	/// The greatest coefficient a Boolean term carries, or `0` where there is
	/// no Boolean term.
	bool_max: IntVal,
	/// The least coefficient a Boolean term carries, or `0` where there is no
	/// Boolean term.
	bool_min: IntVal,
	/// The greatest coefficient any term carries.
	coef_max: IntVal,
	/// The least coefficient any term carries.
	coef_min: IntVal,
	/// The comparator: `0` for `<=`, `1` for `=`, and `2` for `!=`.
	cmp: u8,
	/// The groups of Boolean terms a rewrite could collect.
	groups: Groups,
	/// The domain of the first non-Boolean term, or `0` where there is none.
	///
	/// Only meaningful together with [`CensusRow::n`] and
	/// [`CensusRow::n_bool`]: it names *the* integer term only where the two
	/// differ by one.
	int_domain: IntVal,
	/// The coefficient of the first non-Boolean term, or `0` where there is
	/// none. Read under the same condition as [`CensusRow::int_domain`].
	int_scale: IntVal,
	/// The widest domain any term ranges over.
	max_domain: IntVal,
	/// The number of terms.
	n: usize,
	/// The number of terms that are Boolean.
	n_bool: usize,
	/// The reification: `0` for none, `1` for half, and `2` for full.
	reif: u8,
	/// The term types: `0` all-Boolean, `1` all-integer, and `2` mixed.
	types: u8,
}

/// The groups of Boolean terms that a rewrite could collect into one sum
/// decision: the terms sharing a coefficient, and the terms sharing a divisor.
///
/// Instrumentation; delete with this module.
#[derive(Debug, Default, Eq, PartialEq)]
struct Groups {
	/// The number of distinct coefficient magnitudes among the Boolean terms.
	distinct: usize,
	/// The number of Boolean terms divisible by [`Groups::div_d`], or `0`
	/// where no divisor above one is shared by two terms.
	div: usize,
	/// The divisor above one that the most Boolean terms share, the largest
	/// among ties, or `0` where none is. Sought only where the coefficients
	/// differ, since with one coefficient the group is
	/// [`Groups::equal`].
	div_d: IntVal,
	/// The sum of the coefficients in the divisor group after division, which
	/// is the greatest value the sum decision that group would define takes.
	div_quot: IntVal,
	/// The number of Boolean terms in the largest equal-coefficient group, or
	/// `0` where there is no Boolean term.
	equal: usize,
	/// An order-independent hash of the literals in the largest
	/// equal-coefficient group, the group with the smallest coefficient among
	/// ties, so that a group repeated across constraints can be counted once.
	/// A literal and its negation hash differently, so a group and its
	/// complement are two groups.
	/// Deterministic across runs, so the same group hashes the same in every
	/// census.
	hash: u64,
}

/// The description of `xy = d·x + s·y` where the values `s·y` takes span
/// fewer than `d`, as the census reports it.
///
/// The term `d·x + s·y` is injective: every value it takes is reached by
/// exactly one pair `(x, y)`, so `x` and `y` could be read off `xy` and back
/// value by value, where a bounds propagator sees only the bounds. `s` is one
/// for a lookup as MiniZinc flattens it, and the step between two values
/// where the model layer has narrowed `y` to a Boolean view.
///
/// Instrumentation; delete with this module.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Injective {
	/// The coefficient of `x`, as a magnitude.
	pub(crate) d: IntVal,
	/// The number of values `x` ranges over.
	pub(crate) dom_x: IntVal,
	/// The number of values `xy` ranges over.
	pub(crate) dom_xy: IntVal,
	/// The span of the values `s·y` takes, which is below `d`; the number of
	/// values `y` ranges over less one where `s` is one.
	pub(crate) span_y: IntVal,
}

/// The census file, and the state needed to keep it consistent.
///
/// Instrumentation; delete with this module.
struct Writer {
	/// The buffered census file.
	out: BufWriter<File>,
	/// The path the census is written to, for reporting a write failure.
	path: String,
	/// Rows written since the last flush.
	rows: u64,
}

/// Describe a constraint for the census, reading the bounds of every integer
/// term from the solver being built.
///
/// Instrumentation; delete with this module.
fn describe(
	slv: &LoweringContext<'_>,
	comparator: LinComparator,
	reified: Option<bool>,
	terms: &[solver::View<IntVal>],
) -> CensusRow {
	let mut bools = Vec::new();
	let mut bool_min = IntVal::MAX;
	let mut bool_max = IntVal::MIN;
	let mut coef_min = IntVal::MAX;
	let mut coef_max = IntVal::MIN;
	let mut int_domain: IntVal = 0;
	let mut int_scale: IntVal = 0;
	let mut max_domain: IntVal = 0;
	// The first non-Boolean term is described separately, because a count
	// channelled into a decision is a run of Boolean terms and exactly one
	// other, and the term types alone cannot tell that shape from a mixed sum.
	let mut seen_int = false;
	for v in terms {
		let scale = match v.0 {
			IntView::Bool(bv) => {
				max_domain = max_domain.max(2);
				let scale = bv.scale.get();
				bools.push((bv.var, scale.saturating_abs()));
				bool_min = bool_min.min(scale);
				bool_max = bool_max.max(scale);
				scale
			}
			IntView::Linear(lv) => {
				let (lb, ub) = lv.var.bounds(slv);
				// An unbounded decision spans more than `IntVal` can hold, and
				// the census only ever reads this as "wide".
				let domain = ub.saturating_sub(lb).saturating_add(1);
				max_domain = max_domain.max(domain);
				let scale = lv.scale.get();
				if !seen_int {
					(seen_int, int_domain, int_scale) = (true, domain, scale);
				}
				scale
			}
			// A constant term is folded into the right-hand side during
			// simplification, so one reaching here is still a term the census
			// counts; a unit scale leaves the coefficient range alone.
			IntView::Const(_) => {
				max_domain = max_domain.max(1);
				if !seen_int {
					(seen_int, int_domain, int_scale) = (true, 1, 1);
				}
				1
			}
		};
		coef_min = coef_min.min(scale);
		coef_max = coef_max.max(scale);
	}
	// A constraint with no Boolean term leaves the two bounds at their sentinel
	// values, which no reader should mistake for coefficients.
	if bools.is_empty() {
		(bool_min, bool_max) = (0, 0);
	}
	CensusRow {
		bool_max,
		bool_min,
		coef_max,
		coef_min,
		cmp: match comparator {
			LinComparator::LessEq => 0,
			LinComparator::Equal => 1,
			LinComparator::NotEqual => 2,
		},
		groups: groups(&bools),
		int_domain,
		int_scale,
		max_domain,
		n: terms.len(),
		n_bool: bools.len(),
		reif: match reified {
			None => 0,
			Some(false) => 1,
			Some(true) => 2,
		},
		types: if bools.len() == terms.len() {
			0
		} else if bools.is_empty() {
			1
		} else {
			2
		},
	}
}

/// Write any buffered census rows out.
///
/// A [`LazyLock`] is never dropped, so without this the tail of the file would
/// be lost.
///
/// Instrumentation; delete with this module.
pub(crate) fn flush() {
	let Some(census) = CENSUS.as_ref() else {
		return;
	};
	let mut census = census.lock().unwrap_or_else(|e| e.into_inner());
	let Writer { out, path, .. } = &mut *census;
	out.flush()
		.unwrap_or_else(|e| panic!("unable to write the census file `{path}`: {e}"));
}

/// The groups among Boolean terms given as their decision and the magnitude of
/// their coefficient.
///
/// Generic over the decision so that the grouping can be checked without a
/// solver.
///
/// Instrumentation; delete with this module.
fn groups<D: Hash>(bools: &[(D, IntVal)]) -> Groups {
	let mut by_coef: BTreeMap<IntVal, Vec<&D>> = BTreeMap::new();
	for (var, coef) in bools {
		by_coef.entry(*coef).or_default().push(var);
	}
	let (equal, hash) = by_coef
		.iter()
		.max_by_key(|(coef, vars)| (vars.len(), Reverse(**coef)))
		.map_or((0, 0), |(_, vars)| {
			let hash = vars
				.iter()
				.map(|var| {
					let mut hasher = FxHasher::default();
					var.hash(&mut hasher);
					hasher.finish()
				})
				.fold(0, u64::wrapping_add);
			(vars.len(), hash)
		});

	// Every divisor above one of every coefficient, with the number of terms it
	// divides and the sum of their quotients. Only sought where the
	// coefficients differ, since with one coefficient the divisor group is the
	// equal group. A coefficient divides itself, and the cofactor of a
	// divisor found below the square root is a divisor above it.
	let mut by_div: BTreeMap<IntVal, (usize, IntVal)> = BTreeMap::new();
	if by_coef.len() >= 2 {
		let mut tally = |d: IntVal, count: usize, quotient: IntVal| {
			let (n, q) = by_div.entry(d).or_default();
			*n += count;
			*q = q.saturating_add(quotient.saturating_mul(count as IntVal));
		};
		for (&coef, vars) in &by_coef {
			if coef < 2 {
				continue;
			}
			tally(coef, vars.len(), 1);
			let mut d = 2;
			while d <= DIVISOR_LIMIT && d * d <= coef {
				if coef % d == 0 {
					tally(d, vars.len(), coef / d);
					if coef / d != d {
						tally(coef / d, vars.len(), d);
					}
				}
				d += 1;
			}
		}
	}
	let (div_d, div, div_quot) = by_div
		.iter()
		.filter(|(_, (count, _))| *count >= 2)
		.max_by_key(|(d, (count, _))| (*count, **d))
		.map_or((0, 0, 0), |(&d, &(count, quotient))| (d, count, quotient));

	Groups {
		distinct: by_coef.len(),
		div,
		div_d,
		div_quot,
		equal,
		hash,
	}
}

/// Record one row for the given constraint under the arm it was classified as,
/// if the census is enabled.
///
/// `reified` is [`None`] for a plain constraint, `Some(false)` for a
/// half-reified one, and `Some(true)` for a fully reified one. The origin
/// column is the one [`with_origin`] has set for the current lowering. The
/// injective description belongs to the `injective-ternary` arm alone; every
/// other arm passes [`None`] and reports zeros in those columns.
///
/// Instrumentation; delete with this module.
pub(crate) fn record(
	slv: &LoweringContext<'_>,
	comparator: LinComparator,
	reified: Option<bool>,
	terms: &[solver::View<IntVal>],
	arm: &'static str,
	injective: Option<Injective>,
) {
	let Some(census) = CENSUS.as_ref() else {
		return;
	};
	let origin = ORIGIN.with(Cell::get);
	let row = describe(slv, comparator, reified, terms);
	let inj = injective.unwrap_or(Injective {
		d: 0,
		dom_x: 0,
		dom_xy: 0,
		span_y: 0,
	});
	let mut census = census.lock().unwrap_or_else(|e| e.into_inner());
	let Writer { out, path, rows } = &mut *census;
	writeln!(
		out,
		"{arm},{origin},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
		row.reif,
		row.cmp,
		row.n,
		row.types,
		row.max_domain,
		row.coef_min,
		row.coef_max,
		row.n_bool,
		row.bool_min,
		row.bool_max,
		row.int_scale,
		row.int_domain,
		row.groups.distinct,
		row.groups.equal,
		row.groups.hash,
		row.groups.div_d,
		row.groups.div,
		row.groups.div_quot,
		inj.d,
		inj.span_y,
		inj.dom_xy,
		inj.dom_x,
	)
	.unwrap_or_else(|e| panic!("unable to write the census file `{path}`: {e}"));
	*rows += 1;
	if *rows % FLUSH_INTERVAL == 0 {
		out.flush()
			.unwrap_or_else(|e| panic!("unable to write the census file `{path}`: {e}"));
	}
}

/// Run `f` with the census recording every row under the given origin, and
/// restore the origin that was set before.
///
/// Instrumentation; delete with this module.
pub(crate) fn with_origin<T>(origin: &'static str, f: impl FnOnce() -> T) -> T {
	let previous = ORIGIN.with(|o| o.replace(origin));
	let result = f();
	ORIGIN.with(|o| o.set(previous));
	result
}

thread_local! {
	/// The origin of the rows recorded by the current lowering: `model` for a
	/// constraint as the model states it, `definition` for the sum a like-term
	/// group is gathered into, `residual` for a model constraint with such
	/// sums in place of its groups, `split-definition` for a partial sum the
	/// long-row rewrite creates, and `split-residual` for the final row of that
	/// rewrite.
	///
	/// Instrumentation; delete with this module.
	static ORIGIN: Cell<&'static str> = const { Cell::new("model") };
}

#[cfg(test)]
mod tests {
	use crate::constraints::int_linear::census::{Groups, groups};

	#[test]
	fn test_groups_divisor_with_the_most_terms() {
		// `2x₁ + 4x₂ + 6x₃ + 9x₄`: the divisor 2 reaches three terms, 3 reaches
		// two, and the quotients under 2 sum to `1 + 2 + 3`.
		let g = groups(&[(1_u32, 2), (2, 4), (3, 6), (4, 9)]);
		assert_eq!(
			g,
			Groups {
				distinct: 4,
				div: 3,
				div_d: 2,
				div_quot: 6,
				equal: 1,
				hash: g.hash,
			}
		);
	}

	#[test]
	fn test_groups_equal_coefficients_are_not_a_divisor_group() {
		// With one coefficient the divisor group would be the whole
		// constraint again, so it is not sought; the equal group is reported.
		let g = groups(&[(1_u32, 6), (2, 6), (3, 6)]);
		assert_eq!(g.distinct, 1);
		assert_eq!(g.equal, 3);
		assert_eq!((g.div_d, g.div, g.div_quot), (0, 0, 0));
	}

	#[test]
	fn test_groups_hash_ignores_order_and_coefficient_ties() {
		// The largest equal group is the pair with coefficient 3; the hash
		// depends on which decisions it holds and not on their order.
		let a = groups(&[(1_u32, 3), (2, 3), (3, 5)]);
		let b = groups(&[(2_u32, 3), (3, 5), (1, 3)]);
		assert_eq!(a.equal, 2);
		assert_eq!(a.hash, b.hash);
		// A different pair hashes differently.
		let c = groups(&[(1_u32, 3), (4, 3), (3, 5)]);
		assert_ne!(a.hash, c.hash);
		// Among equal-sized groups the smaller coefficient is taken.
		let d = groups(&[(1_u32, 3), (2, 3), (3, 5), (4, 5)]);
		assert_eq!(d.hash, a.hash);
	}

	#[test]
	fn test_groups_largest_divisor_among_ties() {
		// `4x₁ + 8x₂ + 6x₃`: the divisor 2 reaches three terms and 4 reaches
		// two, so 2 wins outright.
		let g = groups(&[(1_u32, 4), (2, 8), (3, 6)]);
		assert_eq!((g.div_d, g.div, g.div_quot), (2, 3, 2 + 4 + 3));
		// `4x₁ + 8x₂`: both 2 and 4 reach both terms, and the larger divisor is
		// taken, leaving the smaller quotients.
		let g = groups(&[(1_u32, 4), (2, 8)]);
		assert_eq!((g.div_d, g.div, g.div_quot), (4, 2, 1 + 2));
	}

	#[test]
	fn test_groups_none() {
		assert_eq!(groups::<u32>(&[]), Groups::default());
		// Unit coefficients have no divisor above one.
		let g = groups(&[(1_u32, 1), (2, 1), (3, 2)]);
		assert_eq!(g.distinct, 2);
		assert_eq!(g.equal, 2);
		assert_eq!(g.div, 0);
	}
}
