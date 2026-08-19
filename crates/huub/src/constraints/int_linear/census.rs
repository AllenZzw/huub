//! Instrumentation that records how every integer linear constraint reaching
//! lowering was classified, so that the population each shape covers can be
//! measured before an encoding is written for one.
//!
//! Observation only. Nothing here creates a literal, posts a clause, or changes
//! the formula: the description reads bounds and view scales and nothing else,
//! and every constraint reaches the same propagator it would otherwise. The
//! census is written only when `HUUB_CENSUS_CSV` names a file.
//!
//! The classification itself lives in
//! [`IntLinear::to_solver`](crate::constraints::int_linear::IntLinear), because
//! the shapes it names are the ones an encoding would be chosen against. This
//! module only names the columns and writes the file.
//!
//! Instrumentation; delete this module together with its call sites in
//! [`IntLinear::to_solver`](crate::constraints::int_linear::IntLinear) and
//! [`Lowerer`](crate::lower::Lowerer).

use std::{
	env,
	fs::File,
	io::{BufWriter, Write},
	sync::{LazyLock, Mutex},
};

use crate::{
	IntVal,
	actions::IntInspectionActions,
	constraints::int_linear::{IntLinear, LinComparator, Reification},
	helpers::overflow::OverflowMode,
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
		"arm,reif,cmp,n,types,max_domain,coef_min,coef_max,\
		 n_bool,bool_min,bool_max,int_scale,int_domain"
	)
	.unwrap_or_else(|e| panic!("unable to write the census file `{path}`: {e}"));
	Some(Mutex::new(Writer { out, path, rows: 0 }))
});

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
fn describe<OF: OverflowMode>(
	slv: &LoweringContext<'_>,
	lin: &IntLinear<OF>,
	terms: &[solver::View<IntVal>],
) -> CensusRow {
	let mut bools = 0_usize;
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
				bools += 1;
				max_domain = max_domain.max(2);
				let scale = bv.scale.get();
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
	if bools == 0 {
		(bool_min, bool_max) = (0, 0);
	}
	CensusRow {
		bool_max,
		bool_min,
		coef_max,
		coef_min,
		cmp: match lin.comparator {
			LinComparator::LessEq => 0,
			LinComparator::Equal => 1,
			LinComparator::NotEqual => 2,
		},
		int_domain,
		int_scale,
		max_domain,
		n: terms.len(),
		n_bool: bools,
		reif: match lin.reif {
			None => 0,
			Some(Reification::ImpliedBy(_)) => 1,
			Some(Reification::ReifiedBy(_)) => 2,
		},
		types: if bools == terms.len() {
			0
		} else if bools == 0 {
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

/// Record one row for the given constraint under the arm it was classified as,
/// if the census is enabled.
///
/// Instrumentation; delete with this module.
pub(crate) fn record<OF: OverflowMode>(
	slv: &LoweringContext<'_>,
	lin: &IntLinear<OF>,
	terms: &[solver::View<IntVal>],
	arm: &'static str,
) {
	let Some(census) = CENSUS.as_ref() else {
		return;
	};
	let row = describe(slv, lin, terms);
	let mut census = census.lock().unwrap_or_else(|e| e.into_inner());
	let Writer { out, path, rows } = &mut *census;
	writeln!(
		out,
		"{arm},{},{},{},{},{},{},{},{},{},{},{},{}",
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
		row.int_domain
	)
	.unwrap_or_else(|e| panic!("unable to write the census file `{path}`: {e}"));
	*rows += 1;
	if *rows % FLUSH_INTERVAL == 0 {
		out.flush()
			.unwrap_or_else(|e| panic!("unable to write the census file `{path}`: {e}"));
	}
}
