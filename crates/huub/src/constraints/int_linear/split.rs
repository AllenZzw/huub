//! The long-row rewrite of a linear constraint: a chain of exact partial sums,
//! with the original comparison left on the final row.
//!
//! A row with more than a configured number of original terms is cut, in its
//! residual order, into groups of at most that many terms. The sum of every
//! group but the last is made a decision of its own, defined by an equality
//! with the previous partial sum. The last group is compared with the original
//! right-hand side and carries the original reification.
//!
//! The definitions are unconditional and exact, so every assignment to the
//! original decisions extends to exactly one assignment of the partial sums,
//! and the final row is the original row. The rewrite therefore preserves the
//! solution set. It does not preserve propagation strength in general; that is
//! the trade-off the experiment measures.
//!
//! The caller applies the rewrite after gathering like terms. By default it
//! runs before the shape dispatch; in the fallback-only mode it runs only
//! after the row's encoder and the pseudo-Boolean engine have declined it.
//! Either way the definitions and the final row are lowered like any other
//! row. The rewrite is not applied to the definitions that gathering creates,
//! nor to the rows it creates itself.
//!
//! [`Split::new`] refuses a row whose partial sums would leave [`IntVal`], a
//! row with a comparator this rewrite does not state, which is `!=`, and a row
//! with a term or auxiliary boundary at [`IntVal::MIN`], because lowering
//! negates terms with unchecked view arithmetic.

use crate::{
	IntVal,
	actions::IntInspectionActions,
	constraints::int_linear::{DoubleIntVal, LinComparator},
	lower::LoweringContext,
	solver,
};

/// One partial sum and the terms it sums.
#[derive(Debug)]
pub(crate) struct Definition {
	/// The terms of the definition, which are the previous partial sum, if
	/// any, followed by the original terms of the group.
	pub(crate) terms: Vec<solver::View<IntVal>>,
	/// The decision that stands for the partial sum.
	pub(crate) sum: solver::View<IntVal>,
}

/// A linear row after its terms have been cut into a chain of partial sums.
#[derive(Debug)]
pub(crate) struct Split {
	/// The equalities that define every partial sum but the last.
	pub(crate) definitions: Vec<Definition>,
	/// The terms of the final row, which ends with the last group.
	pub(crate) terms: Vec<solver::View<IntVal>>,
	/// The right-hand side of the original row, which the final row keeps.
	pub(crate) rhs: DoubleIntVal,
}

impl Definition {
	/// The terms of the definitional equality `Σ terms − sum = 0`, in the form
	/// the lowering reads.
	pub(crate) fn terms(&self) -> Vec<solver::View<IntVal>> {
		self.terms.iter().copied().chain([-self.sum]).collect()
	}
}

impl Split {
	/// Cut a normalized row into groups of at most `limit` original terms and
	/// return the chain, or [`None`] when the row must stay as it is.
	///
	/// The row is left alone when it is short enough, when its comparator is
	/// `!=`, and when any partial sum or the final row would leave [`IntVal`].
	/// A row that is left alone has not created any auxiliary decision.
	///
	/// The terms are those of a normalized row: no offsets, and Boolean terms
	/// with a positive scale. The bounds of each term are read once, from the
	/// solver being built, to give every partial sum its exact range.
	pub(crate) fn new(
		slv: &mut LoweringContext<'_>,
		terms: &[solver::View<IntVal>],
		comparator: LinComparator,
		rhs: DoubleIntVal,
		limit: usize,
	) -> Option<Self> {
		if limit == 0 || comparator == LinComparator::NotEqual || terms.len() <= limit {
			return None;
		}

		// The cumulative bounds of each group, including every earlier group.
		// Checking them while the groups are formed rejects the row before any
		// auxiliary decision is created.
		let mut groups = Vec::with_capacity(terms.len().div_ceil(limit));
		let mut sum_min: IntVal = 0;
		let mut sum_max: IntVal = 0;
		for group in terms.chunks(limit) {
			let mut group_min: IntVal = 0;
			let mut group_max: IntVal = 0;
			for term in group {
				let (min, max) = term.bounds(slv);
				// Lowering negates terms when it states an equality or the
				// other direction of an inequality, and the view arithmetic is
				// not checked. `-IntVal::MIN` would therefore overflow. A term
				// with this minimum stays unsplit, as does an auxiliary whose
				// cumulative minimum reaches it.
				if min == IntVal::MIN {
					return None;
				}
				group_min = group_min.checked_add(min)?;
				group_max = group_max.checked_add(max)?;
			}
			sum_min = sum_min.checked_add(group_min)?;
			if sum_min == IntVal::MIN {
				return None;
			}
			sum_max = sum_max.checked_add(group_max)?;
			groups.push((group.to_vec(), sum_min, sum_max));
		}

		// `terms.len() > limit` leaves at least two groups, so the last group
		// always has a preceding partial sum and the final row always has one.
		let (last_terms, _, _) = groups.pop().expect("at least two groups");
		let mut definitions = Vec::with_capacity(groups.len());
		let mut previous = None;
		for (group, min, max) in groups {
			let sum = slv.new_int_decision(min..=max);
			let mut definition_terms = Vec::with_capacity(group.len() + 1);
			if let Some(previous) = previous {
				definition_terms.push(previous);
			}
			definition_terms.extend(group);
			definitions.push(Definition {
				terms: definition_terms,
				sum,
			});
			previous = Some(sum);
		}

		let mut final_terms = Vec::with_capacity(last_terms.len() + 1);
		final_terms.push(previous.expect("a preceding partial sum"));
		final_terms.extend(last_terms);
		Some(Self {
			definitions,
			terms: final_terms,
			rhs,
		})
	}
}
