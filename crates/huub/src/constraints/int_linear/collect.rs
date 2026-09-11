//! The like-term rewrite of a linear constraint: the Boolean terms that share
//! a coefficient are gathered into one sum decision, defined by its own count.
//!
//! A group of `m` Boolean terms with coefficient `c` becomes the one term
//! `c·y` with `y` in `0..=m` and the definitional count `Σ xᵢ = y`, which is
//! the shape that the cardinality networks state into a decision. The residual
//! constraint over the sum decisions and the terms left out is shorter, and
//! where the coefficients differed only between groups it is no longer
//! pseudo-Boolean. The rewrite is chosen by [`CollectTerms`].
//!
//! [`CollectTerms`]: crate::lower::CollectTerms

use std::{collections::BTreeMap, num::NonZero};

use crate::{
	IntVal,
	constraints::int_linear::DoubleIntVal,
	lower::LoweringContext,
	solver::{self, view::integer::IntView},
};

/// A linear constraint after its like terms have been gathered.
#[derive(Debug)]
pub(crate) struct Collected {
	/// The sum decisions and the literals each counts, to be lowered as the
	/// definitional counts before the residual constraint.
	pub(crate) definitions: Vec<Definition>,
	/// The right-hand side of the residual constraint.
	pub(crate) rhs: DoubleIntVal,
	/// The terms of the residual constraint: every term that was not gathered,
	/// and one scaled sum decision per group.
	pub(crate) terms: Vec<solver::View<IntVal>>,
}

/// A sum decision and the literals it counts.
#[derive(Debug)]
pub(crate) struct Definition {
	/// The literals of the group.
	pub(crate) lits: Vec<solver::View<bool>>,
	/// The decision that stands for how many of them hold.
	pub(crate) sum: solver::View<IntVal>,
}

/// Gather the Boolean terms of a normalized constraint that share a
/// coefficient into sum decisions, one per coefficient whose group has at
/// least `min` terms.
///
/// The terms are those of a normalized constraint: no offsets, and Boolean
/// terms with a positive scale, which is what [`LinearBoolView::new`]
/// leaves. A term that does carry an offset is left as it is, because the
/// count it would join is over literals alone.
///
/// [`LinearBoolView::new`]: crate::views::LinearBoolView::new
pub(crate) fn equal(
	slv: &mut LoweringContext<'_>,
	terms: Vec<solver::View<IntVal>>,
	rhs: DoubleIntVal,
	min: usize,
) -> Collected {
	let scales: Vec<IntVal> = terms
		.iter()
		.filter_map(|t| match t.0 {
			IntView::Bool(bv) if bv.offset == 0 => Some(bv.scale.get()),
			_ => None,
		})
		.collect();
	let ints = terms
		.iter()
		.filter(|t| matches!(t.0, IntView::Linear(_)))
		.count();
	let coefficients = equal_coefficients(&scales, ints, min);
	if coefficients.is_empty() {
		return Collected {
			definitions: Vec::new(),
			rhs,
			terms,
		};
	}

	let mut groups: BTreeMap<IntVal, Vec<solver::View<bool>>> =
		coefficients.iter().map(|&c| (c, Vec::new())).collect();
	let mut residual = Vec::with_capacity(terms.len());
	for t in terms {
		match t.0 {
			IntView::Bool(bv) if bv.offset == 0 && groups.contains_key(&bv.scale.get()) => {
				groups
					.get_mut(&bv.scale.get())
					.expect("the group was created for this coefficient")
					.push(bv.var.into());
			}
			_ => residual.push(t),
		}
	}
	let mut definitions = Vec::with_capacity(groups.len());
	for (coefficient, lits) in groups {
		let bound = IntVal::try_from(lits.len()).expect("a term count fits an `IntVal`");
		let sum = slv.new_int_decision(0..=bound);
		residual.push(sum * NonZero::new(coefficient).expect("a coefficient is never zero"));
		definitions.push(Definition { lits, sum });
	}
	Collected {
		definitions,
		rhs,
		terms: residual,
	}
}

/// The coefficients whose group among the Boolean terms reaches `min`,
/// ascending, or nothing where gathering would not shorten the constraint.
///
/// `scales` are the coefficients of the Boolean terms, and `ints` the number
/// of integer terms beside them. A constraint whose Boolean coefficients are
/// all equal is a count already: with no integer term it is a cardinality
/// shape, and with one integer term and a unit coefficient it is a count into
/// a decision, so neither is gathered. One integer term beside a scaled count
/// is gathered, because the count into the sum decision is then the shape
/// that the residual `c·y + a·x ⋈ k` can no longer be.
pub(crate) fn equal_coefficients(scales: &[IntVal], ints: usize, min: usize) -> Vec<IntVal> {
	let min = min.max(2);
	let mut by_coefficient: BTreeMap<IntVal, usize> = BTreeMap::new();
	for &scale in scales {
		if scale > 0 {
			*by_coefficient.entry(scale).or_default() += 1;
		}
	}
	let already_a_count = by_coefficient.len() == 1
		&& (ints == 0 || (ints == 1 && by_coefficient.keys().next().is_some_and(|&c| c == 1)));
	if already_a_count {
		return Vec::new();
	}
	by_coefficient
		.into_iter()
		.filter(|&(_, count)| count >= min)
		.map(|(coefficient, _)| coefficient)
		.collect()
}

impl Definition {
	/// The terms of the definitional count `Σ lits − sum = 0`, in the form the
	/// lowering reads.
	pub(crate) fn terms(&self) -> Vec<solver::View<IntVal>> {
		self.lits
			.iter()
			.map(|&l| l.into())
			.chain([-self.sum])
			.collect()
	}
}

#[cfg(test)]
mod tests {
	use crate::constraints::int_linear::collect::equal_coefficients;

	/// A cardinality constraint and a count into a decision are counts
	/// already, and pairwise different coefficients hold no group.
	#[test]
	fn test_equal_coefficients_leaves_counts_and_coprime_sums_alone() {
		assert_eq!(equal_coefficients(&[1, 1, 1, 1], 0, 3), Vec::<i64>::new());
		assert_eq!(equal_coefficients(&[3, 3, 3, 3], 0, 3), Vec::<i64>::new());
		assert_eq!(equal_coefficients(&[1, 1, 1, 1], 1, 3), Vec::<i64>::new());
		assert_eq!(equal_coefficients(&[2, 3, 5, 7], 0, 2), Vec::<i64>::new());
		assert_eq!(equal_coefficients(&[2, 4, 6, 9], 0, 2), Vec::<i64>::new());
		assert_eq!(equal_coefficients(&[], 2, 2), Vec::<i64>::new());
	}

	/// Every coefficient whose group reaches the minimum is gathered,
	/// ascending, and a scaled count beside an integer term is gathered too.
	#[test]
	fn test_equal_coefficients_finds_every_group_that_reaches_the_minimum() {
		assert_eq!(equal_coefficients(&[2, 2, 2, 3, 3, 3, 5], 0, 3), vec![2, 3]);
		assert_eq!(equal_coefficients(&[2, 2, 2, 3, 3, 5], 0, 3), vec![2]);
		assert_eq!(
			equal_coefficients(&[2, 2, 3, 3, 5], 0, 3),
			Vec::<i64>::new()
		);
		assert_eq!(equal_coefficients(&[2, 2, 3, 3, 5], 0, 2), vec![2, 3]);
		assert_eq!(equal_coefficients(&[3, 3, 3], 1, 3), vec![3]);
		assert_eq!(equal_coefficients(&[1, 1, 1], 2, 3), vec![1]);
		// A minimum below two is read as two: one term is no group.
		assert_eq!(equal_coefficients(&[2, 3, 3], 0, 1), vec![3]);
	}
}
