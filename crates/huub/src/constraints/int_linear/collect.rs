//! The like-term rewrite of a linear constraint: the terms that share a
//! coefficient are gathered into one sum decision, defined by its own equality.
//!
//! A group of `m` terms with coefficient `c` becomes the one term `c·y` with
//! `y` ranging over the sums the group can take, and the definitional equality
//! `Σ xᵢ = y`. Over Boolean terms `y` is in `0..=m` and the equality is a
//! count, which is the shape that the cardinality networks state into a
//! decision; over integer terms it is a linear equality for the propagators.
//! The residual constraint over the sum decisions and the terms left out is
//! shorter, and where the coefficients differed only between groups it is no
//! longer pseudo-Boolean. The rule is chosen by [`CollectTerms`]:
//! [`equal_bool`] gathers Boolean terms alone, [`equal_all`] every term.
//!
//! [`CollectTerms`]: crate::lower::CollectTerms

use std::{collections::BTreeMap, num::NonZero};

use crate::{
	IntVal,
	actions::IntInspectionActions,
	constraints::int_linear::DoubleIntVal,
	lower::LoweringContext,
	solver::{self, view::integer::IntView},
};

/// A linear constraint after its like terms have been gathered.
#[derive(Debug)]
pub(crate) struct Collected {
	/// The sum decisions and the terms each sums, to be lowered as the
	/// definitional equalities before the residual constraint.
	pub(crate) definitions: Vec<Definition>,
	/// The right-hand side of the residual constraint.
	pub(crate) rhs: DoubleIntVal,
	/// The terms of the residual constraint: every term that was not gathered,
	/// and one scaled sum decision per group.
	pub(crate) terms: Vec<solver::View<IntVal>>,
}

/// A sum decision and the terms it sums.
#[derive(Debug)]
pub(crate) struct Definition {
	/// The terms of the group, without their shared coefficient.
	pub(crate) terms: Vec<solver::View<IntVal>>,
	/// The decision that stands for their sum.
	pub(crate) sum: solver::View<IntVal>,
}

/// A term that a rule may gather: its coefficient and the least and greatest
/// values of the decision behind it.
type Entry = (IntVal, IntVal, IntVal);

/// Gather every term of a normalized constraint that shares a coefficient,
/// Boolean or integer, into sum decisions, one per coefficient whose group has
/// at least `min` terms and leaves some other term in the constraint.
///
/// The terms are those of a normalized constraint: no offsets, and Boolean
/// terms with a positive scale, which is what [`LinearBoolView::new`] leaves.
/// A term that does carry an offset is left as it is. Coefficients are
/// grouped as signed values, so `c` and `-c` are two groups.
///
/// [`LinearBoolView::new`]: crate::views::LinearBoolView::new
pub(crate) fn equal_all(
	slv: &mut LoweringContext<'_>,
	terms: Vec<solver::View<IntVal>>,
	rhs: DoubleIntVal,
	min: usize,
) -> Collected {
	let entries: Vec<Option<Entry>> = terms
		.iter()
		.map(|t| match t.0 {
			IntView::Bool(bv) if bv.offset == 0 => Some((bv.scale.get(), 0, 1)),
			IntView::Linear(lv) if lv.offset == 0 => {
				let (min, max) = lv.var.bounds(slv);
				Some((lv.scale.get(), min, max))
			}
			_ => None,
		})
		.collect();
	let gatherable: Vec<Entry> = entries.iter().flatten().copied().collect();
	let coefficients = equal_all_coefficients(&gatherable, terms.len(), min);
	if coefficients.is_empty() {
		return Collected {
			definitions: Vec::new(),
			rhs,
			terms,
		};
	}

	let mut groups: BTreeMap<IntVal, (Vec<solver::View<IntVal>>, IntVal, IntVal)> = coefficients
		.iter()
		.map(|&c| (c, (Vec::new(), 0, 0)))
		.collect();
	let mut residual = Vec::with_capacity(terms.len());
	for (t, entry) in terms.into_iter().zip(entries) {
		let Some((coefficient, min, max)) = entry else {
			residual.push(t);
			continue;
		};
		let Some((group, group_min, group_max)) = groups.get_mut(&coefficient) else {
			residual.push(t);
			continue;
		};
		group.push(match t.0 {
			IntView::Bool(bv) => solver::View::<bool>::from(bv.var).into(),
			IntView::Linear(lv) => lv.var.into(),
			IntView::Const(_) => unreachable!("a constant is never gathered"),
		});
		// The sums were checked to fit an `IntVal` when the coefficient was
		// chosen.
		*group_min += min;
		*group_max += max;
	}
	let mut definitions = Vec::with_capacity(groups.len());
	for (coefficient, (group, group_min, group_max)) in groups {
		let sum = slv.new_int_decision(group_min..=group_max);
		residual.push(sum * NonZero::new(coefficient).expect("a coefficient is never zero"));
		definitions.push(Definition { terms: group, sum });
	}
	Collected {
		definitions,
		rhs,
		terms: residual,
	}
}

/// The coefficients whose group among the gatherable terms reaches `min`,
/// ascending, or nothing where gathering would not shorten the constraint.
///
/// `entries` are the gatherable terms of a constraint with `n_terms` terms in
/// all. A group that holds every term of the constraint is not gathered, since
/// the residual would only rename the sum. A group whose least or greatest sum
/// does not fit an `IntVal`, or whose bounds or coefficient-scaled bounds
/// would overflow when the definition is negated, is not gathered either.
fn equal_all_coefficients(entries: &[Entry], n_terms: usize, min: usize) -> Vec<IntVal> {
	let min = min.max(2);
	let mut by_coefficient: BTreeMap<IntVal, (usize, Option<IntVal>, Option<IntVal>, bool)> =
		BTreeMap::new();
	for &(coefficient, term_min, term_max) in entries {
		let (count, group_min, group_max, has_min_term) = by_coefficient
			.entry(coefficient)
			.or_insert((0, Some(0), Some(0), false));
		*count += 1;
		*has_min_term |= term_min == IntVal::MIN;
		*group_min = group_min.and_then(|m| m.checked_add(term_min));
		*group_max = group_max.and_then(|m| m.checked_add(term_max));
	}
	by_coefficient
		.into_iter()
		.filter(
			|&(coefficient, (count, group_min, group_max, has_min_term))| {
				count >= min
					&& count < n_terms
					&& !has_min_term
					&& match (group_min, group_max) {
						(Some(min), Some(max)) => {
							min != IntVal::MIN
								&& coefficient.checked_mul(min).is_some()
								&& coefficient.checked_mul(max).is_some()
						}
						_ => false,
					}
			},
		)
		.map(|(coefficient, _)| coefficient)
		.collect()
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
pub(crate) fn equal_bool(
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

	let mut groups: BTreeMap<IntVal, Vec<solver::View<IntVal>>> =
		coefficients.iter().map(|&c| (c, Vec::new())).collect();
	let mut residual = Vec::with_capacity(terms.len());
	for t in terms {
		match t.0 {
			IntView::Bool(bv) if bv.offset == 0 && groups.contains_key(&bv.scale.get()) => {
				groups
					.get_mut(&bv.scale.get())
					.expect("the group was created for this coefficient")
					.push(solver::View::<bool>::from(bv.var).into());
			}
			_ => residual.push(t),
		}
	}
	let mut definitions = Vec::with_capacity(groups.len());
	for (coefficient, lits) in groups {
		let bound = IntVal::try_from(lits.len()).expect("a term count fits an `IntVal`");
		let sum = slv.new_int_decision(0..=bound);
		residual.push(sum * NonZero::new(coefficient).expect("a coefficient is never zero"));
		definitions.push(Definition { terms: lits, sum });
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
fn equal_coefficients(scales: &[IntVal], ints: usize, min: usize) -> Vec<IntVal> {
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
		.filter(|&(coefficient, count)| {
			count >= min
				&& IntVal::try_from(count)
					.ok()
					.and_then(|count| coefficient.checked_mul(count))
					.is_some()
		})
		.map(|(coefficient, _)| coefficient)
		.collect()
}

impl Definition {
	/// The terms of the definitional equality `Σ terms − sum = 0`, in the form
	/// the lowering reads.
	pub(crate) fn terms(&self) -> Vec<solver::View<IntVal>> {
		self.terms.iter().copied().chain([-self.sum]).collect()
	}
}

#[cfg(test)]
mod tests {
	use itertools::Itertools;

	use crate::{
		IntVal,
		constraints::int_linear::collect::{equal_all_coefficients, equal_coefficients},
		lower::CollectTerms,
		model::{Model, deserialize::AnyView as ModelView},
		solver::{Solver, Status},
	};

	/// Boolean and integer terms count together, coefficients are grouped as
	/// signed values, and every group that reaches the minimum is gathered,
	/// ascending.
	#[test]
	fn test_equal_all_coefficients_groups_every_kind_of_term_by_signed_coefficient() {
		let entries = [(2, 0, 1), (-2, 0, 3), (2, 0, 3), (-2, 0, 1), (5, 0, 1)];
		assert_eq!(equal_all_coefficients(&entries, 5, 2), vec![-2, 2]);
		assert_eq!(equal_all_coefficients(&entries, 5, 3), Vec::<IntVal>::new());
		let mixed = [(3, 0, 1), (3, 0, 3), (3, -2, 2), (1, 0, 1)];
		assert_eq!(equal_all_coefficients(&mixed, 4, 3), vec![3]);
		// A minimum below two is read as two: one term is no group.
		assert_eq!(
			equal_all_coefficients(&[(2, 0, 1), (3, 0, 1), (3, 0, 4)], 3, 1),
			vec![3]
		);
	}

	/// A group that holds every term of the constraint would only rename the
	/// sum, and a group whose sum does not fit an `IntVal` cannot be a
	/// decision.
	#[test]
	fn test_equal_all_coefficients_refuses_the_whole_constraint_and_overflow() {
		assert_eq!(
			equal_all_coefficients(&[(3, 0, 1), (3, 0, 1), (3, 0, 3)], 3, 2),
			Vec::<IntVal>::new()
		);
		// The same group beside a term with an offset, which is not gatherable
		// but still a term of the constraint, is gathered.
		assert_eq!(
			equal_all_coefficients(&[(3, 0, 1), (3, 0, 1), (3, 0, 3)], 4, 2),
			vec![3]
		);
		let wide = [
			(2, IntVal::MIN / 2, IntVal::MAX / 2),
			(2, IntVal::MIN / 2, IntVal::MAX / 2),
			(2, -1, 1),
			(1, 0, 1),
		];
		assert_eq!(equal_all_coefficients(&wide, 4, 2), Vec::<IntVal>::new());
		// The group sum fits an IntVal but its scaled residual term does not:
		// 2 * (MIN / 2 - 1) and 2 * (MAX / 2 + 1) both overflow.
		let scaled_low = [(2, IntVal::MIN / 2 - 1, 1), (2, 0, 1), (1, 0, 1)];
		assert_eq!(
			equal_all_coefficients(&scaled_low, 3, 2),
			Vec::<IntVal>::new()
		);
		let scaled_high = [(2, 0, IntVal::MAX / 2 + 1), (2, 0, 1), (1, 0, 1)];
		assert_eq!(
			equal_all_coefficients(&scaled_high, 3, 2),
			Vec::<IntVal>::new()
		);
		let scaled_negative = [(-2, IntVal::MIN / 2 - 1, 1), (-2, 0, 1), (1, 0, 1)];
		assert_eq!(
			equal_all_coefficients(&scaled_negative, 3, 2),
			Vec::<IntVal>::new()
		);
		// Gathering negates the group terms and the sum when it lowers the
		// definition, so neither may reach IntVal::MIN.
		let min_term = [(2, IntVal::MIN, 0), (2, 0, 1), (1, 0, 1)];
		assert_eq!(
			equal_all_coefficients(&min_term, 3, 2),
			Vec::<IntVal>::new()
		);
		let min_sum = [(2, IntVal::MIN / 2, 0), (2, IntVal::MIN / 2, 0), (1, 0, 1)];
		assert_eq!(equal_all_coefficients(&min_sum, 3, 2), Vec::<IntVal>::new());
		assert_eq!(equal_all_coefficients(&[], 2, 2), Vec::<IntVal>::new());
	}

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
		// The count fits an IntVal but its scaled residual term does not.
		assert_eq!(
			equal_coefficients(&[IntVal::MAX, IntVal::MAX, 1], 1, 2),
			Vec::<IntVal>::new()
		);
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

	/// Every small weighted sum that holds a group of like terms, checked with
	/// the like terms gathered by each rule against the same constraint left
	/// as it is: once with the definitional equalities left to their
	/// propagators, and once with the counts among them stated into the sum
	/// decisions by the cardinality networks.
	///
	/// The Boolean coefficient patterns cover two groups, a group beside a
	/// stray term, a group of unit terms beside a scaled group, a group beside
	/// an integer term with and without a scale, and a plain count that the
	/// rewrite must leave alone. The integer patterns cover an integer group
	/// beside a Boolean one, a Boolean and an integer term sharing a
	/// coefficient, both signs of one coefficient, an integer group alone, and
	/// one coefficient over every term, which nothing may gather. Every
	/// comparator and every reification is taken over each.
	#[test]
	fn test_collect_terms_matches_propagators() {
		let solutions = |coefs: &[IntVal],
		                 ints: &[IntVal],
		                 cmp: usize,
		                 rhs: IntVal,
		                 reif: usize,
		                 collect: CollectTerms,
		                 count: bool| {
			let mut prb = Model::default();
			let lits = prb.new_bool_decisions(coefs.len());
			let mut vars = lits.iter().map(|&l| ModelView::from(l)).collect_vec();
			let mut sum = lits[0] * coefs[0] + lits[1] * coefs[1];
			for (&l, &c) in lits.iter().zip(coefs).skip(2) {
				sum += l * c;
			}
			for &scale in ints {
				let x = prb.new_int_decision(0..=2);
				vars.push(ModelView::from(x));
				sum += x * scale;
			}
			let r = (reif > 0).then(|| prb.new_bool_decision());
			if let Some(r) = r {
				vars.push(ModelView::from(r));
			}
			let lin = prb.linear(sum);
			let lin = match cmp {
				0 => lin.le(rhs),
				1 => lin.eq(rhs),
				_ => lin.ne(rhs),
			};
			let posted = match (reif, r) {
				(1, Some(r)) => lin.implied_by(r).post(),
				(_, Some(r)) => lin.reified_by(r).post(),
				(_, None) => lin.post(),
			};
			// A model the builder already refuses has no solutions to compare.
			if posted.is_err() {
				return None;
			}
			let Ok((mut slv, map)): Result<(Solver, _), _> = prb
				.lower()
				.encode_count(count)
				.collect_terms(collect)
				.collect_min(3)
				.to_solver()
			else {
				return None;
			};
			let vars = vars
				.into_iter()
				.map(|v| map.get_any(&mut slv, v))
				.collect_vec();
			let mut solns = Vec::new();
			let status = slv
				.solve()
				.all_solutions(vars.clone())
				.collect_solutions_in(vars, &mut solns)
				.satisfy();
			assert_eq!(status, Status::Complete);
			solns.sort();
			Some(solns)
		};
		let bool_patterns: [&[IntVal]; 5] = [
			&[2, 2, 2, 3, 3, 3],
			&[2, 2, 2, 1],
			&[1, 1, 1, 2, 2, 2],
			&[3, 3, 3, 3, 5],
			&[2, 2, 2, 2],
		];
		let int_patterns: [(&[IntVal], &[IntVal]); 5] = [
			(&[3, 2, 2, 2], &[3, 3]),
			(&[3, 3, 5], &[3]),
			(&[2, 5], &[2, -2, 2]),
			(&[2, 5], &[1, 1, 1]),
			(&[2, 2], &[2, 2]),
		];
		let patterns = bool_patterns
			.iter()
			.flat_map(|&coefs| [(coefs, &[][..]), (coefs, &[1][..]), (coefs, &[2][..])])
			.chain(int_patterns)
			.collect_vec();
		for (coefs, ints) in patterns {
			for cmp in 0..3 {
				for rhs in [2, 5, 8] {
					for reif in 0..3 {
						let plain =
							solutions(coefs, ints, cmp, rhs, reif, CollectTerms::Off, false);
						for collect in [CollectTerms::EqualBool, CollectTerms::EqualAll] {
							for count in [false, true] {
								assert_eq!(
									plain,
									solutions(coefs, ints, cmp, rhs, reif, collect, count),
									"coefs = {coefs:?}, ints = {ints:?}, cmp = {cmp}, rhs = {rhs}, reif = {reif}, collect = {collect:?}, count = {count}"
								);
							}
						}
					}
				}
			}
		}
	}
}
