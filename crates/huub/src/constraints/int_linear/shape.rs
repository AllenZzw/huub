//! The shape a normalized linear constraint takes, and the choice it leads
//! to: clauses in the SAT solver or a propagator.
//!
//! [`lower_normalized`] is the one place that reads the shape of a row and
//! dispatches it: the two special equalities first (the unique two-term row
//! and the injective ternary row, in [`unique`] and [`injective`]), then the
//! all-Boolean shapes that [`bool_shape`] names and the `encode` submodule
//! states as clauses, then the count of literals into a decision, and
//! everything else to the propagators.
//!
//! [`unique`]: crate::constraints::int_linear::unique
//! [`injective`]: crate::constraints::int_linear::injective

use std::iter;

use itertools::Itertools;

use crate::{
	IntVal,
	actions::IntDecisionActions,
	constraints::{
		NO_REASON,
		int_linear::{
			DoubleIntVal, LinComparator, LinearScheduling, census, encode,
			encode::encode_bool_count,
			injective,
			injective::{IntLinearInjectiveBounds, IntLinearInjectiveDomain, injective_ternary},
			le_bounds::post_less_eq,
			ne_value::{IntLinearNotEqImpValue, IntLinearNotEqValue},
			unique::{UniqueSolution, unique_two_term_solution},
		},
	},
	lower::{AtMostOneEncoding, EncodeLevel, InjectivePropagation, LoweringContext, LoweringError},
	solver,
	solver::{Decision, IntLitMeaning, view::integer::IntView},
};

/// The shape of an all-Boolean integer linear constraint.
///
/// Named for what the constraint *says* rather than for the machinery that
/// would realise it, so that an encoding can be chosen against the shape rather
/// than fall out of whichever code path is tried first.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BoolShape {
	/// `k = n - 1` under `=`: exactly one literal is false.
	AllButOne,
	/// `k = 0`: every literal is forced false.
	AllFalse,
	/// `k = n` under `=`: every literal is forced true.
	AllTrue,
	/// `k = 1` under `<=`: at most one literal is true.
	AtMostOne,
	/// `1 < k < n - 1`: a genuine cardinality constraint.
	Cardinality,
	/// `k = n - 1` under `<=`: the literals are not all true, which is one
	/// clause over their negations.
	Clause,
	/// `k = 1` under `=`: exactly one literal is true.
	ExactlyOne,
	/// A literal count the sum is forbidden to take, under `!=`.
	NotEqK,
	/// The scales differ, so the constraint weighs its literals rather than
	/// counting them.
	PseudoBoolean,
	/// Satisfied by every assignment of the literals.
	Trivial,
	/// Satisfied by no assignment of the literals.
	Unsatisfiable,
}

/// Classify an all-Boolean integer linear constraint by the shape of its terms.
///
/// Returns the shape and the literal count that names it, or [`None`] when a
/// term is not Boolean, so the constraint is a general integer one.
///
/// A Boolean term is `scaleᵢ·lᵢ + offsetᵢ` with every `scaleᵢ >= 1`, because
/// [`LinearBoolView::new`] normalises a non-positive scale by flipping the
/// literal. When the scales are all equal the constraint counts literals rather
/// than weighing them, and dividing through by that common scale leaves a bound
/// `k` that names the shape. When they differ there is no such `k`, and only
/// the right-hand side's position relative to the reachable range `[0, Σaᵢ]`
/// classifies the constraint; the returned bound is then `0` and carries no
/// meaning.
///
/// The right-hand side is taken as a [`DoubleIntVal`], which every
/// [`OverflowMode::Accumulator`] converts into, so that a constraint carrying a
/// value too large for a coefficient is still classified rather than declined.
/// Such a value can only lie outside the range the sum reaches, which settles
/// the constraint. The returned count is of the same width for that reason; it
/// lies in `0..=n`, and so fits an [`IntVal`], exactly for the shapes that name
/// a count.
pub(crate) fn bool_shape(
	comparator: LinComparator,
	rhs: DoubleIntVal,
	terms: &[solver::View<IntVal>],
) -> Option<(BoolShape, DoubleIntVal)> {
	let mut scale: Option<DoubleIntVal> = None;
	let mut equal_scales = true;
	let mut offset: DoubleIntVal = 0;
	// The extreme weights, and the value the sum reaches with every literal
	// true. Only the weighted case reads them, but taking them here keeps this
	// to a single pass over the terms.
	let mut min_scale = DoubleIntVal::MAX;
	let mut scale_sum: DoubleIntVal = 0;
	for v in terms {
		let IntView::Bool(bv) = v.0 else {
			return None;
		};
		// A term count is at most `isize::MAX`, so summing that many values of
		// [`IntVal`] width stays well inside the double width and needs no
		// checking. The right-hand side is the caller's, and is the one value
		// here whose magnitude the types do not bound.
		let s = DoubleIntVal::from(bv.scale.get());
		match scale {
			None => scale = Some(s),
			Some(first) if first != s => equal_scales = false,
			Some(_) => {}
		}
		min_scale = min_scale.min(s);
		scale_sum += s;
		offset += DoubleIntVal::from(bv.offset);
	}
	let scale = scale?;
	let rhs = rhs.checked_sub(offset)?;
	let n = terms.len() as DoubleIntVal;

	// A weighted sum has no count that names its bound, but the right-hand side
	// can still sit outside the range `[0, Σaᵢ]` that the sum reaches, or
	// exactly at one of its ends, and each of those positions settles the
	// constraint without one. Every weight is positive, so the ends are the
	// all-false and the all-true assignment.
	if !equal_scales {
		return Some((
			match comparator {
				LinComparator::LessEq if rhs < 0 => BoolShape::Unsatisfiable,
				LinComparator::Equal if !(0..=scale_sum).contains(&rhs) => BoolShape::Unsatisfiable,
				LinComparator::NotEqual if !(0..=scale_sum).contains(&rhs) => BoolShape::Trivial,
				LinComparator::LessEq if rhs >= scale_sum => BoolShape::Trivial,
				LinComparator::Equal if rhs == scale_sum => BoolShape::AllTrue,
				LinComparator::LessEq if rhs < min_scale => BoolShape::AllFalse,
				LinComparator::Equal if rhs == 0 => BoolShape::AllFalse,
				_ => BoolShape::PseudoBoolean,
			},
			0,
		));
	}

	// The left-hand side only takes multiples of `scale`, so a right-hand side
	// that is not one cannot be met at all.
	if comparator != LinComparator::LessEq && rhs.rem_euclid(scale) != 0 {
		return Some((
			match comparator {
				LinComparator::Equal => BoolShape::Unsatisfiable,
				_ => BoolShape::Trivial,
			},
			0,
		));
	}
	let k = rhs.div_euclid(scale);

	if comparator == LinComparator::Equal {
		return Some(if !(0..=n).contains(&k) {
			(BoolShape::Unsatisfiable, k)
		} else if k == 0 {
			(BoolShape::AllFalse, k)
		} else if k == n {
			(BoolShape::AllTrue, k)
		} else if k == 1 {
			(BoolShape::ExactlyOne, k)
		} else if k == n - 1 {
			(BoolShape::AllButOne, k)
		} else {
			// A count strictly between the extremes, which needs both bounds
			// rather than the single clause the ends collapse to.
			(BoolShape::Cardinality, k)
		});
	}

	if comparator == LinComparator::NotEqual {
		// A count the sum cannot reach forbids nothing.
		return Some(if !(0..=n).contains(&k) {
			(BoolShape::Trivial, k)
		} else {
			(BoolShape::NotEqK, k)
		});
	}

	// `Σ(scale·l) <= rhs` is `Σl <= ⌊rhs/scale⌋`: the left-hand side only takes
	// multiples of `scale`, so the floor loses nothing.
	Some(if k < 0 {
		(BoolShape::Unsatisfiable, k)
	} else if k >= n {
		(BoolShape::Trivial, k)
	} else if k == 0 {
		(BoolShape::AllFalse, k)
	} else if k == n - 1 {
		(BoolShape::Clause, k)
	} else if k == 1 {
		(BoolShape::AtMostOne, k)
	} else {
		(BoolShape::Cardinality, k)
	})
}

/// A Boolean count and the integer term it is stated against, as
/// `count(lits) + term ⋈ rhs`.
///
/// Returns [`None`] unless the constraint has at least two Boolean terms of
/// unit scale, exactly one integer term, and a comparator this shape is stated
/// with. A Boolean scale is always positive, so a unit scale is the whole of
/// what makes the sum a count: the literals then step it by one, which is the
/// step an order literal on the integer term can follow. A wider scale steps
/// the sum past values the term may still take, and no order literal names
/// that.
///
/// The Boolean offsets are folded into the returned right-hand side. The
/// integer term's own scale and offset are left alone, because every reader
/// below goes through its view, where an order literal names a value of the
/// term rather than of the decision beneath it.
fn bool_count_shape(
	terms: &[solver::View<IntVal>],
	comparator: LinComparator,
	rhs: DoubleIntVal,
) -> Option<(Vec<solver::View<bool>>, solver::View<IntVal>, DoubleIntVal)> {
	// A disequality names no bound to refuse, so the count cannot be read off a
	// network at all, and the shape is not this one.
	if comparator == LinComparator::NotEqual {
		return None;
	}
	let mut lits = Vec::with_capacity(terms.len());
	let mut count_rhs = rhs;
	let mut term = None;
	for t in terms {
		match t.0 {
			IntView::Bool(bv) => {
				if bv.scale.get() != 1 {
					return None;
				}
				count_rhs -= DoubleIntVal::from(bv.offset);
				lits.push(bv.var.into());
			}
			// A second integer term leaves the count no single value to name.
			IntView::Linear(_) => {
				if term.replace(*t).is_some() {
					return None;
				}
			}
			// A constant is folded into the right-hand side during
			// simplification, and one reaching here is not a term to count.
			IntView::Const(_) => return None,
		}
	}
	// A single literal is the difference-logic shape, which has its own arm.
	(lits.len() >= 2).then_some(())?;
	Some((lits, term?, count_rhs))
}

/// The literals of an all-Boolean constraint, in the order of its terms.
///
/// Only the shape's own literal is taken, because the scale and the offset that
/// [`bool_shape`] divided and folded away are what leave a shape stated in
/// terms of the literals alone.
fn bool_lits(terms: &[solver::View<IntVal>]) -> Vec<solver::View<bool>> {
	terms
		.iter()
		.map(|v| match v.0 {
			IntView::Bool(bv) => bv.var.into(),
			_ => unreachable!("`bool_shape` returns `None` unless every term is Boolean"),
		})
		.collect()
}

/// The weighted literals of an all-Boolean constraint, in the order of its
/// terms, and `rhs` with their offsets folded into it.
///
/// A weighted shape is the one case [`bool_shape`] classifies without naming a
/// bound, because no count names one, so the weights and the fold of the
/// offsets that it performed have to be taken from the terms again here.
fn bool_weights(
	terms: &[solver::View<IntVal>],
	rhs: DoubleIntVal,
) -> (Vec<(solver::View<bool>, DoubleIntVal)>, DoubleIntVal) {
	let mut offset = 0;
	let weighted = terms
		.iter()
		.map(|v| match v.0 {
			IntView::Bool(bv) => {
				offset += DoubleIntVal::from(bv.offset);
				(bv.var.into(), DoubleIntVal::from(bv.scale.get()))
			}
			_ => unreachable!("`bool_shape` returns `None` unless every term is Boolean"),
		})
		.collect();
	(weighted, rhs - offset)
}

/// The coefficient a term carries, or [`None`] when it is a constant.
pub(crate) fn term_scale(t: &solver::View<IntVal>) -> Option<IntVal> {
	match t.0 {
		IntView::Const(_) => None,
		IntView::Bool(v) => Some(v.scale.get()),
		IntView::Linear(v) => Some(v.scale.get()),
	}
}

/// Lower a normalized linear constraint over solver views: classify its shape,
/// encode it where the level admits, and post the propagators otherwise.
///
/// The terms carry no offset and no common divisor, which
/// [`IntLinear::normalize`] has folded into `rhs`, so that the shapes can be
/// read off the coefficients. `r` and `full_reif` are the reification literal
/// and whether it asks for the converse direction as well.
///
/// [`IntLinear::normalize`]: IntLinear
pub(crate) fn lower_normalized(
	slv: &mut LoweringContext<'_>,
	terms: Vec<solver::View<IntVal>>,
	comparator: LinComparator,
	rhs: DoubleIntVal,
	r: Option<solver::View<bool>>,
	full_reif: bool,
	scheduling: LinearScheduling,
) -> Result<(), LoweringError> {
	let reified = r.map(|_| full_reif);

	// The shape of the constraint, asked for in the order that an encoding
	// would have to be chosen in, so that each arm is the place its encoding
	// will hang off. Every constraint takes exactly one arm; the arms that
	// carry no encoding yet fall through to the propagators below.
	if let Some(solution) = unique_two_term_solution(slv, &terms, comparator, rhs) {
		// The domains admit at most one solution, so the constraint states a
		// conjunction of two equality literals rather than a sum, and a handful
		// of clauses says all of it.
		census::record(
			slv,
			comparator,
			reified,
			&terms,
			match comparator {
				LinComparator::Equal => "unique-eq",
				LinComparator::NotEqual => "unique-ne",
				_ => unreachable!("a unique solution is only sought for `=` and `!=`"),
			},
			None,
		);
		// The equality literals are only asked for once the level admits
		// this shape, because asking for one creates it in the solver.
		if slv.encode_level() >= EncodeLevel::UniqueTwoTerm {
			let assignment = match solution {
				UniqueSolution::Assignment(vals) => Some([
					terms[0].lit(slv, IntLitMeaning::Eq(vals[0])),
					terms[1].lit(slv, IntLitMeaning::Eq(vals[1])),
				]),
				UniqueSolution::Unsatisfiable => None,
			};
			return if comparator == LinComparator::Equal {
				match (assignment, r) {
					(Some([e0, e1]), None) => {
						slv.add_clause([e0])?;
						slv.add_clause([e1])
					}
					(Some([e0, e1]), Some(r)) => {
						slv.add_clause([!r, e0])?;
						slv.add_clause([!r, e1])?;
						if full_reif {
							slv.add_clause([!e0, !e1, r])
						} else {
							Ok(())
						}
					}
					(None, None) => Err(slv.declare_conflict(NO_REASON).into()),
					(None, Some(r)) => slv.add_clause([!r]),
				}
			} else {
				match (assignment, r) {
					(Some([e0, e1]), None) => slv.add_clause([!e0, !e1]),
					(Some([e0, e1]), Some(r)) => {
						slv.add_clause([!r, !e0, !e1])?;
						if full_reif {
							slv.add_clause([r, e0])?;
							slv.add_clause([r, e1])
						} else {
							Ok(())
						}
					}
					(None, None) => Ok(()),
					(None, Some(r)) => {
						if full_reif {
							slv.add_clause([r])
						} else {
							Ok(())
						}
					}
				}
			};
		}
	} else if let Some((injective, roles)) = injective_ternary(slv, &terms, comparator) {
		census::record(
			slv,
			comparator,
			reified,
			&terms,
			"injective-ternary",
			Some(injective),
		);
		// The treatment asked for takes the row when it is not reified; a row
		// it refuses falls through to the bounds propagators like every other
		// one.
		if r.is_none() {
			let taken = match slv.injective() {
				InjectivePropagation::Bounds => false,
				InjectivePropagation::TernaryBounds => {
					IntLinearInjectiveBounds::post_terms(slv, &terms, roles, rhs)
				}
				InjectivePropagation::Domain => {
					IntLinearInjectiveDomain::post_terms(slv, &terms, roles, rhs)
				}
				InjectivePropagation::Clauses => {
					injective::encode_injective(slv, &terms, roles, rhs)?
				}
			};
			if taken {
				return Ok(());
			}
		}
	} else if let Some((shape, k)) = bool_shape(comparator, rhs, &terms) {
		let encoding = slv.encode_level() >= EncodeLevel::Clause;
		let one_of = slv.encode_level() >= EncodeLevel::AtMostOne;
		let amo = slv.encode_amo();
		let reif = encode::Reified::new(r, full_reif);
		match shape {
			BoolShape::AllFalse => {
				census::record(slv, comparator, reified, &terms, "bool-allfalse", None);
				if encoding {
					let lits = bool_lits(&terms);
					return encode::conjunction(slv, lits.iter().map(|&l| !l), reif);
				}
			}
			BoolShape::AllTrue => {
				census::record(slv, comparator, reified, &terms, "bool-alltrue", None);
				if encoding {
					let lits = bool_lits(&terms);
					return encode::conjunction(slv, lits.iter().copied(), reif);
				}
			}
			BoolShape::Trivial => {
				census::record(slv, comparator, reified, &terms, "bool-trivial", None);
				if encoding {
					return encode::conjunction(slv, iter::empty(), reif);
				}
			}
			BoolShape::Unsatisfiable => {
				census::record(slv, comparator, reified, &terms, "bool-unsat", None);
				if encoding {
					return encode::disjunction(slv, iter::empty(), reif);
				}
			}
			BoolShape::AllButOne => {
				census::record(slv, comparator, reified, &terms, "bool-allbutone", None);
				if one_of
					&& let Some(fwd) = reif.forward()
					&& one_of_admitted(slv, terms.len(), amo, true)
				{
					let lits = bool_lits(&terms).into_iter().map(|l| !l).collect_vec();
					return encode::exactly_one(slv, &lits, amo, fwd);
				}
			}
			BoolShape::ExactlyOne => {
				census::record(slv, comparator, reified, &terms, "bool-exactly-one", None);
				if encoding {
					let lits = bool_lits(&terms);
					match (lits.as_slice(), reif.forward()) {
						(&[a, b], _) => return encode::xor(slv, a, b, reif),
						(_, Some(fwd)) if one_of && one_of_admitted(slv, lits.len(), amo, true) => {
							return encode::exactly_one(slv, &lits, amo, fwd);
						}
						_ => {}
					}
				}
			}
			BoolShape::AtMostOne => {
				census::record(slv, comparator, reified, &terms, "bool-atmostone", None);
				if one_of
					&& let Some(fwd) = reif.forward()
					&& one_of_admitted(slv, terms.len(), amo, false)
				{
					let lits = bool_lits(&terms);
					return encode::at_most_one(slv, &lits, amo, fwd);
				}
			}
			BoolShape::Clause => {
				census::record(slv, comparator, reified, &terms, "bool-clause", None);
				if encoding {
					let lits = bool_lits(&terms);
					return encode::disjunction(slv, lits.iter().map(|&l| !l), reif);
				}
			}
			BoolShape::NotEqK => {
				census::record(slv, comparator, reified, &terms, "bool-not-exactly-k", None);
				if encoding {
					let lits = bool_lits(&terms);
					match (lits.as_slice(), k) {
						(&[a, b], 0) => return encode::disjunction(slv, [a, b], reif),
						(&[a, b], 1) => return encode::xnor(slv, a, b, reif),
						(&[a, b], 2) => return encode::disjunction(slv, [!a, !b], reif),
						_ => {}
					}
				}
			}
			BoolShape::Cardinality => {
				census::record(slv, comparator, reified, &terms, "bool-cardinality", None);
				let n = terms.len();
				let equality = comparator == LinComparator::Equal;
				// An equality is two networks, one over the literals and one
				// over their negations, and is priced as both.
				let clauses = |k: usize| {
					encode::at_most_k_clauses(n, k)
						+ if equality {
							encode::at_most_k_clauses(n, n - k)
						} else {
							0
						}
				};
				if slv.encode_level() >= EncodeLevel::Cardinality
					&& let Some(fwd) = reif.forward()
					&& let Ok(k) = usize::try_from(k)
					&& encode::row_admitted(slv, n, encode::wide(k), encode::wide(n), || clauses(k))
				{
					let lits = bool_lits(&terms);
					if equality {
						let rest = lits.iter().map(|&l| !l).collect_vec();
						encode::at_most_k(slv, &rest, n - k, fwd)?;
					}
					return encode::at_most_k(slv, &lits, k, fwd);
				}
			}
			BoolShape::PseudoBoolean => {
				census::record(slv, comparator, reified, &terms, "bool-pseudoboolean", None);
				if slv.encode_level() >= EncodeLevel::PseudoBoolean
					&& let Some(fwd) = reif.forward()
					&& comparator != LinComparator::NotEqual
				{
					let (weighted, bound) = bool_weights(&terms, rhs);
					let pb = slv.encode_pb();
					let equality = comparator == LinComparator::Equal;
					let total: DoubleIntVal = weighted.iter().map(|&(_, w)| w).sum();
					// An equality is two totalizers, one over the literals and
					// one over their negations, and is priced as both.
					let clauses = || {
						let weights = weighted.iter().map(|&(_, w)| w).collect_vec();
						encode::at_most_weighted_clauses(&weights, bound, pb)
							+ if equality {
								encode::at_most_weighted_clauses(&weights, total - bound, pb)
							} else {
								0
							}
					};
					if encode::row_admitted(slv, weighted.len(), bound, total, clauses) {
						if equality {
							let rest = weighted.iter().map(|&(l, w)| (!l, w)).collect_vec();
							encode::at_most_weighted(slv, &rest, total - bound, pb, fwd)?;
						}
						return encode::at_most_weighted(slv, &weighted, bound, pb, fwd);
					}
				}
			}
		};
	} else if let Some((lits, term, count_rhs)) = bool_count_shape(&terms, comparator, rhs) {
		census::record(slv, comparator, reified, &terms, "bool-count-int", None);
		// A bound that is a decision rather than a constant is its own switch
		// rather than a level of the ladder: it is the shape that gathering
		// like Boolean terms creates, so it is measured beside that rewrite,
		// and reading a network in both directions is its own encoding. A
		// fully reified constraint is still left to the propagators, as it is
		// for every other counting shape.
		if slv.encode_count()
			&& let Some(fwd) = encode::Reified::new(r, full_reif).forward()
			&& encode_bool_count(
				slv,
				&lits,
				term,
				count_rhs,
				comparator == LinComparator::Equal,
				fwd,
			)? {
			return Ok(());
		}
	} else if let [t0, t1] = terms.as_slice()
		&& let (Some(s0), Some(s1)) = (term_scale(t0), term_scale(t1))
		&& s0.abs() == 1
		&& s1.abs() == 1
		&& s0 != s1
	{
		census::record(slv, comparator, reified, &terms, "difference-logic", None);
	} else {
		census::record(slv, comparator, reified, &terms, "others", None);
	}

	let negate_terms = |terms: &[solver::View<IntVal>]| terms.iter().map(|&v| -v).collect_vec();

	let sched = scheduling;
	match (comparator, r) {
		(LinComparator::Equal, None) => {
			// coeffs * vars >= c <=> -coeffs * vars <= -c
			post_less_eq(slv, negate_terms(&terms), -rhs, None, sched);
			// coeffs * vars <= c
			post_less_eq(slv, terms, rhs, None, sched);
		}
		(LinComparator::Equal, Some(r)) => {
			if full_reif {
				IntLinearNotEqImpValue::<_, _, Decision<bool>>::post(slv, terms.clone(), rhs, !r);
			}
			post_less_eq(slv, negate_terms(&terms), -rhs, Some(r), sched);
			post_less_eq(slv, terms, rhs, Some(r), sched);
		}
		(LinComparator::LessEq, None) => {
			post_less_eq(slv, terms, rhs, None, sched);
		}
		(LinComparator::LessEq, Some(r)) => {
			if full_reif {
				post_less_eq(slv, negate_terms(&terms), -(rhs + 1), Some(!r), sched);
			}
			post_less_eq(slv, terms, rhs, Some(r), sched);
		}
		(LinComparator::NotEqual, None) => {
			IntLinearNotEqValue::post(slv, terms, rhs);
		}
		(LinComparator::NotEqual, Some(r)) => {
			if full_reif {
				post_less_eq(slv, terms.clone(), rhs, Some(!r), sched);
				post_less_eq(slv, negate_terms(&terms), -rhs, Some(!r), sched);
			}
			IntLinearNotEqImpValue::<_, _, Decision<bool>>::post(slv, terms, rhs, r);
		}
	}
	Ok(())
}

/// Whether the per-row limits admit encoding an at-most-one or exactly-one
/// constraint over `n` literals with `amo`; the bound such a constraint counts
/// to is one.
fn one_of_admitted(
	slv: &LoweringContext<'_>,
	n: usize,
	amo: AtMostOneEncoding,
	exactly: bool,
) -> bool {
	encode::row_admitted(slv, n, 1, encode::wide(n), || {
		encode::amo_clauses(n, amo, exactly)
	})
}

#[cfg(test)]
mod tests {
	use crate::{
		constraints::int_linear::{
			LinComparator,
			shape::{BoolShape, bool_shape},
		},
		solver,
		solver::view::integer::IntView,
		tests::lit,
	};

	#[test]
	fn test_bool_shape_declines_integer_terms() {
		let terms = [lit(1, 1), solver::View(IntView::Const(3))];
		assert_eq!(bool_shape(LinComparator::LessEq, 1, &terms), None);
	}

	#[test]
	fn test_bool_shape_equal_scales() {
		use LinComparator::{Equal, LessEq, NotEqual};
		let three = [lit(1, 1), lit(1, 2), lit(1, 3)];

		// `<=` names the shape by the count it bounds.
		assert_eq!(
			bool_shape(LessEq, -1, &three),
			Some((BoolShape::Unsatisfiable, -1))
		);
		assert_eq!(
			bool_shape(LessEq, 0, &three),
			Some((BoolShape::AllFalse, 0))
		);
		assert_eq!(
			bool_shape(LessEq, 1, &three),
			Some((BoolShape::AtMostOne, 1))
		);
		assert_eq!(bool_shape(LessEq, 2, &three), Some((BoolShape::Clause, 2)));
		assert_eq!(bool_shape(LessEq, 3, &three), Some((BoolShape::Trivial, 3)));

		// `=` pins the count exactly.
		assert_eq!(bool_shape(Equal, 0, &three), Some((BoolShape::AllFalse, 0)));
		assert_eq!(
			bool_shape(Equal, 1, &three),
			Some((BoolShape::ExactlyOne, 1))
		);
		assert_eq!(
			bool_shape(Equal, 2, &three),
			Some((BoolShape::AllButOne, 2))
		);
		assert_eq!(bool_shape(Equal, 3, &three), Some((BoolShape::AllTrue, 3)));
		assert_eq!(
			bool_shape(Equal, 4, &three),
			Some((BoolShape::Unsatisfiable, 4))
		);

		// A count strictly between the extremes is a cardinality constraint,
		// which neither collapses to a clause nor fixes every literal.
		let four = [lit(1, 1), lit(1, 2), lit(1, 3), lit(1, 4)];
		assert_eq!(
			bool_shape(Equal, 2, &four),
			Some((BoolShape::Cardinality, 2))
		);
		assert_eq!(
			bool_shape(LessEq, 2, &four),
			Some((BoolShape::Cardinality, 2))
		);

		// A disequality forbids one count, unless the sum cannot reach it.
		assert_eq!(
			bool_shape(NotEqual, 2, &three),
			Some((BoolShape::NotEqK, 2))
		);
		assert_eq!(
			bool_shape(NotEqual, 4, &three),
			Some((BoolShape::Trivial, 4))
		);

		// The sum only takes multiples of the common scale.
		let scaled = [lit(2, 1), lit(2, 2)];
		assert_eq!(
			bool_shape(Equal, 3, &scaled),
			Some((BoolShape::Unsatisfiable, 0))
		);
		assert_eq!(
			bool_shape(NotEqual, 3, &scaled),
			Some((BoolShape::Trivial, 0))
		);
		assert_eq!(
			bool_shape(Equal, 2, &scaled),
			Some((BoolShape::ExactlyOne, 1))
		);
	}

	#[test]
	fn test_bool_shape_weighted() {
		use LinComparator::{Equal, LessEq};
		// Weights `1, 2, 4` reach `[0, 7]`.
		let terms = [lit(1, 1), lit(2, 2), lit(4, 3)];

		assert_eq!(
			bool_shape(LessEq, -1, &terms),
			Some((BoolShape::Unsatisfiable, 0))
		);
		assert_eq!(
			bool_shape(LessEq, 0, &terms),
			Some((BoolShape::AllFalse, 0))
		);
		assert_eq!(bool_shape(LessEq, 7, &terms), Some((BoolShape::Trivial, 0)));
		assert_eq!(bool_shape(Equal, 7, &terms), Some((BoolShape::AllTrue, 0)));
		assert_eq!(bool_shape(Equal, 0, &terms), Some((BoolShape::AllFalse, 0)));
		assert_eq!(
			bool_shape(Equal, 8, &terms),
			Some((BoolShape::Unsatisfiable, 0))
		);
		// Everything between the ends weighs its literals.
		assert_eq!(
			bool_shape(LessEq, 3, &terms),
			Some((BoolShape::PseudoBoolean, 0))
		);
		assert_eq!(
			bool_shape(Equal, 3, &terms),
			Some((BoolShape::PseudoBoolean, 0))
		);
	}
}
