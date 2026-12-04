//! The shape a normalized linear constraint takes, and the choice it leads
//! to: clauses in the SAT solver or a propagator.
//!
//! [`classify`] reads the shape of a row once, as a [`LinearShape`], in the
//! order the special cases must be caught in: the two special equalities first
//! (the unique two-term row and the injective ternary row, in [`unique`] and
//! [`injective`]), then the all-Boolean shapes that [`bool_shape`] names and
//! the `encode` submodule states as clauses, then the count of literals into a
//! decision, and everything else. [`lower_normalized`] records the shape in
//! the census, offers the row to the one arm that encodes that shape, then a
//! plain Boolean row to the pseudo-Boolean engine when the lowering is
//! configured with it, and posts the propagators when both decline it.
//!
//! [`unique`]: crate::constraints::int_linear::unique
//! [`injective`]: crate::constraints::int_linear::injective

use itertools::Itertools;

use crate::{
	IntVal,
	constraints::int_linear::{
		DoubleIntVal, LinComparator, LinearExplanation, LinearPropagation, LoweringMode,
		PseudoBooleanEngine, PseudoBooleanPropagator, census,
		encode::{Reified, encode_bool_count, encode_bool_shape},
		injective::{InjectiveRoles, injective_ternary, lower_injective},
		le_bounds::post_less_eq,
		ne_value::{IntLinearNotEqImpValue, IntLinearNotEqValue},
		split,
		unique::{UniqueSolution, encode_unique, unique_two_term_solution},
	},
	lower::{LoweringContext, LoweringError},
	solver,
	solver::{Decision, view::integer::IntView},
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

/// The shape a normalized linear constraint is lowered as.
///
/// Every row takes exactly one shape, which is the arm the census counts it
/// under and the one encoder it is offered to, so that a row an encoder
/// declines cannot be offered to a second one, nor counted twice.
#[derive(Debug)]
enum LinearShape {
	/// Every term is Boolean and the bound is a constant.
	Bool {
		/// The shape that [`bool_shape`] names.
		shape: BoolShape,
		/// The literal count the shape is named by.
		k: DoubleIntVal,
	},
	/// Every term but one is a literal of weight one, and the remaining term
	/// is the bound.
	BoolCount {
		/// The literals, in the order of their terms.
		lits: Vec<solver::View<bool>>,
		/// The term that is the bound.
		term: solver::View<IntVal>,
		/// The right-hand side with the literals' offsets folded into it.
		rhs: DoubleIntVal,
	},
	/// Two terms of unit coefficient and opposite sign.
	DifferenceLogic,
	/// `xy = d·x + y`.
	InjectiveTernary {
		/// The description of the row that the census reports.
		injective: census::Injective,
		/// The part each term plays.
		roles: InjectiveRoles,
	},
	/// None of the shapes above.
	Other,
	/// A two-term `=` or `!=` whose domains admit at most one solution.
	UniqueTwoTerm(UniqueSolution),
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

/// The coefficient a term carries, or [`None`] when it is a constant.
fn term_scale(t: &solver::View<IntVal>) -> Option<IntVal> {
	match t.0 {
		IntView::Const(_) => None,
		IntView::Bool(v) => Some(v.scale.get()),
		IntView::Linear(v) => Some(v.scale.get()),
	}
}

/// The shape of a normalized row, asked for in the order that the special
/// cases must be caught in: a two-term equality with one solution is also a
/// Boolean shape when its terms are literals, and the injective row is a
/// three-term equality like any other, so the narrower shape is asked for
/// first.
fn classify(
	slv: &LoweringContext<'_>,
	terms: &[solver::View<IntVal>],
	comparator: LinComparator,
	rhs: DoubleIntVal,
) -> LinearShape {
	if let Some(solution) = unique_two_term_solution(slv, terms, comparator, rhs) {
		return LinearShape::UniqueTwoTerm(solution);
	}
	if let Some((injective, roles)) = injective_ternary(slv, terms, comparator) {
		return LinearShape::InjectiveTernary { injective, roles };
	}
	if let Some((shape, k)) = bool_shape(comparator, rhs, terms) {
		return LinearShape::Bool { shape, k };
	}
	if let Some((lits, term, rhs)) = bool_count_shape(terms, comparator, rhs) {
		return LinearShape::BoolCount { lits, term, rhs };
	}
	if let [t0, t1] = terms
		&& let (Some(s0), Some(s1)) = (term_scale(t0), term_scale(t1))
		&& s0.abs() == 1
		&& s1.abs() == 1
		&& s0 != s1
	{
		LinearShape::DifferenceLogic
	} else {
		LinearShape::Other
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
/// When [`LoweringMode::split_fallback`] is set, a row that neither its
/// shape's encoder nor the pseudo-Boolean engine took is split before its
/// propagators are posted. The resulting definitions and final row are
/// lowered with splitting disabled, so the rewrite cannot run twice on the
/// same row.
///
/// [`IntLinear::normalize`]: IntLinear
pub(crate) fn lower_normalized(
	slv: &mut LoweringContext<'_>,
	terms: Vec<solver::View<IntVal>>,
	comparator: LinComparator,
	rhs: DoubleIntVal,
	r: Option<solver::View<bool>>,
	full_reif: bool,
	mode: LoweringMode,
) -> Result<(), LoweringError> {
	let shape = classify(slv, &terms, comparator, rhs);
	let injective = match &shape {
		LinearShape::InjectiveTernary { injective, .. } => Some(*injective),
		_ => None,
	};
	census::record(
		slv,
		comparator,
		r.map(|_| full_reif),
		&terms,
		shape.arm(comparator),
		injective,
	);

	// Each arm states the row as clauses, or as the propagator of its own,
	// when the level and the limits admit it, and reports whether it did. A
	// row its arm declines is posted as propagators like any other, except a
	// plain Boolean row, which is offered to the pseudo-Boolean engine first.
	let reif = Reified::new(r, full_reif);
	let taken = match shape {
		LinearShape::Bool { shape, k } => {
			encode_bool_shape(slv, &terms, shape, k, comparator, rhs, reif)?
				|| offer_to_pb_engine(
					slv,
					&terms,
					shape,
					comparator,
					rhs,
					r.is_some(),
					mode.propagation.explanation,
				)
		}
		LinearShape::BoolCount { lits, term, rhs } => {
			encode_bool_count(slv, &lits, term, rhs, comparator, reif)?
		}
		LinearShape::DifferenceLogic | LinearShape::Other => false,
		LinearShape::InjectiveTernary { roles, .. } => lower_injective(slv, &terms, roles, rhs, r)?,
		LinearShape::UniqueTwoTerm(solution) => {
			encode_unique(slv, &terms, comparator, solution, r, full_reif)?
		}
	};
	if taken {
		return Ok(());
	}
	if mode.split_fallback
		&& let Some(limit) = slv.split_long_linear()
		&& let Some(chain) = split::Split::new(slv, &terms, comparator, rhs, limit)
	{
		let nested = LoweringMode {
			propagation: mode.propagation,
			split_fallback: false,
		};
		census::with_origin("split-fallback-definition", || {
			for definition in &chain.definitions {
				lower_normalized(
					slv,
					definition.terms(),
					LinComparator::Equal,
					0,
					None,
					false,
					nested,
				)?;
			}
			Ok::<_, LoweringError>(())
		})?;
		return census::with_origin("split-fallback-residual", || {
			lower_normalized(
				slv,
				chain.terms,
				comparator,
				chain.rhs,
				r,
				full_reif,
				nested,
			)
		});
	}
	post_propagators(slv, terms, comparator, rhs, r, full_reif, mode.propagation);
	Ok(())
}

/// Offer a Boolean row of shape `shape` to the pseudo-Boolean engine, and
/// report whether it took it.
///
/// The engine holds the plain rows of the shapes that need search, under `<=`
/// and `=`, when the lowering is configured with it rather than with the
/// bounds propagator. A reified row, a `!=` row, and a shape that is settled
/// without search stay with their propagators, as does a row whose normal
/// form the engine refuses because it repeats a variable or leaves the range
/// of a coefficient.
fn offer_to_pb_engine(
	slv: &mut LoweringContext<'_>,
	terms: &[solver::View<IntVal>],
	shape: BoolShape,
	comparator: LinComparator,
	rhs: DoubleIntVal,
	reified: bool,
	explanation: LinearExplanation,
) -> bool {
	if slv.pb_propagator() == PseudoBooleanPropagator::Bounds
		|| reified
		|| comparator == LinComparator::NotEqual
		|| !matches!(
			shape,
			BoolShape::AtMostOne
				| BoolShape::ExactlyOne
				| BoolShape::AllButOne
				| BoolShape::Cardinality
				| BoolShape::PseudoBoolean
		) {
		return false;
	}
	let Some((row, k)) = PseudoBooleanEngine::normal_form(terms, rhs) else {
		return false;
	};
	slv.pb_row(&row, k, comparator, explanation);
	true
}

/// Post the propagators that enforce a normalized row, as its comparator and
/// its reification ask for, scheduled and explained as `propagation` says.
fn post_propagators(
	slv: &mut LoweringContext<'_>,
	terms: Vec<solver::View<IntVal>>,
	comparator: LinComparator,
	rhs: DoubleIntVal,
	r: Option<solver::View<bool>>,
	full_reif: bool,
	propagation: LinearPropagation,
) {
	let negate_terms = |terms: &[solver::View<IntVal>]| terms.iter().map(|&v| -v).collect_vec();
	match (comparator, r) {
		(LinComparator::Equal, None) => {
			// coeffs * vars >= c <=> -coeffs * vars <= -c
			post_less_eq(slv, negate_terms(&terms), -rhs, None, propagation);
			// coeffs * vars <= c
			post_less_eq(slv, terms, rhs, None, propagation);
		}
		(LinComparator::Equal, Some(r)) => {
			if full_reif {
				IntLinearNotEqImpValue::<_, _, Decision<bool>>::post(slv, terms.clone(), rhs, !r);
			}
			post_less_eq(slv, negate_terms(&terms), -rhs, Some(r), propagation);
			post_less_eq(slv, terms, rhs, Some(r), propagation);
		}
		(LinComparator::LessEq, None) => {
			post_less_eq(slv, terms, rhs, None, propagation);
		}
		(LinComparator::LessEq, Some(r)) => {
			if full_reif {
				post_less_eq(slv, negate_terms(&terms), -(rhs + 1), Some(!r), propagation);
			}
			post_less_eq(slv, terms, rhs, Some(r), propagation);
		}
		(LinComparator::NotEqual, None) => {
			IntLinearNotEqValue::post(slv, terms, rhs);
		}
		(LinComparator::NotEqual, Some(r)) => {
			if full_reif {
				post_less_eq(slv, terms.clone(), rhs, Some(!r), propagation);
				post_less_eq(slv, negate_terms(&terms), -rhs, Some(!r), propagation);
			}
			IntLinearNotEqImpValue::<_, _, Decision<bool>>::post(slv, terms, rhs, r);
		}
	}
}

impl BoolShape {
	/// The name the census counts the shape under.
	fn arm(self) -> &'static str {
		match self {
			BoolShape::AllButOne => "bool-allbutone",
			BoolShape::AllFalse => "bool-allfalse",
			BoolShape::AllTrue => "bool-alltrue",
			BoolShape::AtMostOne => "bool-atmostone",
			BoolShape::Cardinality => "bool-cardinality",
			BoolShape::Clause => "bool-clause",
			BoolShape::ExactlyOne => "bool-exactly-one",
			BoolShape::NotEqK => "bool-not-exactly-k",
			BoolShape::PseudoBoolean => "bool-pseudoboolean",
			BoolShape::Trivial => "bool-trivial",
			BoolShape::Unsatisfiable => "bool-unsat",
		}
	}
}

impl LinearShape {
	/// The name the census counts the shape under; `comparator` tells the two
	/// unique two-term rows apart.
	fn arm(&self, comparator: LinComparator) -> &'static str {
		match self {
			LinearShape::Bool { shape, .. } => shape.arm(),
			LinearShape::BoolCount { .. } => "bool-count-int",
			LinearShape::DifferenceLogic => "difference-logic",
			LinearShape::InjectiveTernary { .. } => "injective-ternary",
			LinearShape::Other => "others",
			LinearShape::UniqueTwoTerm(_) => match comparator {
				LinComparator::Equal => "unique-eq",
				LinComparator::NotEqual => "unique-ne",
				LinComparator::LessEq => {
					unreachable!("a unique solution is only sought for `=` and `!=`")
				}
			},
		}
	}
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
