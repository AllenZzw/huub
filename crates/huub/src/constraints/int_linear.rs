//! Structures and algorithms for the integer linear constraint, including
//! `int_lin_eq`, `int_lin_le`, `int_lin_ne`, and their reification. These
//! constraints enforce a condition on the sum of (linear transformations of)
//! integer decision variables.
//!
//! This module holds the [`IntLinear`] model constraint, the normalisation and
//! shape analysis that decide how it is lowered, and the clausal encodings in
//! the `encode` submodule. The propagators it can lower to each live in a
//! private submodule and are re-exported here: [`IntLinearLessEqBounds`]
//! (bounds consistency for `≤`), [`IntLinearLessEqSlack`] (the same inference,
//! scheduled by the slack of the constraint), [`IntLinearNotEqValue`] (value
//! consistency for `≠`), together with their reified variants, and, for the
//! three-term equality that packs two decisions into one,
//! [`IntLinearInjectiveBounds`] (its bounds in one constant-time propagator)
//! and [`IntLinearInjectiveDomain`] (domain consistency), beside a clause
//! encoding of it in the `injective` submodule.

pub(crate) mod census;
mod collect;
pub(crate) mod encode;
mod injective;
mod le_bounds;
mod le_slack;
mod ne_value;

use std::{cmp::Reverse, iter, num::NonZero};

use itertools::{Either, Itertools};
use pindakaas::propositional_logic::Formula;

pub use crate::constraints::int_linear::{
	injective::{IntLinearInjectiveBounds, IntLinearInjectiveDomain},
	le_bounds::{IntLinearLessEqBounds, IntLinearLessEqBoundsImpl, IntLinearLessEqImpBounds},
	le_slack::{IntLinearLessEqImpSlack, IntLinearLessEqSlack, IntLinearLessEqSlackImpl},
	ne_value::{IntLinearNotEqImpValue, IntLinearNotEqValue, IntLinearNotEqValueImpl},
};
use crate::{
	DeepClone, IntVal,
	actions::{
		BoolAnalyzeActions, BoolInitActions, BoolInspectionActions, BoolPropagationActions,
		BoolSimplificationActions, InitActions, IntAnalyzeActions, IntDecisionActions,
		IntInitActions, IntInspectionActions, IntPropCond, IntPropagationActions,
		IntSimplificationActions, PropagationActions, PropagationContext, ReasonActions,
		ReasoningContext, ReasoningEngine, SimplificationActions,
	},
	constraints::{
		BoolModelActions, BoolSolverActions, Constraint, IntModelActions, IntSolverActions,
		NO_REASON, Propagator, SimplificationStatus, reason_ty,
	},
	helpers::overflow::{OverflowMode, OverflowPossible},
	lower::{
		AtMostOneEncoding, CollectTerms, EncodeLevel, InjectivePropagation, LoweringContext,
		LoweringError,
	},
	model::{self, expressions::proposition::PropositionConstraint},
	solver::{
		self, Decision, IntLitMeaning, Polarity, queue::PriorityLevel, view::integer::IntView,
	},
	views::{LinearBoolView, LinearView},
};

/// The shape of an all-Boolean integer linear constraint.
///
/// Named for what the constraint *says* rather than for the machinery that
/// would realise it, so that an encoding can be chosen against the shape rather
/// than fall out of whichever code path is tried first.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BoolShape {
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

/// A type with twice the bit width of [`IntVal`], allowing for large
/// intermediate value computation.
type DoubleIntVal = i128;

/// Which term of an injective ternary equality plays which part, as indices
/// into the terms.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct InjectiveRoles {
	/// The term under the widest coefficient.
	pub(crate) x: usize,
	/// The term with a unit coefficient that the other two pack into.
	pub(crate) xy: usize,
	/// The term whose scaled values span fewer than the widest coefficient.
	pub(crate) y: usize,
}

/// Representation of an integer equality constraint that cannot be unified.
///
/// This constraint enforces that two integer decisions take the same value.
#[derive(Clone, Debug, DeepClone, Eq, Hash, PartialEq)]
pub(crate) struct IntEq {
	/// The two integer decisions that must be equal.
	pub(crate) vars: [model::View<IntVal>; 2],
}

/// Representation of an integer linear constraint within a model.
///
/// This constraint enforces that a sum of (linear transformations of) integer
/// decision variables is less than, equal, or not equal to a constant value, or
/// the implication or reification or whether this is so.
#[derive(Clone, Debug, DeepClone, Eq, Hash, PartialEq)]
pub struct IntLinear<OF: OverflowMode> {
	/// The integer linear terms that are being summed.
	pub(crate) terms: Vec<model::View<IntVal>>,
	/// The operator that is used to compare the sum to the right-hand side.
	pub(crate) comparator: LinComparator,
	/// The constant right-hand side value.
	pub(crate) rhs: OF::Accumulator,
	/// Boolean decision variable that (half-)reifies the constraint, if any.
	pub(crate) reif: Option<Reification>,
	/// Strategy used to decide when the bounds consistent propagators for this
	/// constraint are scheduled, or [`None`] to take the one lowering is
	/// configured with.
	pub(crate) scheduling: Option<LinearScheduling>,
}

/// Possible operators that can be used for in a linear constraint.
#[derive(Clone, Copy, Debug, DeepClone, Eq, Hash, PartialEq)]
pub(crate) enum LinComparator {
	/// Sum is equal to the constant
	Equal,
	/// Sum is less than or equal to the constant
	LessEq,
	/// Sum is not equal to the constant
	NotEqual,
}

/// Strategy used to decide when the bounds consistent propagator for a linear
/// constraint is scheduled during the search.
///
/// The strategies differ only in how often the propagator runs, never in what
/// it infers when it does.
#[derive(Clone, Copy, Debug, DeepClone, Default, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum LinearScheduling {
	/// Schedule the propagator whenever the minimum of any of its terms
	/// changes.
	#[default]
	Eager,
	/// Track the slack of the constraint, and schedule the propagator only when
	/// the slack is small enough for one of its terms to be pruned.
	Slack,
	/// As [`LinearScheduling::Slack`], but additionally track the maxima of the
	/// terms, so that the propagator is no longer scheduled once the constraint
	/// is entailed. This filters more, at the cost of watching both bounds of
	/// every term instead of one.
	SlackEntailment,
}

/// The result of normalizing the terms of an [`IntLinear`] constraint.
enum Normalization<OF: OverflowMode> {
	/// No assignment of the terms can satisfy the constraint.
	Inconsistent,
	/// The terms, whose offsets have been folded into the right-hand side value
	/// and whose coefficients have been divided by their greatest common
	/// divisor, together with that value.
	Normalized(Vec<solver::View<IntVal>>, OF::Accumulator),
	/// Every assignment of the terms satisfies the constraint.
	Tautology,
}

/// The result of normalizing the right-hand side value of a linear constraint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NormalizedRhs {
	/// No assignment of the terms can satisfy the constraint.
	Inconsistent,
	/// Every assignment of the terms satisfies the constraint.
	Tautology,
	/// The value that the divided terms are compared against.
	Value(DoubleIntVal),
}

/// Reification possibilities for a linear constraint.
#[derive(Clone, Copy, Debug, DeepClone, Eq, Hash, PartialEq)]
pub(crate) enum Reification {
	/// The constraint is half-reified by the given [`BoolDecision`].
	ImpliedBy(model::View<bool>),
	/// The constraint is reified by the given [`BoolDecision`].
	ReifiedBy(model::View<bool>),
}

/// The decision beneath a linear term, as the term reads it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct TermPart {
	/// The greatest value the decision takes.
	max: IntVal,
	/// The least value the decision takes.
	min: IntVal,
	/// The constant the term adds to the scaled decision.
	offset: IntVal,
	/// The coefficient the term multiplies the decision by.
	scale: IntVal,
}

/// The solutions of a two-term linear equality whose terms' domains admit at
/// most one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum UniqueSolution {
	/// The one assignment that satisfies the equality, as the values the terms
	/// take, in the order the terms are given.
	Assignment([IntVal; 2]),
	/// No assignment of the terms satisfies the equality.
	Unsatisfiable,
}

/// Whether the solutions of `s₁·x₁ + s₂·x₂ = c` that lie in decision spans of
/// `span₁` and `span₂` number at most one.
///
/// Solutions form a lattice in which `x₁` steps by `s₂/g` and `x₂` by `s₁/g`,
/// where `g = gcd(s₁, s₂)`, so at most one lies in the domains exactly when one
/// span is narrower than the corresponding step. The right-hand side does not
/// enter: it decides *which* lattice points exist, not how far apart they are.
///
/// Taking the divisor is what makes this sound. Comparing a span against `s₂`
/// alone declares `2·b₁ + 2·b₂ = 2` to have one solution when it has two.
fn admits_one_solution(s1: IntVal, span1: IntVal, s2: IntVal, span2: IntVal) -> bool {
	let Ok(g) = IntVal::try_from(gcd(s1.unsigned_abs(), s2.unsigned_abs())) else {
		return false;
	};
	span1 < s2.abs() / g || span2 < s1.abs() / g
}

/// The greatest common divisor of two values together with the Bézout
/// coefficient of the first, computed using the extended Euclidean algorithm.
///
/// Returns `(g, u)` such that `a·u ≡ g (mod b)`, with `g` non-negative. The
/// coefficient is bounded by `|b| / 2g`, so double-width arithmetic over
/// [`IntVal`] coefficients cannot overflow here.
fn bezout(a: DoubleIntVal, b: DoubleIntVal) -> (DoubleIntVal, DoubleIntVal) {
	let (mut old_r, mut r) = (a, b);
	let (mut old_u, mut u) = (1, 0);
	while r != 0 {
		let q = old_r.div_euclid(r);
		(old_r, r) = (r, old_r - q * r);
		(old_u, u) = (u, old_u - q * u);
	}
	if old_r < 0 {
		(-old_r, -old_u)
	} else {
		(old_r, old_u)
	}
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
fn bool_shape(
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

/// The reading of `count(lits) = rhs - term` that the encoder takes, as how far
/// it has to resolve its count and whether it counts the negated literals.
///
/// The bound is `rhs - term`, running over `lo..=hi`, and the reach is one past
/// the greatest value it takes, which is what the network's width follows from.
/// An equality states the same thing counted either way about, since
/// `count(lits) = bound` is `count(!lits) = n - bound`, so a bound that sits
/// high over its literals is a low one over their negations and the reading
/// that resolves the fewer values has the narrower network.
///
/// Only the equality has the choice. The complement of `count <= bound` is
/// `count >= n - bound`, which asks for an output to be forced up rather than
/// refused, and a network that states only the one direction has nothing to
/// force it with.
///
/// [`None`] where a bound below one leaves every literal forced, which the
/// degenerate shapes state without a network and this one has no output for.
fn count_reading(
	n: usize,
	lo: DoubleIntVal,
	hi: DoubleIntVal,
	equality: bool,
) -> Option<(usize, bool)> {
	let reach = |greatest: DoubleIntVal| -> Option<usize> {
		let reach = usize::try_from(greatest.saturating_add(1)).ok()?.min(n);
		(reach > 0).then_some(reach)
	};
	let width = DoubleIntVal::try_from(n).expect("a term count fits in the double width");
	let direct = reach(hi)?;
	Some(
		equality
			.then(|| reach(width - lo))
			.flatten()
			.filter(|&reach| reach < direct)
			.map_or((direct, false), |reach| (reach, true)),
	)
}

/// Encode `count(lits) + term = rhs`, or `<=` when `equality` is false, by
/// channelling a cardinality network onto the order literals of `term`.
///
/// Returns whether the constraint was stated, which is [`false`] where a bound
/// falls outside what the shape can name and the propagators keep it.
///
/// Neither direction of the constraint needs a network to be read backwards.
/// An upper bound on the count is one network over the literals, paired with
/// the order literals of the term. A lower bound is the same statement about
/// how many literals are *false*, which is an upper bound over their negations,
/// so it is a second network of the same kind rather than a converse of the
/// first.
fn encode_bool_count(
	slv: &mut LoweringContext<'_>,
	lits: &[solver::View<bool>],
	term: solver::View<IntVal>,
	rhs: DoubleIntVal,
	equality: bool,
	reif: encode::Forward,
) -> Result<bool, LoweringError> {
	/// A bound read off `term`, as the order literals that stand for its
	/// values, which is how a bound that is a decision rather than a constant
	/// reaches an encoder.
	///
	/// The values are those of whichever reading of the constraint was taken,
	/// so for the complement they are the values of `n - bound`.
	struct DecisionBound {
		/// `at_least[i]` holds exactly when the bound is at least `i + 1`. It
		/// runs one place past the greatest value the bound takes, where the
		/// literal is the constant that turns the clause beside it into the
		/// refusal of a count the bound cannot reach.
		at_least: Vec<solver::View<bool>>,
		/// The literal that holds where the bound is not negative, needed only
		/// where it can be, since no output of a network stands beside it.
		floor: Option<solver::View<bool>>,
		/// The literal that holds where the bound is past what the literals can
		/// reach. No count follows a bound that no number of literals reaches,
		/// so an equality refuses that bound outright rather than comparing it
		/// against an output the network does not have.
		cap: Option<solver::View<bool>>,
	}

	let n = lits.len();
	let width = DoubleIntVal::try_from(n).expect("a term count fits in the double width");
	let (min, max) = term.bounds(slv);

	// The bound is `rhs - term`, whose `j`th value is `term <= rhs - j`, which
	// is the negation of an order literal. Each value the bound takes is one
	// such literal, and the values it takes come from the term's own.
	let (hi, lo) = (rhs - DoubleIntVal::from(min), rhs - DoubleIntVal::from(max));
	let Some((reach, complemented)) = count_reading(n, lo, hi, equality) else {
		return Ok(false);
	};
	// Priced before the bound is read off the term, because reading it creates
	// the order literals it is read as, which is part of what the budget
	// refuses.
	let clauses = encode::decision_clauses(n, reach, equality);
	if !slv.count_clauses_fit(clauses) {
		return Ok(false);
	}
	let decision_bound = |slv: &mut LoweringContext<'_>| -> Option<DecisionBound> {
		// The literal that holds exactly where the bound is at least `j`.
		let lit = |slv: &mut LoweringContext<'_>, j: DoubleIntVal| {
			let value = IntVal::try_from(rhs - j + 1).ok()?;
			Some(!term.lit(slv, IntLitMeaning::GreaterEq(value)))
		};
		let mut at_least = Vec::with_capacity(reach);
		for i in 0..reach {
			let i = DoubleIntVal::try_from(i).ok()? + 1;
			// The complement counts `n - bound`, which is at least `i` exactly
			// where the bound falls short of `n - i + 1`.
			at_least.push(if complemented {
				!lit(slv, width - i + 1)?
			} else {
				lit(slv, i)?
			});
		}
		// Asking for a literal creates it, so each is asked for only where a
		// reading that uses it meets a bound that can pass it.
		let below = if lo < 0 { Some(lit(slv, 0)?) } else { None };
		let above = if equality && hi > width {
			Some(lit(slv, width + 1)?)
		} else {
			None
		};
		// The floor of one reading is the cap of the other: the complement is
		// not negative exactly where the bound does not pass the literals, and
		// it passes them exactly where the bound is negative.
		let (floor, cap) = if complemented {
			(above.map(|l| !l), below.map(|l| !l))
		} else {
			(below, above)
		};
		Some(DecisionBound {
			at_least,
			floor,
			cap,
		})
	};

	let Some(bound) = decision_bound(slv) else {
		return Ok(false);
	};
	slv.spend_count_clauses(clauses);
	let negated = complemented.then(|| lits.iter().map(|&l| !l).collect_vec());
	let lits = negated.as_deref().unwrap_or(lits);
	if equality {
		// One network read in both directions states the whole equality. Read
		// in one direction it would state `count <= bound` alone, and the
		// converse would take a second network over the other side.
		encode::equal_decision(slv, lits, &bound.at_least, bound.floor, bound.cap, reif)?;
	} else {
		encode::at_most_decision(slv, lits, &bound.at_least, bound.floor, reif)?;
	}
	Ok(true)
}

/// The greatest common divisor of two values, computed using the Euclidean
/// algorithm.
///
/// The arguments are magnitudes, and `gcd(0, v)` is `v`, so the function can be
/// folded over a sequence of coefficients starting from zero.
fn gcd(mut a: u64, mut b: u64) -> u64 {
	while b != 0 {
		(a, b) = (b, a % b);
	}
	a
}

/// The injective ternary shape among three terms, judged from their parts,
/// with the part each term plays, or [`None`] when they do not take it.
///
/// The shape is `xy = d·x + s·y` where the values `s·y` takes span fewer than
/// `d`: `x` carries the widest coefficient, `xy` a unit one, and `y` whatever
/// is left. Where both remaining terms are units the narrower one is `y`. A
/// scaled `y` arises when the model layer narrows a decision to two values,
/// which the solver then carries as a Boolean view with the step of the two
/// values as its scale. Signs do not matter, since negating a term keeps the
/// sum injective, and neither does the right-hand side, which is an offset on
/// `xy`.
fn injective_parts(
	parts: [TermPart; 3],
	comparator: LinComparator,
) -> Option<(census::Injective, InjectiveRoles)> {
	if comparator != LinComparator::Equal {
		return None;
	}
	let mut parts = [(0, parts[0]), (1, parts[1]), (2, parts[2])];
	parts.sort_by_key(|(_, p)| Reverse(p.scale.unsigned_abs()));
	let [(ix, x), (ia, a), (ib, b)] = parts;
	let d = IntVal::try_from(x.scale.unsigned_abs()).ok()?;
	if d == 1 {
		return None;
	}
	let unit = |p: &TermPart| p.scale.unsigned_abs() == 1;
	let ((iy, y), (ixy, xy)) = match (unit(&a), unit(&b)) {
		(true, true) if a.span() <= b.span() => ((ia, a), (ib, b)),
		(true, true) => ((ib, b), (ia, a)),
		(true, false) => ((ib, b), (ia, a)),
		(false, true) => ((ia, a), (ib, b)),
		(false, false) => return None,
	};
	let span_y = IntVal::try_from(y.scale.unsigned_abs())
		.ok()?
		.saturating_mul(y.span());
	if span_y >= d {
		return None;
	}
	Some((
		census::Injective {
			d,
			dom_x: x.span().saturating_add(1),
			dom_xy: xy.span().saturating_add(1),
			span_y,
		},
		InjectiveRoles {
			x: ix,
			xy: ixy,
			y: iy,
		},
	))
}

/// The injective ternary shape `xy = d·x + y` among the given terms, which is
/// what the flattening of a multi-dimensional array lookup produces, with the
/// part each term plays, or [`None`] when the terms do not take it.
///
/// The shape is recorded in the census and, when the lowering asks for it,
/// posted as [`IntLinearInjectiveDomain`]; otherwise it is left to the
/// propagators like any other three-term constraint.
fn injective_ternary(
	slv: &LoweringContext<'_>,
	terms: &[solver::View<IntVal>],
	comparator: LinComparator,
) -> Option<(census::Injective, InjectiveRoles)> {
	let [t0, t1, t2] = terms else {
		return None;
	};
	let parts = [
		term_part(slv, t0)?,
		term_part(slv, t1)?,
		term_part(slv, t2)?,
	];
	injective_parts(parts, comparator)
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
fn lower_normalized(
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
		let encoding = slv.encode_level() >= EncodeLevel::Degenerate;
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

/// Fold the total offset of a linear constraint's terms into its right-hand
/// side value, and divide the result by the common divisor of its coefficients.
///
/// Once the offsets are gone the sum of the terms only ever takes multiples of
/// the divisor, which decides two of the three comparators outright when the
/// divisor does not divide the value: the equality cannot hold, and the
/// disequality cannot fail. Bounds propagation sees neither, because it only
/// compares the value against the interval that the terms span.
fn normalize_rhs(
	rhs: DoubleIntVal,
	offset: DoubleIntVal,
	divisor: IntVal,
	comparator: LinComparator,
) -> NormalizedRhs {
	let value = rhs - offset;
	if divisor <= 1 {
		return NormalizedRhs::Value(value);
	}
	let divisor = DoubleIntVal::from(divisor);
	if value.rem_euclid(divisor) != 0 {
		match comparator {
			LinComparator::Equal => return NormalizedRhs::Inconsistent,
			LinComparator::NotEqual => return NormalizedRhs::Tautology,
			// Rounding towards negative infinity is what `<=` needs, since
			// `g·k <= c` exactly when `k <= ⌊c/g⌋`. Matched exhaustively rather
			// than through a wildcard, because a comparator that rounded the
			// other way would need the ceiling and should not reach this
			// silently.
			LinComparator::LessEq => {}
		}
	}
	NormalizedRhs::Value(value.div_euclid(divisor))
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

/// Post the bounds consistent propagator for `terms <= rhs` selected by
/// `scheduling`, half-reified by `r` when one is given.
fn post_less_eq(
	slv: &mut LoweringContext<'_>,
	terms: Vec<solver::View<IntVal>>,
	rhs: impl Into<DoubleIntVal>,
	r: Option<solver::View<bool>>,
	scheduling: LinearScheduling,
) {
	let rhs = rhs.into();
	match (scheduling, r) {
		(LinearScheduling::Eager, None) => IntLinearLessEqBounds::post(slv, terms, rhs),
		(LinearScheduling::Slack, None) => {
			IntLinearLessEqSlack::<_, _, false>::post(slv, terms, rhs);
		}
		(LinearScheduling::SlackEntailment, None) => {
			IntLinearLessEqSlack::<_, _, true>::post(slv, terms, rhs);
		}
		(LinearScheduling::Eager, Some(r)) => {
			IntLinearLessEqImpBounds::<_, _, Decision<bool>>::post(slv, terms, rhs, r);
		}
		(LinearScheduling::Slack, Some(r)) => {
			IntLinearLessEqImpSlack::<_, _, Decision<bool>, false>::post(slv, terms, rhs, r);
		}
		(LinearScheduling::SlackEntailment, Some(r)) => {
			IntLinearLessEqImpSlack::<_, _, Decision<bool>, true>::post(slv, terms, rhs, r);
		}
	}
}

/// Clamp an accumulated value into the [`IntVal`] range, so that it can be
/// stored in a [`Trailed`] value.
///
/// Clamping is only correct because both quantities that are stored this way
/// are slacks: clamping at [`IntVal::MAX`] under-estimates the slack, which
/// only leads to a propagator being scheduled when it has nothing to do, and
/// clamping at [`IntVal::MIN`] leaves a negative slack negative.
fn saturate(val: DoubleIntVal) -> IntVal {
	val.clamp(IntVal::MIN.into(), IntVal::MAX.into()) as IntVal
}

/// The decision beneath a term, as the term reads it, or [`None`] when the term
/// is a constant.
fn term_part(slv: &LoweringContext<'_>, t: &solver::View<IntVal>) -> Option<TermPart> {
	match t.0 {
		IntView::Const(_) => None,
		// A Boolean term is `s·b + o` over a two-valued decision, so it takes part
		// on the same footing as an integer one. Its span is always one, which is
		// what makes the uniqueness test free whenever the other coefficient
		// exceeds one.
		IntView::Bool(v) => Some(TermPart {
			max: 1,
			min: 0,
			offset: v.offset,
			scale: v.scale.get(),
		}),
		IntView::Linear(v) => {
			let (min, max) = v.var.bounds(slv);
			Some(TermPart {
				max,
				min,
				offset: v.offset,
				scale: v.scale.get(),
			})
		}
	}
}

/// The coefficient a term carries, or [`None`] when it is a constant.
fn term_scale(t: &solver::View<IntVal>) -> Option<IntVal> {
	match t.0 {
		IntView::Const(_) => None,
		IntView::Bool(v) => Some(v.scale.get()),
		IntView::Linear(v) => Some(v.scale.get()),
	}
}

/// The assignment satisfying `t₀ + t₁ = rhs` when the bounds of the two terms
/// admit at most one, judged from the bounds alone.
///
/// Returns [`None`] when uniqueness cannot be established, which is the case
/// the caller must leave to the propagators: a conjunction of equality literals
/// would then exclude solutions rather than restate them.
fn unique_assignment(p0: TermPart, p1: TermPart, rhs: DoubleIntVal) -> Option<UniqueSolution> {
	if !admits_one_solution(p0.scale, p0.span(), p1.scale, p1.span()) {
		return None;
	}

	// Whichever decision's span is narrower than the step its solutions take
	// carries at most one candidate, so solving for that one and deriving the
	// other is what makes the answer unique. Leading with the other decision
	// would leave several candidates to choose between.
	let (g, _) = bezout(p0.scale.into(), p1.scale.into());
	let swapped = DoubleIntVal::from(p0.span()) >= DoubleIntVal::from(p1.scale).abs() / g;
	let (narrow, wide) = if swapped { (p1, p0) } else { (p0, p1) };

	let c = rhs
		.checked_sub(narrow.offset.into())?
		.checked_sub(wide.offset.into())?;
	let (g, u) = bezout(narrow.scale.into(), wide.scale.into());
	// The sum only takes multiples of the common divisor of the coefficients.
	if c % g != 0 {
		return Some(UniqueSolution::Unsatisfiable);
	}
	let step = DoubleIntVal::from(wide.scale).abs() / g;
	// `u·(c/g)` solves the equality for the narrow decision, but neither factor
	// is bounded by the step, so both are reduced before they are multiplied.
	let base = (u.rem_euclid(step) * (c / g).rem_euclid(step)).rem_euclid(step);
	let min = DoubleIntVal::from(narrow.min);
	let val = min + (base - min).rem_euclid(step);
	if val > narrow.max.into() {
		return Some(UniqueSolution::Unsatisfiable);
	}
	let rest = c.checked_sub(DoubleIntVal::from(narrow.scale) * val)?;
	let wide_scale = DoubleIntVal::from(wide.scale);
	debug_assert_eq!(rest % wide_scale, 0, "the step divides the remainder");
	let wide_val = rest / wide_scale;
	if !(DoubleIntVal::from(wide.min)..=wide.max.into()).contains(&wide_val) {
		return Some(UniqueSolution::Unsatisfiable);
	}

	// The caller asks for equality literals on the terms, so the values are the
	// decisions' read back through each term's own scale and offset.
	let (n, w) = (narrow.value(val)?, wide.value(wide_val)?);
	Some(UniqueSolution::Assignment(if swapped {
		[w, n]
	} else {
		[n, w]
	}))
}

/// Whether the domains of a two-term constraint admit at most one assignment
/// satisfying the corresponding equality.
fn unique_two_term_solution(
	slv: &LoweringContext<'_>,
	terms: &[solver::View<IntVal>],
	cmp: LinComparator,
	rhs: DoubleIntVal,
) -> Option<UniqueSolution> {
	if cmp == LinComparator::LessEq {
		return None;
	}
	let [t0, t1] = terms else {
		return None;
	};
	let (Some(p0), Some(p1)) = (term_part(slv, t0), term_part(slv, t1)) else {
		return None;
	};
	match unique_assignment(p0, p1, rhs)? {
		// A value the decision no longer admits leaves the equality with no
		// solution at all, which the bounds alone cannot see.
		UniqueSolution::Assignment(vals)
			if !t0.in_domain(slv, vals[0]) || !t1.in_domain(slv, vals[1]) =>
		{
			Some(UniqueSolution::Unsatisfiable)
		}
		solution => Some(solution),
	}
}

impl<E> Constraint<E> for IntEq
where
	E: ReasoningEngine,
	for<'a> E::PropagationContext<'a>: SimplificationActions<Target = E>,
	model::View<IntVal>: IntModelActions<E>,
	model::View<bool>: BoolModelActions<E>,
{
	fn simplify(
		&mut self,
		ctx: &mut E::PropagationContext<'_>,
	) -> Result<SimplificationStatus, E::Conflict> {
		self.propagate(ctx)?;
		// Note that one variable might be fixed and not the other one. Gaps in
		// domains or linear view might require multiple rounds of propagation
		// to reach a fixpoint.
		if self.vars.iter().all(|v| v.val(ctx).is_some()) {
			Ok(SimplificationStatus::Subsumed)
		} else {
			Ok(SimplificationStatus::NoFixpoint)
		}
	}

	fn to_solver(&self, actions: &mut LoweringContext<'_>) -> Result<(), LoweringError> {
		let lin = IntLinear::<OverflowPossible> {
			terms: vec![self.vars[0], -self.vars[1]],
			comparator: LinComparator::Equal,
			rhs: 0,
			reif: None,
			scheduling: None,
		};
		<_ as Constraint<E>>::to_solver(&lin, actions)
	}
}

impl<E> Propagator<E> for IntEq
where
	E: ReasoningEngine,
	model::View<IntVal>: IntSolverActions<E>,
{
	fn initialize(&mut self, ctx: &mut E::InitializationContext<'_>) {
		ctx.set_priority(PriorityLevel::Highest);

		for iv in self.vars {
			iv.enqueue_when(ctx, IntPropCond::Bounds);
		}
	}

	fn propagate(&mut self, ctx: &mut E::PropagationContext<'_>) -> Result<(), E::Conflict> {
		// Channel bounds of self.vars[0] to self.vars[1]
		self.vars[0].tighten_min(ctx, self.vars[1].min(ctx), |ctx, reason| {
			reason.push(self.vars[1].min_lit(ctx));
		})?;
		self.vars[0].tighten_max(ctx, self.vars[1].max(ctx), |ctx, reason| {
			reason.push(self.vars[1].max_lit(ctx));
		})?;

		// Channel bounds of self.vars[1] to self.vars[0]
		self.vars[1].tighten_min(ctx, self.vars[0].min(ctx), |ctx, reason| {
			reason.push(self.vars[0].min_lit(ctx));
		})?;
		self.vars[1].tighten_max(ctx, self.vars[0].max(ctx), |ctx, reason| {
			reason.push(self.vars[0].max_lit(ctx));
		})?;
		Ok(())
	}
}

impl<OF: OverflowMode> IntLinear<OF> {
	/// Internal method to negate the linear constraint.
	fn negate<Ctx>(self, ctx: &mut Ctx) -> Result<Self, Ctx::Conflict>
	where
		Ctx: PropagationContext + ?Sized,
		model::View<IntVal>: IntPropagationActions<Ctx>,
	{
		Ok(match self.comparator {
			LinComparator::Equal => Self {
				comparator: LinComparator::NotEqual,
				..self
			},
			LinComparator::LessEq => Self {
				terms: self
					.terms
					.into_iter()
					.map(|v| v.bounding_neg(ctx))
					.try_collect()?,
				rhs: -self.rhs - 1.into(),
				..self
			},
			LinComparator::NotEqual => Self {
				comparator: LinComparator::Equal,
				..self
			},
		})
	}

	/// Move the constant part of every term into the right-hand side value, and
	/// divide the coefficients that remain by their greatest common divisor.
	///
	/// The coefficients that reach lowering are not the ones that
	/// simplification normalized. A two-valued decision becomes a scaled
	/// Boolean view, and unification can turn an integer decision into a
	/// scaled view of another decision, so view extraction manufactures offsets
	/// and common divisors that the model never saw. Anything that reasons
	/// about coefficients therefore has to establish the invariant here rather
	/// than rely on simplification.
	///
	/// Bounds propagation is indifferent to the offsets, since one shifts a
	/// view's bounds consistently, but everything that compares or groups terms
	/// depends on them being gone: two views over the same decision only look
	/// alike once their constant parts have been accounted for.
	fn normalize(
		&self,
		slv: &LoweringContext<'_>,
		terms: Vec<solver::View<IntVal>>,
	) -> Normalization<OF> {
		let term_offset = |t: &solver::View<IntVal>| match t.0 {
			IntView::Const(val) => val,
			IntView::Linear(lin) => lin.offset,
			IntView::Bool(lin) => lin.offset,
		};

		let mut offset: DoubleIntVal = 0;
		let mut divisor = 0;
		for t in &terms {
			offset += DoubleIntVal::from(term_offset(t));
			// The running divisor never grows, so a single unit coefficient
			// settles it for the whole constraint, which is the common case by a
			// wide margin.
			if divisor != 1 {
				let scale = match t.0 {
					IntView::Const(_) => continue,
					IntView::Linear(lin) => lin.scale,
					IntView::Bool(lin) => lin.scale,
				};
				divisor = gcd(divisor, scale.get().unsigned_abs());
			}
		}

		// A divisor that is not representable as a coefficient cannot be divided
		// out, but the offsets can still be folded. The divisor is still zero
		// when no term carries a coefficient at all, which dividing by would be
		// a panic rather than a no-op.
		let divisor = IntVal::try_from(divisor).unwrap_or(1).max(1);
		if offset == 0 && divisor <= 1 {
			return Normalization::Normalized(terms, self.rhs);
		}

		let value = match normalize_rhs(self.rhs.into(), offset, divisor, self.comparator) {
			NormalizedRhs::Inconsistent => return Normalization::Inconsistent,
			NormalizedRhs::Tautology => return Normalization::Tautology,
			NormalizedRhs::Value(value) => value,
		};
		let Ok(value) = IntVal::try_from(value) else {
			return Normalization::Normalized(terms, self.rhs);
		};

		let wide_divisor = DoubleIntVal::from(divisor);
		let mut normalized = Vec::with_capacity(terms.len());
		for t in &terms {
			// Taking the constant part out of a term shifts its bounds, so a
			// range that was representable need not stay so. Dividing only ever
			// shrinks them, and the division is exact because the bound less the
			// offset is a coefficient times a value of the decision.
			let shift = DoubleIntVal::from(term_offset(t));
			let (min, max) = t.bounds(slv);
			let min = (DoubleIntVal::from(min) - shift).div_euclid(wide_divisor);
			let max = (DoubleIntVal::from(max) - shift).div_euclid(wide_divisor);
			if IntVal::try_from(min).is_err() || IntVal::try_from(max).is_err() {
				return Normalization::Normalized(terms, self.rhs);
			}

			normalized.push(solver::View(match t.0 {
				// The value of a constant term has been folded into the
				// right-hand side value already.
				IntView::Const(_) => IntView::Const(0),
				IntView::Linear(lin) => IntView::Linear(LinearView::new(
					NonZero::new(lin.scale.get() / divisor).unwrap(),
					0,
					lin.var,
				)),
				IntView::Bool(lin) => IntView::Bool(LinearBoolView::new(
					NonZero::new(lin.scale.get() / divisor).unwrap(),
					0,
					lin.var,
				)),
			}));
		}

		// Folding the offsets into the right-hand side value moves value out of
		// the terms, so the sum of the normalized terms is not covered by the
		// overflow check that chose `OF` for this constraint.
		if !OF::HANDLE_OVERFLOW && IntLinear::<OverflowPossible>::can_overflow(slv, &normalized) {
			return Normalization::Normalized(terms, self.rhs);
		}
		Normalization::Normalized(normalized, OF::Accumulator::from(value))
	}
}

impl IntLinear<OverflowPossible> {
	/// Returns whether the given terms that are summed in integer linear
	/// expressions can overflow.
	///
	/// Note that the order of the terms matters. If the terms are reordered,
	/// then the result of this method may change.
	pub(crate) fn can_overflow<Ctx, IV>(ctx: &Ctx, terms: &[IV]) -> bool
	where
		Ctx: ReasoningContext + ?Sized,
		IV: IntInspectionActions<Ctx>,
	{
		let mut acc_min: IntVal = 0;
		let mut acc_max: IntVal = 0;
		for iv in terms {
			let (lb, ub) = iv.bounds(ctx);
			if let Some(min) = acc_min.checked_sub(lb) {
				acc_min = min;
			} else {
				return true;
			}
			if let Some(max) = acc_max.checked_add(ub) {
				acc_max = max;
			} else {
				return true;
			}
		}
		false
	}
}

impl<E, OF> Constraint<E> for IntLinear<OF>
where
	E: ReasoningEngine,
	for<'a> E::PropagationContext<'a>: SimplificationActions<Target = E>,
	model::View<IntVal>: IntModelActions<E>,
	model::View<bool>: BoolModelActions<E>,
	OF: OverflowMode,
{
	fn analyze(&self, ctx: &mut E::InitializationContext<'_>) {
		match self.reif {
			// A half-reified constraint is vacuously satisfied when the
			// implication literal is false.
			Some(Reification::ImpliedBy(r)) => r.polarity(ctx, Polarity::Negative),
			// For an `int_lin_le` constraint (sum <= rhs), making each term
			// smaller makes the constraint easier to satisfy.
			None if self.comparator == LinComparator::LessEq => {
				for t in &self.terms {
					t.polarity(ctx, Polarity::Negative);
				}
			}
			_ => {}
		}
	}

	fn simplify(
		&mut self,
		ctx: &mut E::PropagationContext<'_>,
	) -> Result<SimplificationStatus, E::Conflict> {
		// If the reification of the constraint is known, simplify to
		// non-reified version
		if let Some(Reification::ImpliedBy(r) | Reification::ReifiedBy(r)) = self.reif {
			match r.val(ctx) {
				Some(true) => {
					let mut lin = self.clone();
					lin.reif = None;
					ctx.post_constraint(lin);
					return Ok(SimplificationStatus::Subsumed);
				}
				Some(false) => {
					if matches!(self.reif.unwrap(), Reification::ReifiedBy(_)) {
						let mut lin = self.clone().negate(ctx)?;
						lin.reif = None;
						ctx.post_constraint(lin);
					}
					return Ok(SimplificationStatus::Subsumed);
				}
				None => {}
			}
		}

		// Filter known values from the terms
		let (vals, terms): (Vec<_>, _) =
			self.terms.iter().partition_map(|&var| match var.val(ctx) {
				Some(val) => Either::Left(val),
				None => Either::Right(var),
			});
		self.terms = terms;
		self.rhs -= vals.into_iter().map(OF::Accumulator::from).sum();

		// Perform single-term domain changes and any possible unification
		match *self.terms.as_slice() {
			[var] if self.reif.is_none() => {
				match (self.comparator, self.rhs.try_into()) {
					(LinComparator::Equal, Ok(rhs)) => var.fix(ctx, rhs, NO_REASON)?,
					(LinComparator::Equal, Err(_)) => {
						return Err(ctx.declare_conflict(NO_REASON));
					}
					(LinComparator::LessEq, Ok(rhs)) => {
						var.tighten_max(ctx, rhs, NO_REASON)?;
					}
					(LinComparator::LessEq, Err(_)) if self.rhs < IntVal::MIN.into() => {
						return Err(ctx.declare_conflict(NO_REASON));
					}
					(LinComparator::LessEq, Err(_)) => {
						debug_assert!(self.rhs > IntVal::MAX.into());
					}
					(LinComparator::NotEqual, Ok(rhs)) => {
						var.remove_val(ctx, rhs, NO_REASON)?;
					}
					(LinComparator::NotEqual, Err(_)) => {}
				}
				return Ok(SimplificationStatus::Subsumed);
			}
			[var] => {
				let lit = match (self.comparator, self.rhs.try_into()) {
					(LinComparator::Equal, Ok(rhs)) => var.eq(rhs),
					(LinComparator::Equal, Err(_)) => false.into(),
					(LinComparator::LessEq, Ok(rhs)) => var.leq(rhs),
					(LinComparator::LessEq, Err(_)) if self.rhs < IntVal::MIN.into() => {
						false.into()
					}
					(LinComparator::LessEq, Err(_)) => {
						debug_assert!(self.rhs > IntVal::MAX.into());
						true.into()
					}
					(LinComparator::NotEqual, Ok(rhs)) => var.ne(rhs),
					(LinComparator::NotEqual, Err(_)) => false.into(),
				};
				match self.reif.unwrap() {
					Reification::ImpliedBy(r) => {
						let _ = ctx.post_constraint(PropositionConstraint(Formula::Implies(
							Box::new(r.into()),
							Box::new(lit.into()),
						)));
					}
					Reification::ReifiedBy(r) => r.unify(ctx, lit)?,
				}
				return Ok(SimplificationStatus::Subsumed);
			}
			[a, b] if self.comparator == LinComparator::Equal && self.reif.is_none() => {
				match self.rhs.try_into() {
					Ok(rhs) => {
						let b = b.bounding_neg(ctx)?.bounding_add(ctx, rhs)?;
						a.unify(ctx, b)?;
					}
					Err(_) => {
						// TODO: might be incorrect
						return Err(ctx.declare_conflict(NO_REASON));
					}
				}
				return Ok(SimplificationStatus::Subsumed);
			}
			_ => {}
		}

		// Collect variable bounds and create their sums
		let lb = self.terms.iter().map(|v| v.min(ctx)).collect_vec();
		let ub = self.terms.iter().map(|v| v.max(ctx)).collect_vec();

		let lb_sum: OF::Accumulator = lb.iter().copied().map(OF::Accumulator::from).sum();
		let ub_sum: OF::Accumulator = ub.iter().copied().map(OF::Accumulator::from).sum();

		// Check if the constraint is already known to be true or false
		let known_result = match self.comparator {
			LinComparator::Equal if lb_sum > self.rhs || ub_sum < self.rhs => Some(false),
			LinComparator::Equal if lb_sum == ub_sum => {
				debug_assert_eq!(lb_sum, self.rhs);
				Some(true)
			}
			LinComparator::LessEq if ub_sum <= self.rhs => Some(true),
			LinComparator::LessEq if lb_sum > self.rhs => Some(false),
			LinComparator::NotEqual if lb_sum > self.rhs || ub_sum < self.rhs => Some(true),
			LinComparator::NotEqual if lb_sum == ub_sum => {
				debug_assert_eq!(lb_sum, self.rhs);
				Some(false)
			}
			_ => None,
		};
		let fail_reason = reason_ty::<E::PropagationContext<'_>, _>(|ctx, reason| {
			reason.extend(self.terms.iter().map(|v| match self.comparator {
				LinComparator::Equal if lb_sum > self.rhs => v.min_lit(ctx),
				LinComparator::Equal if ub_sum < self.rhs => v.max_lit(ctx),
				LinComparator::LessEq => v.min_lit(ctx),
				LinComparator::NotEqual => v.val_lit(ctx).unwrap(),
				_ => unreachable!(),
			}));
		});

		if let Some(satisfied) = known_result {
			return match self.reif {
				Some(Reification::ImpliedBy(r)) => {
					if !satisfied {
						r.fix(ctx, false, fail_reason)?;
					}
					Ok(SimplificationStatus::Subsumed)
				}
				Some(Reification::ReifiedBy(r)) if satisfied => {
					r.require(ctx, |ctx, reason| {
						reason.extend(self.terms.iter().flat_map(|v| match self.comparator {
							LinComparator::NotEqual if lb_sum > self.rhs => {
								vec![v.min_lit(ctx)]
							}
							LinComparator::NotEqual if ub_sum < self.rhs => {
								vec![v.max_lit(ctx)]
							}
							LinComparator::LessEq => vec![v.max_lit(ctx)],
							LinComparator::NotEqual => {
								vec![v.min_lit(ctx), v.max_lit(ctx)]
							}
							_ => unreachable!(),
						}));
					})?;
					Ok(SimplificationStatus::Subsumed)
				}
				Some(Reification::ReifiedBy(r)) => {
					debug_assert!(!satisfied);
					r.fix(ctx, false, fail_reason)?;
					Ok(SimplificationStatus::Subsumed)
				}
				None if !satisfied => Err(ctx.declare_conflict(fail_reason)),
				None => Ok(SimplificationStatus::Subsumed),
			};
		} else if self.comparator == LinComparator::NotEqual {
			// No further bounds propagation possible
			return Ok(SimplificationStatus::NoFixpoint);
		}

		// The difference between the right-hand-side value and the sum of the
		// lower bounds. The current lower bound plus this difference is an
		// upper bound for each variable.
		let lb_diff = self.rhs - lb_sum;
		// Propagate the upper bounds of the variables
		for (i, v) in self.terms.iter().enumerate() {
			let lb_i = lb[i].into();
			let new_ub = lb_diff + lb_i;
			let reason = reason_ty::<E::PropagationContext<'_>, _>(|ctx, reason| {
				reason.extend(
					self.terms
						.iter()
						.enumerate()
						.filter(|&(j, _)| j != i)
						.map(|(_, w)| w.min_lit(ctx)),
				);
			});
			if let Some(Reification::ReifiedBy(r) | Reification::ImpliedBy(r)) = self.reif {
				if lb_i > new_ub {
					r.fix(ctx, false, reason)?;
					return Ok(SimplificationStatus::Subsumed);
				}
			} else {
				match new_ub.try_into() {
					Ok(new_ub) => v.tighten_max(ctx, new_ub, reason)?,
					Err(_) if new_ub < IntVal::MIN.into() => {
						return Err(ctx.declare_conflict(NO_REASON));
					}
					Err(_) => {
						debug_assert!(new_ub > IntVal::MAX.into());
					}
				}
			}
		}

		// For equality constraints, propagate the lower bounds of the variables
		if self.comparator == LinComparator::Equal {
			if lb_sum == ub_sum {
				assert_eq!(lb_sum, self.rhs);
				return Ok(SimplificationStatus::Subsumed);
			}

			// The amount the sum of the upper bounds exceeds the
			// right-hand-side value (negated). Used to propagate lower
			// bounds of each variable.
			let ub_diff = self.rhs - ub_sum;
			for (i, v) in self.terms.iter().enumerate() {
				let ub_i = ub[i].into();
				let new_lb = ub_diff + ub_i;
				let reason = reason_ty::<E::PropagationContext<'_>, _>(|ctx, reason| {
					reason.extend(
						self.terms
							.iter()
							.enumerate()
							.filter(|&(j, _)| j != i)
							.map(|(_, &w)| w.max_lit(ctx)),
					);
				});
				if let Some(Reification::ReifiedBy(r) | Reification::ImpliedBy(r)) = self.reif {
					if ub_i < new_lb {
						r.fix(ctx, false, reason)?;
						return Ok(SimplificationStatus::Subsumed);
					}
				} else {
					match new_lb.try_into() {
						Ok(new_lb) => v.tighten_min(ctx, new_lb, reason)?,
						Err(_) if new_lb > IntVal::MAX.into() => {
							return Err(ctx.declare_conflict(NO_REASON));
						}
						Err(_) => {
							debug_assert!(new_lb < IntVal::MAX.into());
						}
					}
				}

				// We create a negated view in [`Self::to_solver`], ensure that
				// it is correctly bounded.
				let _ = v.bounding_neg(ctx)?;
			}
		}
		Ok(SimplificationStatus::NoFixpoint)
	}

	fn to_solver(&self, slv: &mut LoweringContext<'_>) -> Result<(), LoweringError> {
		use Reification::*;

		// Linear constraints should otherwise have been simplified.
		debug_assert!(
			self.terms.len() > 1,
			"`IntLinear` must have at least two terms"
		);

		let terms = self.terms.iter().map(|&v| slv.solver_view(v)).collect_vec();
		let r = self.reif.as_ref().map(|&r| {
			slv.solver_view(match r {
				ImpliedBy(r) | ReifiedBy(r) => r,
			})
		});
		let full_reif = matches!(self.reif, Some(ReifiedBy(_)));

		// Fold the term offsets into the right-hand side value and divide out any
		// common divisor that view extraction introduced, before anything
		// inspects the coefficients.
		let (terms, rhs) = match self.normalize(slv, terms) {
			Normalization::Normalized(terms, rhs) => (terms, rhs),
			Normalization::Inconsistent => {
				return match r {
					Some(r) => slv.add_clause([!r]),
					None => Err(slv.declare_conflict(NO_REASON).into()),
				};
			}
			Normalization::Tautology => {
				return match r {
					Some(r) if full_reif => slv.add_clause([r]),
					_ => Ok(()),
				};
			}
		};

		let rhs: DoubleIntVal = rhs.into();
		let scheduling = self.scheduling.unwrap_or(slv.linear_scheduling());
		let (terms, rhs, origin) = match slv.collect_terms() {
			CollectTerms::Off => (terms, rhs, "model"),
			rule @ (CollectTerms::EqualBool | CollectTerms::EqualAll) => {
				let collected = match rule {
					CollectTerms::EqualBool => {
						collect::equal_bool(slv, terms, rhs, slv.collect_min())
					}
					_ => collect::equal_all(slv, terms, rhs, slv.collect_min()),
				};
				// The definitional sums are lowered first and unconditionally:
				// they define the sum decisions and always hold, whatever the
				// residual constraint is conditional on.
				census::with_origin("definition", || {
					for definition in &collected.definitions {
						lower_normalized(
							slv,
							definition.terms(),
							LinComparator::Equal,
							0,
							None,
							false,
							scheduling,
						)?;
					}
					Ok::<_, LoweringError>(())
				})?;
				let origin = if collected.definitions.is_empty() {
					"model"
				} else {
					"residual"
				};
				(collected.terms, collected.rhs, origin)
			}
		};
		census::with_origin(origin, || {
			lower_normalized(slv, terms, self.comparator, rhs, r, full_reif, scheduling)
		})
	}
}

impl<E, OF> Propagator<E> for IntLinear<OF>
where
	E: ReasoningEngine,
	model::View<IntVal>: IntSolverActions<E>,
	model::View<bool>: BoolSolverActions<E>,
	OF: OverflowMode,
{
	fn initialize(&mut self, ctx: &mut E::InitializationContext<'_>) {
		for &iv in &self.terms {
			iv.enqueue_when(ctx, IntPropCond::Bounds);
		}
		if let Some(Reification::ImpliedBy(r) | Reification::ReifiedBy(r)) = self.reif {
			r.enqueue_when_fixed(ctx);
		}
	}

	fn propagate(&mut self, _: &mut E::PropagationContext<'_>) -> Result<(), E::Conflict> {
		unreachable!()
	}
}

impl TermPart {
	/// The number of values between the decision's bounds, less one.
	///
	/// Saturating, because an unbounded decision spans more than [`IntVal`] can
	/// hold and every caller only reads this as "wide".
	fn span(&self) -> IntVal {
		self.max.saturating_sub(self.min)
	}

	/// The value the term takes when its decision takes the given one, or
	/// [`None`] when that lies outside [`IntVal`].
	fn value(&self, decision: DoubleIntVal) -> Option<IntVal> {
		(DoubleIntVal::from(self.scale) * decision + DoubleIntVal::from(self.offset))
			.try_into()
			.ok()
	}
}

#[cfg(test)]
mod tests {
	use std::{
		iter,
		num::{NonZero, NonZeroI32},
	};

	use expect_test::expect;
	use itertools::Itertools;
	use pindakaas::Lit as RawLit;
	use tracing_test::traced_test;

	use crate::{
		IntSet, IntVal,
		constraints::int_linear::{
			BoolShape, DoubleIntVal, InjectiveRoles, LinComparator, LinearScheduling,
			NormalizedRhs, TermPart, UniqueSolution, admits_one_solution, bezout, bool_shape,
			census, count_reading,
			encode::{amo_clauses, at_most_k_clauses, at_most_weighted_clauses, decision_clauses},
			gcd, injective_parts, normalize_rhs, unique_assignment,
		},
		lower::{
			AtMostOneEncoding, CollectTerms, EncodeLevel, InjectivePropagation, Lowerer,
			PseudoBooleanEncoding,
		},
		model::{Model, deserialize::AnyView as ModelView, expressions::IntLinearExp, view::View},
		solver::{self, Decision, Solver, Status, Value, view::integer::IntView},
		views::LinearBoolView,
	};

	#[test]
	fn double_int_val() {
		assert_eq!(size_of::<DoubleIntVal>(), 2 * size_of::<IntVal>());
	}

	/// The number of literals in `soln` that hold.
	fn holding(soln: &[Value]) -> usize {
		soln.iter().filter(|&v| *v == Value::Bool(true)).count()
	}

	/// A Boolean term with the given coefficient, over a distinct literal.
	fn lit(scale: IntVal, index: i32) -> solver::View<IntVal> {
		solver::View(IntView::Bool(LinearBoolView::new(
			NonZero::new(scale).unwrap(),
			0,
			Decision(RawLit::from_raw(NonZeroI32::new(index).unwrap())),
		)))
	}

	/// The scheduling that lowering is configured with is taken by every
	/// constraint that does not choose one itself, and a constraint's own
	/// choice wins over it.
	#[test]
	#[traced_test]
	fn test_linear_scheduling_option() {
		for (option, own, expected) in [
			(LinearScheduling::Eager, None, "Bounds"),
			(LinearScheduling::Slack, None, "Slack"),
			(LinearScheduling::SlackEntailment, None, "Slack"),
			(
				LinearScheduling::Slack,
				Some(LinearScheduling::Eager),
				"Bounds",
			),
			(
				LinearScheduling::Eager,
				Some(LinearScheduling::Slack),
				"Slack",
			),
		] {
			let mut prb = Model::default();
			let x = prb.new_int_decision(0..=5);
			let y = prb.new_int_decision(0..=5);
			prb.linear(x + y)
				.le(5)
				.maybe_scheduling(own)
				.post()
				.unwrap();
			let (slv, _): (Solver, _) = prb.lower().linear_scheduling(option).to_solver().unwrap();
			let propagators = slv
				.engine
				.borrow()
				.propagators
				.iter()
				.map(|p| format!("{p:?}"))
				.collect_vec();
			assert_eq!(propagators.len(), 1, "{option:?} {own:?}");
			assert!(
				propagators[0].contains(expected),
				"{option:?} {own:?}: {}",
				propagators[0]
			);
		}
	}

	/// The scheduling strategy must not change what the propagator infers, only
	/// how often it runs, so every strategy has to admit the same solutions.
	#[test]
	#[traced_test]
	fn scheduling_preserves_solutions() {
		for scheduling in [
			LinearScheduling::Eager,
			LinearScheduling::Slack,
			LinearScheduling::SlackEntailment,
		] {
			let mut prb = Model::default();
			let r = prb.new_bool_decision();
			let a = prb.new_int_decision(1..=4);
			let b = prb.new_int_decision(1..=4);
			// A two-valued domain is backed by a Boolean, whose advisor arrives
			// through the literal path without a value to attribute the change to.
			let c = prb.new_int_decision(1..=2);

			// A `le`, a `ge` (negated terms) and a half-reified `le`, so that both
			// the plain and the reified propagator are covered in both directions.
			prb.linear(a * 2 + b + c)
				.le(9)
				.scheduling(scheduling)
				.post()
				.unwrap();
			prb.linear(a + b * 3 - c)
				.ge(2)
				.scheduling(scheduling)
				.post()
				.unwrap();
			prb.linear(a + b + c)
				.le(6)
				.implied_by(r)
				.scheduling(scheduling)
				.post()
				.unwrap();

			prb.expect_solutions(
				&[r.into(), a, b, c],
				expect![[r#"
    0, 1, 1, 1
    0, 1, 1, 2
    0, 1, 2, 1
    0, 1, 2, 2
    0, 1, 3, 1
    0, 1, 3, 2
    0, 1, 4, 1
    0, 1, 4, 2
    0, 2, 1, 1
    0, 2, 1, 2
    0, 2, 2, 1
    0, 2, 2, 2
    0, 2, 3, 1
    0, 2, 3, 2
    0, 2, 4, 1
    0, 3, 1, 1
    0, 3, 1, 2
    0, 3, 2, 1
    1, 1, 1, 1
    1, 1, 1, 2
    1, 1, 2, 1
    1, 1, 2, 2
    1, 1, 3, 1
    1, 1, 3, 2
    1, 1, 4, 1
    1, 2, 1, 1
    1, 2, 1, 2
    1, 2, 2, 1
    1, 2, 2, 2
    1, 2, 3, 1
    1, 3, 1, 1
    1, 3, 1, 2
    1, 3, 2, 1"#]],
			);
		}
	}

	/// The unit-weighted sum of `lits`, of which there is at least one.
	fn sum_of(lits: &[View<bool>]) -> IntLinearExp {
		lits[1..]
			.iter()
			.fold(IntLinearExp::from(lits[0] * 1), |acc, &l| acc + l * 1)
	}

	#[test]
	fn test_admits_one_solution() {
		// `2·b₁ + 2·b₂ = c` has solutions stepping by one, not two. Comparing a
		// span against the coefficient alone would call this unique when it has
		// two solutions, which is the soundness bug the divisor exists to stop.
		assert!(!admits_one_solution(2, 1, 2, 1));
		// `b₁ + b₂ = c` likewise has two solutions, which is what leaves a
		// two-literal parity to the Boolean shapes rather than this arm.
		assert!(!admits_one_solution(1, 1, 1, 1));
		// `b₁ + 2·b₂ = c` steps by two in `b₁`, which a span of one cannot hold
		// twice.
		assert!(admits_one_solution(1, 1, 2, 1));
		// A sign does not change how far apart the solutions are.
		assert!(admits_one_solution(-1, 1, 2, 1));
		// Unit coefficients over wide decisions are never unique.
		assert!(!admits_one_solution(1, 100, 1, 100));
		// A common divisor is taken from both coefficients, so scaling the whole
		// constraint cannot make it unique: `6x + 4y = 12` over `0..=3` has both
		// `(0, 3)` and `(2, 0)`.
		assert!(!admits_one_solution(6, 3, 4, 3));
		// Narrowing one span far enough does make it unique, since `y` then steps
		// further than its domain reaches.
		assert!(admits_one_solution(6, 2, 4, 2));
	}

	#[test]
	fn test_bezout() {
		let cases: [(DoubleIntVal, DoubleIntVal); 7] =
			[(1, 3), (3, 1), (6, 4), (-6, 4), (6, -4), (7, 13), (5, 5)];
		for (a, b) in cases {
			let (g, u) = bezout(a, b);
			assert!(g > 0);
			assert_eq!(a % g, 0);
			assert_eq!(b % g, 0);
			// The defining property, and the only one the caller relies on.
			assert_eq!((a * u - g).rem_euclid(b.abs()), 0, "a={a} b={b}");
		}
	}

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

	#[test]
	fn test_constraint_rewriting() {
		// Regression test for GitHub issue 233, where a `int_lin_le_reif` known
		// to be false was rewritten incorrectly. It allowed `a` to be 2.
		let mut prb = Model::default();
		let a = prb.new_int_decision(1..=2);
		let r: View<bool> = false.into();

		prb.linear(-a).le(-2).reified_by(r).post().unwrap();

		prb.expect_solutions(&[a], expect![[r#"1"#]]);
	}

	/// An equality states the same thing counted either way about, so the
	/// reading whose network is narrower is the one taken, and only an equality
	/// has a second reading to take.
	#[test]
	fn test_count_reading_prefers_the_narrower_side() {
		for (n, lo, hi, equality, reading) in [
			// A bound low over its literals is read as it stands.
			(12, 0, 3, true, Some((4, false))),
			// One high over them is read over their negations, where three
			// values stand for what would otherwise take twelve.
			(12, 10, 12, true, Some((3, true))),
			// The same bound at most, which has no second reading.
			(12, 10, 12, false, Some((12, false))),
			// A bound that passes the literals still reaches no further.
			(12, 2, 20, true, Some((11, true))),
			// Neither reading resolves fewer than the one value.
			(12, 12, 12, true, Some((1, true))),
			// A bound below one leaves no output to state it against.
			(12, -4, -1, true, None),
		] {
			assert_eq!(
				count_reading(n, lo, hi, equality),
				reading,
				"n = {n}, bound in {lo}..={hi}, equality = {equality}"
			);
		}
	}

	/// Every degenerate shape, at each of the three reifications, checked
	/// against the solution set that the propagators produce for it.
	///
	/// The models are built so that `bool_shape` reaches the intended arm: the
	/// terms are Boolean decisions with equal scales, so the bound counts
	/// literals.
	#[test]
	fn test_encode_all_but_one() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1).eq(2).post().unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c],
			EncodeLevel::AtMostOne,
			expect![[r#"
    false, true, true
    true, false, true
    true, true, false"#]],
		);
	}

	#[test]
	fn test_encode_all_but_one_half_reified() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1)
			.eq(2)
			.implied_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, r],
			EncodeLevel::AtMostOne,
			expect![[r#"
    false, false, false, false
    false, false, true, false
    false, true, false, false
    false, true, true, false
    false, true, true, true
    true, false, false, false
    true, false, true, false
    true, false, true, true
    true, true, false, false
    true, true, false, true
    true, true, true, false"#]],
		);
	}

	#[test]
	fn test_encode_all_false() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1).eq(0).post().unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c],
			EncodeLevel::Degenerate,
			expect![[r#"
    false, false, false"#]],
		);
	}

	#[test]
	fn test_encode_all_false_reified() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1)
			.eq(0)
			.reified_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, r],
			EncodeLevel::Degenerate,
			expect![[r#"
    false, false, true
    false, true, false
    true, false, false
    true, true, false"#]],
		);
	}

	#[test]
	fn test_encode_all_true() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1).eq(3).post().unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c],
			EncodeLevel::Degenerate,
			expect![[r#"
    true, true, true"#]],
		);
	}

	#[test]
	fn test_encode_all_true_reified() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1)
			.eq(2)
			.reified_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, r],
			EncodeLevel::Degenerate,
			expect![[r#"
    false, false, false
    false, true, false
    true, false, false
    true, true, true"#]],
		);
	}

	#[test]
	fn test_encode_at_most_one() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1).le(1).post().unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c],
			EncodeLevel::AtMostOne,
			expect![[r#"
    false, false, false
    false, false, true
    false, true, false
    true, false, false"#]],
		);
	}

	/// The counts that the encodings are documented at, read back from the
	/// statistics that lowering keeps: the ladder at `n + 1` decisions and
	/// `4n` clauses, and the grid of `r` rows and `c` columns at `2(r + c) + 2`
	/// and `2n + 5(r + c)`.
	#[test]
	fn test_encode_at_most_one_costs_as_documented() {
		let costs = |n: usize, amo: AtMostOneEncoding| {
			let mut prb = Model::default();
			let lits = prb.new_bool_decisions(n);
			prb.linear(sum_of(&lits)).le(1).post().unwrap();
			let (slv, _): (Solver, _) = prb
				.lower()
				.encode(EncodeLevel::AtMostOne)
				.encode_amo(amo)
				.to_solver()
				.unwrap();
			let stats = slv.init_statistics();
			(stats.auxiliary_decisions, stats.clauses)
		};
		assert_eq!(costs(3, AtMostOneEncoding::Ladder), (4, 12));
		assert_eq!(costs(30, AtMostOneEncoding::Ladder), (31, 120));
		// Three literals on a grid of two rows and two columns, which is the
		// larger network at that width.
		assert_eq!(costs(3, AtMostOneEncoding::Product), (10, 26));
		// Thirty literals fill a grid of five rows and six columns.
		assert_eq!(costs(30, AtMostOneEncoding::Product), (24, 115));
	}

	/// The price of the at-most-one family is the clause count that lowering
	/// keeps, for both networks, both constraints, and every width up to one
	/// past where the grid becomes the smaller network.
	#[test]
	fn test_encode_at_most_one_priced_exactly() {
		for n in 3..=40 {
			for amo in [AtMostOneEncoding::Ladder, AtMostOneEncoding::Product] {
				for exactly in [false, true] {
					let mut prb = Model::default();
					let lits = prb.new_bool_decisions(n);
					let builder = prb.linear(sum_of(&lits));
					if exactly {
						builder.eq(1).post().unwrap();
					} else {
						builder.le(1).post().unwrap();
					}
					let (slv, _): (Solver, _) = prb
						.lower()
						.encode(EncodeLevel::AtMostOne)
						.encode_amo(amo)
						.to_solver()
						.unwrap();
					assert_eq!(
						slv.init_statistics().clauses,
						amo_clauses(n, amo, exactly),
						"n = {n}, {amo:?}, exactly = {exactly}"
					);
				}
			}
		}
	}

	/// The price of a cardinality network is never below the clauses that
	/// lowering states, under either comparator, and it is the count itself
	/// where the literals fill their blocks and nothing folds out.
	#[test]
	fn test_encode_cardinality_priced_as_a_bound() {
		let mut exact = 0;
		for n in 4..=24 {
			for k in 2..n - 1 {
				for equality in [false, true] {
					let mut prb = Model::default();
					let lits = prb.new_bool_decisions(n);
					let builder = prb.linear(sum_of(&lits));
					let rhs = IntVal::try_from(k).unwrap();
					if equality {
						builder.eq(rhs).post().unwrap();
					} else {
						builder.le(rhs).post().unwrap();
					}
					let (slv, _): (Solver, _) = prb
						.lower()
						.encode(EncodeLevel::Cardinality)
						.to_solver()
						.unwrap();
					let stated = slv.init_statistics().clauses;
					let priced = at_most_k_clauses(n, k)
						+ if equality {
							at_most_k_clauses(n, n - k)
						} else {
							0
						};
					assert!(
						priced >= stated,
						"n = {n}, k = {k}, equality = {equality}: priced {priced} under {stated}"
					);
					exact += usize::from(priced == stated);
				}
			}
		}
		assert!(exact > 0, "the bound is never the count itself");
	}

	/// The price of a pseudo-Boolean constraint follows the totalizer it
	/// would build sum for sum, so it is the clause count that lowering keeps,
	/// for both encodings and both comparators.
	#[test]
	fn test_encode_pseudo_boolean_priced_exactly() {
		// A fixed sequence of weights, so that every run prices the same
		// constraints.
		let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
		let mut next = move || {
			seed ^= seed << 13;
			seed ^= seed >> 7;
			seed ^= seed << 17;
			seed
		};
		let mut checked = 0;
		for n in 2..=9 {
			for _ in 0..8 {
				let weights = (0..n)
					.map(|_| IntVal::try_from(next() % 9 + 1).unwrap())
					.collect_vec();
				// Equal weights are a cardinality constraint, and a common
				// divisor is folded out before the shape is read, which would
				// price other weights than these.
				let divisor = weights
					.iter()
					.fold(0, |g, &w| gcd(g, u64::try_from(w).unwrap()));
				if weights.iter().all_equal() || divisor != 1 {
					continue;
				}
				let total: IntVal = weights.iter().sum();
				// A weight past the bound fixes its literal before lowering,
				// and so does one the bound cannot do without under an
				// equality; the bounds between leave every term to the
				// encoder.
				let widest = *weights.iter().max().unwrap();
				let (lo, hi) = (widest, total - widest);
				if lo > hi {
					continue;
				}
				for rhs in [lo, (lo + hi) / 2, hi] {
					for equality in [false, true] {
						for pb in [PseudoBooleanEncoding::Gte, PseudoBooleanEncoding::Gmto] {
							let mut prb = Model::default();
							let lits = prb.new_bool_decisions(n);
							let sum =
								lits[1..].iter().zip(&weights[1..]).fold(
									IntLinearExp::from(lits[0] * weights[0]),
									|acc, (&l, &w)| acc + l * w,
								);
							// The totalizer's tree follows the order of the
							// terms, which is the order the expression
							// holds them in.
							let wide = sum
								.terms
								.values()
								.map(|&w| DoubleIntVal::from(w))
								.collect_vec();
							let builder = prb.linear(sum);
							let posted = if equality {
								builder.eq(rhs).post()
							} else {
								builder.le(rhs).post()
							};
							// A bound no subset of the weights meets is refused
							// at posting, and there is then nothing to price.
							if posted.is_err() {
								continue;
							}
							let Ok((slv, _)): Result<(Solver, _), _> = prb
								.lower()
								.encode(EncodeLevel::PseudoBoolean)
								.encode_pb(pb)
								.to_solver()
							else {
								continue;
							};
							// Only the weighted shape is priced; a bound the
							// weights make trivial or degenerate is a clause.
							if slv.init_statistics().auxiliary_decisions == 0 {
								continue;
							}
							let (bound, total) =
								(DoubleIntVal::from(rhs), DoubleIntVal::from(total));
							let priced = at_most_weighted_clauses(&wide, bound, pb)
								+ if equality {
									at_most_weighted_clauses(&wide, total - bound, pb)
								} else {
									0
								};
							assert_eq!(
								priced,
								slv.init_statistics().clauses,
								"{weights:?} {} {rhs} by {pb:?}",
								if equality { "=" } else { "<=" }
							);
							checked += 1;
						}
					}
				}
			}
		}
		assert!(checked > 100, "only {checked} constraints priced");
	}

	/// Each per-row limit leaves a constraint to its propagators exactly past
	/// the limit and encodes it at the limit, and the limits are read by the
	/// three families alone: a clause is a clause whatever they say.
	///
	/// The limits are given as the most terms, the greatest percentage, and
	/// the most clauses, each unset when `None`.
	#[test]
	fn test_encode_row_limits_fall_through_past_the_limit() {
		type Limits = (Option<usize>, Option<usize>, Option<usize>);
		let propagators = |mut prb: Model, level: EncodeLevel, (terms, ratio, clauses): Limits| {
			let (slv, _): (Solver, _) = prb
				.lower()
				.encode(level)
				.maybe_encode_max_terms(terms)
				.maybe_encode_max_ratio(ratio)
				.maybe_encode_max_clauses(clauses)
				.to_solver()
				.unwrap();
			slv.init_statistics().propagators
		};

		// At-most-one over five literals: the ladder is twenty clauses, and a
		// bound of one in five is twenty percent.
		let at_most_one = |limits: Limits| {
			let mut prb = Model::default();
			let lits = prb.new_bool_decisions(5);
			prb.linear(sum_of(&lits)).le(1).post().unwrap();
			propagators(prb, EncodeLevel::AtMostOne, limits)
		};
		assert_eq!(at_most_one((None, None, None)), 0);
		assert_eq!(at_most_one((Some(5), None, None)), 0);
		assert_eq!(at_most_one((Some(4), None, None)), 1);
		assert_eq!(at_most_one((None, Some(20), None)), 0);
		assert_eq!(at_most_one((None, Some(19), None)), 1);
		assert_eq!(at_most_one((None, None, Some(20))), 0);
		assert_eq!(at_most_one((None, None, Some(19))), 1);

		// Three of six literals, under both comparators: the bound is half of
		// the literals, and an equality is priced as two networks.
		let cardinality = |equality: bool, limits: Limits| {
			let mut prb = Model::default();
			let lits = prb.new_bool_decisions(6);
			let builder = prb.linear(sum_of(&lits));
			if equality {
				builder.eq(3).post().unwrap();
			} else {
				builder.le(3).post().unwrap();
			}
			propagators(prb, EncodeLevel::Cardinality, limits)
		};
		let one = at_most_k_clauses(6, 3);
		assert_eq!(cardinality(false, (None, Some(50), None)), 0);
		assert_eq!(cardinality(false, (None, Some(49), None)), 1);
		assert_eq!(cardinality(true, (None, Some(49), None)), 2);
		assert_eq!(cardinality(false, (None, None, Some(one))), 0);
		assert_eq!(cardinality(true, (None, None, Some(2 * one))), 0);
		assert_eq!(cardinality(true, (None, None, Some(2 * one - 1))), 2);

		// Weights one to four under a bound of five: half of what they reach.
		let pseudo_boolean = |limits: Limits| {
			let mut prb = Model::default();
			let lits = prb.new_bool_decisions(4);
			prb.linear(lits[0] * 1 + lits[1] * 2 + lits[2] * 3 + lits[3] * 4)
				.le(5)
				.post()
				.unwrap();
			propagators(prb, EncodeLevel::PseudoBoolean, limits)
		};
		let gte = at_most_weighted_clauses(&[1, 2, 3, 4], 5, PseudoBooleanEncoding::Gte);
		assert_eq!(pseudo_boolean((None, Some(50), None)), 0);
		assert_eq!(pseudo_boolean((None, Some(49), None)), 1);
		assert_eq!(pseudo_boolean((Some(3), None, None)), 1);
		assert_eq!(pseudo_boolean((None, None, Some(gte))), 0);
		assert_eq!(pseudo_boolean((None, None, Some(gte - 1))), 1);

		// Not all of three is one clause at the clause level, and the limits
		// do not reach it.
		let mut prb = Model::default();
		let lits = prb.new_bool_decisions(3);
		prb.linear(sum_of(&lits)).le(2).post().unwrap();
		let (slv, _): (Solver, _) = prb
			.lower()
			.encode(EncodeLevel::Degenerate)
			.encode_max_terms(1)
			.encode_max_ratio(0)
			.encode_max_clauses(0)
			.to_solver()
			.unwrap();
		assert_eq!(slv.init_statistics().propagators, 0);
		assert_eq!(slv.init_statistics().clauses, 1);
	}

	/// The ladder costs auxiliary decisions, so the degenerate level must leave
	/// the shape to its propagators.
	#[test]
	fn test_encode_at_most_one_falls_through_below_its_level() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1).le(1).post().unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c],
			EncodeLevel::Degenerate,
			expect![[r#"
    false, false, false
    false, false, true
    false, true, false
    true, false, false"#]],
		);
	}

	#[test]
	fn test_encode_at_most_one_half_reified() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1)
			.le(1)
			.implied_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, r],
			EncodeLevel::AtMostOne,
			expect![[r#"
    false, false, false, false
    false, false, false, true
    false, false, true, false
    false, false, true, true
    false, true, false, false
    false, true, false, true
    false, true, true, false
    true, false, false, false
    true, false, false, true
    true, false, true, false
    true, true, false, false
    true, true, true, false"#]],
		);
	}

	/// Thirty literals, so that the grid is the smaller network and no row or
	/// column is a single literal; the solutions of a constraint that wide are
	/// checked by their shape rather than written out.
	#[test]
	fn test_encode_at_most_one_product() {
		let mut prb = Model::default();
		let lits = prb.new_bool_decisions(30);
		prb.linear(sum_of(&lits)).le(1).post().unwrap();
		prb.assert_solutions_encoded_by(
			&lits,
			EncodeLevel::AtMostOne,
			AtMostOneEncoding::Product,
			31,
			|soln| holding(soln) <= 1,
		);
	}

	/// The grids too small for the product encoding to be the better bargain
	/// still have to state the constraint: a single literal, a full square,
	/// and a last row with one literal in it.
	#[test]
	fn test_encode_at_most_one_product_small() {
		for n in 1..=5_usize {
			let mut prb = Model::default();
			let lits = prb.new_bool_decisions(n);
			prb.linear(sum_of(&lits)).le(1).post().unwrap();
			prb.assert_solutions_encoded_by(
				&lits,
				EncodeLevel::AtMostOne,
				AtMostOneEncoding::Product,
				n + 1,
				|soln| holding(soln) <= 1,
			);
			let mut prb = Model::default();
			let lits = prb.new_bool_decisions(n);
			prb.linear(sum_of(&lits)).eq(1).post().unwrap();
			prb.assert_solutions_encoded_by(
				&lits,
				EncodeLevel::AtMostOne,
				AtMostOneEncoding::Product,
				n,
				|soln| holding(soln) == 1,
			);
		}
	}

	/// A fully reified `AtMostOne` asks for the converse direction, which the
	/// ladder does not state, so it must keep falling through to its
	/// propagators.
	#[test]
	fn test_encode_at_most_one_reified_falls_through() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1)
			.le(1)
			.reified_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, r],
			EncodeLevel::AtMostOne,
			expect![[r#"
    false, false, false, true
    false, false, true, true
    false, true, false, true
    false, true, true, false
    true, false, false, true
    true, false, true, false
    true, true, false, false
    true, true, true, false"#]],
		);
	}

	/// Five literals leave three rungs to carry along, so the ladder is walked
	/// rather than only entered and left.
	#[test]
	fn test_encode_at_most_one_wide() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let d = prb.new_bool_decision();
		let e = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1 + d * 1 + e * 1)
			.le(1)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, d, e],
			EncodeLevel::AtMostOne,
			expect![[r#"
    false, false, false, false, false
    false, false, false, false, true
    false, false, false, true, false
    false, false, true, false, false
    false, true, false, false, false
    true, false, false, false, false"#]],
		);
	}

	/// Every small weighted sum that holds a group of like terms, checked with
	/// the like terms gathered by each rule against the same constraint left
	/// The injective ternary rows a model produces reach the domain consistent
	/// propagator through the lowering option, and agree with the bounds
	/// propagators on every solution: the plain lookup, a scaled `y` with
	/// offsets and a negative packed term, and the same rows reified, which
	/// stay on the bounds propagators.
	#[test]
	fn test_injective_lowering_matches_bounds() {
		let solutions = |scale_x: IntVal,
		                 scale_y: IntVal,
		                 scale_xy: IntVal,
		                 rhs: IntVal,
		                 reified: bool,
		                 injective: InjectivePropagation| {
			let mut prb = Model::default();
			let x = prb.new_int_decision(IntSet::from_iter([0..=1, 3..=4]));
			let y = prb.new_int_decision(IntSet::from_iter([0..=0, 2..=2]));
			let xy = prb.new_int_decision(IntSet::from_iter([-40..=-30, -12..=3, 5..=6, 11..=24]));
			let mut vars = vec![ModelView::from(x), ModelView::from(y), ModelView::from(xy)];
			let r = reified.then(|| prb.new_bool_decision());
			let lin = prb
				.linear(x * scale_x + y * scale_y + xy * scale_xy)
				.eq(rhs);
			if let Some(r) = r {
				vars.push(ModelView::from(r));
				lin.implied_by(r).post().unwrap();
			} else {
				lin.post().unwrap();
			}
			let (mut slv, map): (Solver, _) = prb.lower().injective(injective).to_solver().unwrap();
			// The unreified row is one specialised propagator, no propagator
			// under the clause encoding, or two bounds propagators; the
			// reified row stays on the bounds propagators.
			let propagators = slv.engine.borrow().propagators.len();
			match (injective, reified) {
				(InjectivePropagation::TernaryBounds | InjectivePropagation::Domain, false) => {
					assert_eq!(propagators, 1);
				}
				(InjectivePropagation::Clauses, false) => assert_eq!(propagators, 0),
				_ => assert_eq!(propagators, 2),
			}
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
			solns
		};
		for (scale_x, scale_y, scale_xy, rhs) in [(5, 1, -1, 0), (-5, 2, 1, 3), (5, -1, -1, -7)] {
			for reified in [false, true] {
				let bounds = solutions(
					scale_x,
					scale_y,
					scale_xy,
					rhs,
					reified,
					InjectivePropagation::Bounds,
				);
				assert!(!bounds.is_empty());
				for injective in [
					InjectivePropagation::TernaryBounds,
					InjectivePropagation::Domain,
					InjectivePropagation::Clauses,
				] {
					let other = solutions(scale_x, scale_y, scale_xy, rhs, reified, injective);
					assert_eq!(
						bounds, other,
						"scale_x = {scale_x}, scale_y = {scale_y}, scale_xy = {scale_xy}, rhs = {rhs}, reified = {reified}, {injective:?}"
					);
				}
			}
		}
	}

	/// A row whose packed term is wider than the encoding limit stays on the
	/// two bounds propagators under the clause encoding and the domain
	/// propagator, and goes to the one specialised bounds propagator.
	#[test]
	#[traced_test]
	fn test_injective_lowering_cap() {
		for (injective, propagators) in [
			(InjectivePropagation::Bounds, 2),
			(InjectivePropagation::TernaryBounds, 1),
			(InjectivePropagation::Domain, 2),
			(InjectivePropagation::Clauses, 2),
		] {
			let mut prb = Model::default();
			let x = prb.new_int_decision(0..=499);
			let y = prb.new_int_decision(0..=9);
			let xy = prb.new_int_decision(0..=4999);
			prb.linear(x * 10 + y - xy).eq(0).post().unwrap();
			let (slv, _): (Solver, _) = prb.lower().injective(injective).to_solver().unwrap();
			assert_eq!(
				slv.engine.borrow().propagators.len(),
				propagators,
				"{injective:?}"
			);
		}
	}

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

	/// Every count into a decision that fits in a small enumeration, checked
	/// against the propagators over the shapes of bound the encoding
	/// distinguishes: one the literals cannot reach, one they exactly reach,
	/// one past them, and one that can be negative.
	///
	/// The widths up to `n` leave the network one sorted block, and the narrow
	/// bounds over more literals leave it several folded together by the
	/// truncated merge, which is the only place a two-way reading could lose a
	/// position.
	#[test]
	fn test_encode_bool_count_matches_propagators() {
		let solutions = |n: usize, lo: IntVal, hi: IntVal, reified: bool, count: bool| {
			let mut prb = Model::default();
			let lits = prb.new_bool_decisions(n);
			let y = prb.new_int_decision(lo..=hi);
			let sum = lits[2..]
				.iter()
				.fold(lits[0] * 1 + lits[1] * 1, |acc, &l| acc + l * 1);
			let mut vars = lits.iter().map(|&l| ModelView::from(l)).collect_vec();
			vars.push(ModelView::from(y));
			let posted = if reified {
				let r = prb.new_bool_decision();
				vars.push(ModelView::from(r));
				prb.linear(sum).eq(y).implied_by(r).post()
			} else {
				prb.linear(sum).eq(y).post()
			};
			// A model the builder already refuses has no solutions to compare,
			// and it refuses it before either level is reached.
			if posted.is_err() {
				return None;
			}
			let Ok((mut slv, map)): Result<(Solver, _), _> =
				prb.lower().encode_count(count).to_solver()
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
		// A half-reified constraint that does not hold leaves every literal
		// free, so its enumeration is the whole cube and only the widths that
		// stay small are asked for it.
		let cases = (2..=8)
			.flat_map(|n| {
				let v = IntVal::try_from(n).unwrap();
				[
					(0, v),
					(0, v + 3),
					(-2, v + 2),
					(0, 0),
					(v, v),
					(1, 2),
					(2, v),
					(-3, -1),
					(v + 1, v + 4),
				]
				.map(|(lo, hi)| (n, lo, hi, true))
			})
			.chain(
				[9_usize, 12, 17]
					.into_iter()
					.flat_map(|n| [(0, 2), (1, 2), (0, 3)].map(|(lo, hi)| (n, lo, hi, false))),
			);
		for (n, lo, hi, reify) in cases {
			if lo > hi {
				continue;
			}
			for reified in [false, true] {
				if reified && !reify {
					continue;
				}
				assert_eq!(
					solutions(n, lo, hi, reified, false),
					solutions(n, lo, hi, reified, true),
					"n = {n}, y in {lo}..={hi}, reified = {reified}"
				);
			}
		}
	}

	#[test]
	fn test_encode_cardinality_eq() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let d = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1 + d * 1)
			.eq(2)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, d],
			EncodeLevel::Cardinality,
			expect![[r#"
    false, false, true, true
    false, true, false, true
    false, true, true, false
    true, false, false, true
    true, false, true, false
    true, true, false, false"#]],
		);
	}

	#[test]
	fn test_encode_cardinality_eq_half_reified() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let d = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1 + d * 1)
			.eq(2)
			.implied_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, d, r],
			EncodeLevel::Cardinality,
			expect![[r#"
    false, false, false, false, false
    false, false, false, true, false
    false, false, true, false, false
    false, false, true, true, false
    false, false, true, true, true
    false, true, false, false, false
    false, true, false, true, false
    false, true, false, true, true
    false, true, true, false, false
    false, true, true, false, true
    false, true, true, true, false
    true, false, false, false, false
    true, false, false, true, false
    true, false, false, true, true
    true, false, true, false, false
    true, false, true, false, true
    true, false, true, true, false
    true, true, false, false, false
    true, true, false, false, true
    true, true, false, true, false
    true, true, true, false, false
    true, true, true, true, false"#]],
		);
	}

	/// Six literals round the network up to eight, so the padding that the
	/// comparators fold away is carried through a whole merge.
	#[test]
	fn test_encode_cardinality_eq_padded() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let d = prb.new_bool_decision();
		let e = prb.new_bool_decision();
		let f = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1 + d * 1 + e * 1 + f * 1)
			.eq(3)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, d, e, f],
			EncodeLevel::Cardinality,
			expect![[r#"
    false, false, false, true, true, true
    false, false, true, false, true, true
    false, false, true, true, false, true
    false, false, true, true, true, false
    false, true, false, false, true, true
    false, true, false, true, false, true
    false, true, false, true, true, false
    false, true, true, false, false, true
    false, true, true, false, true, false
    false, true, true, true, false, false
    true, false, false, false, true, true
    true, false, false, true, false, true
    true, false, false, true, true, false
    true, false, true, false, false, true
    true, false, true, false, true, false
    true, false, true, true, false, false
    true, true, false, false, false, true
    true, true, false, false, true, false
    true, true, false, true, false, false
    true, true, true, false, false, false"#]],
		);
	}

	/// The network costs auxiliary decisions, so a level below its own must
	/// leave the shape to its propagators.
	#[test]
	fn test_encode_cardinality_falls_through_below_its_level() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let d = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1 + d * 1)
			.le(2)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, d],
			EncodeLevel::AtMostOne,
			expect![[r#"
    false, false, false, false
    false, false, false, true
    false, false, true, false
    false, false, true, true
    false, true, false, false
    false, true, false, true
    false, true, true, false
    true, false, false, false
    true, false, false, true
    true, false, true, false
    true, true, false, false"#]],
		);
	}

	#[test]
	fn test_encode_cardinality_le() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let d = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1 + d * 1)
			.le(2)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, d],
			EncodeLevel::Cardinality,
			expect![[r#"
    false, false, false, false
    false, false, false, true
    false, false, true, false
    false, false, true, true
    false, true, false, false
    false, true, false, true
    false, true, true, false
    true, false, false, false
    true, false, false, true
    true, false, true, false
    true, true, false, false"#]],
		);
	}

	#[test]
	fn test_encode_cardinality_le_half_reified() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let d = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1 + d * 1)
			.le(2)
			.implied_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, d, r],
			EncodeLevel::Cardinality,
			expect![[r#"
    false, false, false, false, false
    false, false, false, false, true
    false, false, false, true, false
    false, false, false, true, true
    false, false, true, false, false
    false, false, true, false, true
    false, false, true, true, false
    false, false, true, true, true
    false, true, false, false, false
    false, true, false, false, true
    false, true, false, true, false
    false, true, false, true, true
    false, true, true, false, false
    false, true, true, false, true
    false, true, true, true, false
    true, false, false, false, false
    true, false, false, false, true
    true, false, false, true, false
    true, false, false, true, true
    true, false, true, false, false
    true, false, true, false, true
    true, false, true, true, false
    true, true, false, false, false
    true, true, false, false, true
    true, true, false, true, false
    true, true, true, false, false
    true, true, true, true, false"#]],
		);
	}

	/// Padding and a bound below the width at once, so that the outputs the
	/// network drops and the ones a comparator folds a constant out of are both
	/// in play.
	#[test]
	fn test_encode_cardinality_le_padded() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let d = prb.new_bool_decision();
		let e = prb.new_bool_decision();
		let f = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1 + d * 1 + e * 1 + f * 1)
			.le(2)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, d, e, f],
			EncodeLevel::Cardinality,
			expect![[r#"
    false, false, false, false, false, false
    false, false, false, false, false, true
    false, false, false, false, true, false
    false, false, false, false, true, true
    false, false, false, true, false, false
    false, false, false, true, false, true
    false, false, false, true, true, false
    false, false, true, false, false, false
    false, false, true, false, false, true
    false, false, true, false, true, false
    false, false, true, true, false, false
    false, true, false, false, false, false
    false, true, false, false, false, true
    false, true, false, false, true, false
    false, true, false, true, false, false
    false, true, true, false, false, false
    true, false, false, false, false, false
    true, false, false, false, false, true
    true, false, false, false, true, false
    true, false, false, true, false, false
    true, false, true, false, false, false
    true, true, false, false, false, false"#]],
		);
	}

	/// Nine literals bounded at two fill three blocks of the cardinality
	/// network, so a merge is asked to take a run that an earlier merge already
	/// cut short, which is where a wrong cut would compound rather than show up
	/// once.
	#[test]
	fn test_encode_cardinality_le_three_blocks() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let d = prb.new_bool_decision();
		let e = prb.new_bool_decision();
		let f = prb.new_bool_decision();
		let g = prb.new_bool_decision();
		let h = prb.new_bool_decision();
		let i = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1 + d * 1 + e * 1 + f * 1 + g * 1 + h * 1 + i * 1)
			.le(2)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, d, e, f, g, h, i],
			EncodeLevel::Cardinality,
			expect![[r#"
    false, false, false, false, false, false, false, false, false
    false, false, false, false, false, false, false, false, true
    false, false, false, false, false, false, false, true, false
    false, false, false, false, false, false, false, true, true
    false, false, false, false, false, false, true, false, false
    false, false, false, false, false, false, true, false, true
    false, false, false, false, false, false, true, true, false
    false, false, false, false, false, true, false, false, false
    false, false, false, false, false, true, false, false, true
    false, false, false, false, false, true, false, true, false
    false, false, false, false, false, true, true, false, false
    false, false, false, false, true, false, false, false, false
    false, false, false, false, true, false, false, false, true
    false, false, false, false, true, false, false, true, false
    false, false, false, false, true, false, true, false, false
    false, false, false, false, true, true, false, false, false
    false, false, false, true, false, false, false, false, false
    false, false, false, true, false, false, false, false, true
    false, false, false, true, false, false, false, true, false
    false, false, false, true, false, false, true, false, false
    false, false, false, true, false, true, false, false, false
    false, false, false, true, true, false, false, false, false
    false, false, true, false, false, false, false, false, false
    false, false, true, false, false, false, false, false, true
    false, false, true, false, false, false, false, true, false
    false, false, true, false, false, false, true, false, false
    false, false, true, false, false, true, false, false, false
    false, false, true, false, true, false, false, false, false
    false, false, true, true, false, false, false, false, false
    false, true, false, false, false, false, false, false, false
    false, true, false, false, false, false, false, false, true
    false, true, false, false, false, false, false, true, false
    false, true, false, false, false, false, true, false, false
    false, true, false, false, false, true, false, false, false
    false, true, false, false, true, false, false, false, false
    false, true, false, true, false, false, false, false, false
    false, true, true, false, false, false, false, false, false
    true, false, false, false, false, false, false, false, false
    true, false, false, false, false, false, false, false, true
    true, false, false, false, false, false, false, true, false
    true, false, false, false, false, false, true, false, false
    true, false, false, false, false, true, false, false, false
    true, false, false, false, true, false, false, false, false
    true, false, false, true, false, false, false, false, false
    true, false, true, false, false, false, false, false, false
    true, true, false, false, false, false, false, false, false"#]],
		);
	}

	/// A bound well below the width leaves the network asking for fewer outputs
	/// than a half of it produces, which is the case that drops the rest.
	#[test]
	fn test_encode_cardinality_le_truncated() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let d = prb.new_bool_decision();
		let e = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1 + d * 1 + e * 1)
			.le(2)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, d, e],
			EncodeLevel::Cardinality,
			expect![[r#"
    false, false, false, false, false
    false, false, false, false, true
    false, false, false, true, false
    false, false, false, true, true
    false, false, true, false, false
    false, false, true, false, true
    false, false, true, true, false
    false, true, false, false, false
    false, true, false, false, true
    false, true, false, true, false
    false, true, true, false, false
    true, false, false, false, false
    true, false, false, false, true
    true, false, false, true, false
    true, false, true, false, false
    true, true, false, false, false"#]],
		);
	}

	/// A fully reified cardinality constraint asks for the converse direction,
	/// which the network does not state, so it must keep falling through to its
	/// propagators.
	#[test]
	fn test_encode_cardinality_reified_falls_through() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let d = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1 + d * 1)
			.le(2)
			.reified_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, d, r],
			EncodeLevel::Cardinality,
			expect![[r#"
    false, false, false, false, true
    false, false, false, true, true
    false, false, true, false, true
    false, false, true, true, true
    false, true, false, false, true
    false, true, false, true, true
    false, true, true, false, true
    false, true, true, true, false
    true, false, false, false, true
    true, false, false, true, true
    true, false, true, false, true
    true, false, true, true, false
    true, true, false, false, true
    true, true, false, true, false
    true, true, true, false, false
    true, true, true, true, false"#]],
		);
	}

	#[test]
	fn test_encode_clause() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1).le(2).post().unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c],
			EncodeLevel::Degenerate,
			expect![[r#"
    false, false, false
    false, false, true
    false, true, false
    false, true, true
    true, false, false
    true, false, true
    true, true, false"#]],
		);
	}

	#[test]
	fn test_encode_clause_half_reified() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1)
			.le(1)
			.implied_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, r],
			EncodeLevel::Degenerate,
			expect![[r#"
    false, false, false
    false, false, true
    false, true, false
    false, true, true
    true, false, false
    true, false, true
    true, true, false"#]],
		);
	}

	#[test]
	fn test_encode_clause_reified() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1)
			.le(1)
			.reified_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, r],
			EncodeLevel::Degenerate,
			expect![[r#"
    false, false, true
    false, true, true
    true, false, true
    true, true, false"#]],
		);
	}

	/// The budget is spent over a whole lowering rather than held against one
	/// constraint, so the counts a model states after it runs out are the ones
	/// left to their propagators.
	///
	/// Each encoded count takes away the two bounds propagators that an
	/// unreified equality posts, which is what says how many of the three
	/// counts the budget reached. The solutions are the same however many that
	/// is, since the propagators state what the network would have.
	#[test]
	fn test_encode_count_budget_is_cumulative() {
		const COUNTS: usize = 3;
		const WIDTH: usize = 3;

		let one = decision_clauses(WIDTH, WIDTH, true);

		let lower = |budget: usize| {
			let mut prb = Model::default();
			let mut vars = Vec::new();
			for _ in 0..COUNTS {
				let lits = prb.new_bool_decisions(WIDTH);
				let y = prb.new_int_decision(0..=IntVal::try_from(WIDTH).unwrap());
				let sum = lits[2..]
					.iter()
					.fold(lits[0] * 1 + lits[1] * 1, |acc, &l| acc + l * 1);
				prb.linear(sum).eq(y).post().unwrap();
				vars.extend(lits.iter().map(|&l| ModelView::from(l)));
				vars.push(ModelView::from(y));
			}
			let (mut slv, map): (Solver, _) = prb
				.lower()
				.encode_count(true)
				.count_budget(budget)
				.to_solver()
				.unwrap();
			let propagators = slv.init_statistics().propagators;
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
			(propagators, solns)
		};

		// A budget below the price of one count reaches none of them, and is
		// the propagator count the others are read against.
		let (unencoded, expected) = lower(one - 1);
		for encoded in 1..=COUNTS {
			let (propagators, solns) = lower(encoded * one);
			assert_eq!(
				unencoded - 2 * encoded,
				propagators,
				"a budget of {} clauses should reach {encoded} of the {COUNTS} counts",
				encoded * one
			);
			assert_eq!(expected, solns, "encoded = {encoded}");
		}
	}

	/// The count channelled onto a decision that ranges exactly as far as the
	/// count does, which is the shape as the census finds it most often.
	#[test]
	fn test_encode_count_eq_exact() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let y = prb.new_int_decision(0..=3);
		prb.linear(a * 1 + b * 1 + c * 1 - y).eq(0).post().unwrap();
		prb.expect_solutions_count_encoded(
			&[
				ModelView::from(a),
				ModelView::from(b),
				ModelView::from(c),
				ModelView::from(y),
			],
			expect![[r#"
    false, false, false, 0
    false, false, true, 1
    false, true, false, 1
    false, true, true, 2
    true, false, false, 1
    true, false, true, 2
    true, true, false, 2
    true, true, true, 3"#]],
		);
	}

	/// Half reification leaves the whole channelling conditional, so a false
	/// reification constrains neither the count nor the decision.
	#[test]
	fn test_encode_count_eq_half_reified() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let y = prb.new_int_decision(0..=1);
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 - y)
			.eq(0)
			.implied_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_count_encoded(
			&[
				ModelView::from(a),
				ModelView::from(b),
				ModelView::from(y),
				ModelView::from(r),
			],
			expect![[r#"
    false, false, 0, false
    false, false, 0, true
    false, false, 1, false
    false, true, 0, false
    false, true, 1, false
    false, true, 1, true
    true, false, 0, false
    true, false, 1, false
    true, false, 1, true
    true, true, 0, false
    true, true, 1, false"#]],
		);
	}

	/// A decision narrower than the count, which is what lets the network stop
	/// short: only the values `y` can take need an output to stand beside.
	#[test]
	fn test_encode_count_eq_narrow() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let d = prb.new_bool_decision();
		let y = prb.new_int_decision(1..=2);
		prb.linear(a * 1 + b * 1 + c * 1 + d * 1 - y)
			.eq(0)
			.post()
			.unwrap();
		prb.expect_solutions_count_encoded(
			&[
				ModelView::from(a),
				ModelView::from(b),
				ModelView::from(c),
				ModelView::from(d),
				ModelView::from(y),
			],
			expect![[r#"
    false, false, false, true, 1
    false, false, true, false, 1
    false, false, true, true, 2
    false, true, false, false, 1
    false, true, false, true, 2
    false, true, true, false, 2
    true, false, false, false, 1
    true, false, false, true, 2
    true, false, true, false, 2
    true, true, false, false, 2"#]],
		);
	}

	/// A decision scaled past the step the count takes, which no order literal
	/// can follow, so the shape is recognised and left to the propagators.
	#[test]
	fn test_encode_count_eq_scaled() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let y = prb.new_int_decision(0..=2);
		prb.linear(a * 1 + b * 1 + c * 1 - y * 2)
			.eq(0)
			.post()
			.unwrap();
		prb.expect_solutions_count_encoded(
			&[
				ModelView::from(a),
				ModelView::from(b),
				ModelView::from(c),
				ModelView::from(y),
			],
			expect![[r#"
    false, false, false, 0
    false, true, true, 1
    true, false, true, 1
    true, true, false, 1"#]],
		);
	}

	/// The count against a decision it is offset from, and under `<=` rather
	/// than `=`, which states one of the two networks rather than both.
	#[test]
	fn test_encode_count_le_offset() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let y = prb.new_int_decision(0..=2);
		prb.linear(a * 1 + b * 1 + c * 1 - y).le(1).post().unwrap();
		prb.expect_solutions_count_encoded(
			&[
				ModelView::from(a),
				ModelView::from(b),
				ModelView::from(c),
				ModelView::from(y),
			],
			expect![[r#"
    false, false, false, 0
    false, false, false, 1
    false, false, false, 2
    false, false, true, 0
    false, false, true, 1
    false, false, true, 2
    false, true, false, 0
    false, true, false, 1
    false, true, false, 2
    false, true, true, 1
    false, true, true, 2
    true, false, false, 0
    true, false, false, 1
    true, false, false, 2
    true, false, true, 1
    true, false, true, 2
    true, true, false, 1
    true, true, false, 2
    true, true, true, 2"#]],
		);
	}

	/// The channelling held to the propagators over every shape it recognises
	/// within a small range, rather than only the five written out beside this.
	///
	/// Two to four literals, decisions of every width and offset the range
	/// admits, coefficients on either side of the step the count takes, and
	/// both comparators. Each model is solved twice and the two solution sets
	/// must agree, which is the same check `expect_solutions_encoded` makes and
	/// the only one that reaches a combination nobody thought to write down.
	#[test]
	fn test_encode_count_matches_propagators() {
		let solutions = |scale: IntVal,
		                 lo: IntVal,
		                 hi: IntVal,
		                 n: usize,
		                 rhs: IntVal,
		                 equality: bool,
		                 count: bool| {
			let mut prb = Model::default();
			let bools = (0..n).map(|_| prb.new_bool_decision()).collect_vec();
			let y = prb.new_int_decision(lo..=hi);
			let mut sum = bools[0] * 1 + y * scale;
			for &b in &bools[1..] {
				sum += b * 1;
			}
			let builder = prb.linear(sum);
			// A right-hand side the terms cannot reach is refused at posting,
			// and there is no encoding to compare on a model that never lowers.
			if if equality {
				builder.eq(rhs).post()
			} else {
				builder.le(rhs).post()
			}
			.is_err()
			{
				return None;
			}
			let vars = bools
				.into_iter()
				.map(ModelView::from)
				.chain([ModelView::from(y)])
				.collect_vec();
			let (mut slv, map): (Solver, _) = prb.lower().encode_count(count).to_solver().ok()?;
			let vars = vars
				.iter()
				.map(|v| map.get_any(&mut slv, v.clone()))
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
		for n in 2..=4 {
			for scale in [-2, -1, 1, 2] {
				for lo in -2..=1 {
					for width in 0..=3 {
						for rhs in -2..=4 {
							for equality in [true, false] {
								let hi = lo + width;
								assert_eq!(
									solutions(scale, lo, hi, n, rhs, equality, false),
									solutions(scale, lo, hi, n, rhs, equality, true),
									"n={n} scale={scale} y in {lo}..={hi} rhs={rhs} eq={equality}"
								);
							}
						}
					}
				}
			}
		}
	}

	/// The count into a decision is its own switch: no level of the ladder
	/// encodes it, and the switch encodes it at every level.
	///
	/// The solutions are the same either way, so the propagator count is what
	/// separates the two: the arm replaces the pair of bounds propagators that
	/// an unreified equality posts.
	#[test]
	fn test_encode_count_is_its_own_switch() {
		let propagators = |level: EncodeLevel, count: bool| {
			let mut prb = Model::default();
			let lits = prb.new_bool_decisions(4);
			let y = prb.new_int_decision(0..=4);
			let sum = lits[2..]
				.iter()
				.fold(lits[0] * 1 + lits[1] * 1, |acc, &l| acc + l * 1);
			prb.linear(sum).eq(y).post().unwrap();
			let (slv, _): (Solver, _) = prb
				.lower()
				.encode(level)
				.encode_count(count)
				.to_solver()
				.unwrap();
			slv.init_statistics().propagators
		};
		let left = propagators(EncodeLevel::None, false);
		assert_eq!(
			left,
			propagators(EncodeLevel::PseudoBoolean, false),
			"no level of the ladder should touch the count"
		);
		assert_eq!(
			left - 2,
			propagators(EncodeLevel::None, true),
			"the switch should take away the two propagators of an unreified equality"
		);
		assert_eq!(left - 2, propagators(EncodeLevel::PseudoBoolean, true));
	}

	/// A wider `ExactlyOne` costs an auxiliary decision, so it is not
	/// degenerate and must keep falling through to its propagators at that
	/// level.
	#[test]
	fn test_encode_exactly_one_of_three_falls_through() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1).eq(1).post().unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c],
			EncodeLevel::Degenerate,
			expect![[r#"
    false, false, true
    false, true, false
    true, false, false"#]],
		);
	}

	#[test]
	fn test_encode_exactly_one_of_three_ladder() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1).eq(1).post().unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c],
			EncodeLevel::AtMostOne,
			expect![[r#"
    false, false, true
    false, true, false
    true, false, false"#]],
		);
	}

	#[test]
	fn test_encode_exactly_one_of_three_ladder_half_reified() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1)
			.eq(1)
			.implied_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, r],
			EncodeLevel::AtMostOne,
			expect![[r#"
    false, false, false, false
    false, false, true, false
    false, false, true, true
    false, true, false, false
    false, true, false, true
    false, true, true, false
    true, false, false, false
    true, false, false, true
    true, false, true, false
    true, true, false, false
    true, true, true, false"#]],
		);
	}

	/// A fully reified `ExactlyOne` asks for the converse direction, which the
	/// ladder does not state, so it must keep falling through to its
	/// propagators. Were it encoded forward-only, the reification would be left
	/// free to be false on a solution and this would gain solutions.
	#[test]
	fn test_encode_exactly_one_of_three_reified_falls_through() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1)
			.eq(1)
			.reified_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, r],
			EncodeLevel::AtMostOne,
			expect![[r#"
    false, false, false, false
    false, false, true, true
    false, true, false, true
    false, true, true, false
    true, false, false, true
    true, false, true, false
    true, true, false, false
    true, true, true, false"#]],
		);
	}

	#[test]
	fn test_encode_exactly_one_of_two() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1).eq(1).post().unwrap();
		prb.expect_solutions_encoded(
			&[a, b],
			EncodeLevel::Degenerate,
			expect![[r#"
    false, true
    true, false"#]],
		);
	}

	#[test]
	fn test_encode_exactly_one_of_two_reified() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1)
			.eq(1)
			.reified_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, r],
			EncodeLevel::Degenerate,
			expect![[r#"
    false, false, false
    false, true, true
    true, false, true
    true, true, false"#]],
		);
	}

	#[test]
	fn test_encode_exactly_one_product() {
		let mut prb = Model::default();
		let lits = prb.new_bool_decisions(30);
		prb.linear(sum_of(&lits)).eq(1).post().unwrap();
		prb.assert_solutions_encoded_by(
			&lits,
			EncodeLevel::AtMostOne,
			AtMostOneEncoding::Product,
			30,
			|soln| holding(soln) == 1,
		);
	}

	/// Where the reification is false the encoding must constrain nothing, so
	/// a second constraint keeps the solutions there few enough to enumerate:
	/// all but at most one literal hold, which is itself the all-but-one shape
	/// on a grid, and which no exactly-one solution satisfies.
	#[test]
	fn test_encode_exactly_one_product_half_reified() {
		let mut prb = Model::default();
		let lits = prb.new_bool_decisions(30);
		let r = prb.new_bool_decision();
		prb.linear(sum_of(&lits))
			.eq(1)
			.implied_by(r)
			.post()
			.unwrap();
		prb.linear(sum_of(&lits)).ge(29).post().unwrap();
		let mut vars = lits.iter().map(|&l| ModelView::from(l)).collect_vec();
		vars.push(ModelView::from(r));
		prb.assert_solutions_encoded_by(
			&vars,
			EncodeLevel::AtMostOne,
			AtMostOneEncoding::Product,
			31,
			|soln| {
				let (lits, r) = soln.split_at(30);
				r[0] == Value::Bool(false) && holding(lits) >= 29
			},
		);
	}

	/// The reified clauses with the reification holding, which is the plain
	/// encoding with one literal more in every clause.
	#[test]
	fn test_encode_exactly_one_product_half_reified_holding() {
		let mut prb = Model::default();
		let lits = prb.new_bool_decisions(30);
		let r = prb.new_bool_decision();
		prb.linear(sum_of(&lits))
			.eq(1)
			.implied_by(r)
			.post()
			.unwrap();
		prb.linear(r * 1).ge(1).post().unwrap();
		let mut vars = lits.iter().map(|&l| ModelView::from(l)).collect_vec();
		vars.push(ModelView::from(r));
		prb.assert_solutions_encoded_by(
			&vars,
			EncodeLevel::AtMostOne,
			AtMostOneEncoding::Product,
			30,
			|soln| {
				let (lits, r) = soln.split_at(30);
				r[0] == Value::Bool(true) && holding(lits) == 1
			},
		);
	}

	#[test]
	fn test_encode_not_exactly_k_of_two() {
		// Each of the three bounds a two-literal disequality can take.
		for (k, expected) in [
			(
				0,
				expect![[r#"
    false, true
    true, false
    true, true"#]],
			),
			(
				1,
				expect![[r#"
    false, false
    true, true"#]],
			),
			(
				2,
				expect![[r#"
    false, false
    false, true
    true, false"#]],
			),
		] {
			let mut prb = Model::default();
			let a = prb.new_bool_decision();
			let b = prb.new_bool_decision();
			prb.linear(a * 1 + b * 1).ne(k).post().unwrap();
			prb.expect_solutions_encoded(&[a, b], EncodeLevel::Degenerate, expected);
		}
	}

	#[test]
	fn test_encode_not_exactly_k_of_two_reified() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1)
			.ne(1)
			.reified_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, r],
			EncodeLevel::Degenerate,
			expect![[r#"
    false, false, true
    false, true, false
    true, false, false
    true, true, true"#]],
		);
	}

	/// The two networks on the same constraint, read back from the statistics
	/// that lowering keeps: twenty terms weighted one to twenty, bounded at a
	/// hundred, which is wide enough for the modulus to pay for itself.
	#[test]
	fn test_encode_pseudo_boolean_costs_by_encoding() {
		let costs = |pb: PseudoBooleanEncoding| {
			let mut prb = Model::default();
			let lits = prb.new_bool_decisions(20);
			let sum = lits
				.iter()
				.enumerate()
				.skip(1)
				.fold(IntLinearExp::from(lits[0] * 1), |acc, (i, &l)| {
					acc + l * (i as IntVal + 1)
				});
			prb.linear(sum).le(100).post().unwrap();
			let (slv, _): (Solver, _) = prb
				.lower()
				.encode(EncodeLevel::PseudoBoolean)
				.encode_pb(pb)
				.to_solver()
				.unwrap();
			let stats = slv.init_statistics();
			(stats.auxiliary_decisions, stats.clauses)
		};
		// The totalizer carries a decision per reachable sum up to a hundred and
		// one at every node near the root, and a node's clauses are the product
		// of its children's. The modulus is eleven, so a node carries at most
		// ten quotients and eleven remainders instead.
		assert_eq!(costs(PseudoBooleanEncoding::Gte), (445, 11_224));
		assert_eq!(costs(PseudoBooleanEncoding::Gmto), (181, 952));
	}

	/// A scale that the right-hand side is not a multiple of settles the
	/// constraint without a count, which the encoding must state rather than
	/// leave to a propagator.
	#[test]
	fn test_encode_pseudo_boolean_eq() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 2 + c * 3).eq(3).post().unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c],
			EncodeLevel::PseudoBoolean,
			expect![[r#"
    false, false, true
    true, true, false"#]],
		);
	}

	/// The modulo totalizer on the constraints the totalizer is tested on.
	#[test]
	fn test_encode_pseudo_boolean_eq_gmto() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 2 + c * 3).eq(3).post().unwrap();
		prb.expect_solutions_encoded_pb(
			&[a, b, c],
			PseudoBooleanEncoding::Gmto,
			expect![[r#"
    false, false, true
    true, true, false"#]],
		);
	}

	/// The totalizer costs auxiliary decisions, so a level below its own must
	/// leave the shape to its propagators.
	#[test]
	fn test_encode_pseudo_boolean_falls_through_below_its_level() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 2 + c * 3).le(3).post().unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c],
			EncodeLevel::Cardinality,
			expect![[r#"
    false, false, false
    false, false, true
    false, true, false
    true, false, false
    true, true, false"#]],
		);
	}

	#[test]
	fn test_encode_pseudo_boolean_le() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 2 + c * 3).le(3).post().unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c],
			EncodeLevel::PseudoBoolean,
			expect![[r#"
    false, false, false
    false, false, true
    false, true, false
    true, false, false
    true, true, false"#]],
		);
	}

	/// Weights whose sums run well past the bound, so that the values a node
	/// folds onto the least forbidden one are the bulk of them.
	#[test]
	fn test_encode_pseudo_boolean_le_clamped() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let d = prb.new_bool_decision();
		prb.linear(a * 3 + b * 5 + c * 7 + d * 2)
			.le(8)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, d],
			EncodeLevel::PseudoBoolean,
			expect![[r#"
    false, false, false, false
    false, false, false, true
    false, false, true, false
    false, true, false, false
    false, true, false, true
    true, false, false, false
    true, false, false, true
    true, true, false, false"#]],
		);
	}

	/// Weights whose sums run well past the bound, so that most quotients
	/// fold onto the first refused one and the remainders wrap more than once.
	#[test]
	fn test_encode_pseudo_boolean_le_clamped_gmto() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let d = prb.new_bool_decision();
		prb.linear(a * 3 + b * 5 + c * 7 + d * 2)
			.le(8)
			.post()
			.unwrap();
		prb.expect_solutions_encoded_pb(
			&[a, b, c, d],
			PseudoBooleanEncoding::Gmto,
			expect![[r#"
    false, false, false, false
    false, false, false, true
    false, false, true, false
    false, true, false, false
    false, true, false, true
    true, false, false, false
    true, false, false, true
    true, true, false, false"#]],
		);
	}

	#[test]
	fn test_encode_pseudo_boolean_le_gmto() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 2 + c * 3).le(3).post().unwrap();
		prb.expect_solutions_encoded_pb(
			&[a, b, c],
			PseudoBooleanEncoding::Gmto,
			expect![[r#"
    false, false, false
    false, false, true
    false, true, false
    true, false, false
    true, true, false"#]],
		);
	}

	#[test]
	fn test_encode_pseudo_boolean_le_half_reified() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 2 + c * 3)
			.le(3)
			.implied_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, r],
			EncodeLevel::PseudoBoolean,
			expect![[r#"
    false, false, false, false
    false, false, false, true
    false, false, true, false
    false, false, true, true
    false, true, false, false
    false, true, false, true
    false, true, true, false
    true, false, false, false
    true, false, false, true
    true, false, true, false
    true, true, false, false
    true, true, false, true
    true, true, true, false"#]],
		);
	}

	#[test]
	fn test_encode_pseudo_boolean_le_half_reified_gmto() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 2 + c * 3)
			.le(3)
			.implied_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded_pb(
			&[a, b, c, r],
			PseudoBooleanEncoding::Gmto,
			expect![[r#"
    false, false, false, false
    false, false, false, true
    false, false, true, false
    false, false, true, true
    false, true, false, false
    false, true, false, true
    false, true, true, false
    true, false, false, false
    true, false, false, true
    true, false, true, false
    true, true, false, false
    true, true, false, true
    true, true, true, false"#]],
		);
	}

	/// A single weight past the bound, which the tree has to fold onto the
	/// least forbidden sum where it stands rather than only where two sums
	/// meet. The constraint is reified because model propagation fixes such a
	/// literal false outright when it is not.
	#[test]
	fn test_encode_pseudo_boolean_le_weight_past_bound() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 100 + c * 2)
			.le(5)
			.implied_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, r],
			EncodeLevel::PseudoBoolean,
			expect![[r#"
    false, false, false, false
    false, false, false, true
    false, false, true, false
    false, false, true, true
    false, true, false, false
    false, true, true, false
    true, false, false, false
    true, false, false, true
    true, false, true, false
    true, false, true, true
    true, true, false, false
    true, true, true, false"#]],
		);
	}

	/// A single weight past the bound, whose quotient alone is past the
	/// bound's and so folds onto the refused one at the leaf.
	#[test]
	fn test_encode_pseudo_boolean_le_weight_past_bound_gmto() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 100 + c * 2)
			.le(5)
			.implied_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded_pb(
			&[a, b, c, r],
			PseudoBooleanEncoding::Gmto,
			expect![[r#"
    false, false, false, false
    false, false, false, true
    false, false, true, false
    false, false, true, true
    false, true, false, false
    false, true, true, false
    true, false, false, false
    true, false, false, true
    true, false, true, false
    true, false, true, true
    true, true, false, false
    true, true, true, false"#]],
		);
	}

	/// Every weighted upper bound and equality over two to four literals with
	/// small distinct-enough weights, unconditional and half-reified, lowered
	/// three ways: left to the propagators, as a generalized totalizer, and
	/// as a generalized modulo totalizer. The three must agree on every
	/// solution, which is the whole correctness claim of the two networks.
	#[test]
	fn test_encode_pseudo_boolean_matches_propagators() {
		let mut checked = 0;
		for n in 2..=4_usize {
			// Four literals over four weights would take the better part of a
			// minute, and three weights still reach every join of the tree.
			let choices: &[IntVal] = if n < 4 { &[1, 2, 3, 5] } else { &[1, 2, 5] };
			for weights in iter::repeat_n(choices.iter().copied(), n).multi_cartesian_product() {
				// Equal weights count rather than weigh, which is another
				// shape's business.
				if weights.iter().all_equal() {
					continue;
				}
				let total: IntVal = weights.iter().sum();
				for rhs in 0..=total {
					for (equality, reified) in
						[(false, false), (false, true), (true, false), (true, true)]
					{
						let mut prb = Model::default();
						let lits = prb.new_bool_decisions(n);
						let r = reified.then(|| prb.new_bool_decision());
						let sum = lits
							.iter()
							.zip(&weights)
							.skip(1)
							.fold(IntLinearExp::from(lits[0] * weights[0]), |acc, (&l, &w)| {
								acc + l * w
							});
						let mut vars = lits.iter().map(|&l| ModelView::from(l)).collect_vec();
						vars.extend(r.map(ModelView::from));
						let builder = prb.linear(sum);
						let builder = if equality {
							builder.eq(rhs)
						} else {
							builder.le(rhs)
						};
						let posted = match r {
							Some(r) => builder.implied_by(r).post(),
							None => builder.post(),
						};
						// An equality no subset of the weights meets is refused
						// at posting when unconditional, and there is then
						// nothing to lower.
						if posted.is_err() {
							assert!(equality && !reified, "{weights:?} {rhs} refused");
							continue;
						}
						let by_propagators = prb.solutions_lowered(
							&vars,
							EncodeLevel::None,
							Lowerer::DEFAULT_ENCODE_AMO,
							Lowerer::DEFAULT_ENCODE_PB,
						);
						for pb in [PseudoBooleanEncoding::Gte, PseudoBooleanEncoding::Gmto] {
							assert_eq!(
								by_propagators,
								prb.solutions_lowered(
									&vars,
									EncodeLevel::PseudoBoolean,
									Lowerer::DEFAULT_ENCODE_AMO,
									pb
								),
								"{weights:?} {} {rhs}, reified {reified}, by {pb:?}",
								if equality { "=" } else { "<=" }
							);
						}
						checked += 1;
					}
				}
			}
		}
		assert!(checked > 1_000, "only {checked} constraints checked");
	}

	/// A weighted disequality is neither an upper bound nor a pair of them, so
	/// it must keep falling through to its propagators.
	#[test]
	fn test_encode_pseudo_boolean_ne_falls_through() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 2 + c * 3).ne(3).post().unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c],
			EncodeLevel::PseudoBoolean,
			expect![[r#"
    false, false, false
    false, true, false
    false, true, true
    true, false, false
    true, false, true
    true, true, true"#]],
		);
	}

	/// A fully reified weighted sum asks for the converse direction, which the
	/// totalizer does not state, so it must keep falling through to its
	/// propagators.
	#[test]
	fn test_encode_pseudo_boolean_reified_falls_through() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 2 + c * 3)
			.le(3)
			.reified_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, r],
			EncodeLevel::PseudoBoolean,
			expect![[r#"
    false, false, false, true
    false, false, true, true
    false, true, false, true
    false, true, true, false
    true, false, false, true
    true, false, true, false
    true, true, false, true
    true, true, true, false"#]],
		);
	}

	#[test]
	fn test_encode_unsatisfiable_reified() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 2 + b * 2)
			.eq(3)
			.reified_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, r],
			EncodeLevel::Degenerate,
			expect![[r#"
    false, false, false
    false, true, false
    true, false, false
    true, true, false"#]],
		);
	}

	#[test]
	fn test_gcd() {
		assert_eq!(gcd(0, 0), 0);
		// Zero is the identity, so that the function can be folded from zero.
		assert_eq!(gcd(0, 7), 7);
		assert_eq!(gcd(7, 0), 7);
		assert_eq!(gcd(12, 18), 6);
		assert_eq!(gcd(18, 12), 6);
		assert_eq!(gcd(7, 13), 1);
		// The magnitude of `IntVal::MIN` is not representable as an `IntVal`.
		assert_eq!(gcd(IntVal::MIN.unsigned_abs(), 0), 1 << 63);
	}

	#[test]
	fn test_injective_parts() {
		let part = |scale: IntVal, min: IntVal, max: IntVal| TermPart {
			max,
			min,
			offset: 0,
			scale,
		};
		// A lookup into a `96 × 20` array flattens to `xy = 20·x + y`, which
		// normalisation states as `xy - 20·x - y = 0`.
		let shape =
			|parts: [TermPart; 3]| injective_parts(parts, LinComparator::Equal).map(|(i, _)| i);
		let roles =
			|parts: [TermPart; 3]| injective_parts(parts, LinComparator::Equal).map(|(_, r)| r);
		let lookup = [part(1, 0, 1919), part(-20, 0, 95), part(-1, 0, 19)];
		assert_eq!(
			shape(lookup),
			Some(census::Injective {
				d: 20,
				dom_x: 96,
				dom_xy: 1920,
				span_y: 19,
			})
		);
		// The terms may come in any order and with any signs.
		let shuffled = [part(20, 0, 95), part(1, 0, 19), part(-1, 0, 1919)];
		assert_eq!(roles(lookup), Some(InjectiveRoles { x: 1, xy: 0, y: 2 }));
		assert_eq!(shape(shuffled), shape(lookup));
		assert_eq!(roles(shuffled), Some(InjectiveRoles { x: 0, xy: 2, y: 1 }));
		// A `y` spanning as many values as `d` reaches the next row, so the
		// sum is no longer injective.
		let wide = [part(1, 0, 1919), part(-20, 0, 95), part(-1, 0, 20)];
		assert_eq!(shape(wide), None);
		// Where both unit terms are narrow the narrower one is `y`.
		let narrow = [part(1, 0, 5), part(-10, 0, 1), part(-1, 0, 3)];
		assert_eq!(shape(narrow).map(|i| (i.span_y, i.dom_xy)), Some((3, 6)));
		// Three unit coefficients are another shape.
		let units = [part(1, 0, 5), part(-1, 0, 1), part(-1, 0, 3)];
		assert_eq!(shape(units), None);
		// A scaled `y` keeps the shape as long as the values it takes stay
		// within one row: `2·y` over `0..3` reaches `6`, below `10`.
		let scaled = [part(1, 0, 5), part(-10, 0, 1), part(-2, 0, 3)];
		assert_eq!(shape(scaled).map(|i| (i.d, i.span_y)), Some((10, 6)));
		// `2·y` over `0..5` reaches `10`, the next row.
		let scaled_wide = [part(1, 0, 5), part(-10, 0, 1), part(-2, 0, 5)];
		assert_eq!(shape(scaled_wide), None);
		// The AVR key of elitserien, `3·contestant + hap`, once the bye value
		// is gone from `hap` and it is a Boolean view `2·b + 1`.
		let avr = [part(3, 1, 14), part(2, 0, 1), part(-1, 4, 45)];
		assert_eq!(
			shape(avr),
			Some(census::Injective {
				d: 3,
				dom_x: 14,
				dom_xy: 42,
				span_y: 2,
			})
		);
		// Two coefficients as wide as each other leave no unit term for `xy`
		// unless the third is one, and then the scaled term reaches the next
		// row.
		let tied = [part(3, 0, 5), part(3, 0, 1), part(-1, 0, 20)];
		assert_eq!(shape(tied), None);
		// Only an equality is the lookup.
		assert_eq!(injective_parts(lookup, LinComparator::LessEq), None);
		assert_eq!(injective_parts(lookup, LinComparator::NotEqual), None);
	}

	#[test]
	#[traced_test]
	fn test_linear_eq_indivisible() {
		// The sum of the terms steps by two, so it can never equal three. Note
		// that the bounds of the terms do not reveal this.
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();

		prb.linear(a * 2 + b * 2 + c * 2).eq(3).post().unwrap();

		let res: Result<(Solver, _), _> = prb.lower().to_solver();
		assert!(res.is_err());
	}

	#[test]
	#[traced_test]
	fn test_linear_eq_indivisible_reified() {
		// A reification of the same constraint must be false, and must leave the
		// terms themselves unconstrained.
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let r = prb.new_bool_decision();

		prb.linear(a * 2 + b * 2 + c * 2)
			.eq(3)
			.reified_by(r)
			.post()
			.unwrap();

		prb.expect_solutions(
			&[a, b, c, r],
			expect![[r#"
    false, false, false, false
    false, false, true, false
    false, true, false, false
    false, true, true, false
    true, false, false, false
    true, false, true, false
    true, true, false, false
    true, true, true, false"#]],
		);
	}

	#[test]
	#[traced_test]
	fn test_linear_ge_unsat() {
		let mut prb = Model::default();
		let a = prb.new_int_decision(1..=2);
		let b = prb.new_int_decision(1..=2);
		let c = prb.new_int_decision(1..=2);

		assert!(prb.linear(a * 2 + b + c).ge(10).post().is_err());
	}

	#[test]
	#[traced_test]
	fn test_linear_le_common_divisor() {
		// Dividing by two rounds the bound down to `a + b + c <= 2`, which forbids
		// exactly the assignment that makes the original sum six.
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();

		prb.linear(a * 2 + b * 2 + c * 2).le(5).post().unwrap();

		prb.expect_solutions(
			&[a, b, c],
			expect![[r#"
    false, false, false
    false, false, true
    false, true, false
    false, true, true
    true, false, false
    true, false, true
    true, true, false"#]],
		);
	}

	#[test]
	#[traced_test]
	fn test_linear_le_unsat() {
		let mut prb = Model::default();
		let a = prb.new_int_decision(1..=4);
		let b = prb.new_int_decision(1..=4);
		let c = prb.new_int_decision(1..=4);

		assert!(prb.linear(a * 2 + b + c).le(3).post().is_err());
	}

	#[test]
	#[traced_test]
	fn test_linear_ne_indivisible() {
		// The sum can never equal three, so the constraint holds vacuously.
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();

		prb.linear(a * 2 + b * 2 + c * 2).ne(3).post().unwrap();

		prb.expect_solutions(
			&[a, b, c],
			expect![[r#"
    false, false, false
    false, false, true
    false, true, false
    false, true, true
    true, false, false
    true, false, true
    true, true, false
    true, true, true"#]],
		);
	}

	#[test]
	fn test_normalize_rhs() {
		use LinComparator::{Equal, LessEq, NotEqual};

		// `3(x + 1) + 6y ⋈ 20`: the terms carry a total offset of three and a
		// common divisor of three, leaving `c = 17`. The offset has to reach the
		// right-hand side before the divisibility is read off it — on the
		// coefficients alone `20 mod 3 = 2` would give the right answer here for
		// the wrong reason.
		assert_eq!(normalize_rhs(20, 3, 3, Equal), NormalizedRhs::Inconsistent);
		assert_eq!(normalize_rhs(20, 3, 3, NotEqual), NormalizedRhs::Tautology);
		// `⌊17/3⌋ = 5`.
		assert_eq!(normalize_rhs(20, 3, 3, LessEq), NormalizedRhs::Value(5));

		// `21 − 3 = 18` is a multiple of three, so every comparator divides
		// exactly and none of them is decided.
		for cmp in [Equal, LessEq, NotEqual] {
			assert_eq!(normalize_rhs(21, 3, 3, cmp), NormalizedRhs::Value(6));
		}

		// A unit divisor folds the offset and divides by nothing, which is the
		// common case.
		for cmp in [Equal, LessEq, NotEqual] {
			assert_eq!(normalize_rhs(20, 3, 1, cmp), NormalizedRhs::Value(17));
			assert_eq!(normalize_rhs(20, 0, 1, cmp), NormalizedRhs::Value(20));
		}

		// The division rounds towards negative infinity rather than towards
		// zero, which is what `<=` needs.
		assert_eq!(normalize_rhs(0, 1, 3, LessEq), NormalizedRhs::Value(-1));
		assert_eq!(normalize_rhs(-8, 0, 3, LessEq), NormalizedRhs::Value(-3));
		assert_eq!(normalize_rhs(0, 1, 3, Equal), NormalizedRhs::Inconsistent);
	}

	#[test]
	#[traced_test]
	fn test_offsets_fold_into_the_rhs() {
		// `x + (y + 3) <= 5`, that is `x + y <= 2`.
		//
		// The fold cannot be observed from outside: an offset shifts a view's
		// bounds consistently, so the propagator accepts the same assignments
		// either way. This pins the equivalence, and [`test_normalize_rhs`] pins
		// the arithmetic that the fold actually performs.
		let mut prb = Model::default();
		let x = prb.new_int_decision(0..=5);
		let y = prb.new_int_decision(0..=5);

		prb.linear(x + (y + 3)).le(5).post().unwrap();

		prb.expect_solutions(
			&[x, y],
			expect![[r#"
    0, 0
    0, 1
    0, 2
    1, 0
    1, 1
    2, 0"#]],
		);
	}

	#[test]
	#[traced_test]
	fn test_reified_linear_ge_sat() {
		let mut prb = Model::default();
		let r = prb.new_bool_decision();
		let a = prb.new_int_decision(1..=2);
		let b = prb.new_int_decision(1..=2);
		let c = prb.new_int_decision(1..=2);

		prb.linear(a * 2 + b + c)
			.ge(7)
			.implied_by(r)
			.post()
			.unwrap();

		let (mut slv, map): (Solver, _) = prb.lower().to_solver().unwrap();
		let a = map.get_any(&mut slv, a.into());
		let b = map.get_any(&mut slv, b.into());
		let c = map.get_any(&mut slv, c.into());
		let r = map.get_any(&mut slv, r.into());
		slv.expect_solutions(
			&[r, a, b, c],
			expect![[r#"
		false, 1, 1, 1
		false, 1, 1, 2
		false, 1, 2, 1
		false, 1, 2, 2
		false, 2, 1, 1
		false, 2, 1, 2
		false, 2, 2, 1
		false, 2, 2, 2
		true, 2, 1, 2
		true, 2, 2, 1
		true, 2, 2, 2"#]],
		);
	}

	#[test]
	#[traced_test]
	fn test_reified_linear_le_sat() {
		let mut prb = Model::default();
		let r = prb.new_bool_decision();
		let a = prb.new_int_decision(1..=2);
		let b = prb.new_int_decision(1..=2);
		let c = prb.new_int_decision(1..=2);

		prb.linear(a * 2 + b + c)
			.le(5)
			.implied_by(r)
			.post()
			.unwrap();

		let (mut slv, map): (Solver, _) = prb.lower().to_solver().unwrap();
		let a = map.get_any(&mut slv, a.into());
		let b = map.get_any(&mut slv, b.into());
		let c = map.get_any(&mut slv, c.into());
		let r = map.get_any(&mut slv, r.into());
		slv.expect_solutions(
			&[r, a, b, c],
			expect![[r#"
		false, 1, 1, 1
		false, 1, 1, 2
		false, 1, 2, 1
		false, 1, 2, 2
		false, 2, 1, 1
		false, 2, 1, 2
		false, 2, 2, 1
		false, 2, 2, 2
		true, 1, 1, 1
		true, 1, 1, 2
		true, 1, 2, 1"#]],
		);
	}

	#[test]
	#[traced_test]
	fn test_reified_linear_ne_sat() {
		let mut prb = Model::default();
		let r = prb.new_bool_decision();
		let a = prb.new_int_decision(1..=2);
		let b = prb.new_int_decision(1..=2);
		let c = prb.new_int_decision(1..=2);

		prb.linear(a * 2 + b + c)
			.ne(6)
			.implied_by(r)
			.post()
			.unwrap();

		let (mut slv, map): (Solver, _) = prb.lower().to_solver().unwrap();
		let a = map.get_any(&mut slv, a.into());
		let b = map.get_any(&mut slv, b.into());
		let c = map.get_any(&mut slv, c.into());
		let r = map.get_any(&mut slv, r.into());
		slv.expect_solutions(
			&[r, a, b, c],
			expect![[r#"
		false, 1, 1, 1
		false, 1, 1, 2
		false, 1, 2, 1
		false, 1, 2, 2
		false, 2, 1, 1
		false, 2, 1, 2
		false, 2, 2, 1
		false, 2, 2, 2
		true, 1, 1, 1
		true, 1, 1, 2
		true, 1, 2, 1
		true, 2, 1, 2
		true, 2, 2, 1
		true, 2, 2, 2"#]],
		);
	}

	#[test]
	fn test_unique_assignment() {
		let part = |scale, offset, min, max| TermPart {
			max,
			min,
			offset,
			scale,
		};
		// `x + 3·y = 7` over `x ∈ 0..=2`, `y ∈ 0..=5`. `x` steps by three and
		// spans two, so at most one solution fits, and `(1, 2)` is it.
		let (x, y) = (part(1, 0, 0, 2), part(3, 0, 0, 5));
		assert_eq!(
			unique_assignment(x, y, 7),
			Some(UniqueSolution::Assignment([1, 6]))
		);
		// The order of the terms is the order of the answer.
		assert_eq!(
			unique_assignment(y, x, 7),
			Some(UniqueSolution::Assignment([6, 1]))
		);
		// Uniqueness is established through `y` here rather than `x`, so the
		// narrow decision is the second one.
		let wide = part(1, 0, 0, 100);
		assert_eq!(
			unique_assignment(wide, part(101, 0, 0, 5), 250),
			Some(UniqueSolution::Assignment([48, 202]))
		);
		// A right-hand side no assignment reaches.
		assert_eq!(
			unique_assignment(part(1, 0, 0, 1), y, 8),
			Some(UniqueSolution::Unsatisfiable)
		);
		// The sum steps by two, so an odd right-hand side is out of reach even
		// though it lies between the bounds.
		assert_eq!(
			unique_assignment(part(2, 0, 0, 1), part(4, 0, 0, 5), 7),
			Some(UniqueSolution::Unsatisfiable)
		);
		// Offsets shift the values the terms take without moving the lattice.
		assert_eq!(
			unique_assignment(part(1, 10, 0, 2), part(3, -4, 0, 5), 13),
			Some(UniqueSolution::Assignment([11, 2]))
		);
		// Two unit coefficients over wide domains admit many solutions, which
		// the caller must leave to the propagators.
		assert_eq!(unique_assignment(wide, wide, 50), None);
		// Scaling the whole constraint does not make it unique: `6x + 4y = 12`
		// over `0..=3` has both `(0, 3)` and `(2, 0)`.
		assert_eq!(
			unique_assignment(part(6, 0, 0, 3), part(4, 0, 0, 3), 12),
			None
		);
	}

	#[test]
	fn test_unique_eq_encoding() {
		// `x + 3·y = 7` has the single solution `(1, 2)`, which the encoding
		// must state without excluding or admitting anything else.
		let mut prb = Model::default();
		let x = prb.new_int_decision(0..=2);
		let y = prb.new_int_decision(0..=5);
		prb.linear(x + y * 3).eq(7).post().unwrap();
		prb.expect_solutions_encoded(&[x, y], EncodeLevel::UniqueTwoTerm, expect![[r#"1, 2"#]]);
	}

	#[test]
	fn test_unique_eq_encoding_no_solution() {
		// No assignment reaches eight. An unreified two-term equality never gets
		// as far as lowering to say so: uniqueness needs the span to be narrower
		// than the step, and a window that narrow holds at most one multiple of
		// the step, so bounds propagation refutes exactly the same constraints
		// the lattice does. The branch in `to_solver` guards the paths where
		// view extraction introduces the coefficients afterwards.
		let mut prb = Model::default();
		let x = prb.new_int_decision(0..=1);
		let y = prb.new_int_decision(0..=5);
		assert!(prb.linear(x + y * 3).eq(8).post().is_err());
	}

	#[test]
	fn test_unique_eq_encoding_reified() {
		// The reification must be true exactly on the one solution, and must
		// leave the terms otherwise unconstrained.
		let mut prb = Model::default();
		let x = prb.new_int_decision(0..=2);
		let y = prb.new_int_decision(0..=2);
		let r = prb.new_bool_decision();
		prb.linear(x + y * 3).eq(7).reified_by(r).post().unwrap();
		prb.expect_solutions_encoded(
			&[ModelView::from(x), ModelView::from(y), ModelView::from(r)],
			EncodeLevel::UniqueTwoTerm,
			expect![[r#"
    0, 0, false
    0, 1, false
    0, 2, false
    1, 0, false
    1, 1, false
    1, 2, true
    2, 0, false
    2, 1, false
    2, 2, false"#]],
		);
	}

	#[test]
	fn test_unique_eq_encoding_reified_no_solution() {
		// With no solution the reification is false, and the terms stay free.
		let mut prb = Model::default();
		let x = prb.new_int_decision(0..=1);
		let y = prb.new_int_decision(0..=1);
		let r = prb.new_bool_decision();
		prb.linear(x + y * 3).eq(8).reified_by(r).post().unwrap();
		prb.expect_solutions_encoded(
			&[ModelView::from(x), ModelView::from(y), ModelView::from(r)],
			EncodeLevel::UniqueTwoTerm,
			expect![[r#"
    0, 0, false
    0, 1, false
    1, 0, false
    1, 1, false"#]],
		);
	}

	#[test]
	fn test_unique_ne_encoding() {
		// The disequality forbids the one assignment the equality admits.
		let mut prb = Model::default();
		let x = prb.new_int_decision(0..=2);
		let y = prb.new_int_decision(0..=2);
		prb.linear(x + y * 3).ne(7).post().unwrap();
		prb.expect_solutions_encoded(
			&[x, y],
			EncodeLevel::UniqueTwoTerm,
			expect![[r#"
    0, 0
    0, 1
    0, 2
    1, 0
    1, 1
    2, 0
    2, 1
    2, 2"#]],
		);
	}

	#[test]
	fn test_unique_ne_encoding_no_solution() {
		// The assignment the disequality forbids does not exist, so every
		// assignment satisfies it.
		let mut prb = Model::default();
		let x = prb.new_int_decision(0..=1);
		let y = prb.new_int_decision(0..=1);
		prb.linear(x + y * 3).ne(8).post().unwrap();
		prb.expect_solutions_encoded(
			&[x, y],
			EncodeLevel::UniqueTwoTerm,
			expect![[r#"
    0, 0
    0, 1
    1, 0
    1, 1"#]],
		);
	}

	#[test]
	fn test_unique_ne_encoding_reified() {
		// `r <-> (x + 3y != 7)` is the equality's reification with the literal
		// flipped, so `r` is false exactly on `(1, 2)`.
		let mut prb = Model::default();
		let x = prb.new_int_decision(0..=2);
		let y = prb.new_int_decision(0..=2);
		let r = prb.new_bool_decision();
		prb.linear(x + y * 3).ne(7).reified_by(r).post().unwrap();
		prb.expect_solutions_encoded(
			&[ModelView::from(x), ModelView::from(y), ModelView::from(r)],
			EncodeLevel::UniqueTwoTerm,
			expect![[r#"
    0, 0, true
    0, 1, true
    0, 2, true
    1, 0, true
    1, 1, true
    1, 2, false
    2, 0, true
    2, 1, true
    2, 2, true"#]],
		);
	}

	#[test]
	fn test_unique_two_terms_not_unique() {
		// Two unit coefficients admit many solutions, so this must fall through
		// to the propagators rather than be stated as a conjunction.
		let mut prb = Model::default();
		let x = prb.new_int_decision(0..=3);
		let y = prb.new_int_decision(0..=3);
		prb.linear(x + y).eq(3).post().unwrap();
		prb.expect_solutions(
			&[x, y],
			expect![[r#"
    0, 3
    1, 2
    2, 1
    3, 0"#]],
		);
	}
}
