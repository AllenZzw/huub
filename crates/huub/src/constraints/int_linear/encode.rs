//! Clausal encodings for the shapes that [`bool_shape`] recognises.
//!
//! Each encoder writes the clauses that state its shape and nothing else, so
//! that the choice between encoding the constraint and leaving it to a
//! propagator can be made per shape: [`encode_bool_shape`] makes it for the
//! all-Boolean shapes against the level and the per-row limits, and
//! [`encode_bool_count`] for the count of literals into a decision.
//!
//! This module holds what every family shares: the two reification types, the
//! comparator, and the encoders that need no auxiliary decision. The
//! at-most-one family lives in [`amo`], the cardinality constraints in
//! [`cardinality`], and the pseudo-Boolean constraints in [`pb`]; their
//! entry points are re-exported here.
//!
//! [`bool_shape`]: crate::constraints::int_linear::shape::bool_shape

mod amo;
mod cardinality;
mod pb;

use std::iter;

use itertools::Itertools;

use self::{
	amo::{at_most_one, clauses as amo_clauses, exactly_one},
	cardinality::{
		at_most_decision, at_most_k, clauses as at_most_k_clauses, decision_clauses,
		equal_decision, equal_decision_totalizer, totalizer_decision_clauses,
	},
	pb::{at_most_weighted, clauses as at_most_weighted_clauses, fits},
};
use crate::{
	IntVal,
	actions::{IntDecisionActions, IntInspectionActions},
	constraints::int_linear::{DoubleIntVal, LinComparator, shape::BoolShape},
	lower::{AtMostOneEncoding, CountEncoding, EncodeLevel, LoweringContext, LoweringError},
	solver::{self, BoolView, IntLitMeaning, view::integer::IntView},
};

/// A reification that asks only that a constraint follows from it.
///
/// A forward-only encoding may state any clause the constraint entails, and a
/// reification weakens each of those by the one literal held here. The converse
/// direction is not available that cheaply once an encoding introduces
/// auxiliary decisions: the clauses only constrain those decisions in one
/// direction, so a satisfied constraint does not force them, and the
/// reification cannot be read off them. Encoders that reach forward only
/// therefore take this in place of a [`Reified`], which leaves the shapes that
/// ask for the converse to the propagators by construction rather than by a
/// check that could be forgotten.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Forward(Option<solver::View<bool>>);

/// The way a constraint being encoded is reified.
///
/// The two reified cases are kept apart from the plain one, rather than being
/// an `Option` beside a flag, because only [`Reified::Equivalent`] asks for the
/// converse clauses, and a reification is needed to state them at all.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Reified {
	/// `r <-> constraint`, so the constraint implies `r` as well as following
	/// from it.
	Equivalent(solver::View<bool>),
	/// `r -> constraint`.
	Implied(solver::View<bool>),
	/// The constraint holds unconditionally.
	Plain,
}

/// The literals of an all-Boolean constraint, in the order of its terms.
///
/// Only the shape's own literal is taken, because the scale and the offset that
/// [`bool_shape`] divided and folded away are what leave a shape stated in
/// terms of the literals alone.
///
/// [`bool_shape`]: crate::constraints::int_linear::shape::bool_shape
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
///
/// [`bool_shape`]: crate::constraints::int_linear::shape::bool_shape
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

/// The greater and the lesser of two literals, as a pair of decisions that the
/// literals raise but that lower nothing back.
fn compared(
	slv: &mut LoweringContext<'_>,
	x: solver::View<bool>,
	y: solver::View<bool>,
	exact: bool,
) -> Result<(solver::View<bool>, solver::View<bool>), LoweringError> {
	// A literal that cannot hold is the lesser of any pair, which is what keeps
	// the padding that rounds the network up to a power of two nearly free.
	// Nothing here builds a constant that does hold, so it has no arm of its
	// own; the general case below would state it correctly in any event,
	// because a clause folds its constants away as it is added.
	match (x.0, y.0) {
		(BoolView::Const(false), _) => return Ok((y, false.into())),
		(_, BoolView::Const(false)) => return Ok((x, false.into())),
		_ => {}
	}
	let pair = slv.new_bool_decisions(2);
	let (hi, lo) = (pair[0], pair[1]);
	slv.add_clause([!x, hi])?;
	slv.add_clause([!y, hi])?;
	slv.add_clause([!x, !y, lo])?;
	// The converses lower the pair back onto the literals, which makes it the
	// greater and the lesser rather than bounds on them. They cost three
	// clauses and no decision, and only a reading that has to recover a literal
	// from an output asks for them.
	if exact {
		slv.add_clause([!hi, x, y])?;
		slv.add_clause([!lo, x])?;
		slv.add_clause([!lo, y])?;
	}
	Ok((hi, lo))
}

/// Encode that every literal in `lits` holds.
///
/// An empty `lits` states nothing, which under [`Reified::Equivalent`] still
/// fixes the reification to true.
fn conjunction(
	slv: &mut LoweringContext<'_>,
	lits: impl IntoIterator<Item = solver::View<bool>> + Clone,
	reif: Reified,
) -> Result<(), LoweringError> {
	for lit in lits.clone() {
		slv.add_clause(reif.guard().into_iter().chain([lit]))?;
	}
	// The negation of a conjunction is the clause over the negated literals, so
	// the converse costs one clause however many literals there are.
	if let Reified::Equivalent(r) = reif {
		slv.add_clause(lits.into_iter().map(|l| !l).chain([r]))?;
	}
	Ok(())
}

/// Encode that at least one literal in `lits` holds.
///
/// An empty `lits` cannot hold, so it is a conflict when the constraint is
/// unconditional, and fixes the reification to false otherwise.
fn disjunction(
	slv: &mut LoweringContext<'_>,
	lits: impl IntoIterator<Item = solver::View<bool>> + Clone,
	reif: Reified,
) -> Result<(), LoweringError> {
	slv.add_clause(reif.guard().into_iter().chain(lits.clone()))?;
	// The negation of a clause is the conjunction of the negated literals, so
	// the converse costs one clause per literal.
	if let Reified::Equivalent(r) = reif {
		for lit in lits {
			slv.add_clause([!lit, r])?;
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
	row_admitted(slv, n, 1, wide(n), || amo_clauses(n, amo, exactly))
}

/// Whether the per-row limits of the lowering admit encoding a constraint of
/// `n` literals whose bound is `bound` out of the `total` the literals can
/// reach, and that `clauses` clauses would state.
///
/// The limits are read in the order of their cost. The count of terms and the
/// bound come with the shape, while the clause count is computed only when a
/// limit on it is set, because pricing a pseudo-Boolean constraint walks the
/// sums its totalizer would reach. The ratio is compared cross-multiplied so
/// that no division rounds it.
fn row_admitted(
	slv: &LoweringContext<'_>,
	n: usize,
	bound: DoubleIntVal,
	total: DoubleIntVal,
	clauses: impl FnOnce() -> usize,
) -> bool {
	if slv.encode_max_terms().is_some_and(|max| n > max) {
		return false;
	}
	if slv
		.encode_max_ratio()
		.is_some_and(|percent| bound.saturating_mul(100) > total.saturating_mul(wide(percent)))
	{
		return false;
	}
	slv.encode_max_clauses().is_none_or(|max| clauses() <= max)
}

/// A count of terms as a value a bound is compared with.
///
/// The conversion only fails past the range of the wide type, which no term
/// count reaches, and saturating there keeps the comparison sound.
fn wide(n: usize) -> DoubleIntVal {
	DoubleIntVal::try_from(n).unwrap_or(DoubleIntVal::MAX)
}

/// Encode that `a` and `b` take the same value.
fn xnor(
	slv: &mut LoweringContext<'_>,
	a: solver::View<bool>,
	b: solver::View<bool>,
	reif: Reified,
) -> Result<(), LoweringError> {
	let guard = reif.guard();
	slv.add_clause(guard.into_iter().chain([a, !b]))?;
	slv.add_clause(guard.into_iter().chain([!a, b]))?;
	if let Reified::Equivalent(r) = reif {
		slv.add_clause([a, b, r])?;
		slv.add_clause([!a, !b, r])?;
	}
	Ok(())
}

/// Encode that exactly one of `a` and `b` holds.
fn xor(
	slv: &mut LoweringContext<'_>,
	a: solver::View<bool>,
	b: solver::View<bool>,
	reif: Reified,
) -> Result<(), LoweringError> {
	let guard = reif.guard();
	slv.add_clause(guard.into_iter().chain([a, b]))?;
	slv.add_clause(guard.into_iter().chain([!a, !b]))?;
	if let Reified::Equivalent(r) = reif {
		slv.add_clause([!a, b, r])?;
		slv.add_clause([a, !b, r])?;
	}
	Ok(())
}

impl Forward {
	/// `lits` as a clause that need only hold when the reification does.
	fn clause(
		self,
		lits: impl IntoIterator<Item = solver::View<bool>>,
	) -> impl Iterator<Item = solver::View<bool>> {
		self.0.into_iter().chain(lits)
	}
}

impl Reified {
	/// This reification as one that asks only for the constraint to follow from
	/// it, or [`None`] when it asks for the converse direction as well.
	fn forward(self) -> Option<Forward> {
		match self {
			Reified::Equivalent(_) => None,
			Reified::Implied(_) | Reified::Plain => Some(Forward(self.guard())),
		}
	}

	/// The literal that the constraint is conditional on, if any, negated so
	/// that it can be prepended to a clause that states the constraint.
	fn guard(self) -> Option<solver::View<bool>> {
		match self {
			Reified::Equivalent(r) | Reified::Implied(r) => Some(!r),
			Reified::Plain => None,
		}
	}

	/// The reification described by the literal and the flag that
	/// [`IntLinear::to_solver`] holds.
	///
	/// [`IntLinear::to_solver`]: super::IntLinear
	pub(crate) fn new(reif: Option<solver::View<bool>>, full: bool) -> Self {
		match (reif, full) {
			(Some(r), true) => Reified::Equivalent(r),
			(Some(r), false) => Reified::Implied(r),
			(None, _) => Reified::Plain,
		}
	}
}

/// State an all-Boolean row as the clauses of its shape, when the level and the
/// per-row limits admit it, and report whether it was stated.
///
/// `shape` and `k` are what [`bool_shape`] read off the row. Each family is
/// admitted by its own level: the shapes that are a clause or a fixed
/// assignment by [`EncodeLevel::Clause`], the at-most-one family by
/// [`EncodeLevel::AtMostOne`], and so on up the ladder, each priced against
/// the per-row limits where it creates more than a clause. A shape whose
/// encoder takes only a [`Forward`] leaves a fully reified row to the
/// propagators, as does one that cannot name its bound.
///
/// [`bool_shape`]: crate::constraints::int_linear::shape::bool_shape
pub(crate) fn encode_bool_shape(
	slv: &mut LoweringContext<'_>,
	terms: &[solver::View<IntVal>],
	shape: BoolShape,
	k: DoubleIntVal,
	comparator: LinComparator,
	rhs: DoubleIntVal,
	reif: Reified,
) -> Result<bool, LoweringError> {
	let encoding = slv.encode_level() >= EncodeLevel::Clause;
	let one_of = slv.encode_level() >= EncodeLevel::AtMostOne;
	let amo = slv.encode_amo();
	let card = slv.encode_card();
	match shape {
		BoolShape::AllFalse => {
			if encoding {
				let lits = bool_lits(terms);
				conjunction(slv, lits.iter().map(|&l| !l), reif)?;
				return Ok(true);
			}
		}
		BoolShape::AllTrue => {
			if encoding {
				let lits = bool_lits(terms);
				conjunction(slv, lits.iter().copied(), reif)?;
				return Ok(true);
			}
		}
		BoolShape::Trivial => {
			if encoding {
				conjunction(slv, iter::empty(), reif)?;
				return Ok(true);
			}
		}
		BoolShape::Unsatisfiable => {
			if encoding {
				disjunction(slv, iter::empty(), reif)?;
				return Ok(true);
			}
		}
		BoolShape::AllButOne => {
			if one_of
				&& let Some(fwd) = reif.forward()
				&& one_of_admitted(slv, terms.len(), amo, true)
			{
				let lits = bool_lits(terms).into_iter().map(|l| !l).collect_vec();
				exactly_one(slv, &lits, amo, fwd)?;
				return Ok(true);
			}
		}
		BoolShape::ExactlyOne => {
			if encoding {
				let lits = bool_lits(terms);
				match (lits.as_slice(), reif.forward()) {
					(&[a, b], _) => {
						xor(slv, a, b, reif)?;
						return Ok(true);
					}
					(_, Some(fwd)) if one_of && one_of_admitted(slv, lits.len(), amo, true) => {
						exactly_one(slv, &lits, amo, fwd)?;
						return Ok(true);
					}
					_ => {}
				}
			}
		}
		BoolShape::AtMostOne => {
			if one_of
				&& let Some(fwd) = reif.forward()
				&& one_of_admitted(slv, terms.len(), amo, false)
			{
				let lits = bool_lits(terms);
				at_most_one(slv, &lits, amo, fwd)?;
				return Ok(true);
			}
		}
		BoolShape::Clause => {
			if encoding {
				let lits = bool_lits(terms);
				disjunction(slv, lits.iter().map(|&l| !l), reif)?;
				return Ok(true);
			}
		}
		BoolShape::NotEqK => {
			if encoding {
				let lits = bool_lits(terms);
				match (lits.as_slice(), k) {
					(&[a, b], 0) => {
						disjunction(slv, [a, b], reif)?;
						return Ok(true);
					}
					(&[a, b], 1) => {
						xnor(slv, a, b, reif)?;
						return Ok(true);
					}
					(&[a, b], 2) => {
						disjunction(slv, [!a, !b], reif)?;
						return Ok(true);
					}
					_ => {}
				}
			}
		}
		BoolShape::Cardinality => {
			let n = terms.len();
			let equality = comparator == LinComparator::Equal;
			// An equality is two networks, one over the literals and one over
			// their negations, and is priced as both.
			let clauses = |k: usize| {
				at_most_k_clauses(n, k, card)
					+ if equality {
						at_most_k_clauses(n, n - k, card)
					} else {
						0
					}
			};
			if slv.encode_level() >= EncodeLevel::Cardinality
				&& let Some(fwd) = reif.forward()
				&& let Ok(k) = usize::try_from(k)
				&& row_admitted(slv, n, wide(k), wide(n), || clauses(k))
			{
				let lits = bool_lits(terms);
				if equality {
					let rest = lits.iter().map(|&l| !l).collect_vec();
					at_most_k(slv, &rest, n - k, card, fwd)?;
				}
				at_most_k(slv, &lits, k, card, fwd)?;
				return Ok(true);
			}
		}
		BoolShape::PseudoBoolean => {
			if slv.encode_level() >= EncodeLevel::PseudoBoolean
				&& let Some(fwd) = reif.forward()
				&& comparator != LinComparator::NotEqual
			{
				let (weighted, bound) = bool_weights(terms, rhs);
				let pb = slv.encode_pb();
				let equality = comparator == LinComparator::Equal;
				let total: DoubleIntVal = weighted.iter().map(|&(_, w)| w).sum();
				let weights = weighted.iter().map(|&(_, w)| w).collect_vec();
				// An equality is two totalizers, one over the literals and one
				// over their negations, and is priced as both.
				let clauses = || {
					at_most_weighted_clauses(&weights, bound, pb)
						+ if equality {
							at_most_weighted_clauses(&weights, total - bound, pb)
						} else {
							0
						}
				};
				let buildable =
					fits(&weights, bound, pb) && (!equality || fits(&weights, total - bound, pb));
				if buildable && row_admitted(slv, weighted.len(), bound, total, clauses) {
					if equality {
						let rest = weighted.iter().map(|&(l, w)| (!l, w)).collect_vec();
						at_most_weighted(slv, &rest, total - bound, pb, fwd)?;
					}
					at_most_weighted(slv, &weighted, bound, pb, fwd)?;
					return Ok(true);
				}
			}
		}
	}
	Ok(false)
}

/// Encode `count(lits) + term = rhs`, or `<=` when `equality` is false, by
/// channelling a cardinality network onto the order literals of `term`.
///
/// Returns whether the constraint was stated, which is [`false`] where a bound
/// falls outside what the shape can name and the propagators keep it. A bound
/// that is a decision rather than a constant is its own switch rather than a
/// level of the ladder: it is the shape that gathering like Boolean terms
/// creates, so it is measured beside that rewrite. A fully reified constraint
/// is left to the propagators, as it is for every other counting shape.
///
/// Neither direction of the constraint needs a network to be read backwards.
/// An upper bound on the count is one network over the literals, paired with
/// the order literals of the term. A lower bound is the same statement about
/// how many literals are *false*, which is an upper bound over their negations,
/// so it is a second network of the same kind rather than a converse of the
/// first. The count encoding selects the cut network or a totalizer for the
/// one-directional cases; an equality with the totalizer uses one totalizer for
/// each direction.
pub(crate) fn encode_bool_count(
	slv: &mut LoweringContext<'_>,
	lits: &[solver::View<bool>],
	term: solver::View<IntVal>,
	rhs: DoubleIntVal,
	comparator: LinComparator,
	reif: Reified,
) -> Result<bool, LoweringError> {
	if !slv.encode_count() {
		return Ok(false);
	}
	let Some(reif) = reif.forward() else {
		return Ok(false);
	};
	let equality = comparator == LinComparator::Equal;
	let encoding = slv.encode_count_encoding();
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
	let reach = |greatest: DoubleIntVal| -> Option<usize> {
		let reach = usize::try_from(greatest.saturating_add(1)).ok()?.min(n);
		(reach > 0).then_some(reach)
	};
	let decision_bound = |slv: &mut LoweringContext<'_>,
	                      complemented: bool,
	                      reach: usize|
	 -> Option<DecisionBound> {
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

	if encoding == CountEncoding::Totalizer && equality {
		// A totalizer reads only forwards, so equality takes one totalizer for
		// each direction: `count <= bound` and `n - count <= n - bound`.
		let Some(direct_reach) = reach(hi) else {
			return Ok(false);
		};
		let Some(complement_reach) = reach(width - lo) else {
			return Ok(false);
		};
		let clauses = totalizer_decision_clauses(n, direct_reach)
			.saturating_add(totalizer_decision_clauses(n, complement_reach));
		if !slv.count_clauses_fit(clauses) {
			return Ok(false);
		}
		let Some(bound) = decision_bound(slv, false, direct_reach) else {
			return Ok(false);
		};
		let Some(complement) = decision_bound(slv, true, complement_reach) else {
			return Ok(false);
		};
		slv.spend_count_clauses(clauses);
		equal_decision_totalizer(
			slv,
			lits,
			&bound.at_least,
			bound.floor,
			&complement.at_least,
			complement.floor,
			reif,
		)?;
		return Ok(true);
	}

	let Some((reach, complemented)) = count_reading(n, lo, hi, equality) else {
		return Ok(false);
	};
	// Priced before the bound is read off the term, because reading it creates
	// the order literals it is read as, which is part of what the budget
	// refuses.
	let clauses = match encoding {
		CountEncoding::Network => decision_clauses(n, reach, equality),
		CountEncoding::Totalizer => totalizer_decision_clauses(n, reach),
	};
	if !slv.count_clauses_fit(clauses) {
		return Ok(false);
	}
	let Some(bound) = decision_bound(slv, complemented, reach) else {
		return Ok(false);
	};
	slv.spend_count_clauses(clauses);
	let negated = complemented.then(|| lits.iter().map(|&l| !l).collect_vec());
	let lits = negated.as_deref().unwrap_or(lits);
	if equality {
		// One network read in both directions states the whole equality. Read
		// in one direction it would state `count <= bound` alone, and the
		// converse would take a second network over the other side.
		equal_decision(slv, lits, &bound.at_least, bound.floor, bound.cap, reif)?;
	} else {
		at_most_decision(slv, lits, &bound.at_least, bound.floor, encoding, reif)?;
	}
	Ok(true)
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
/// clause-level shapes state without a network and this one has no output for.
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

#[cfg(test)]
mod tests {
	use expect_test::expect;

	use crate::{
		constraints::int_linear::encode::{
			at_most_k_clauses, at_most_weighted_clauses, count_reading,
		},
		lower::{EncodeLevel, Lowerer, PseudoBooleanEncoding},
		model::Model,
		solver::Solver,
		tests::sum_of,
	};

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

	#[test]
	fn test_encode_all_false() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 1 + c * 1).eq(0).post().unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c],
			EncodeLevel::Clause,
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
			EncodeLevel::Clause,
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
			EncodeLevel::Clause,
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
			EncodeLevel::Clause,
			expect![[r#"
    false, false, false
    false, true, false
    true, false, false
    true, true, true"#]],
		);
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
		let one = at_most_k_clauses(6, 3, Lowerer::DEFAULT_ENCODE_CARD);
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
			.encode(EncodeLevel::Clause)
			.encode_max_terms(1)
			.encode_max_ratio(0)
			.encode_max_clauses(0)
			.to_solver()
			.unwrap();
		assert_eq!(slv.init_statistics().propagators, 0);
		assert_eq!(slv.init_statistics().clauses, 1);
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
			EncodeLevel::Clause,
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
			EncodeLevel::Clause,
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
			EncodeLevel::Clause,
			expect![[r#"
    false, false, true
    false, true, true
    true, false, true
    true, true, false"#]],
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
			prb.expect_solutions_encoded(&[a, b], EncodeLevel::Clause, expected);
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
			EncodeLevel::Clause,
			expect![[r#"
    false, false, true
    false, true, false
    true, false, false
    true, true, true"#]],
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
			EncodeLevel::Clause,
			expect![[r#"
    false, false, false
    false, true, false
    true, false, false
    true, true, false"#]],
		);
	}
}
