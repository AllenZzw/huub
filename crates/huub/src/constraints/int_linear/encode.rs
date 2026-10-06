//! Clausal encodings for the shapes that [`bool_shape`] recognises.
//!
//! Each encoder writes the clauses that state its shape and nothing else, so
//! that the caller can choose, per shape, between encoding the constraint and
//! leaving it to a propagator.
//!
//! This module holds what every family shares: the two reification types, the
//! comparator, and the encoders that need no auxiliary decision. The
//! at-most-one family lives in [`amo`], the cardinality constraints in
//! [`cardinality`], and the pseudo-Boolean constraints in [`pb`]; their
//! entry points are re-exported here.
//!
//! [`bool_shape`]: super::bool_shape

mod amo;
mod cardinality;
mod pb;

pub(crate) use self::{
	amo::{at_most_one, clauses as amo_clauses, exactly_one},
	cardinality::{
		at_most_decision, at_most_k, clauses as at_most_k_clauses, decision_clauses, equal_decision,
	},
	pb::{at_most_weighted, clauses as at_most_weighted_clauses},
};
use crate::{
	constraints::int_linear::DoubleIntVal,
	lower::{LoweringContext, LoweringError},
	solver::{self, BoolView},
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
pub(crate) struct Forward(Option<solver::View<bool>>);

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
pub(crate) fn conjunction(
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
pub(crate) fn disjunction(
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

/// Whether the per-row limits of the lowering admit encoding a constraint of
/// `n` literals whose bound is `bound` out of the `total` the literals can
/// reach, and that `clauses` clauses would state.
///
/// The limits are read in the order of their cost. The count of terms and the
/// bound come with the shape, while the clause count is computed only when a
/// limit on it is set, because pricing a pseudo-Boolean constraint walks the
/// sums its totalizer would reach. The ratio is compared cross-multiplied so
/// that no division rounds it.
pub(crate) fn row_admitted(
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
pub(crate) fn wide(n: usize) -> DoubleIntVal {
	DoubleIntVal::try_from(n).unwrap_or(DoubleIntVal::MAX)
}

/// Encode that `a` and `b` take the same value.
pub(crate) fn xnor(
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
pub(crate) fn xor(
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
	pub(crate) fn forward(self) -> Option<Forward> {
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
