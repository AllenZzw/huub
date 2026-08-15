//! Clausal encodings for the shapes that [`bool_shape`] recognises.
//!
//! Each encoder writes the clauses that state its shape and nothing else, so
//! that the caller can choose, per shape, between encoding the constraint and
//! leaving it to a propagator.
//!
//! [`bool_shape`]: super::bool_shape

use crate::{
	lower::{LoweringContext, LoweringError},
	solver,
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

/// Encode that at most one literal in `lits` holds, using a ladder of
/// auxiliary decisions.
///
/// The `i`th rung records that a literal at or before position `i` holds, and
/// is carried along the ladder, so that a later literal meeting a raised rung
/// is what the encoding refuses. Only one direction of that reading is stated:
/// a rung may be raised with no literal below it, which costs nothing because
/// raising a rung never satisfies a clause that a literal would not.
///
/// This costs `n - 1` auxiliary decisions and `3n - 4` clauses, against the
/// `n(n-1)/2` clauses and no auxiliary decision of stating every pair.
pub(crate) fn at_most_one(
	slv: &mut LoweringContext<'_>,
	lits: &[solver::View<bool>],
	reif: Forward,
) -> Result<(), LoweringError> {
	// A ladder spans the gaps between the literals, of which fewer than two
	// literals leave none; the shapes that reach here have at least three.
	if lits.len() < 2 {
		return Ok(());
	}
	let ladder = slv.new_bool_decisions(lits.len() - 1);
	slv.add_clause(reif.clause([!lits[0], ladder[0]]))?;
	// Each literal but the first raises its own rung, inherits the rung below
	// it, and may not be met by one already raised. The last literal needs the
	// refusal alone, because no rung is carried past it.
	for ((&lit, &below), &rung) in lits[1..].iter().zip(&ladder).zip(&ladder[1..]) {
		slv.add_clause(reif.clause([!lit, rung]))?;
		slv.add_clause(reif.clause([!below, rung]))?;
		slv.add_clause(reif.clause([!lit, !below]))?;
	}
	slv.add_clause(reif.clause([!lits[lits.len() - 1], !ladder[ladder.len() - 1]]))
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

/// Encode that exactly one literal in `lits` holds.
///
/// An empty `lits` cannot hold, so it is a conflict when the constraint is
/// unconditional, and fixes the reification to false otherwise.
pub(crate) fn exactly_one(
	slv: &mut LoweringContext<'_>,
	lits: &[solver::View<bool>],
	reif: Forward,
) -> Result<(), LoweringError> {
	slv.add_clause(reif.clause(lits.iter().copied()))?;
	at_most_one(slv, lits, reif)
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
