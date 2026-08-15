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

impl Reified {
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
