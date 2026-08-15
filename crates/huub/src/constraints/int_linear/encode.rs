//! Clausal encodings for the shapes that [`bool_shape`] recognises.
//!
//! Each encoder writes the clauses that state its shape and nothing else, so
//! that the caller can choose, per shape, between encoding the constraint and
//! leaving it to a propagator.
//!
//! [`bool_shape`]: super::bool_shape

use itertools::Itertools;

use crate::{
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

/// Encode that at most `k` literals in `lits` hold, using a sorting network.
///
/// The network's outputs are the literals sorted greatest first, so its `k`th
/// output holds exactly when `k + 1` literals do, and refusing that output is
/// the constraint. Only one direction of the network is stated: the literals
/// force the outputs up and nothing forces them down, so an output is refused
/// only where the literals raise it, and no clause needs to read an input back
/// off an output.
///
/// Only that refusal is conditional on the reification. The rest of the network
/// defines its outputs from its inputs, and raising every output satisfies all
/// of it, so stating it unconditionally constrains no literal.
pub(crate) fn at_most_k(
	slv: &mut LoweringContext<'_>,
	lits: &[solver::View<bool>],
	k: usize,
	reif: Forward,
) -> Result<(), LoweringError> {
	if k >= lits.len() {
		return Ok(());
	}
	// The network joins runs of equal length, so its width is rounded up to a
	// power of two with literals that cannot hold, which the comparators fold
	// back out. Only the outputs up to the bound are asked for.
	let mut padded = lits.to_vec();
	padded.resize(lits.len().next_power_of_two(), false.into());
	let out = sorted(slv, &padded, (k + 1).next_power_of_two())?;
	slv.add_clause(reif.clause([!out[k]]))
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

/// The greater and the lesser of two literals, as a pair of decisions that the
/// literals raise but that lower nothing back.
fn compared(
	slv: &mut LoweringContext<'_>,
	x: solver::View<bool>,
	y: solver::View<bool>,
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

/// Two runs sorted greatest first, joined into one, by Batcher's odd-even
/// merge.
///
/// The runs are of equal length, and that length is a power of two. Merging the
/// even positions of both runs and the odd positions of both runs separately
/// leaves two results that, read alongside each other, are out of order by at
/// most one place, so a single comparator per place finishes the join.
fn merged(
	slv: &mut LoweringContext<'_>,
	a: &[solver::View<bool>],
	b: &[solver::View<bool>],
) -> Result<Vec<solver::View<bool>>, LoweringError> {
	debug_assert_eq!(a.len(), b.len(), "the runs of a merge are of equal length");
	if let (&[a], &[b]) = (a, b) {
		let (hi, lo) = compared(slv, a, b)?;
		return Ok(vec![hi, lo]);
	}
	let every_other = |run: &[solver::View<bool>], from: usize| {
		run.iter().skip(from).step_by(2).copied().collect_vec()
	};
	let evens = merged(slv, &every_other(a, 0), &every_other(b, 0))?;
	let odds = merged(slv, &every_other(a, 1), &every_other(b, 1))?;
	// The greatest of the whole is the greatest of the even positions, and the
	// least is the least of the odd ones; each place in between is settled by
	// one comparator.
	let mut out = Vec::with_capacity(2 * a.len());
	out.push(evens[0]);
	for (&x, &y) in evens[1..].iter().zip(&odds) {
		let (hi, lo) = compared(slv, x, y)?;
		out.push(hi);
		out.push(lo);
	}
	out.push(odds[odds.len() - 1]);
	Ok(out)
}

/// The greatest `limit` of `lits`, sorted greatest first.
///
/// Both `lits.len()` and `limit` are powers of two, so every merge below joins
/// two runs of equal length, and the result holds `min(lits.len(), limit)`
/// literals. Dropping all but the first `limit` of a half is sound because the
/// `i`th greatest of the whole lies at position `i` or earlier within whichever
/// half it came from.
fn sorted(
	slv: &mut LoweringContext<'_>,
	lits: &[solver::View<bool>],
	limit: usize,
) -> Result<Vec<solver::View<bool>>, LoweringError> {
	if lits.len() < 2 {
		return Ok(lits.to_vec());
	}
	let (left, right) = lits.split_at(lits.len() / 2);
	let left = sorted(slv, left, limit)?;
	let right = sorted(slv, right, limit)?;
	let mut out = merged(slv, &left, &right)?;
	out.truncate(limit);
	Ok(out)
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
