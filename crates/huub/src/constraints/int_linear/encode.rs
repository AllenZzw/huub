//! Clausal encodings for the shapes that [`bool_shape`] recognises.
//!
//! Each encoder writes the clauses that state its shape and nothing else, so
//! that the caller can choose, per shape, between encoding the constraint and
//! leaving it to a propagator.
//!
//! [`bool_shape`]: super::bool_shape

use std::{
	collections::{BTreeMap, BTreeSet},
	iter,
};

use itertools::Itertools;

use crate::{
	constraints::int_linear::DoubleIntVal,
	lower::{AtMostOneEncoding, LoweringContext, LoweringError, PseudoBooleanEncoding},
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

/// The sums a run of weighted literals can reach by a modulus, as the
/// decisions that stand for the quotient and for the remainder of the sum,
/// each keyed by the value it stands for.
///
/// A quotient decision says that the quotient is at least its key, and a
/// remainder decision that the remainder is at least its key; both maps hold
/// the constant `true` at zero, which is what lets one side of a run carry its
/// values up on its own. Quotients at or past `over` are folded onto `over`,
/// as [`totalized`] folds its sums, because they are all refused alike.
///
/// This is the generalized modulo totalizer of Zha, Koshimura, and Fujita,
/// *N-level modulo-based CNF encodings of pseudo-Boolean constraints for
/// MaxSAT* (Constraints, 2019), at a single level. Where two remainders reach
/// the modulus together the node raises a carry, which stands beside the
/// remainder it would otherwise have raised and adds one to the quotient. The
/// carry is only implied by the wrap, never forced false by its absence, which
/// leaves the search free to raise it early; that can only raise the quotient
/// further, and every decision here is a lower bound on what it stands for, so
/// nothing a raised carry says is beyond what the bound then refuses.
struct ModuloRun {
	/// The quotient decisions by the value each is a lower bound on.
	quotient: BTreeMap<DoubleIntVal, solver::View<bool>>,
	/// The remainder decisions by the value each is a lower bound on.
	remainder: BTreeMap<DoubleIntVal, solver::View<bool>>,
}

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

/// Encode that at most as many literals in `lits` hold as a bound that is a
/// decision rather than a constant, given as the order literals that stand for
/// its values: `at_least[i]` holds exactly when the bound is at least `i + 1`,
/// and `floor` holds when it is at least zero.
///
/// The network raises its `i`th output for any `i + 1` of the literals and for
/// nothing else, so pairing that output with `at_least[i]` states the bound
/// where the literals reach it and states nothing where they do not. A bound
/// the literals cannot reach needs no output of its own: `at_least` runs only
/// as far as the greatest value the bound can take, and refusing the output
/// beside it is what the caller passes a constant `false` for.
///
/// `floor` is separate because no output stands beside it: the count is never
/// negative, so a bound that can be is refused outright rather than compared.
pub(crate) fn at_most_decision(
	slv: &mut LoweringContext<'_>,
	lits: &[solver::View<bool>],
	at_least: &[solver::View<bool>],
	floor: Option<solver::View<bool>>,
	reif: Forward,
) -> Result<(), LoweringError> {
	debug_assert!(
		!at_least.is_empty() && at_least.len() <= lits.len(),
		"a decision bound is read from one output per value it can take"
	);
	if let Some(floor) = floor {
		slv.add_clause(reif.clause([floor]))?;
	}
	let run = counted(slv, lits, at_least.len() - 1, false)?;
	for (i, &bound) in at_least.iter().enumerate() {
		slv.add_clause(reif.clause([!run[i], bound]))?;
	}
	Ok(())
}

/// Encode that at most `k` literals in `lits` hold, using a cardinality
/// network.
///
/// The network's outputs are the greatest of the literals sorted greatest
/// first, so its `k`th output holds exactly when `k + 1` literals do, and
/// refusing that output is the constraint. A cardinality network is a sorting
/// network that never sorts further than that output has to be read from.
///
/// Only one direction of the network is stated: the literals force the outputs
/// up and nothing forces them down, so an output is refused only where the
/// literals raise it, and no clause needs to read an input back off an output.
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
	let run = counted(slv, lits, k, false)?;
	slv.add_clause(reif.clause([!run[k]]))
}

/// Encode that at most one literal in `lits` holds, with the network that
/// `encoding` selects.
pub(crate) fn at_most_one(
	slv: &mut LoweringContext<'_>,
	lits: &[solver::View<bool>],
	encoding: AtMostOneEncoding,
	reif: Forward,
) -> Result<(), LoweringError> {
	match encoding {
		AtMostOneEncoding::Ladder => ladder(slv, lits, false, reif),
		AtMostOneEncoding::Product => product(slv, lits, false, reif),
	}
}

/// Encode that the weighted literals in `terms` sum to at most `bound`, with
/// the network that `encoding` selects.
///
/// Both networks are binary trees over the terms whose nodes carry decisions
/// for the sum their own literals reach, raised by whichever pair of values
/// below them reaches it, and both refuse the values past the bound at the
/// root. As in [`at_most_k`], only the forward direction is stated and only
/// the refusal is conditional on the reification.
///
/// The generalized totalizer ([`totalized`]) carries one decision per
/// reachable sum, and every sum at or past the least forbidden one is the same
/// news, so they are folded onto that one value and refusing it is the
/// constraint. Its node costs the product of its two children's sums, so it
/// grows with the bound as well as with the number of terms; over the 45
/// instances of the MiniZinc Challenge pool that carry the shape, the largest
/// constraint takes about twenty million clauses.
///
/// The generalized modulo totalizer ([`modulo_totalized`]) carries a sum as
/// its quotient and its remainder by a modulus of about the square root of
/// the bound, and refuses a quotient past the bound's, or the bound's quotient
/// beside a remainder past its remainder. Each of its two parts is about the
/// square root of the bound wide, so a node costs about the bound rather than
/// its square.
pub(crate) fn at_most_weighted(
	slv: &mut LoweringContext<'_>,
	terms: &[(solver::View<bool>, DoubleIntVal)],
	bound: DoubleIntVal,
	encoding: PseudoBooleanEncoding,
	reif: Forward,
) -> Result<(), LoweringError> {
	match encoding {
		PseudoBooleanEncoding::Gte => {
			let sums = totalized(slv, terms, bound + 1)?;
			match sums.binary_search_by_key(&(bound + 1), |&(sum, _)| sum) {
				Ok(i) => slv.add_clause(reif.clause([!sums[i].1])),
				// The terms cannot reach past the bound, so it forbids nothing.
				Err(_) => Ok(()),
			}
		}
		PseudoBooleanEncoding::Gmto => {
			let modulus = ceil_sqrt(bound + 1);
			let (quotient, remainder) = (bound / modulus, bound % modulus);
			let run = modulo_totalized(slv, terms, modulus, quotient + 1)?;
			if let Some(&past) = run.quotient.get(&(quotient + 1)) {
				slv.add_clause(reif.clause([!past]))?;
			}
			// The remainders past the bound's are refused one by one, because
			// the run only holds the ones it reaches and those need not be
			// consecutive.
			if let Some(&at) = run.quotient.get(&quotient) {
				for &lit in run.remainder.range(remainder + 1..).map(|(_, lit)| lit) {
					slv.add_clause(reif.clause([!at, !lit]))?;
				}
			}
			Ok(())
		}
	}
}

/// The least integer whose square is at least `n`, for a non-negative `n`.
fn ceil_sqrt(n: DoubleIntVal) -> DoubleIntVal {
	let root = n.isqrt();
	if root * root < n { root + 1 } else { root }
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

/// The literals sorted greatest first, far enough to read position `reads`.
///
/// Output `i` is raised by any `i + 1` of the literals holding and by nothing
/// else. Only that one direction is stated, which is what lets every caller
/// pair an output with a clause and leave it free where the literals do not
/// reach it.
fn counted(
	slv: &mut LoweringContext<'_>,
	lits: &[solver::View<bool>],
	reads: usize,
	exact: bool,
) -> Result<Vec<solver::View<bool>>, LoweringError> {
	// The literals are taken in blocks just wide enough to read the position
	// off, each sorted in full, and the blocks are then folded together. A merge
	// keeps only as many outputs as a block is wide, which is sound because the
	// `i`th greatest of the whole lies at position `i` or earlier within
	// whichever block it came from, and `i` never reaches the width.
	//
	// The width is a power of two so that every merge joins two runs of equal
	// length, and the last block is padded with literals that cannot hold,
	// which the comparators fold back out.
	let width = (reads + 1).next_power_of_two();
	let mut padded = lits.to_vec();
	padded.resize(lits.len().next_multiple_of(width), false.into());
	let mut run = sorted(slv, &padded[..width], exact)?;
	for block in padded[width..].chunks(width) {
		let block = sorted(slv, block, exact)?;
		run = simplified_merge(slv, &run, &block, exact)?;
		run.truncate(width);
	}
	Ok(run)
}

/// An upper bound on the clauses that [`equal_decision`] or
/// [`at_most_decision`] states over `n` literals for a bound that takes `reach`
/// values, without building any of them.
pub(crate) fn decision_clauses(n: usize, reach: usize, equality: bool) -> usize {
	let width = reach.next_power_of_two();
	// The number of merge stages a Batcher network of this width takes.
	let stages = width.trailing_zeros() as usize;
	let blocks = n.div_ceil(width);
	// Sorting `width` literals takes `(k^2 - k + 4) * 2^(k - 2) - 1`
	// comparators, and merging two sorted runs of that length and keeping the
	// greater half takes `width * (k + 2) / 2`.
	let sort = (stages * stages - stages + 4) * width / 4 - 1;
	let merge = width * (stages + 2) / 2;
	let comparators = blocks
		.saturating_mul(sort)
		.saturating_add((blocks - 1).saturating_mul(merge));
	// Every comparator states three clauses, and three more where the reading
	// has to recover a literal from an output. Each value the bound takes is
	// then channelled onto the output beside it, in one clause per value or in
	// two where the channelling runs both ways, and the floor and the cap are
	// a unit clause each.
	let (per_comparator, per_value) = if equality { (6, 2) } else { (3, 1) };
	comparators
		.saturating_mul(per_comparator)
		.saturating_add(reach.saturating_mul(per_value))
		.saturating_add(2)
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

/// Encode that as many literals in `lits` hold as a bound that is a decision
/// rather than a constant, given as the order literals that stand for its
/// values: `at_least[i]` holds exactly when the bound is at least `i + 1`,
/// `floor` holds when it is at least zero, and `cap` holds when it is past what
/// the literals can reach.
///
/// The comparators state their converses here, so the network's `i`th output
/// holds exactly when `i + 1` literals do and the bound can be read off it as
/// well as onto it. One equivalence per value then states the whole equality,
/// which is what lets this take one network where [`at_most_decision`] would
/// take one per side: the converse of `count <= bound` is `n - count <= n -
/// bound`, a bound of its own over the negated literals.
///
/// Two values of the bound are left for a clause rather than an equivalence,
/// because no output stands beside either. `floor` refuses a bound below zero,
/// which no count reaches from above, and `cap` refuses one past `lits.len()`,
/// which no count reaches from below.
pub(crate) fn equal_decision(
	slv: &mut LoweringContext<'_>,
	lits: &[solver::View<bool>],
	at_least: &[solver::View<bool>],
	floor: Option<solver::View<bool>>,
	cap: Option<solver::View<bool>>,
	reif: Forward,
) -> Result<(), LoweringError> {
	debug_assert!(
		!at_least.is_empty() && at_least.len() <= lits.len(),
		"a decision bound is read from one output per value it can take"
	);
	if let Some(floor) = floor {
		slv.add_clause(reif.clause([floor]))?;
	}
	if let Some(cap) = cap {
		slv.add_clause(reif.clause([!cap]))?;
	}
	let run = counted(slv, lits, at_least.len() - 1, true)?;
	for (i, &bound) in at_least.iter().enumerate() {
		slv.add_clause(reif.clause([!run[i], bound]))?;
		slv.add_clause(reif.clause([run[i], !bound]))?;
	}
	Ok(())
}

/// Encode that exactly one literal in `lits` holds, with the network that
/// `encoding` selects.
///
/// An empty `lits` cannot hold, so it is a conflict when the constraint is
/// unconditional, and fixes the reification to false otherwise.
pub(crate) fn exactly_one(
	slv: &mut LoweringContext<'_>,
	lits: &[solver::View<bool>],
	encoding: AtMostOneEncoding,
	reif: Forward,
) -> Result<(), LoweringError> {
	match encoding {
		AtMostOneEncoding::Ladder => ladder(slv, lits, true, reif),
		AtMostOneEncoding::Product => product(slv, lits, true, reif),
	}
}

/// The rows and columns of the grid that [`product`] places `n` literals on.
///
/// The width is the least that squares to at least `n`, and the height is what
/// `n` then takes of that width, so the two are equal or the height is the
/// smaller by one. Zero literals have no width to be placed on.
fn grid(n: usize) -> (usize, usize) {
	let root = n.isqrt();
	let cols = if root * root < n { root + 1 } else { root };
	let rows = if cols == 0 { 0 } else { n.div_ceil(cols) };
	(rows, cols)
}

/// Encode that at most one literal in `lits` holds, or exactly one when
/// `exactly`, with a ladder of auxiliary decisions.
///
/// Rung `i` records that the literal holding, if one does, lies at or after
/// position `i`, so the rungs fall exactly once and only where the literal that
/// holds is. Both directions of that reading are stated, which channels the
/// rungs to the literals: the literals fix the rungs, and the rungs fix the
/// literals. Asking the rungs to start raised and end lowered is then what
/// turns at most one into exactly one, rather than a clause over the literals.
///
/// This costs `n + 1` auxiliary decisions and `4n` clauses, against the
/// `n(n-1)/2` clauses and no auxiliary decision of stating every pair. It
/// matches the ladder that pindakaas encodes a `CardinalityOne` with, including
/// the two rungs that `exactly` fixes rather than leaves out.
fn ladder(
	slv: &mut LoweringContext<'_>,
	lits: &[solver::View<bool>],
	exactly: bool,
	reif: Forward,
) -> Result<(), LoweringError> {
	let rungs = slv.new_bool_decisions(lits.len() + 1);
	if exactly {
		slv.add_clause(reif.clause([rungs[0]]))?;
		slv.add_clause(reif.clause([!rungs[lits.len()]]))?;
	}
	for (i, &lit) in lits.iter().enumerate() {
		let (below, rung) = (rungs[i], rungs[i + 1]);
		slv.add_clause(reif.clause([!rung, below]))?;
		slv.add_clause(reif.clause([!lit, below]))?;
		slv.add_clause(reif.clause([!lit, !rung]))?;
		slv.add_clause(reif.clause([!below, rung, lit]))?;
	}
	Ok(())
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
	exact: bool,
) -> Result<Vec<solver::View<bool>>, LoweringError> {
	debug_assert_eq!(a.len(), b.len(), "the runs of a merge are of equal length");
	if let (&[a], &[b]) = (a, b) {
		let (hi, lo) = compared(slv, a, b, exact)?;
		return Ok(vec![hi, lo]);
	}
	let every_other = |run: &[solver::View<bool>], from: usize| {
		run.iter().skip(from).step_by(2).copied().collect_vec()
	};
	let evens = merged(slv, &every_other(a, 0), &every_other(b, 0), exact)?;
	let odds = merged(slv, &every_other(a, 1), &every_other(b, 1), exact)?;
	// The greatest of the whole is the greatest of the even positions, and the
	// least is the least of the odd ones; each place in between is settled by
	// one comparator.
	let mut out = Vec::with_capacity(2 * a.len());
	out.push(evens[0]);
	for (&x, &y) in evens[1..].iter().zip(&odds) {
		let (hi, lo) = compared(slv, x, y, exact)?;
		out.push(hi);
		out.push(lo);
	}
	out.push(odds[odds.len() - 1]);
	Ok(out)
}

/// The quotient and the remainder by `modulus` of the sum of `terms`, as the
/// decisions of a [`ModuloRun`], with every quotient at or past `over` folded
/// onto `over`.
///
/// A single term is its own run: its literal stands for the quotient and the
/// remainder of its weight alike. Two runs are joined by three groups of
/// clauses. Two remainders short of the modulus together raise their sum as a
/// remainder unless the carry is raised; two that reach it raise the carry and
/// their sum less the modulus. Two quotients raise their sum, and their sum
/// plus one where the carry is raised as well.
fn modulo_totalized(
	slv: &mut LoweringContext<'_>,
	terms: &[(solver::View<bool>, DoubleIntVal)],
	modulus: DoubleIntVal,
	over: DoubleIntVal,
) -> Result<ModuloRun, LoweringError> {
	let mut run = ModuloRun {
		quotient: BTreeMap::from([(0, true.into())]),
		remainder: BTreeMap::from([(0, true.into())]),
	};
	match terms {
		[] => return Ok(run),
		&[(lit, weight)] => {
			let (quotient, remainder) = (weight / modulus, weight % modulus);
			if quotient > 0 {
				let _ = run.quotient.insert(quotient.min(over), lit);
			}
			if remainder > 0 {
				let _ = run.remainder.insert(remainder, lit);
			}
			return Ok(run);
		}
		_ => {}
	}
	let (left, right) = terms.split_at(terms.len() / 2);
	let left = modulo_totalized(slv, left, modulus, over)?;
	let right = modulo_totalized(slv, right, modulus, over)?;
	let wraps = left
		.remainder
		.keys()
		.any(|&a| right.remainder.keys().any(|&b| a + b >= modulus));
	let carry = if wraps {
		Some(slv.new_bool_decision())
	} else {
		None
	};
	for (&a, &la) in &left.remainder {
		for (&b, &lb) in &right.remainder {
			if a + b < modulus {
				let raised = run.remainder_at(slv, a + b);
				slv.add_clause(carry.into_iter().chain([!la, !lb, raised]))?;
			} else {
				let carry = carry.expect("a pair that wraps is what created the carry");
				slv.add_clause([!la, !lb, carry])?;
				let raised = run.remainder_at(slv, a + b - modulus);
				slv.add_clause([!la, !lb, raised])?;
			}
		}
	}
	for (&a, &la) in &left.quotient {
		for (&b, &lb) in &right.quotient {
			let raised = run.quotient_at(slv, (a + b).min(over));
			slv.add_clause([!la, !lb, raised])?;
			// A pair already folded onto `over` is raised there with or
			// without the carry.
			if let Some(carry) = carry
				&& a + b < over
			{
				let raised = run.quotient_at(slv, a + b + 1);
				slv.add_clause([!la, !lb, !carry, raised])?;
			}
		}
	}
	Ok(run)
}

/// Encode that at most one literal in `lits` holds, or exactly one when
/// `exactly`, by placing the literals on a grid and stating the constraint over
/// its rows and over its columns instead.
///
/// This is the product encoding of Chen, *A new SAT encoding of the
/// at-most-one constraint* (ModRef 2010). Each literal raises the decision for
/// its row and the one for its column, so two literals that hold raise two
/// column decisions if they share a row and two row decisions otherwise, and a
/// ladder over the rows and one over the columns refuse both. The row and
/// column decisions are also defined from their literals in the other
/// direction, as the ladder defines its rungs, so that no auxiliary decision
/// is left for the search to branch on freely. That converse is what makes
/// exactly one row the same as exactly one literal, so `exactly` is asked of
/// the row ladder and of nothing else.
///
/// A grid of `r` rows and `c` columns, both about `sqrt(n)`, costs
/// `2n + 5(r + c)` clauses and `2(r + c) + 2` auxiliary decisions against the
/// `4n` and `n + 1` of the ladder. The grid pays for its rows and columns
/// before it saves anything on the literals, so it is the smaller network only
/// from twenty-eight literals on; the choice between the two is the caller's.
fn product(
	slv: &mut LoweringContext<'_>,
	lits: &[solver::View<bool>],
	exactly: bool,
	reif: Forward,
) -> Result<(), LoweringError> {
	// A grid has no width to place nothing on; the ladder states the empty
	// constraint, which is nothing at all or, when `exactly`, a conflict.
	if lits.is_empty() {
		return ladder(slv, lits, exactly, reif);
	}
	let (rows, cols) = grid(lits.len());
	let row_of = slv.new_bool_decisions(rows);
	let col_of = slv.new_bool_decisions(cols);
	for (i, &lit) in lits.iter().enumerate() {
		slv.add_clause(reif.clause([!lit, row_of[i / cols]]))?;
		slv.add_clause(reif.clause([!lit, col_of[i % cols]]))?;
	}
	for (row, &r) in row_of.iter().enumerate() {
		let members = lits.iter().skip(row * cols).take(cols).copied();
		slv.add_clause(reif.clause(iter::once(!r).chain(members)))?;
	}
	for (col, &c) in col_of.iter().enumerate() {
		let members = lits.iter().skip(col).step_by(cols).copied();
		slv.add_clause(reif.clause(iter::once(!c).chain(members)))?;
	}
	ladder(slv, &row_of, exactly, reif)?;
	ladder(slv, &col_of, false, reif)
}

/// Two runs sorted greatest first, joined into one that is only long enough to
/// carry one place past either of them.
fn simplified_merge(
	slv: &mut LoweringContext<'_>,
	a: &[solver::View<bool>],
	b: &[solver::View<bool>],
	exact: bool,
) -> Result<Vec<solver::View<bool>>, LoweringError> {
	debug_assert_eq!(a.len(), b.len(), "the runs of a merge are of equal length");
	if let (&[a], &[b]) = (a, b) {
		let (hi, lo) = compared(slv, a, b, exact)?;
		return Ok(vec![hi, lo]);
	}
	let every_other = |run: &[solver::View<bool>], from: usize| {
		run.iter().skip(from).step_by(2).copied().collect_vec()
	};
	let evens = simplified_merge(slv, &every_other(a, 0), &every_other(b, 0), exact)?;
	let odds = simplified_merge(slv, &every_other(a, 1), &every_other(b, 1), exact)?;
	let mut out = Vec::with_capacity(a.len() + 1);
	out.push(evens[0]);
	for (&x, &y) in evens[1..].iter().zip(&odds) {
		let (hi, lo) = compared(slv, x, y, exact)?;
		out.push(hi);
		out.push(lo);
	}
	Ok(out)
}

/// The literals of `lits` sorted greatest first.
///
/// `lits.len()` is a power of two, so every merge below joins two runs of equal
/// length.
fn sorted(
	slv: &mut LoweringContext<'_>,
	lits: &[solver::View<bool>],
	exact: bool,
) -> Result<Vec<solver::View<bool>>, LoweringError> {
	if lits.len() < 2 {
		return Ok(lits.to_vec());
	}
	let (left, right) = lits.split_at(lits.len() / 2);
	let left = sorted(slv, left, exact)?;
	let right = sorted(slv, right, exact)?;
	merged(slv, &left, &right, exact)
}

/// The sums a run of weighted literals can reach, each with the decision that
/// reaching it raises, and each at or past `over` folded onto `over` itself.
///
/// A sum is reachable either by one side of the run alone or by one from each
/// side, which is what the three groups of clauses say. Read the other way,
/// they say that the sum the literals do reach raises its own decision, which
/// is the only direction a bound on the run needs.
fn totalized(
	slv: &mut LoweringContext<'_>,
	terms: &[(solver::View<bool>, DoubleIntVal)],
	over: DoubleIntVal,
) -> Result<Vec<(DoubleIntVal, solver::View<bool>)>, LoweringError> {
	if terms.len() < 2 {
		return Ok(terms
			.iter()
			.map(|&(lit, weight)| (weight.min(over), lit))
			.collect());
	}
	let (left, right) = terms.split_at(terms.len() / 2);
	let left = totalized(slv, left, over)?;
	let right = totalized(slv, right, over)?;
	let values: BTreeSet<DoubleIntVal> = left
		.iter()
		.chain(&right)
		.map(|&(sum, _)| sum)
		.chain(
			left.iter()
				.flat_map(|&(a, _)| right.iter().map(move |&(b, _)| (a + b).min(over))),
		)
		.collect();
	let decisions = slv.new_bool_decisions(values.len());
	let sums: Vec<_> = values.into_iter().zip(decisions).collect();
	let at = |sum: DoubleIntVal| {
		let i = sums
			.binary_search_by_key(&sum, |&(v, _)| v)
			.expect("a sum a side reaches is a sum the whole run reaches");
		sums[i].1
	};
	for &(sum, lit) in left.iter().chain(&right) {
		slv.add_clause([!lit, at(sum)])?;
	}
	for &(a, la) in &left {
		for &(b, lb) in &right {
			slv.add_clause([!la, !lb, at((a + b).min(over))])?;
		}
	}
	Ok(sums)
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

impl ModuloRun {
	/// The decision that stands for the quotient being at least `value`,
	/// created on first use.
	fn quotient_at(
		&mut self,
		slv: &mut LoweringContext<'_>,
		value: DoubleIntVal,
	) -> solver::View<bool> {
		*self
			.quotient
			.entry(value)
			.or_insert_with(|| slv.new_bool_decision())
	}

	/// The decision that stands for the remainder being at least `value`,
	/// created on first use.
	fn remainder_at(
		&mut self,
		slv: &mut LoweringContext<'_>,
		value: DoubleIntVal,
	) -> solver::View<bool> {
		*self
			.remainder
			.entry(value)
			.or_insert_with(|| slv.new_bool_decision())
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

#[cfg(test)]
mod tests {
	use itertools::Itertools;

	use crate::constraints::int_linear::encode::{decision_clauses, grid};

	/// The comparators that [`counted`] writes for `n` literals and a bound of
	/// `reach` values, counted over the same recursion the encoder takes and
	/// so to be kept in step with it.
	///
	/// A wire is `true` where a literal could hold. The padding cannot, and a
	/// comparator with such an input is the one [`compared`] folds away, which
	/// is what the closed form of [`decision_clauses`] cannot see.
	fn comparators(n: usize, reach: usize) -> usize {
		fn compared(x: bool, y: bool, count: &mut usize) -> (bool, bool) {
			if !x {
				return (y, false);
			}
			if !y {
				return (x, false);
			}
			*count += 1;
			(true, true)
		}
		fn merge(a: &[bool], b: &[bool], count: &mut usize, truncated: bool) -> Vec<bool> {
			if let (&[a], &[b]) = (a, b) {
				let (hi, lo) = compared(a, b, count);
				return vec![hi, lo];
			}
			let every_other =
				|run: &[bool], from: usize| run.iter().skip(from).step_by(2).copied().collect_vec();
			let even = merge(&every_other(a, 0), &every_other(b, 0), count, truncated);
			let odd = merge(&every_other(a, 1), &every_other(b, 1), count, truncated);
			let mut out = vec![even[0]];
			for (&x, &y) in even[1..].iter().zip(odd.iter()) {
				let (hi, lo) = compared(x, y, count);
				out.push(hi);
				out.push(lo);
			}
			if !truncated {
				out.push(*odd.last().unwrap());
			}
			out
		}
		fn sorted(wires: &[bool], count: &mut usize) -> Vec<bool> {
			if wires.len() < 2 {
				return wires.to_vec();
			}
			let half = wires.len() / 2;
			let (a, b) = (sorted(&wires[..half], count), sorted(&wires[half..], count));
			merge(&a, &b, count, false)
		}

		let width = reach.next_power_of_two();
		let mut padded = vec![true; n];
		padded.resize(n.next_multiple_of(width), false);
		let mut count = 0;
		let mut run = sorted(&padded[..width], &mut count);
		for block in padded[width..].chunks(width) {
			let block = sorted(block, &mut count);
			run = merge(&run, &block, &mut count, true);
			run.truncate(width);
		}
		count
	}

	/// A budget that under-prices a network lets through a lowering that cannot
	/// finish, so [`decision_clauses`] has to be an over-estimate and never the
	/// other way about.
	///
	/// It is reached exactly where every block is full, and is loose where the
	/// reach sits just past a power of two and leaves a block mostly padding.
	#[test]
	fn test_decision_clauses_never_under_prices_the_network() {
		for n in 1..=66_usize {
			for reach in 1..=n {
				let written = comparators(n, reach);
				for (equality, per_comparator, per_value) in [(true, 6, 2), (false, 3, 1)] {
					let actual = written * per_comparator + reach * per_value + 2;
					assert!(
						decision_clauses(n, reach, equality) >= actual,
						"n = {n}, reach = {reach}, equality = {equality}"
					);
				}
				if n % reach.next_power_of_two() == 0 {
					assert_eq!(
						decision_clauses(n, reach, true),
						written * 6 + reach * 2 + 2,
						"a network of full blocks is priced exactly: n = {n}, reach = {reach}"
					);
				}
			}
		}
	}

	/// The grid is as narrow as it can be while holding every literal, and it
	/// is never a row taller than it needs to be.
	#[test]
	fn test_grid_holds_every_literal_and_no_empty_row() {
		assert_eq!(grid(0), (0, 0));
		for n in 1..=10_000_usize {
			let (rows, cols) = grid(n);
			assert!(rows * cols >= n, "n = {n}: {rows} x {cols} holds less");
			assert!(
				(cols - 1) * (cols - 1) < n,
				"n = {n}: {cols} columns is one too many"
			);
			assert!(
				(rows - 1) * cols < n,
				"n = {n}: {rows} rows is one too many"
			);
			assert!(rows <= cols && cols <= rows + 1, "n = {n}: {rows} x {cols}");
		}
	}
}
