//! Encodings of the cardinality constraints, whose bound is a constant or a
//! decision, with a cardinality network read in one direction or in both.
//!
//! The network is Batcher's odd-even merge sort over the literals, cut down to
//! the outputs a bound has to be read from, and [`decision_clauses`] prices it
//! without building it.

use itertools::Itertools;

use crate::{
	constraints::int_linear::encode::{Forward, compared},
	lower::{LoweringContext, LoweringError},
	solver,
};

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

/// An upper bound on the clauses that [`at_most_k`] states over `n` literals
/// with the bound `k`, without building any of them.
///
/// The network is the one [`counted`] builds to read position `k`, at three
/// clauses per comparator, and the reading is one clause. It is a bound rather
/// than a count because the padding and the constant folding of the merges
/// only ever remove comparators.
pub(crate) fn clauses(n: usize, k: usize) -> usize {
	if k >= n {
		return 0;
	}
	comparators(n, (k + 1).next_power_of_two())
		.saturating_mul(3)
		.saturating_add(1)
}

/// The comparators that [`counted`] spends sorting `n` literals in blocks of
/// `width`, a power of two, and folding the blocks together, before any of
/// its constant folding removes one.
fn comparators(n: usize, width: usize) -> usize {
	// The number of merge stages a Batcher network of this width takes.
	let stages = width.trailing_zeros() as usize;
	let blocks = n.div_ceil(width);
	// Sorting `width` literals takes `(k^2 - k + 4) * 2^(k - 2) - 1`
	// comparators, and merging two sorted runs of that length and keeping the
	// greater half takes `width * (k + 2) / 2`.
	let sort = (stages * stages - stages + 4) * width / 4 - 1;
	let merge = width * (stages + 2) / 2;
	blocks
		.saturating_mul(sort)
		.saturating_add(blocks.saturating_sub(1).saturating_mul(merge))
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
	let comparators = comparators(n, reach.next_power_of_two());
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

#[cfg(test)]
mod tests {
	use itertools::Itertools;

	use crate::constraints::int_linear::encode::cardinality::decision_clauses;

	/// The comparators that [`counted`] writes for `n` literals and a bound of
	/// `reach` values, counted over the same recursion the encoder takes and
	/// so to be kept in step with it.
	///
	/// A wire is `true` where a literal could hold. The padding cannot, and a
	/// comparator with such an input is the one
	/// [`compared`](crate::constraints::int_linear::encode::compared) folds
	/// away, which is what the closed form of [`decision_clauses`] cannot see.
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
}
