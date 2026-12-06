//! Encodings of the cardinality constraints, whose bound is a constant or a
//! decision, with a cardinality network or a totalizer read in one direction or
//! in both.
//!
//! The network is Batcher's odd-even merge sort over the literals, cut down to
//! the outputs a bound has to be read from, and [`decision_clauses`] prices it
//! without building it. The totalizer is a balanced tree of unary counters; a
//! decision bound that needs both directions uses one totalizer per direction,
//! because its outputs are stated only forwards.

use itertools::Itertools;

use crate::{
	constraints::int_linear::encode::{Forward, compared},
	lower::{CardinalityEncoding, CountEncoding, LoweringContext, LoweringError},
	solver,
};

/// Encode that at most as many literals in `lits` hold as a bound that is a
/// decision rather than a constant, given as the order literals that stand for
/// its values: `at_least[i]` holds exactly when the bound is at least `i + 1`,
/// and `floor` holds when it is at least zero.
///
/// The selected encoding raises its `i`th output for any `i + 1` of the
/// literals and for nothing else, so pairing that output with `at_least[i]`
/// states the bound where the literals reach it and states nothing where they
/// do not. A bound the literals cannot reach needs no output of its own:
/// `at_least` runs only as far as the greatest value the bound can take, and
/// refusing the output beside it is what the caller passes a constant `false`
/// for.
///
/// `floor` is separate because no output stands beside it: the count is never
/// negative, so a bound that can be is refused outright rather than compared.
pub(super) fn at_most_decision(
	slv: &mut LoweringContext<'_>,
	lits: &[solver::View<bool>],
	at_least: &[solver::View<bool>],
	floor: Option<solver::View<bool>>,
	encoding: CountEncoding,
	reif: Forward,
) -> Result<(), LoweringError> {
	debug_assert!(
		!at_least.is_empty() && at_least.len() <= lits.len(),
		"a decision bound is read from one output per value it can take"
	);
	if let Some(floor) = floor {
		slv.add_clause(reif.clause([floor]))?;
	}
	let run = match encoding {
		CountEncoding::Network => counted(slv, lits, at_least.len() - 1, false)?,
		CountEncoding::Totalizer => totalizer(slv, lits, at_least.len())?,
	};
	for (i, &bound) in at_least.iter().enumerate() {
		slv.add_clause(reif.clause([!run[i], bound]))?;
	}
	Ok(())
}

/// Encode that at most `k` literals in `lits` hold, with the cardinality
/// encoding `encoding`.
///
/// Every encoding raises an output for the literals that hold and refuses the
/// output that stands for `k + 1` of them, so refusing it is the constraint.
/// [`CardinalityEncoding::Network`] is a sorting network that never sorts
/// further than that output has to be read from.
///
/// Only one direction is stated: the literals force the outputs up and nothing
/// forces them down, so an output is refused only where the literals raise it,
/// and no clause needs to read an input back off an output.
///
/// Only that refusal is conditional on the reification. The rest defines
/// outputs from inputs, and raising every output satisfies all of it, so
/// stating it unconditionally constrains no literal.
pub(super) fn at_most_k(
	slv: &mut LoweringContext<'_>,
	lits: &[solver::View<bool>],
	k: usize,
	encoding: CardinalityEncoding,
	reif: Forward,
) -> Result<(), LoweringError> {
	if k >= lits.len() {
		return Ok(());
	}
	let refused = match encoding {
		CardinalityEncoding::Network => counted(slv, lits, k, false)?[k],
		CardinalityEncoding::Sorting => sorting(slv, lits)?[k],
		CardinalityEncoding::Totalizer => totalizer(slv, lits, k + 1)?[k],
	};
	slv.add_clause(reif.clause([!refused]))
}

/// An upper bound on the clauses that [`at_most_k`] states over `n` literals
/// with the bound `k`, without building any of them.
///
/// The network is the one [`counted`] builds to read position `k`, at three
/// clauses per comparator, the sorter is the full network over `n` rounded up
/// to a power of two, and the totalizer is priced over its tree. The reading is
/// one clause. It is a bound rather than a count because the padding and the
/// folding of constants and unit clauses only ever remove clauses.
pub(super) fn clauses(n: usize, k: usize, encoding: CardinalityEncoding) -> usize {
	if k >= n {
		return 0;
	}
	let defined = match encoding {
		CardinalityEncoding::Network => {
			comparators(n, (k + 1).next_power_of_two()).saturating_mul(3)
		}
		CardinalityEncoding::Sorting => {
			let width = n.next_power_of_two();
			comparators(width, width).saturating_mul(3)
		}
		CardinalityEncoding::Totalizer => totalizer_clauses(n, k + 1).1,
	};
	defined.saturating_add(1)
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
	// off, each sorted in full, and the blocks are then folded together. A
	// merge keeps only as many outputs as a block is wide, which is sound
	// because the `i`th greatest of the whole lies at position `i` or earlier
	// within whichever block it came from, and `i` never reaches the width.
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
		run = merged(slv, &run, &block, exact, true)?;
		run.truncate(width);
	}
	Ok(run)
}

/// An upper bound on the clauses that [`equal_decision`] or
/// [`at_most_decision`] states over `n` literals for a bound that takes `reach`
/// values, without building any of them.
pub(super) fn decision_clauses(n: usize, reach: usize, equality: bool) -> usize {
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

/// An upper bound on the clauses that one directional totalizer in
/// [`at_most_decision`] states over `n` literals for a bound that takes
/// `reach` values.
pub(super) fn totalizer_decision_clauses(n: usize, reach: usize) -> usize {
	totalizer_clauses(n, reach)
		.1
		.saturating_add(reach)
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
pub(super) fn equal_decision(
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

/// Encode an equality against a decision with two directional totalizers, the
/// first stating `count(lits) <= bound` and the second stating `n - count(lits)
/// <= n - bound`, which is `count(lits) >= bound`.
///
/// The totalizer states only the forward direction of each counter, so unlike
/// [`equal_decision`] it cannot read an output back into an input. Two
/// directional counters are enough: each one is a sound forward encoding of
/// one side of the equality, and together they state both sides. This is the
/// totalizer counterpart of the single exact network in [`equal_decision`].
pub(super) fn equal_decision_totalizer(
	slv: &mut LoweringContext<'_>,
	lits: &[solver::View<bool>],
	at_least: &[solver::View<bool>],
	floor: Option<solver::View<bool>>,
	complement_at_least: &[solver::View<bool>],
	complement_floor: Option<solver::View<bool>>,
	reif: Forward,
) -> Result<(), LoweringError> {
	debug_assert!(
		!at_least.is_empty()
			&& at_least.len() <= lits.len()
			&& !complement_at_least.is_empty()
			&& complement_at_least.len() <= lits.len(),
		"each side of a decision equality is read from one output per value"
	);
	at_most_decision(slv, lits, at_least, floor, CountEncoding::Totalizer, reif)?;
	let negated = lits.iter().map(|&l| !l).collect_vec();
	at_most_decision(
		slv,
		&negated,
		complement_at_least,
		complement_floor,
		CountEncoding::Totalizer,
		reif,
	)
}

/// Two runs sorted greatest first, joined into one, by Batcher's odd-even
/// merge.
///
/// The runs are of equal length, and that length is a power of two. Merging the
/// even positions of both runs and the odd positions of both runs separately
/// leaves two results that, read alongside each other, are out of order by at
/// most one place, so a single comparator per place finishes the join.
///
/// The least of the whole is the least of the odd positions, and `truncated`
/// leaves it out, so that the join is only long enough to carry one place past
/// either run.
fn merged(
	slv: &mut LoweringContext<'_>,
	a: &[solver::View<bool>],
	b: &[solver::View<bool>],
	exact: bool,
	truncated: bool,
) -> Result<Vec<solver::View<bool>>, LoweringError> {
	debug_assert_eq!(a.len(), b.len(), "the runs of a merge are of equal length");
	if let (&[a], &[b]) = (a, b) {
		let (hi, lo) = compared(slv, a, b, exact)?;
		return Ok(vec![hi, lo]);
	}
	let every_other = |run: &[solver::View<bool>], from: usize| {
		run.iter().skip(from).step_by(2).copied().collect_vec()
	};
	let evens = merged(
		slv,
		&every_other(a, 0),
		&every_other(b, 0),
		exact,
		truncated,
	)?;
	let odds = merged(
		slv,
		&every_other(a, 1),
		&every_other(b, 1),
		exact,
		truncated,
	)?;
	// The greatest of the whole is the greatest of the even positions; each
	// place in between is settled by one comparator.
	let mut out = Vec::with_capacity(2 * a.len());
	out.push(evens[0]);
	for (&x, &y) in evens[1..].iter().zip(&odds) {
		let (hi, lo) = compared(slv, x, y, exact)?;
		out.push(hi);
		out.push(lo);
	}
	if !truncated {
		out.push(odds[odds.len() - 1]);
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
	merged(slv, &left, &right, exact, false)
}

/// The literals of `lits`, padded to a power of two with literals that cannot
/// hold, sorted greatest first in full.
fn sorting(
	slv: &mut LoweringContext<'_>,
	lits: &[solver::View<bool>],
) -> Result<Vec<solver::View<bool>>, LoweringError> {
	let mut padded = lits.to_vec();
	padded.resize(lits.len().next_power_of_two(), false.into());
	sorted(slv, &padded, false)
}

/// The unary counter of `lits` by a balanced tree of totalizer nodes, whose
/// `i`th output is raised by any `i + 1` of the literals, kept to `cap`
/// outputs.
///
/// A node joins the counters of its halves: `l_i` and `r_j` raise the output
/// for `i + j`, and each half raises the output of its own count, where an
/// output past `cap` is the last one. `cap` is at least one.
fn totalizer(
	slv: &mut LoweringContext<'_>,
	lits: &[solver::View<bool>],
	cap: usize,
) -> Result<Vec<solver::View<bool>>, LoweringError> {
	if let &[lit] = lits {
		return Ok(vec![lit]);
	}
	let (left, right) = lits.split_at(lits.len() / 2);
	let left = totalizer(slv, left, cap)?;
	let right = totalizer(slv, right, cap)?;
	let out = slv.new_bool_decisions((left.len() + right.len()).min(cap));
	for i in 0..=left.len() {
		for j in 0..=right.len() {
			if i + j == 0 {
				continue;
			}
			let inputs = [
				i.checked_sub(1).map(|i| !left[i]),
				j.checked_sub(1).map(|j| !right[j]),
			];
			let target = out[(i + j).min(cap) - 1];
			slv.add_clause(inputs.into_iter().flatten().chain([target]))?;
		}
	}
	Ok(out)
}

/// The outputs and an upper bound on the clauses of [`totalizer`] over `n`
/// literals kept to `cap` outputs.
fn totalizer_clauses(n: usize, cap: usize) -> (usize, usize) {
	if n == 1 {
		return (1, 0);
	}
	let half = n / 2;
	let ((left, left_clauses), (right, right_clauses)) = (
		totalizer_clauses(half, cap),
		totalizer_clauses(n - half, cap),
	);
	let node = (left + 1).saturating_mul(right + 1) - 1;
	(
		(left + right).min(cap),
		left_clauses
			.saturating_add(right_clauses)
			.saturating_add(node),
	)
}

#[cfg(test)]
mod tests {
	use expect_test::{Expect, expect};
	use itertools::Itertools;

	use crate::{
		IntVal,
		constraints::int_linear::encode::{
			at_most_k_clauses,
			cardinality::{decision_clauses, totalizer_decision_clauses},
		},
		lower::{
			AtMostOneEncoding, CardinalityEncoding, CountEncoding, EncodeLevel, Lowerer,
			PseudoBooleanEncoding,
		},
		model::{Model, deserialize::AnyView as ModelView},
		solver::{Solver, Status},
		tests::sum_of,
	};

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
					let priced = at_most_k_clauses(n, k, Lowerer::DEFAULT_ENCODE_CARD)
						+ if equality {
							at_most_k_clauses(n, n - k, Lowerer::DEFAULT_ENCODE_CARD)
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

	const EXPECTED_PLAIN: Expect = expect![[r#"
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
    true, true, false, false"#]];
	const EXPECTED_REIFIED: Expect = expect![[r#"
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
    true, true, true, true, false"#]];

	/// The clauses lowering states for `n` literals bounded at `k` with
	/// `encoding`.
	fn stated(n: usize, k: usize, encoding: CardinalityEncoding) -> usize {
		stated_row(n, k, encoding, false)
	}

	/// As [`stated`], for an equality row when `equality` is set.
	fn stated_row(n: usize, k: usize, encoding: CardinalityEncoding, equality: bool) -> usize {
		let mut prb = Model::default();
		let lits = prb.new_bool_decisions(n);
		let k = IntVal::try_from(k).unwrap();
		if equality {
			prb.linear(sum_of(&lits)).eq(k).post().unwrap();
		} else {
			prb.linear(sum_of(&lits)).le(k).post().unwrap();
		}
		let (slv, _): (Solver, _) = prb
			.lower()
			.encode(EncodeLevel::Cardinality)
			.encode_card(encoding)
			.to_solver()
			.unwrap();
		slv.init_statistics().clauses
	}

	/// A bound below the literals at most four wide, plain and half reified.
	fn expect_encoded(encoding: CardinalityEncoding, reified: bool, expected: Expect) {
		let mut prb = Model::default();
		let mut decisions = prb.new_bool_decisions(4);
		let sum = decisions[0] * 1 + decisions[1] * 1 + decisions[2] * 1 + decisions[3] * 1;
		if reified {
			let r = prb.new_bool_decision();
			decisions.push(r);
			prb.linear(sum).le(2).implied_by(r).post().unwrap();
		} else {
			prb.linear(sum).le(2).post().unwrap();
		}
		prb.expect_solutions_encoded_with(
			&decisions,
			EncodeLevel::Cardinality,
			AtMostOneEncoding::Ladder,
			encoding,
			PseudoBooleanEncoding::Gte,
			expected,
		);
	}

	#[test]
	fn test_encode_cardinality_sorting() {
		expect_encoded(CardinalityEncoding::Sorting, false, EXPECTED_PLAIN);
	}

	#[test]
	fn test_encode_cardinality_sorting_half_reified() {
		expect_encoded(CardinalityEncoding::Sorting, true, EXPECTED_REIFIED);
	}

	#[test]
	fn test_encode_cardinality_totalizer() {
		expect_encoded(CardinalityEncoding::Totalizer, false, EXPECTED_PLAIN);
	}

	#[test]
	fn test_encode_cardinality_totalizer_half_reified() {
		expect_encoded(CardinalityEncoding::Totalizer, true, EXPECTED_REIFIED);
	}

	/// A bound of one is an at-most-one shape and never reaches the cardinality
	/// encodings, so the bounds start at two.
	#[test]
	fn test_cardinality_new_encodings_priced_as_a_bound() {
		for encoding in [CardinalityEncoding::Sorting, CardinalityEncoding::Totalizer] {
			for n in 2..=6 {
				for k in 2..n {
					let priced = at_most_k_clauses(n, k, encoding);
					let stated = stated(n, k, encoding);
					assert!(
						priced >= stated,
						"{encoding:?}, n = {n}, k = {k}: {priced} under {stated}"
					);
				}
			}
		}
	}

	/// An equality row is priced as the bound plus the bound on the negated
	/// literals, the sum encode.rs uses.
	#[test]
	fn test_cardinality_new_encodings_priced_as_an_equality() {
		for encoding in [CardinalityEncoding::Sorting, CardinalityEncoding::Totalizer] {
			for n in 3..=6 {
				for k in 2..n - 1 {
					let priced =
						at_most_k_clauses(n, k, encoding) + at_most_k_clauses(n, n - k, encoding);
					let stated = stated_row(n, k, encoding, true);
					assert!(
						priced >= stated,
						"{encoding:?}, n = {n}, k = {k}: {priced} under {stated}"
					);
				}
			}
		}
	}

	#[test]
	fn test_cardinality_network_states_no_more_than_sorting() {
		for (n, k) in [(8, 2), (8, 3), (16, 3)] {
			assert!(
				stated(n, k, CardinalityEncoding::Network)
					<= stated(n, k, CardinalityEncoding::Sorting),
				"n = {n}, k = {k}"
			);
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
		let check = |n: usize, lo: IntVal, hi: IntVal, reified: bool| {
			let mut prb = Model::default();
			let lits = prb.new_bool_decisions(n);
			let y = prb.new_int_decision(lo..=hi);
			let sum = lits[2..]
				.iter()
				.fold(lits[0] * 1 + lits[1] * 1, |acc, &l| acc + l * 1);
			let mut decisions = lits.iter().map(|&l| ModelView::from(l)).collect_vec();
			decisions.push(ModelView::from(y));
			let posted = if reified {
				let r = prb.new_bool_decision();
				decisions.push(ModelView::from(r));
				prb.linear(sum).eq(y).implied_by(r).post()
			} else {
				prb.linear(sum).eq(y).post()
			};
			// A model the builder already refuses has no solutions to compare.
			if posted.is_ok() {
				let expected = prb.solutions_lowered(
					&decisions,
					EncodeLevel::None,
					Lowerer::DEFAULT_ENCODE_AMO,
					Lowerer::DEFAULT_ENCODE_PB,
				);
				for encoding in [CountEncoding::Network, CountEncoding::Totalizer] {
					assert_eq!(
						expected,
						prb.solutions_lowered_count_with(&decisions, encoding),
						"n = {n}, y in {lo}..={hi}, reified = {reified}, encoding = {encoding:?}"
					);
				}
			}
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
			if lo <= hi {
				check(n, lo, hi, false);
				if reify {
					check(n, lo, hi, true);
				}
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
			let mut decisions = Vec::new();
			for _ in 0..COUNTS {
				let lits = prb.new_bool_decisions(WIDTH);
				let y = prb.new_int_decision(0..=IntVal::try_from(WIDTH).unwrap());
				let sum = lits[2..]
					.iter()
					.fold(lits[0] * 1 + lits[1] * 1, |acc, &l| acc + l * 1);
				prb.linear(sum).eq(y).post().unwrap();
				decisions.extend(lits.iter().map(|&l| ModelView::from(l)));
				decisions.push(ModelView::from(y));
			}
			let (mut slv, map): (Solver, _) = prb
				.lower()
				.encode_count(true)
				.count_budget(budget)
				.to_solver()
				.unwrap();
			let propagators = slv.init_statistics().propagators;
			let decisions = decisions
				.into_iter()
				.map(|v| map.get_any(&mut slv, v))
				.collect_vec();
			let mut solns = Vec::new();
			let status = slv
				.solve()
				.all_solutions(decisions.clone())
				.collect_solutions_in(decisions, &mut solns)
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

	/// The totalizer equality is priced as a bound, not as an under-estimate:
	/// it states two directional totalizers and their channelling clauses, and
	/// the budget must refuse the count before that combination exceeds it.
	#[test]
	fn test_totalizer_count_priced_as_a_bound() {
		for n in 2..=8 {
			let mut prb = Model::default();
			let lits = prb.new_bool_decisions(n);
			let y = prb.new_int_decision(0..=IntVal::try_from(n).unwrap());
			let sum = lits[2..]
				.iter()
				.fold(lits[0] * 1 + lits[1] * 1, |acc, &l| acc + l * 1);
			prb.linear(sum).eq(y).post().unwrap();
			let (slv, _): (Solver, _) = prb
				.lower()
				.encode_count(true)
				.encode_count_encoding(CountEncoding::Totalizer)
				.to_solver()
				.unwrap();
			let stated = slv.init_statistics().clauses;
			let priced =
				totalizer_decision_clauses(n, n).saturating_add(totalizer_decision_clauses(n, n));
			assert!(
				priced >= stated,
				"n = {n}: priced {priced} under the stated {stated}"
			);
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
		let check =
			|scale: IntVal, lo: IntVal, hi: IntVal, n: usize, rhs: IntVal, equality: bool| {
				let mut prb = Model::default();
				let bools = (0..n).map(|_| prb.new_bool_decision()).collect_vec();
				let y = prb.new_int_decision(lo..=hi);
				let mut sum = bools[0] * 1 + y * scale;
				for &b in &bools[1..] {
					sum += b * 1;
				}
				let builder = prb.linear(sum);
				let posted = if equality {
					builder.eq(rhs).post()
				} else {
					builder.le(rhs).post()
				};
				// A right-hand side the terms cannot reach is refused at
				// posting, and there is no encoding to compare on a model
				// that never lowers.
				if posted.is_ok() {
					let decisions = bools
						.into_iter()
						.map(ModelView::from)
						.chain([ModelView::from(y)])
						.collect_vec();
					let expected = prb.solutions_lowered(
						&decisions,
						EncodeLevel::None,
						Lowerer::DEFAULT_ENCODE_AMO,
						Lowerer::DEFAULT_ENCODE_PB,
					);
					for encoding in [CountEncoding::Network, CountEncoding::Totalizer] {
						assert_eq!(
							expected,
							prb.solutions_lowered_count_with(&decisions, encoding),
							"n={n} scale={scale} y in {lo}..={hi} rhs={rhs} eq={equality} encoding={encoding:?}"
						);
					}
				}
			};
		for n in 2..=4 {
			for scale in [-2, -1, 1, 2] {
				for lo in -2..=1 {
					for width in 0..=3 {
						for rhs in -2..=4 {
							for equality in [true, false] {
								check(scale, lo, lo + width, n, rhs, equality);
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
}
