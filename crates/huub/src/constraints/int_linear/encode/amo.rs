//! Encodings of the at-most-one and exactly-one constraints.
//!
//! Both constraints are stated with the ladder or with the product encoding,
//! chosen by the [`AtMostOneEncoding`] that the lowering was configured with.

use std::iter;

use crate::{
	constraints::int_linear::encode::Forward,
	lower::{AtMostOneEncoding, LoweringContext, LoweringError},
	solver,
};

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

/// The clauses that [`at_most_one`] or, when `exactly`, [`exactly_one`] states
/// over `n` literals with `encoding`, without stating any of them.
///
/// Both networks are stated in full whatever the literals are, so the count
/// is exact rather than a bound; it follows the construction below clause for
/// clause.
pub(crate) fn clauses(n: usize, encoding: AtMostOneEncoding, exactly: bool) -> usize {
	let ladder = |n: usize, exactly: bool| 4 * n + if exactly { 2 } else { 0 };
	match encoding {
		AtMostOneEncoding::Ladder => ladder(n, exactly),
		AtMostOneEncoding::Product if n == 0 => ladder(n, exactly),
		AtMostOneEncoding::Product => {
			let (rows, cols) = grid(n);
			2 * n + rows + cols + ladder(rows, exactly) + ladder(cols, false)
		}
	}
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

#[cfg(test)]
mod tests {
	use crate::constraints::int_linear::encode::amo::grid;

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
