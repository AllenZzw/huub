//! Encodings of the at-most-one and exactly-one constraints.
//!
//! Both constraints are stated with the ladder, the product, or the bitwise
//! encoding, chosen by the [`AtMostOneEncoding`] that the lowering was
//! configured with.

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
		AtMostOneEncoding::Bitwise => bitwise(slv, lits, false, reif),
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
		AtMostOneEncoding::Bitwise => n * bits(n) + usize::from(exactly),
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
		AtMostOneEncoding::Bitwise => bitwise(slv, lits, true, reif),
	}
}

/// The number of bits that tell `n` literals apart, which is `ceil(log2 n)`.
fn bits(n: usize) -> usize {
	if n <= 1 {
		0
	} else {
		n.next_power_of_two().trailing_zeros() as usize
	}
}

/// Encode that at most one literal in `lits` holds, or exactly one when
/// `exactly`, with the binary encoding.
///
/// Literal `i` fixes `ceil(log2 n)` auxiliary decisions to the bits of `i`, so
/// two literals that hold would have to agree on every bit, which only a
/// literal does with itself. That costs `n * ceil(log2 n)` binary clauses, plus
/// the clause over the literals that `exactly` adds. Only the literals fix the
/// bits: the auxiliary decisions are unconstrained when no literal holds, and
/// propagation through the encoding is weaker than the ladder's.
fn bitwise(
	slv: &mut LoweringContext<'_>,
	lits: &[solver::View<bool>],
	exactly: bool,
	reif: Forward,
) -> Result<(), LoweringError> {
	let code = slv.new_bool_decisions(bits(lits.len()));
	for (i, &lit) in lits.iter().enumerate() {
		for (j, &bit) in code.iter().enumerate() {
			let bit = if i >> j & 1 == 1 { bit } else { !bit };
			slv.add_clause(reif.clause([!lit, bit]))?;
		}
	}
	if exactly {
		slv.add_clause(reif.clause(lits.iter().copied()))?;
	}
	Ok(())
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
	use expect_test::expect;
	use itertools::Itertools;

	use crate::{
		constraints::int_linear::encode::{amo::grid, amo_clauses},
		lower::{AtMostOneEncoding, EncodeLevel, Lowerer},
		model::{Model, deserialize::AnyView as ModelView},
		solver::{Solver, Value},
		tests::{holding, sum_of},
	};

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

	/// Every clause-level shape, at each of the three reifications, checked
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

	/// The ladder costs auxiliary decisions, so the clause level must leave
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
			EncodeLevel::Clause,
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

	/// A wider `ExactlyOne` costs an auxiliary decision, so it is not
	/// a clause and must keep falling through to its propagators at that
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
			EncodeLevel::Clause,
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
			EncodeLevel::Clause,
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
			EncodeLevel::Clause,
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
	fn test_encode_at_most_one_bitwise() {
		let mut prb = Model::default();
		let lits = prb.new_bool_decisions(3);
		prb.linear(sum_of(&lits)).le(1).post().unwrap();
		prb.expect_solutions_encoded_with(
			&lits,
			EncodeLevel::AtMostOne,
			AtMostOneEncoding::Bitwise,
			Lowerer::DEFAULT_ENCODE_CARD,
			Lowerer::DEFAULT_ENCODE_PB,
			expect![[r#"
    false, false, false
    false, false, true
    false, true, false
    true, false, false"#]],
		);
	}

	#[test]
	fn test_encode_exactly_one_bitwise() {
		let mut prb = Model::default();
		let lits = prb.new_bool_decisions(3);
		prb.linear(sum_of(&lits)).eq(1).post().unwrap();
		prb.expect_solutions_encoded_with(
			&lits,
			EncodeLevel::AtMostOne,
			AtMostOneEncoding::Bitwise,
			Lowerer::DEFAULT_ENCODE_CARD,
			Lowerer::DEFAULT_ENCODE_PB,
			expect![[r#"
    false, false, true
    false, true, false
    true, false, false"#]],
		);
	}

	#[test]
	fn test_encode_at_most_one_bitwise_half_reified() {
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
		prb.expect_solutions_encoded_with(
			&[a, b, c, r],
			EncodeLevel::AtMostOne,
			AtMostOneEncoding::Bitwise,
			Lowerer::DEFAULT_ENCODE_CARD,
			Lowerer::DEFAULT_ENCODE_PB,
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

	#[test]
	fn test_encode_at_most_one_bitwise_priced_exactly() {
		for n in 3..=6 {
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
					.encode_amo(AtMostOneEncoding::Bitwise)
					.to_solver()
					.unwrap();
				assert_eq!(
					slv.init_statistics().clauses,
					amo_clauses(n, AtMostOneEncoding::Bitwise, exactly),
					"n = {n}, exactly = {exactly}"
				);
			}
		}
	}
}
