//! Encodings of the pseudo-Boolean constraints, whose terms are weighted
//! literals, with the generalized totalizer or the generalized modulo
//! totalizer, chosen by the [`PseudoBooleanEncoding`] that the lowering was
//! configured with.

use std::collections::{BTreeMap, BTreeSet};

use crate::{
	constraints::int_linear::{DoubleIntVal, encode::Forward},
	lower::{LoweringContext, LoweringError, PseudoBooleanEncoding},
	solver,
};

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

/// The quotients and the remainders that a run of weighted literals can reach
/// by a modulus, as [`modulo_totalized_sums`] prices them: the keys of a
/// [`ModuloRun`] without its decisions.
#[derive(Debug)]
struct ModuloSums {
	/// The quotients the run reaches, zero among them.
	quotient: BTreeSet<DoubleIntVal>,
	/// The remainders the run reaches, zero among them.
	remainder: BTreeSet<DoubleIntVal>,
}

/// Encode that the weighted literals in `terms` sum to at most `bound`, with
/// the network that `encoding` selects.
///
/// Both networks are binary trees over the terms whose nodes carry decisions
/// for the sum their own literals reach, raised by whichever pair of values
/// below them reaches it, and both refuse the values past the bound at the
/// root. As in
/// [`at_most_k`](crate::constraints::int_linear::encode::at_most_k), only the
/// forward direction is stated and only the refusal is conditional on the
/// reification.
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

/// An upper bound on the clauses that [`at_most_weighted`] states over terms
/// of the given `weights` under `bound` with `encoding`, without stating any
/// of them.
///
/// The walk is the encoder's own over the sums alone, and counts what the
/// encoder would state: a totalizer node costs the sums of its two children
/// and their product, and a modulo totalizer node its remainder pairs, two
/// where they wrap, and its quotient pairs, two where a carry can raise them,
/// less the pairs that raise the constant at zero and state nothing. It is a
/// bound rather than a count only because a clause the solver finds satisfied
/// at posting for any other reason is not kept.
pub(crate) fn clauses(
	weights: &[DoubleIntVal],
	bound: DoubleIntVal,
	encoding: PseudoBooleanEncoding,
) -> usize {
	match encoding {
		PseudoBooleanEncoding::Gte => {
			let (sums, clauses) = totalized_sums(weights, bound + 1);
			clauses + usize::from(sums.contains(&(bound + 1)))
		}
		PseudoBooleanEncoding::Gmto => {
			let modulus = ceil_sqrt(bound + 1);
			let (quotient, remainder) = (bound / modulus, bound % modulus);
			let (run, clauses) = modulo_totalized_sums(weights, modulus, quotient + 1);
			let past = usize::from(run.quotient.contains(&(quotient + 1)));
			let refused = if run.quotient.contains(&quotient) {
				run.remainder.range(remainder + 1..).count()
			} else {
				0
			};
			clauses + past + refused
		}
	}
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

/// The quotients and the remainders that [`modulo_totalized`] would give a run
/// of the given `weights`, and the clauses it would state on the way, without
/// creating a decision.
///
/// It follows [`modulo_totalized`] step for step, so that the two cannot
/// disagree on what a run reaches; the test on the encoding holds them to it.
fn modulo_totalized_sums(
	weights: &[DoubleIntVal],
	modulus: DoubleIntVal,
	over: DoubleIntVal,
) -> (ModuloSums, usize) {
	let mut run = ModuloSums {
		quotient: BTreeSet::from([0]),
		remainder: BTreeSet::from([0]),
	};
	match weights {
		[] => return (run, 0),
		&[weight] => {
			let (quotient, remainder) = (weight / modulus, weight % modulus);
			if quotient > 0 {
				let _ = run.quotient.insert(quotient.min(over));
			}
			if remainder > 0 {
				let _ = run.remainder.insert(remainder);
			}
			return (run, 0);
		}
		_ => {}
	}
	let (left, right) = weights.split_at(weights.len() / 2);
	let (left, left_clauses) = modulo_totalized_sums(left, modulus, over);
	let (right, right_clauses) = modulo_totalized_sums(right, modulus, over);
	let wraps = left
		.remainder
		.iter()
		.any(|&a| right.remainder.iter().any(|&b| a + b >= modulus));
	let mut clauses = left_clauses + right_clauses;
	// A pair that raises the constant at zero states a clause the lowering
	// drops as satisfied, so it is walked for the sums it reaches and priced
	// at nothing.
	for &a in &left.remainder {
		for &b in &right.remainder {
			if a + b < modulus {
				let _ = run.remainder.insert(a + b);
				clauses += usize::from(a + b > 0);
			} else {
				let _ = run.remainder.insert(a + b - modulus);
				clauses += 1 + usize::from(a + b > modulus);
			}
		}
	}
	for &a in &left.quotient {
		for &b in &right.quotient {
			let _ = run.quotient.insert((a + b).min(over));
			clauses += usize::from(a + b > 0);
			if wraps && a + b < over {
				let _ = run.quotient.insert(a + b + 1);
				clauses += 1;
			}
		}
	}
	(run, clauses)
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

/// The sums that [`totalized`] would give a run of the given `weights`, and the
/// clauses it would state on the way, without creating a decision.
///
/// It follows [`totalized`] step for step, so that the two cannot disagree on
/// what a run reaches; the test on the encoding holds them to it.
fn totalized_sums(weights: &[DoubleIntVal], over: DoubleIntVal) -> (BTreeSet<DoubleIntVal>, usize) {
	if weights.len() < 2 {
		return (weights.iter().map(|&w| w.min(over)).collect(), 0);
	}
	let (left, right) = weights.split_at(weights.len() / 2);
	let (left, left_clauses) = totalized_sums(left, over);
	let (right, right_clauses) = totalized_sums(right, over);
	let sums = left
		.iter()
		.chain(&right)
		.copied()
		.chain(
			left.iter()
				.flat_map(|&a| right.iter().map(move |&b| (a + b).min(over))),
		)
		.collect();
	let clauses =
		left_clauses + right_clauses + left.len() + right.len() + left.len() * right.len();
	(sums, clauses)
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
