//! Encodings of the pseudo-Boolean constraints, whose terms are weighted
//! literals, with the generalized totalizer, the generalized modulo totalizer,
//! a binary decision diagram, or the sequential weight counter, chosen by the
//! [`PseudoBooleanEncoding`] that the lowering was configured with.

use std::collections::{BTreeMap, BTreeSet};

use itertools::Itertools;

use crate::{
	constraints::int_linear::{DoubleIntVal, encode::Forward},
	lower::{LoweringContext, LoweringError, PseudoBooleanEncoding},
	solver,
};

/// The most nodes a [`BddGraph`] is allowed, past which the row is left to its
/// propagators because the diagram of weights without much structure grows with
/// the number of distinct sums rather than with the number of terms.
const BDD_MAX_NODES: usize = 100_000;

/// The most decisions a sequential weight counter may create, past which the
/// row is left to its propagators.
const SWC_MAX_DECISIONS: usize = 10_000_000;

/// A branch of a [`BddNode`]: one of the two constants, or a node.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BddChild {
	/// The terms that follow cannot be made to fit.
	False,
	/// The node at this index of [`BddGraph::nodes`].
	Node(usize),
	/// The terms that follow fit whatever they are set to.
	True,
}

/// The decision diagram of a weighted bound, without any decision.
struct BddGraph {
	/// The nodes, each after both of its children.
	nodes: Vec<BddNode>,
	/// The root of the diagram.
	root: BddChild,
}

/// A node of a [`BddGraph`]: the term it branches on, and where each value of
/// that term leads.
struct BddNode {
	/// The branch taken when the term is false.
	lo: BddChild,
	/// The branch taken when the term is true.
	hi: BddChild,
	/// The index of the term in the order of decreasing weight.
	level: usize,
}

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
/// The two totalizers are binary trees over the terms whose nodes carry
/// decisions for the sum their own literals reach, raised by whichever pair of
/// values below them reaches it, and both refuse the values past the bound at
/// the root. The diagram ([`bdd`]) and the sequential weight counter ([`swc`])
/// are stated by their own functions. As in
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
pub(super) fn at_most_weighted(
	slv: &mut LoweringContext<'_>,
	terms: &[(solver::View<bool>, DoubleIntVal)],
	bound: DoubleIntVal,
	encoding: PseudoBooleanEncoding,
	reif: Forward,
) -> Result<(), LoweringError> {
	match encoding {
		PseudoBooleanEncoding::Bdd => bdd(slv, terms, bound, reif),
		PseudoBooleanEncoding::Swc => swc(slv, terms, bound, reif),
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

/// Encode that the weighted literals in `terms` sum to at most `bound` as a
/// reduced ordered binary decision diagram, after Eén and Sörensson,
/// *Translating pseudo-Boolean constraints into SAT* (JSAT, 2006).
///
/// The terms are taken by decreasing weight, and a node stands for the bound
/// still to be met by the terms from its level on. A node that holds says that
/// its term's value leads to a node that holds, which is the forward direction
/// alone, so the definitions are satisfied by leaving every node false and only
/// the root is stated through `reif`. The graph is built before any decision
/// exists, and a row past [`BDD_MAX_NODES`] is one that [`fits`] refuses, which
/// the caller consults first.
fn bdd(
	slv: &mut LoweringContext<'_>,
	terms: &[(solver::View<bool>, DoubleIntVal)],
	bound: DoubleIntVal,
	reif: Forward,
) -> Result<(), LoweringError> {
	let ordered = terms
		.iter()
		.copied()
		.sorted_by_key(|&(_, weight)| std::cmp::Reverse(weight))
		.collect_vec();
	let weights = ordered.iter().map(|&(_, w)| w).collect_vec();
	let graph = bdd_graph(&weights, bound, BDD_MAX_NODES)
		.expect("a row over the node cap is refused by `fits` before it is encoded");
	let decisions = slv.new_bool_decisions(graph.nodes.len());
	let at = |child: BddChild| match child {
		BddChild::Node(i) => Some(decisions[i]),
		BddChild::False | BddChild::True => None,
	};
	for (node, &lit) in graph.nodes.iter().zip(&decisions) {
		let x = ordered[node.level].0;
		match node.hi {
			BddChild::True => {}
			BddChild::False => slv.add_clause([!lit, !x])?,
			hi => slv.add_clause([!lit, !x, at(hi).expect("a node")])?,
		}
		match node.lo {
			BddChild::True => {}
			BddChild::False => slv.add_clause([!lit, x])?,
			lo => slv.add_clause([!lit, x, at(lo).expect("a node")])?,
		}
	}
	match graph.root {
		BddChild::True => Ok(()),
		BddChild::False => slv.add_clause(reif.clause([])),
		root => slv.add_clause(reif.clause(at(root))),
	}
}

/// The decision diagram of `weights` taken by decreasing weight under `bound`,
/// or [`None`] once it would hold more than `cap` nodes. The levels of its
/// nodes index the weights in that order.
///
/// A node is made for a bound still to be met, and stands for every bound in
/// the interval that gives the same two branches, so the nodes that two bounds
/// share are one. A bound below zero is false, and one that the weights from
/// the level on cannot exceed is true.
fn bdd_graph(weights: &[DoubleIntVal], bound: DoubleIntVal, cap: usize) -> Option<BddGraph> {
	struct Builder<'a> {
		cap: usize,
		/// For each level, the intervals of bounds that share a node, by their
		/// least bound, with it.
		intervals: Vec<BTreeMap<DoubleIntVal, (DoubleIntVal, BddChild)>>,
		nodes: Vec<BddNode>,
		/// The weights at and after each level, summed.
		suffix: Vec<DoubleIntVal>,
		weights: &'a [DoubleIntVal],
	}
	impl Builder<'_> {
		/// The child for `slack` at `level` and the interval of slacks that it
		/// stands for.
		fn build(
			&mut self,
			level: usize,
			slack: DoubleIntVal,
		) -> Option<(BddChild, DoubleIntVal, DoubleIntVal)> {
			if slack < 0 {
				return Some((BddChild::False, DoubleIntVal::MIN, -1));
			}
			if slack >= self.suffix[level] {
				return Some((BddChild::True, self.suffix[level], DoubleIntVal::MAX));
			}
			if let Some((&lo, &(hi, child))) = self.intervals[level].range(..=slack).next_back()
				&& slack <= hi
			{
				return Some((child, lo, hi));
			}
			let weight = self.weights[level];
			let (lo, lo_min, lo_max) = self.build(level + 1, slack)?;
			let (hi, hi_min, hi_max) = self.build(level + 1, slack - weight)?;
			let (min, max) = (
				lo_min.max(hi_min.saturating_add(weight)),
				lo_max.min(hi_max.saturating_add(weight)),
			);
			let child = if lo == hi {
				lo
			} else {
				if self.nodes.len() >= self.cap {
					return None;
				}
				self.nodes.push(BddNode { lo, hi, level });
				BddChild::Node(self.nodes.len() - 1)
			};
			self.intervals[level].insert(min, (max, child));
			Some((child, min, max))
		}
	}
	let weights = weights
		.iter()
		.copied()
		.sorted_by_key(|&w| std::cmp::Reverse(w))
		.collect_vec();
	let weights = weights.as_slice();
	let mut suffix = vec![0; weights.len() + 1];
	for (i, &w) in weights.iter().enumerate().rev() {
		suffix[i] = suffix[i + 1] + w;
	}
	let mut builder = Builder {
		cap,
		intervals: vec![BTreeMap::new(); weights.len() + 1],
		nodes: Vec::new(),
		suffix,
		weights,
	};
	let (root, _, _) = builder.build(0, bound)?;
	Some(BddGraph {
		nodes: builder.nodes,
		root,
	})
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
pub(super) fn clauses(
	weights: &[DoubleIntVal],
	bound: DoubleIntVal,
	encoding: PseudoBooleanEncoding,
) -> usize {
	match encoding {
		PseudoBooleanEncoding::Bdd => match bdd_graph(weights, bound, BDD_MAX_NODES) {
			// A branch to the constant true states nothing, and the root states
			// one clause unless it is that constant.
			Some(graph) => {
				let branches = graph
					.nodes
					.iter()
					.flat_map(|node| [node.lo, node.hi])
					.filter(|&child| child != BddChild::True)
					.count();
				branches + usize::from(graph.root != BddChild::True)
			}
			// The encoder refuses this row, so what it would cost is unbounded.
			None => usize::MAX,
		},
		PseudoBooleanEncoding::Swc => swc_clauses(weights, bound),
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

/// Whether the encoder of `encoding` can build the row over terms of the given
/// `weights` under `bound` at all, which is checked before any decision is
/// created.
///
/// Only two encoders can refuse a row: a diagram of weights without much
/// structure holds more nodes than [`BDD_MAX_NODES`], and a sequential weight
/// counter needs more decisions than [`SWC_MAX_DECISIONS`].
pub(super) fn fits(
	weights: &[DoubleIntVal],
	bound: DoubleIntVal,
	encoding: PseudoBooleanEncoding,
) -> bool {
	match encoding {
		PseudoBooleanEncoding::Bdd => bdd_graph(weights, bound, BDD_MAX_NODES).is_some(),
		PseudoBooleanEncoding::Swc => usize::try_from(bound + 1)
			.ok()
			.and_then(|k| k.checked_mul(weights.len()))
			.is_some_and(|decisions| decisions <= SWC_MAX_DECISIONS),
		PseudoBooleanEncoding::Gmto | PseudoBooleanEncoding::Gte => true,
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

/// Encode that the weighted literals in `terms` sum to at most `bound` as a
/// sequential weight counter, after Hölldobler, Manthey, and Steinke, *A
/// compact encoding of pseudo-Boolean constraints into SAT* (KI 2012).
///
/// The decision `s[i][j]` says that the first `i` terms sum to at least `j`,
/// for `j` up to `bound + 1`, where every larger sum is folded. A counter is
/// carried to the next term, and raised by the term's weight when it is true,
/// which is the forward direction alone: the definitions are satisfied by
/// leaving every counter false, and only the refusal of the last counter at
/// `bound + 1` goes through `reif`. It costs a table of `n * (bound + 1)`
/// decisions.
fn swc(
	slv: &mut LoweringContext<'_>,
	terms: &[(solver::View<bool>, DoubleIntVal)],
	bound: DoubleIntVal,
	reif: Forward,
) -> Result<(), LoweringError> {
	let total: DoubleIntVal = terms.iter().map(|&(_, w)| w).sum();
	if bound < 0 {
		return slv.add_clause(reif.clause([]));
	}
	// The terms cannot reach past the bound, so it forbids nothing.
	if total <= bound {
		return Ok(());
	}
	let k = bound + 1;
	let width = usize::try_from(k).expect("a row that `fits` has a table that can be indexed");
	let mut previous: Option<Vec<solver::View<bool>>> = None;
	for &(x, weight) in terms {
		let row = slv.new_bool_decisions(width);
		let at = |sum: DoubleIntVal| {
			row[usize::try_from(sum.min(k) - 1).expect("a sum is at least one")]
		};
		slv.add_clause([!x, at(weight)])?;
		if let Some(previous) = &previous {
			for (j, &before) in previous.iter().enumerate() {
				slv.add_clause([!before, row[j]])?;
				let sum = DoubleIntVal::try_from(j + 1).expect("a counter fits the double width");
				slv.add_clause([!x, !before, at(sum + weight)])?;
			}
		}
		previous = Some(row);
	}
	let last = previous.expect("terms that sum past the bound are not empty");
	slv.add_clause(reif.clause([!last[width - 1]]))
}

/// An upper bound on the clauses that [`swc`] states over terms of the given
/// `weights` under `bound`: one for the first term, `2 * (bound + 1) + 1` for
/// each of the others, and the refusal.
fn swc_clauses(weights: &[DoubleIntVal], bound: DoubleIntVal) -> usize {
	let total: DoubleIntVal = weights.iter().sum();
	if bound < 0 {
		return 1;
	}
	if total <= bound {
		return 0;
	}
	let k = usize::try_from(bound + 1).unwrap_or(usize::MAX);
	let later = weights.len().saturating_sub(1);
	later
		.saturating_mul(k.saturating_mul(2).saturating_add(1))
		.saturating_add(2)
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

#[cfg(test)]
mod tests {
	use std::iter;

	use expect_test::{Expect, expect};
	use itertools::Itertools;

	use crate::{
		IntVal,
		constraints::int_linear::{
			DoubleIntVal,
			encode::{at_most_weighted_clauses, fits, pb::bdd_graph},
			gcd,
		},
		lower::{EncodeLevel, Lowerer, PseudoBooleanEncoding},
		model::{Model, deserialize::AnyView as ModelView, expressions::IntLinearExp},
		solver::Solver,
	};

	const EXPECTED_PLAIN: Expect = expect![[r#"
    false, false, false, false
    false, false, false, true
    false, false, true, false
    false, true, false, false
    false, true, false, true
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
    false, true, false, false, false
    false, true, false, false, true
    false, true, false, true, false
    false, true, false, true, true
    false, true, true, false, false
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

	/// The row `a + 2b + 3c + 2d <= 4`, optionally implied by a literal.
	fn expect_encoded(pb: PseudoBooleanEncoding, reified: bool, expect: Expect) {
		let mut prb = Model::default();
		let [a, b, c, d, r] = [0; 5].map(|_| prb.new_bool_decision());
		let row = prb.linear(a * 1 + b * 2 + c * 3 + d * 2).le(4);
		let decisions = if reified {
			row.implied_by(r).post().unwrap();
			vec![a, b, c, d, r]
		} else {
			row.post().unwrap();
			vec![a, b, c, d]
		};
		prb.expect_solutions_encoded_with(
			&decisions,
			EncodeLevel::PseudoBoolean,
			Lowerer::DEFAULT_ENCODE_AMO,
			Lowerer::DEFAULT_ENCODE_CARD,
			pb,
			expect,
		);
	}

	/// Bdd encoding of the row.
	#[test]
	fn test_encode_pseudo_boolean_bdd() {
		expect_encoded(PseudoBooleanEncoding::Bdd, false, EXPECTED_PLAIN);
	}

	/// A diagram that would hold more nodes than the cap is not built.
	#[test]
	fn test_encode_pseudo_boolean_bdd_graph_cap() {
		let weights = [3, 5, 7, 11, 13];
		assert_eq!(
			bdd_graph(&weights, 20, 1_000).map(|g| g.nodes.len()),
			Some(8)
		);
		assert!(bdd_graph(&weights, 20, 7).is_none());
	}

	/// Bdd encoding of the row implied by a literal.
	#[test]
	fn test_encode_pseudo_boolean_bdd_half_reified() {
		expect_encoded(PseudoBooleanEncoding::Bdd, true, EXPECTED_REIFIED);
	}

	/// The two networks on the same constraint, read back from the statistics
	/// that lowering keeps: twenty terms weighted one to twenty, bounded at a
	/// hundred, which is wide enough for the modulus to pay for itself.
	#[test]
	fn test_encode_pseudo_boolean_costs_by_encoding() {
		let costs = |pb: PseudoBooleanEncoding| {
			let mut prb = Model::default();
			let lits = prb.new_bool_decisions(20);
			let sum = lits
				.iter()
				.enumerate()
				.skip(1)
				.fold(IntLinearExp::from(lits[0] * 1), |acc, (i, &l)| {
					acc + l * (i as IntVal + 1)
				});
			prb.linear(sum).le(100).post().unwrap();
			let (slv, _): (Solver, _) = prb
				.lower()
				.encode(EncodeLevel::PseudoBoolean)
				.encode_pb(pb)
				.to_solver()
				.unwrap();
			let stats = slv.init_statistics();
			(stats.auxiliary_decisions, stats.clauses)
		};
		// The totalizer carries a decision per reachable sum up to a hundred
		// and one at every node near the root, and a node's clauses are the
		// product of its children's. The modulus is eleven, so a node carries
		// at most ten quotients and eleven remainders instead.
		assert_eq!(costs(PseudoBooleanEncoding::Gte), (445, 11_224));
		assert_eq!(costs(PseudoBooleanEncoding::Gmto), (181, 952));
	}

	/// A scale that the right-hand side is not a multiple of settles the
	/// constraint without a count, which the encoding must state rather than
	/// leave to a propagator.
	#[test]
	fn test_encode_pseudo_boolean_eq() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 2 + c * 3).eq(3).post().unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c],
			EncodeLevel::PseudoBoolean,
			expect![[r#"
    false, false, true
    true, true, false"#]],
		);
	}

	/// The modulo totalizer on the constraints the totalizer is tested on.
	#[test]
	fn test_encode_pseudo_boolean_eq_gmto() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 2 + c * 3).eq(3).post().unwrap();
		prb.expect_solutions_encoded_pb(
			&[a, b, c],
			PseudoBooleanEncoding::Gmto,
			expect![[r#"
    false, false, true
    true, true, false"#]],
		);
	}

	/// The totalizer costs auxiliary decisions, so a level below its own must
	/// leave the shape to its propagators.
	#[test]
	fn test_encode_pseudo_boolean_falls_through_below_its_level() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 2 + c * 3).le(3).post().unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c],
			EncodeLevel::Cardinality,
			expect![[r#"
    false, false, false
    false, false, true
    false, true, false
    true, false, false
    true, true, false"#]],
		);
	}

	/// A sequential weight counter whose table would not fit in memory is
	/// refused, and the other encodings never are.
	#[test]
	fn test_encode_pseudo_boolean_fits() {
		let weights = [1; 200];
		assert!(!fits(&weights, 5_000_000, PseudoBooleanEncoding::Swc));
		assert!(fits(&weights, 5_000_000, PseudoBooleanEncoding::Gte));
		assert!(fits(&weights, 5, PseudoBooleanEncoding::Swc));
		assert!(fits(&[1, 2, 3, 2], 4, PseudoBooleanEncoding::Bdd));
		// Forty weights spread over a thousand values share almost no
		// intervals, so the diagram outgrows the cap.
		let weights: Vec<DoubleIntVal> = (0..40).map(|i| 500 + (i * i * 37) % 1000).collect();
		let bound = weights.iter().sum::<DoubleIntVal>() / 2;
		assert!(!fits(&weights, bound, PseudoBooleanEncoding::Bdd));
	}

	/// The clause limit admits a row at its estimate and refuses it one below,
	/// for the diagram and the counter.
	#[test]
	fn test_encode_pseudo_boolean_gate_by_estimate() {
		for pb in [PseudoBooleanEncoding::Bdd, PseudoBooleanEncoding::Swc] {
			let estimate = at_most_weighted_clauses(&[1, 2, 3, 2], 4, pb);
			let encoded = |max| {
				let mut prb = Model::default();
				let lits = prb.new_bool_decisions(4);
				prb.linear(lits[0] * 1 + lits[1] * 2 + lits[2] * 3 + lits[3] * 2)
					.le(4)
					.post()
					.unwrap();
				let (slv, _): (Solver, _) = prb
					.lower()
					.encode(EncodeLevel::PseudoBoolean)
					.encode_pb(pb)
					.encode_max_clauses(max)
					.to_solver()
					.unwrap();
				slv.init_statistics().propagators == 0
			};
			assert!(encoded(estimate), "{pb:?} refused at its estimate");
			assert!(!encoded(estimate - 1), "{pb:?} admitted past its estimate");
		}
	}

	#[test]
	fn test_encode_pseudo_boolean_le() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 2 + c * 3).le(3).post().unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c],
			EncodeLevel::PseudoBoolean,
			expect![[r#"
    false, false, false
    false, false, true
    false, true, false
    true, false, false
    true, true, false"#]],
		);
	}

	/// Weights whose sums run well past the bound, so that the values a node
	/// folds onto the least forbidden one are the bulk of them.
	#[test]
	fn test_encode_pseudo_boolean_le_clamped() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let d = prb.new_bool_decision();
		prb.linear(a * 3 + b * 5 + c * 7 + d * 2)
			.le(8)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, d],
			EncodeLevel::PseudoBoolean,
			expect![[r#"
    false, false, false, false
    false, false, false, true
    false, false, true, false
    false, true, false, false
    false, true, false, true
    true, false, false, false
    true, false, false, true
    true, true, false, false"#]],
		);
	}

	/// Weights whose sums run well past the bound, so that most quotients
	/// fold onto the first refused one and the remainders wrap more than once.
	#[test]
	fn test_encode_pseudo_boolean_le_clamped_gmto() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let d = prb.new_bool_decision();
		prb.linear(a * 3 + b * 5 + c * 7 + d * 2)
			.le(8)
			.post()
			.unwrap();
		prb.expect_solutions_encoded_pb(
			&[a, b, c, d],
			PseudoBooleanEncoding::Gmto,
			expect![[r#"
    false, false, false, false
    false, false, false, true
    false, false, true, false
    false, true, false, false
    false, true, false, true
    true, false, false, false
    true, false, false, true
    true, true, false, false"#]],
		);
	}

	#[test]
	fn test_encode_pseudo_boolean_le_gmto() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 2 + c * 3).le(3).post().unwrap();
		prb.expect_solutions_encoded_pb(
			&[a, b, c],
			PseudoBooleanEncoding::Gmto,
			expect![[r#"
    false, false, false
    false, false, true
    false, true, false
    true, false, false
    true, true, false"#]],
		);
	}

	#[test]
	fn test_encode_pseudo_boolean_le_half_reified() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 2 + c * 3)
			.le(3)
			.implied_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, r],
			EncodeLevel::PseudoBoolean,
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
    true, true, false, true
    true, true, true, false"#]],
		);
	}

	#[test]
	fn test_encode_pseudo_boolean_le_half_reified_gmto() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 2 + c * 3)
			.le(3)
			.implied_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded_pb(
			&[a, b, c, r],
			PseudoBooleanEncoding::Gmto,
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
    true, true, false, true
    true, true, true, false"#]],
		);
	}

	/// A single weight past the bound, which the tree has to fold onto the
	/// least forbidden sum where it stands rather than only where two sums
	/// meet. The constraint is reified because model propagation fixes such a
	/// literal false outright when it is not.
	#[test]
	fn test_encode_pseudo_boolean_le_weight_past_bound() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 100 + c * 2)
			.le(5)
			.implied_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, r],
			EncodeLevel::PseudoBoolean,
			expect![[r#"
    false, false, false, false
    false, false, false, true
    false, false, true, false
    false, false, true, true
    false, true, false, false
    false, true, true, false
    true, false, false, false
    true, false, false, true
    true, false, true, false
    true, false, true, true
    true, true, false, false
    true, true, true, false"#]],
		);
	}

	/// A single weight past the bound, whose quotient alone is past the
	/// bound's and so folds onto the refused one at the leaf.
	#[test]
	fn test_encode_pseudo_boolean_le_weight_past_bound_gmto() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 100 + c * 2)
			.le(5)
			.implied_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded_pb(
			&[a, b, c, r],
			PseudoBooleanEncoding::Gmto,
			expect![[r#"
    false, false, false, false
    false, false, false, true
    false, false, true, false
    false, false, true, true
    false, true, false, false
    false, true, true, false
    true, false, false, false
    true, false, false, true
    true, false, true, false
    true, false, true, true
    true, true, false, false
    true, true, true, false"#]],
		);
	}

	/// Every weighted upper bound and equality over two to four literals with
	/// small distinct-enough weights, unconditional and half-reified, lowered
	/// three ways: left to the propagators, as a generalized totalizer, and
	/// as a generalized modulo totalizer. The three must agree on every
	/// solution, which is the whole correctness claim of the two networks.
	#[test]
	fn test_encode_pseudo_boolean_matches_propagators() {
		let mut checked = 0;
		for n in 2..=4_usize {
			// Four literals over four weights would take the better part of a
			// minute, and three weights still reach every join of the tree.
			let choices: &[IntVal] = if n < 4 { &[1, 2, 3, 5] } else { &[1, 2, 5] };
			for weights in iter::repeat_n(choices.iter().copied(), n).multi_cartesian_product() {
				// Equal weights count rather than weigh, which is another
				// shape's business.
				if weights.iter().all_equal() {
					continue;
				}
				let total: IntVal = weights.iter().sum();
				for rhs in 0..=total {
					for (equality, reified) in
						[(false, false), (false, true), (true, false), (true, true)]
					{
						let mut prb = Model::default();
						let lits = prb.new_bool_decisions(n);
						let r = reified.then(|| prb.new_bool_decision());
						let sum = lits
							.iter()
							.zip(&weights)
							.skip(1)
							.fold(IntLinearExp::from(lits[0] * weights[0]), |acc, (&l, &w)| {
								acc + l * w
							});
						let mut decisions = lits.iter().map(|&l| ModelView::from(l)).collect_vec();
						decisions.extend(r.map(ModelView::from));
						let builder = prb.linear(sum);
						let builder = if equality {
							builder.eq(rhs)
						} else {
							builder.le(rhs)
						};
						let posted = match r {
							Some(r) => builder.implied_by(r).post(),
							None => builder.post(),
						};
						// An equality no subset of the weights meets is refused
						// at posting when unconditional, and there is then
						// nothing to lower.
						if posted.is_err() {
							assert!(equality && !reified, "{weights:?} {rhs} refused");
							continue;
						}
						let by_propagators = prb.solutions_lowered(
							&decisions,
							EncodeLevel::None,
							Lowerer::DEFAULT_ENCODE_AMO,
							Lowerer::DEFAULT_ENCODE_PB,
						);
						for pb in [PseudoBooleanEncoding::Gte, PseudoBooleanEncoding::Gmto] {
							assert_eq!(
								by_propagators,
								prb.solutions_lowered(
									&decisions,
									EncodeLevel::PseudoBoolean,
									Lowerer::DEFAULT_ENCODE_AMO,
									pb
								),
								"{weights:?} {} {rhs}, reified {reified}, by {pb:?}",
								if equality { "=" } else { "<=" }
							);
						}
						checked += 1;
					}
				}
			}
		}
		assert!(checked > 1_000, "only {checked} constraints checked");
	}

	/// A weighted disequality is neither an upper bound nor a pair of them, so
	/// it must keep falling through to its propagators.
	#[test]
	fn test_encode_pseudo_boolean_ne_falls_through() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		prb.linear(a * 1 + b * 2 + c * 3).ne(3).post().unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c],
			EncodeLevel::PseudoBoolean,
			expect![[r#"
    false, false, false
    false, true, false
    false, true, true
    true, false, false
    true, false, true
    true, true, true"#]],
		);
	}

	/// The price of a pseudo-Boolean constraint follows the totalizer it
	/// would build sum for sum, so it is the clause count that lowering keeps,
	/// for both encodings and both comparators.
	#[test]
	fn test_encode_pseudo_boolean_priced_exactly() {
		// A fixed sequence of weights, so that every run prices the same
		// constraints.
		let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
		let mut next = move || {
			seed ^= seed << 13;
			seed ^= seed >> 7;
			seed ^= seed << 17;
			seed
		};
		let mut checked = 0;
		for n in 2..=9 {
			for _ in 0..8 {
				let weights = (0..n)
					.map(|_| IntVal::try_from(next() % 9 + 1).unwrap())
					.collect_vec();
				// Equal weights are a cardinality constraint, and a common
				// divisor is folded out before the shape is read, which would
				// price other weights than these.
				let divisor = weights
					.iter()
					.fold(0, |g, &w| gcd(g, u64::try_from(w).unwrap()));
				if weights.iter().all_equal() || divisor != 1 {
					continue;
				}
				let total: IntVal = weights.iter().sum();
				// A weight past the bound fixes its literal before lowering,
				// and so does one the bound cannot do without under an
				// equality; the bounds between leave every term to the
				// encoder.
				let widest = *weights.iter().max().unwrap();
				let (lo, hi) = (widest, total - widest);
				if lo > hi {
					continue;
				}
				for rhs in [lo, (lo + hi) / 2, hi] {
					for equality in [false, true] {
						for pb in [PseudoBooleanEncoding::Gte, PseudoBooleanEncoding::Gmto] {
							let mut prb = Model::default();
							let lits = prb.new_bool_decisions(n);
							let sum =
								lits[1..].iter().zip(&weights[1..]).fold(
									IntLinearExp::from(lits[0] * weights[0]),
									|acc, (&l, &w)| acc + l * w,
								);
							// The totalizer's tree follows the order of the
							// terms, which is the order the expression
							// holds them in.
							let wide = sum
								.terms
								.values()
								.map(|&w| DoubleIntVal::from(w))
								.collect_vec();
							let builder = prb.linear(sum);
							let posted = if equality {
								builder.eq(rhs).post()
							} else {
								builder.le(rhs).post()
							};
							// A bound no subset of the weights meets is refused
							// at posting, and there is then nothing to price.
							if posted.is_err() {
								continue;
							}
							let Ok((slv, _)): Result<(Solver, _), _> = prb
								.lower()
								.encode(EncodeLevel::PseudoBoolean)
								.encode_pb(pb)
								.to_solver()
							else {
								continue;
							};
							// Only the weighted shape is priced; a bound the
							// weights make trivial or a clause is not priced.
							if slv.init_statistics().auxiliary_decisions == 0 {
								continue;
							}
							let (bound, total) =
								(DoubleIntVal::from(rhs), DoubleIntVal::from(total));
							let priced = at_most_weighted_clauses(&wide, bound, pb)
								+ if equality {
									at_most_weighted_clauses(&wide, total - bound, pb)
								} else {
									0
								};
							let stated = slv.init_statistics().clauses;
							let message = format!(
								"{weights:?} {} {rhs} by {pb:?}",
								if equality { "=" } else { "<=" }
							);
							assert_eq!(priced, stated, "{message}");
							checked += 1;
						}
					}
				}
			}
		}
		assert!(checked > 100, "only {checked} constraints priced");
	}

	/// The diagram and the counter are priced as upper bounds, because a clause
	/// that folds is not kept.
	#[test]
	fn test_encode_pseudo_boolean_priced_bound_bdd_swc() {
		for (weights, rhs) in [(vec![1, 2, 3, 2], 4), (vec![1, 2, 3, 4, 5], 7)] {
			for pb in [PseudoBooleanEncoding::Bdd, PseudoBooleanEncoding::Swc] {
				let mut prb = Model::default();
				let lits = prb.new_bool_decisions(weights.len());
				let sum = lits[1..]
					.iter()
					.zip(&weights[1..])
					.fold(IntLinearExp::from(lits[0] * weights[0]), |acc, (&l, &w)| {
						acc + l * w
					});
				let wide = sum
					.terms
					.values()
					.map(|&w| DoubleIntVal::from(w))
					.collect_vec();
				prb.linear(sum).le(rhs).post().unwrap();
				let (slv, _): (Solver, _) = prb
					.lower()
					.encode(EncodeLevel::PseudoBoolean)
					.encode_pb(pb)
					.to_solver()
					.unwrap();
				let priced = at_most_weighted_clauses(&wide, DoubleIntVal::from(rhs), pb);
				let stated = slv.init_statistics().clauses;
				assert!(
					stated <= priced,
					"{stated} > {priced}, {weights:?} by {pb:?}"
				);
			}
		}
	}

	/// A fully reified weighted sum asks for the converse direction, which the
	/// totalizer does not state, so it must keep falling through to its
	/// propagators.
	#[test]
	fn test_encode_pseudo_boolean_reified_falls_through() {
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let r = prb.new_bool_decision();
		prb.linear(a * 1 + b * 2 + c * 3)
			.le(3)
			.reified_by(r)
			.post()
			.unwrap();
		prb.expect_solutions_encoded(
			&[a, b, c, r],
			EncodeLevel::PseudoBoolean,
			expect![[r#"
    false, false, false, true
    false, false, true, true
    false, true, false, true
    false, true, true, false
    true, false, false, true
    true, false, true, false
    true, true, false, true
    true, true, true, false"#]],
		);
	}

	/// Swc encoding of the row.
	#[test]
	fn test_encode_pseudo_boolean_swc() {
		expect_encoded(PseudoBooleanEncoding::Swc, false, EXPECTED_PLAIN);
	}

	/// Swc encoding of the row implied by a literal.
	#[test]
	fn test_encode_pseudo_boolean_swc_half_reified() {
		expect_encoded(PseudoBooleanEncoding::Swc, true, EXPECTED_REIFIED);
	}
}
