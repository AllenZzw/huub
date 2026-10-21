//! One propagator for every plain pseudo-Boolean row of a solver.
//!
//! A pseudo-Boolean row is a linear constraint `Σ aᵢ·ℓᵢ ≤ k` over literals
//! `ℓᵢ` with positive coefficients `aᵢ`, kept sorted by decreasing
//! coefficient. Only a literal becoming true lowers the slack `k − Σ_{true}
//! aᵢ` of the row, an unassigned literal has to become false exactly when its
//! coefficient exceeds the slack, and the row is violated exactly when the
//! slack is negative. Nothing can happen while the slack is at least the
//! largest coefficient, so a row needs to run only when its slack drops below
//! that, and then only over the prefix of coefficients that exceed it.
//!
//! The engine holds every such row of a solver in a single propagator, in the
//! manner of RoundingSat (Elffers and Nordström, 2018): it subscribes once per
//! distinct variable, keeps the lists of row entries to visit when a literal
//! becomes true itself, and maintains a counter per row from those visits. A
//! *counting* row (Chai and Kuehlmann, 2005) lists every one of its literals,
//! so its counter is the slack. A *watched* row (Devriendt, 2020) lists only a
//! set `W` of its literals, none true, whose coefficients alone certify that
//! nothing can happen: its counter is the watch slack `Σ_{W, not true} aᵢ −
//! (Σ aᵢ − k)`, which never exceeds the slack, and the row rests while the
//! watch slack is at least its largest coefficient. When a watched literal
//! becomes true and breaks that, the row watches further literals until it is
//! restored, or, once every literal that is not true is watched, the watch
//! slack is the slack and the row propagates from it. The events that lowered
//! a counter are kept on an undo stack whose valid length is trailed, so that
//! a backtrack tells the engine exactly which events to add back. The
//! algorithms follow the restatement of Nieuwenhuis, Oliveras,
//! Rodríguez-Carbonell, and Zhao, "Speeding up pseudo-Boolean propagation"
//! (SAT 2024), and the [`PseudoBooleanHybrid`] rules choose per row between
//! the two.
//!
//! An inference is explained by the literals of the row that are true at the
//! point of the inference, either all of them or, lifted, with the lightest
//! ones left out as far as the inference allows, by the rule of the bounds
//! propagator in the sibling `le_bounds` module.

use std::{cmp::Reverse, collections::hash_map::Entry, mem};

use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
	DeepClone, IntVal,
	actions::{
		BoolInitActions, BoolInspectionActions, BoolPropagationActions, ConstructionActions,
		DeferReasonActions, InitActions, PropagationActions, ReasonActions, ReasoningEngine,
		Trailed, TrailingActions,
	},
	constraints::{
		BoolSolverActions, Propagator,
		int_linear::{DoubleIntVal, LinearExplanation},
	},
	solver::{self, Decision, queue::PriorityLevel, view::integer::IntView},
};

/// The term part of the data of a deferred reason for the counter of a row
/// being negative.
const CONFLICT_TERM: u32 = u32::MAX;

/// One propagator holding every plain pseudo-Boolean row of a solver.
///
/// Rows are added with [`Self::add_le_row`] and [`Self::add_eq_row`] before
/// the engine is posted; it subscribes to its variables when it is
/// initialized.
#[derive(Clone, Debug, DeepClone, Eq, PartialEq)]
pub(crate) struct PseudoBooleanEngine {
	/// The number of backtracks the engine has been advised of. A watched row
	/// compares it with its own stamp to learn, when it is next visited,
	/// that a backtrack has happened since its last scan.
	backtracks: u64,
	/// The positive literal of every variable the rows mention, in the order
	/// in which they were first seen. The advisor of a variable is registered
	/// with its index here, so that the engine is advised once per variable.
	decisions: Vec<Decision<bool>>,
	/// The index in [`Self::decisions`] of every variable, by its positive
	/// literal.
	decision_index: FxHashMap<Decision<bool>, u32>,
	/// The rule that chooses the mode of a row when [`Self::mode`] is
	/// [`PseudoBooleanPropagator::Hybrid`].
	hybrid: PseudoBooleanHybrid,
	/// How the rows hear of their literals: counting, watched, or chosen per
	/// row.
	mode: PseudoBooleanPropagator,
	/// The rows, in the order in which they were added.
	rows: Vec<Row>,
	/// The entries to visit when a literal becomes true, by that literal. A
	/// counting row lists every literal it has that was not yet fixed when the
	/// engine was initialized; a watched row lists its watched literals.
	watches: FxHashMap<Decision<bool>, Vec<WatchRef>>,
	/// The rows whose counter dropped below their largest coefficient since
	/// the engine last ran, each at most once.
	dirty: Vec<u32>,
	/// The entries whose visit lowered the counter of their row and are still
	/// listed, in the order of the visits. Only the first [`Self::undo_len`]
	/// of them are current; the rest were made at a decision level that has
	/// been left, and are added back and popped at the next backtrack.
	undo: Vec<WatchRef>,
	/// The number of entries of [`Self::undo`] made at the decision levels
	/// that are still open. The trail restores it on backtrack, which is how
	/// the engine learns which events to undo.
	undo_len: Trailed<u32>,
	/// The number of visits of the entries of watched rows.
	watch_visits: u64,
}

/// The rule by which the pseudo-Boolean engine chooses, per row, between
/// counting and watching.
///
/// Both rules read the coefficients of the row once, at posting.
#[derive(Clone, Copy, Debug, DeepClone, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum PseudoBooleanHybrid {
	/// Watch the row when the shortest prefix of coefficients that certifies
	/// it holds at most `1 − p` of its literals, and count it otherwise, with
	/// `p` given in per mille. RoundingSat's rule, with `p = 0.7` as its
	/// default.
	Prefix(u32),
	/// Count the row when its largest coefficient exceeds its second largest
	/// by at least the given amount, and watch it otherwise. The rule of Müßig
	/// and Johannsen (2025).
	Additive(IntVal),
}

/// The propagator the lowering gives the plain Boolean linear rows that it
/// does not state as clauses.
#[derive(Clone, Copy, Debug, DeepClone, Default, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum PseudoBooleanPropagator {
	/// The bounds propagator of every linear constraint, one per row.
	#[default]
	Bounds,
	/// The pseudo-Boolean engine, with every row counting.
	Counting,
	/// The pseudo-Boolean engine, with every row watched.
	Watched,
	/// The pseudo-Boolean engine, choosing per row by a
	/// [`PseudoBooleanHybrid`] rule.
	Hybrid,
}

/// One row `Σ aᵢ·ℓᵢ ≤ k` of the engine.
#[derive(Clone, Debug, DeepClone, Eq, PartialEq)]
struct Row {
	/// The literals of the row, in the order of their coefficients.
	lits: Box<[Decision<bool>]>,
	/// The coefficients of the row, positive and decreasing; ties keep the
	/// order in which the terms were given.
	coefs: Box<[IntVal]>,
	/// The right-hand side of the row, in `[0, total]`.
	k: IntVal,
	/// The sum of the coefficients.
	total: IntVal,
	/// The counter of the row: `k` less the coefficients of the literals
	/// whose entries have been visited, which is the slack of a counting row,
	/// and the watch slack `Σ_{W, not true} aᵢ − (total − k)` of a watched
	/// row, which is the slack once every literal that is not true is
	/// watched.
	slack: IntVal,
	/// How the row hears of its literals.
	mode: RowMode,
	/// How the inferences of the row are explained.
	explanation: LinearExplanation,
	/// Whether the row is listed in the engine's dirty rows.
	dirty: bool,
	/// Whether the coefficient of each term is in the counter and its entry
	/// still listed, that is, whether the term is on the undo stack. The SAT
	/// solver reports a fixed literal again at times, for one at the root
	/// after a restart, and a term that is marked is left alone until a
	/// backtrack has taken it out of the counter.
	applied: Box<[bool]>,
	/// Whether each term of a watched row is in `W`, that is, listed under
	/// its literal; empty for a counting row.
	watched: Box<[bool]>,
	/// The position at which the next scan of a watched row for literals to
	/// watch starts; it rotates through the row, so that the scans of a
	/// decision level do not keep revisiting the same watched or true terms.
	pointer: u32,
	/// Whether a scan of a watched row since the last backtrack failed to
	/// restore the watch slack to the largest coefficient. Every literal that
	/// is not true was watched then, and remains so until a backtrack, so a
	/// further scan would find nothing.
	scan_failed: bool,
	/// The backtrack count of the engine that [`Self::pointer`] and
	/// [`Self::scan_failed`] belong to; both are reset when the row is
	/// visited after a backtrack.
	epoch: u64,
}

/// How a row hears of its literals becoming true.
#[derive(Clone, Copy, Debug, DeepClone, Eq, PartialEq)]
pub(crate) enum RowMode {
	/// Every literal of the row reports, and the counter is the slack.
	Counting,
	/// The watched literals of the row report, and the counter is the watch
	/// slack.
	Watched,
}

/// A reference to a term of a row, as listed under the literal of the term.
#[derive(Clone, Copy, Debug, DeepClone, Eq, PartialEq)]
struct WatchRef {
	/// The index of the row in the engine.
	row: u32,
	/// The position of the term in the row.
	idx: u32,
}

/// The length of the shortest prefix of the decreasing coefficients `coefs`
/// whose sum certifies the row `Σ aᵢ·ℓᵢ ≤ k`, that is, reaches `(Σ aᵢ − k) +
/// a₁`, or the length of the row when no prefix does.
fn certifying_prefix(coefs: &[IntVal], k: IntVal) -> usize {
	let total: DoubleIntVal = coefs.iter().map(|&a| DoubleIntVal::from(a)).sum();
	let needed = total - DoubleIntVal::from(k) + DoubleIntVal::from(coefs[0]);
	let mut sum: DoubleIntVal = 0;
	for (m, &a) in coefs.iter().enumerate() {
		sum += DoubleIntVal::from(a);
		if sum >= needed {
			return m + 1;
		}
	}
	coefs.len()
}

/// Pack the row and the position of the term an inference is deferred for
/// into the data of its reason.
fn pack(row: usize, term: u32) -> u64 {
	((row as u64) << 32) | u64::from(term)
}

/// The positive literal of the variable beneath a literal.
fn positive(lit: Decision<bool>) -> Decision<bool> {
	if lit.is_negated() { !lit } else { lit }
}

/// The mode the rule `hybrid` gives the row `Σ aᵢ·ℓᵢ ≤ k` with the
/// decreasing coefficients `coefs`.
pub(crate) fn row_mode_for(coefs: &[IntVal], k: IntVal, hybrid: PseudoBooleanHybrid) -> RowMode {
	match hybrid {
		PseudoBooleanHybrid::Prefix(p) => {
			// Watch iff `m / n ≤ 1 − p`, with `p` in per mille.
			let m = certifying_prefix(coefs, k) as u64;
			let n = coefs.len() as u64;
			if m * 1000 <= n * u64::from(1000_u32.saturating_sub(p)) {
				RowMode::Watched
			} else {
				RowMode::Counting
			}
		}
		PseudoBooleanHybrid::Additive(c) => {
			let a1 = DoubleIntVal::from(coefs[0]);
			let a2 = coefs.get(1).map_or(0, |&a| DoubleIntVal::from(a));
			if a1 >= DoubleIntVal::from(c) + a2 {
				RowMode::Counting
			} else {
				RowMode::Watched
			}
		}
	}
}

/// The row and the position of the term that the data of a deferred reason
/// packs.
fn unpack(data: u64) -> (usize, u32) {
	((data >> 32) as usize, data as u32)
}

impl PseudoBooleanEngine {
	/// Add the row `Σ aᵢ·ℓᵢ = k` as the two rows `Σ aᵢ·ℓᵢ ≤ k` and
	/// `Σ aᵢ·¬ℓᵢ ≤ Σ aᵢ − k`.
	///
	/// # Panics
	///
	/// Panics as [`Self::add_le_row`] does.
	pub(crate) fn add_eq_row(
		&mut self,
		terms: &[(Decision<bool>, IntVal)],
		k: IntVal,
		explanation: LinearExplanation,
	) {
		self.add_le_row(terms, k, explanation);
		// The first row has established that the coefficients sum within the
		// range.
		let total: IntVal = terms.iter().map(|&(_, a)| a).sum();
		let negated: Vec<_> = terms.iter().map(|&(lit, a)| (!lit, a)).collect();
		self.add_le_row(&negated, total - k, explanation);
	}

	/// Add the row `Σ aᵢ·ℓᵢ ≤ k`, explained as `explanation` says.
	///
	/// # Panics
	///
	/// Panics if the row has no terms, if a coefficient is not positive, if
	/// the coefficients do not sum within the `IntVal` range, or if `k` lies
	/// outside `[0, Σ aᵢ]`. A row outside that range is settled without
	/// search, and the caller has to state it directly; inside it, no counter
	/// of the row can leave the `IntVal` range.
	pub(crate) fn add_le_row(
		&mut self,
		terms: &[(Decision<bool>, IntVal)],
		k: IntVal,
		explanation: LinearExplanation,
	) {
		assert!(
			!terms.is_empty(),
			"a pseudo-Boolean row must be given at least one term"
		);
		let total: DoubleIntVal = terms
			.iter()
			.map(|&(_, a)| {
				assert!(
					a > 0,
					"the coefficients of a pseudo-Boolean row are positive"
				);
				DoubleIntVal::from(a)
			})
			.sum();
		let total = IntVal::try_from(total)
			.expect("the coefficients of a pseudo-Boolean row sum within the range");
		assert!(
			(0..=total).contains(&k),
			"the right-hand side of a pseudo-Boolean row lies in [0, Σ a]"
		);
		let mut sorted = terms.to_vec();
		sorted.sort_by_key(|&(_, a)| Reverse(a));
		for &(lit, _) in &sorted {
			if let Entry::Vacant(e) = self.decision_index.entry(positive(lit)) {
				let _ = e.insert(self.decisions.len() as u32);
				self.decisions.push(positive(lit));
			}
		}
		let coefs: Box<[IntVal]> = sorted.iter().map(|&(_, a)| a).collect();
		let mode = match self.mode {
			// Ruled out by `new`.
			PseudoBooleanPropagator::Bounds => {
				unreachable!("the pseudo-Boolean engine is not the bounds propagator")
			}
			PseudoBooleanPropagator::Counting => RowMode::Counting,
			PseudoBooleanPropagator::Watched => RowMode::Watched,
			PseudoBooleanPropagator::Hybrid => row_mode_for(&coefs, k, self.hybrid),
		};
		let watched = match mode {
			RowMode::Counting => Box::default(),
			RowMode::Watched => vec![false; sorted.len()].into_boxed_slice(),
		};
		self.rows.push(Row {
			lits: sorted.iter().map(|&(lit, _)| lit).collect(),
			coefs,
			k,
			total,
			slack: k,
			mode,
			explanation,
			dirty: false,
			applied: vec![false; sorted.len()].into_boxed_slice(),
			watched,
			pointer: 0,
			scan_failed: false,
			epoch: 0,
		});
	}

	/// Create an engine without rows, whose rows will hear of their literals
	/// as `mode` says, with `hybrid` deciding per row under
	/// [`PseudoBooleanPropagator::Hybrid`].
	///
	/// # Panics
	///
	/// Panics if `mode` is [`PseudoBooleanPropagator::Bounds`], which asks for
	/// one bounds propagator per row rather than for the engine.
	pub(crate) fn new<E: ConstructionActions + ?Sized>(
		solver: &mut E,
		mode: PseudoBooleanPropagator,
		hybrid: PseudoBooleanHybrid,
	) -> Self {
		assert_ne!(
			mode,
			PseudoBooleanPropagator::Bounds,
			"the pseudo-Boolean engine is not the bounds propagator"
		);
		Self {
			backtracks: 0,
			decisions: Vec::new(),
			decision_index: FxHashMap::default(),
			hybrid,
			mode,
			rows: Vec::new(),
			watches: FxHashMap::default(),
			dirty: Vec::new(),
			undo: Vec::new(),
			undo_len: solver.new_trailed(0),
			watch_visits: 0,
		}
	}

	/// The row `Σ aᵢ·ℓᵢ ≤ k` that the Boolean terms `aᵢ·bᵢ + oᵢ` state with
	/// the right-hand side `rhs`: the literals and their coefficients, in the
	/// order of the terms, and `k = rhs − Σ oᵢ`.
	///
	/// Returns [`None`] when a term is not Boolean, when a variable occurs in
	/// two terms, which the engine does not merge, or when `k` lies outside
	/// `[0, Σ aᵢ]` or `Σ aᵢ` outside the `IntVal` range; the caller then
	/// states the row some other way.
	pub(crate) fn normal_form(
		terms: &[solver::View<IntVal>],
		rhs: DoubleIntVal,
	) -> Option<(Vec<(Decision<bool>, IntVal)>, IntVal)> {
		let mut seen = FxHashSet::default();
		let mut offset: DoubleIntVal = 0;
		let mut total: DoubleIntVal = 0;
		let mut row = Vec::with_capacity(terms.len());
		for v in terms {
			let IntView::Bool(bv) = v.0 else {
				return None;
			};
			if !seen.insert(positive(bv.var)) {
				return None;
			}
			let a = bv.scale.get();
			debug_assert!(a > 0, "a Boolean view keeps its scale positive");
			total += DoubleIntVal::from(a);
			offset += DoubleIntVal::from(bv.offset);
			row.push((bv.var, a));
		}
		let total = IntVal::try_from(total).ok()?;
		let k = IntVal::try_from(rhs.checked_sub(offset)?).ok()?;
		(0..=total).contains(&k).then_some((row, k))
	}

	/// Whether a scan of the watched row at `row` since the last backtrack
	/// failed to restore its watch slack.
	#[cfg(test)]
	pub(crate) fn row_scan_failed(&self, row: usize) -> bool {
		let row = &self.rows[row];
		row.scan_failed && row.epoch == self.backtracks
	}

	/// The counter of the row at `row`: its slack when counting, its watch
	/// slack when watched.
	#[cfg(test)]
	pub(crate) fn row_slack(&self, row: usize) -> IntVal {
		self.rows[row].slack
	}

	/// The watched literals of the row at `row`, in the order of the row.
	#[cfg(test)]
	pub(crate) fn row_watched(&self, row: usize) -> Vec<Decision<bool>> {
		let row = &self.rows[row];
		row.lits
			.iter()
			.zip(&*row.watched)
			.filter_map(|(&lit, &w)| w.then_some(lit))
			.collect()
	}

	/// The number of events on the undo stack.
	#[cfg(test)]
	pub(crate) fn undo_depth(&self) -> usize {
		self.undo.len()
	}

	/// The number of times an entry of a watched row has been visited.
	pub(crate) fn watch_visits(&self) -> u64 {
		self.watch_visits
	}
}

impl<E> Propagator<E> for PseudoBooleanEngine
where
	E: ReasoningEngine,
	Decision<bool>: BoolSolverActions<E>,
{
	fn advise_of_backtrack(&mut self, ctx: &mut E::NotificationContext<'_>) {
		self.backtracks += 1;
		let keep = ctx.trailed(self.undo_len) as usize;
		while self.undo.len() > keep {
			let w = self.undo.pop().unwrap();
			let row = &mut self.rows[w.row as usize];
			row.applied[w.idx as usize] = false;
			row.slack += row.coefs[w.idx as usize];
			debug_assert!((row.k - row.total..=row.k).contains(&row.slack));
		}
		// A row that was waiting to run at a level that has been left was
		// already at its fixpoint at the level returned to, since the search
		// only opens a level once propagation is complete.
		for &r in &self.dirty {
			self.rows[r as usize].dirty = false;
		}
		self.dirty.clear();
	}

	fn advise_of_bool_change(&mut self, ctx: &mut E::NotificationContext<'_>, data: u64) -> bool {
		let d = self.decisions[data as usize];
		let Some(value) = d.val(ctx) else {
			debug_assert!(false, "advised of a literal that is not fixed");
			return false;
		};
		let lit = if value { d } else { !d };
		let Some(list) = self.watches.get_mut(&lit) else {
			return false;
		};
		// The list is taken out while it is walked, so that entries can be
		// moved to the lists of other literals as they are visited. The
		// walked literal is true, so no entry is listed under it meanwhile.
		let mut entries = mem::take(list);
		let mut enqueue = false;
		let Self {
			backtracks,
			rows,
			watches,
			dirty,
			undo,
			watch_visits,
			..
		} = self;
		entries.retain(|&w| {
			let row = &mut rows[w.row as usize];
			let idx = w.idx as usize;
			// The literal is reported again; its coefficient is in the counter
			// already.
			if row.applied[idx] {
				return true;
			}
			row.slack -= row.coefs[idx];
			if row.mode == RowMode::Watched {
				*watch_visits += 1;
				row.refresh(*backtracks);
				if row.slack < row.coefs[0] && !row.scan_failed {
					row.scan(w.row, watches, &*ctx);
					row.scan_failed = row.slack < row.coefs[0];
				}
				// The other watched literals certify the row on their own,
				// so the watch on the literal that became true is dropped,
				// and there is nothing to add back when it is unassigned.
				if row.slack >= row.coefs[0] {
					row.watched[idx] = false;
					return false;
				}
			}
			row.applied[idx] = true;
			undo.push(w);
			if row.slack < row.coefs[0] {
				enqueue = true;
				if !row.dirty {
					row.dirty = true;
					dirty.push(w.row);
				}
			}
			true
		});
		let _ = ctx.set_trailed(self.undo_len, self.undo.len() as u32);
		*self.watches.get_mut(&lit).unwrap() = entries;
		enqueue
	}

	#[tracing::instrument(
		name = "pseudo_boolean_engine",
		target = "solver",
		level = "trace",
		skip(self, ctx, reason)
	)]
	fn explain(
		&mut self,
		ctx: &mut E::ExplanationContext<'_>,
		_lit: E::Atom,
		data: u64,
		reason: &mut E::ReasonSink<'_>,
	) {
		let (r, term) = unpack(data);
		let row = &self.rows[r];
		let skip = (term != CONFLICT_TERM).then_some(term as usize);
		// The counters are not reverted with the state, so the literals that
		// were true at the inference are read back from the trail.
		let mut held: Vec<usize> = (0..row.lits.len())
			.filter(|&j| Some(j) != skip && row.lits[j].val(ctx) == Some(true))
			.collect();
		match row.explanation {
			LinearExplanation::Tight => {
				reason.reserve(held.len());
				for j in held {
					reason.push(row.lits[j].into());
				}
			}
			LinearExplanation::Lifted => {
				// The literals pushed need to sum to more than `k` for a
				// conflict, and to more than `k − aᵢ` for the literal of the
				// term `i`; whatever they sum to beyond that may be left out,
				// lightest first, which is the rule of the bounds propagator.
				let sum: DoubleIntVal =
					held.iter().map(|&j| DoubleIntVal::from(row.coefs[j])).sum();
				let needed = match skip {
					None => DoubleIntVal::from(row.k) + 1,
					Some(i) => DoubleIntVal::from(row.k) - DoubleIntVal::from(row.coefs[i]) + 1,
				};
				let mut budget = sum - needed;
				debug_assert!(
					budget >= 0,
					"the true literals do not justify the inference"
				);
				held.sort_by_key(|&j| row.coefs[j]);
				for j in held {
					let cost = DoubleIntVal::from(row.coefs[j]);
					if cost <= budget {
						budget -= cost;
					} else {
						reason.push(row.lits[j].into());
					}
				}
			}
		}
	}

	fn initialize(&mut self, ctx: &mut E::InitializationContext<'_>) {
		ctx.set_priority(PriorityLevel::Low);
		ctx.advise_on_backtrack();
		for (i, d) in self.decisions.iter().enumerate() {
			d.advise_when_fixed(ctx, i as u64);
		}
		// The engine may be initialized some time after its rows were added,
		// so a literal fixed in the meantime, which the subscription above
		// skips, is folded into the counter of its row here instead.
		self.watches.clear();
		self.dirty.clear();
		let mut needed = false;
		for (r, row) in self.rows.iter_mut().enumerate() {
			row.applied.fill(false);
			match row.mode {
				RowMode::Counting => {
					row.slack = row.k;
					for (j, (&lit, &a)) in row.lits.iter().zip(&*row.coefs).enumerate() {
						match lit.val(ctx) {
							Some(true) => row.slack -= a,
							Some(false) => {}
							None => self.watches.entry(lit).or_default().push(WatchRef {
								row: r as u32,
								idx: j as u32,
							}),
						}
					}
				}
				RowMode::Watched => {
					// The shortest prefix of the literals that are not true
					// certifies the row, if any does.
					row.slack = row.k - row.total;
					row.watched.fill(false);
					row.epoch = self.backtracks;
					row.scan(r as u32, &mut self.watches, ctx);
					row.pointer = 0;
				}
			}
			row.dirty = row.slack < row.coefs[0];
			if row.dirty {
				self.dirty.push(r as u32);
				needed = true;
			}
		}
		ctx.enqueue_now(needed);
	}

	#[tracing::instrument(
		name = "pseudo_boolean_engine",
		target = "solver",
		level = "trace",
		skip(self, ctx)
	)]
	fn propagate(&mut self, ctx: &mut E::PropagationContext<'_>) -> Result<(), E::Conflict> {
		let dirty = mem::take(&mut self.dirty);
		for &r in &dirty {
			self.rows[r as usize].dirty = false;
		}
		let result = dirty.iter().try_for_each(|&r| {
			let r = r as usize;
			let row = &self.rows[r];
			if row.slack < 0 {
				return Err(ctx.declare_conflict(|_, rsn| rsn.defer(pack(r, CONFLICT_TERM))));
			}
			for (j, (&lit, &a)) in row.lits.iter().zip(&*row.coefs).enumerate() {
				if a <= row.slack {
					break;
				}
				// A true literal is already in the counter, which is what the
				// prefix is read against.
				if lit.val(ctx) != Some(true) {
					let data = pack(r, j as u32);
					(!lit).require(ctx, move |_, rsn| rsn.defer(data))?;
				}
			}
			Ok(())
		});
		// The rows left when a conflict interrupts the pass are at their
		// fixpoint at the level the search returns to, as on a backtrack.
		self.dirty = dirty;
		self.dirty.clear();
		result
	}
}

impl Default for PseudoBooleanHybrid {
	/// RoundingSat's rule with `p = 0.7`.
	fn default() -> Self {
		Self::Prefix(700)
	}
}

impl Row {
	/// Forget the scan state of a watched row when a backtrack has happened
	/// since it was last visited: literals may have become unassigned, so a
	/// scan may find literals to watch again.
	fn refresh(&mut self, backtracks: u64) {
		if self.epoch != backtracks {
			self.epoch = backtracks;
			self.scan_failed = false;
			self.pointer = 0;
		}
	}

	/// Watch literals of the watched row at `r` that are not true, from the
	/// pointer around the row, until the watch slack reaches the largest
	/// coefficient or every such literal is watched, listing each under its
	/// literal in `watches`.
	fn scan<C>(&mut self, r: u32, watches: &mut FxHashMap<Decision<bool>, Vec<WatchRef>>, ctx: &C)
	where
		Decision<bool>: BoolInspectionActions<C>,
	{
		let n = self.lits.len();
		let mut i = self.pointer as usize;
		for _ in 0..n {
			if self.slack >= self.coefs[0] {
				break;
			}
			if !self.watched[i] && self.lits[i].val(ctx) != Some(true) {
				self.watched[i] = true;
				self.slack += self.coefs[i];
				watches.entry(self.lits[i]).or_default().push(WatchRef {
					row: r,
					idx: i as u32,
				});
			}
			i += 1;
			if i == n {
				i = 0;
			}
		}
		self.pointer = i as u32;
	}
}

#[cfg(test)]
mod tests {
	use std::array;

	use itertools::Itertools;
	use tracing_test::traced_test;

	use crate::{
		IntVal,
		constraints::int_linear::{
			IntLinearLessEqBounds, LinComparator, LinearExplanation, PseudoBooleanEngine,
			PseudoBooleanHybrid, PseudoBooleanPropagator,
			pb::{RowMode, row_mode_for},
		},
		solver::{Decision, IntLitMeaning, Solver, View, engine::PropagatorId},
	};

	/// A backtrack adds the undone events back to the counter and leaves the
	/// undo stack empty.
	#[test]
	#[traced_test]
	fn backtrack_restores_counter() {
		let mut slv = Solver::default();
		let (id, [a, ..]) = post_2a_2b_c_d_le_4(&mut slv);

		slv.new_decision_level();
		slv.assign_int_lit(View::from(a), IntLitMeaning::Eq(1));
		{
			let engine = slv.propagator::<PseudoBooleanEngine>(id).unwrap();
			assert_eq!(engine.row_slack(0), 2);
			assert_eq!(engine.undo_depth(), 1);
		}

		slv.backtrack_to(0);
		let engine = slv.propagator::<PseudoBooleanEngine>(id).unwrap();
		assert_eq!(engine.row_slack(0), 4);
		assert_eq!(engine.undo_depth(), 0);
	}

	/// Fresh Boolean decisions.
	fn bools<const N: usize>(slv: &mut Solver) -> [Decision<bool>; N] {
		array::from_fn(|_| slv.new_bool_decision())
	}

	/// A counting row schedules the engine exactly when a literal becoming
	/// true leaves less slack than its largest coefficient; a literal
	/// becoming false never does.
	#[test]
	#[traced_test]
	fn counting_enqueues_below_largest_coefficient() {
		let mut slv = Solver::default();
		let (id, [a, b, c, d]) = post_2a_2b_c_d_le_4(&mut slv);
		assert!(!slv.propagator_enqueued(id.raw()));

		let slack = |slv: &Solver| {
			slv.propagator::<PseudoBooleanEngine>(id)
				.unwrap()
				.row_slack(0)
		};

		slv.assign_int_lit(View::from(c), IntLitMeaning::Eq(1));
		assert_eq!(slack(&slv), 3);
		assert!(!slv.propagator_enqueued(id.raw()));
		slv.assign_int_lit(View::from(d), IntLitMeaning::Eq(0));
		assert_eq!(slack(&slv), 3);
		assert!(!slv.propagator_enqueued(id.raw()));

		slv.assign_int_lit(View::from(a), IntLitMeaning::Eq(1));
		assert_eq!(slack(&slv), 1);
		assert!(slv.propagator_enqueued(id.raw()));
		assert_eq!(slv.propagate_next().unwrap(), vec![!View::from(b)]);
	}

	/// The engine explains a propagated literal and a conflict with the
	/// clauses of the bounds propagator, tight and lifted (see
	/// `lifted_explanations` in `le_bounds`).
	#[test]
	#[traced_test]
	fn explanations_match_bounds_propagator() {
		let not = |l: Decision<bool>| !View::<bool>::from(l);
		let row = |slv: &mut Solver, explanation| {
			let [a, b, c] = bools(slv);
			let terms = vec![
				View::<bool>::from(a) * 3,
				View::<bool>::from(b) * 2,
				View::<bool>::from(c) * 2,
			];
			let _ = post(
				slv,
				PseudoBooleanPropagator::Counting,
				explanation,
				vec![(terms, LinComparator::LessEq, 4)],
			);
			(a, b, c)
		};
		for explanation in [LinearExplanation::Tight, LinearExplanation::Lifted] {
			let lifted = explanation == LinearExplanation::Lifted;

			// `3a + 2b + 2c <= 4` with `b` and `c` gives `!a`, which holds
			// without `b`.
			let mut slv = Solver::default();
			let (a, b, c) = row(&mut slv, explanation);
			slv.assign_int_lit(View::from(b), IntLitMeaning::Eq(1));
			slv.assign_int_lit(View::from(c), IntLitMeaning::Eq(1));
			assert_eq!(slv.propagate_next().unwrap(), vec![not(a)]);
			let expected = if lifted {
				vec![not(a), not(c)]
			} else {
				vec![not(a), not(b), not(c)]
			};
			assert_eq!(slv.reason_clause(not(a)), expected, "{explanation:?}");

			// With all three the sum exceeds the bound by three, so a lifted
			// explanation leaves out the first of the two terms of weight two.
			let mut slv = Solver::default();
			let (a, b, c) = row(&mut slv, explanation);
			for l in [a, b, c] {
				slv.assign_int_lit(View::from(l), IntLitMeaning::Eq(1));
			}
			let conflict = slv.propagate_next().unwrap_err();
			let expected = if lifted {
				vec![not(c), not(a)]
			} else {
				vec![not(a), not(b), not(c)]
			};
			assert_eq!(slv.conflict_clause(&conflict), expected, "{explanation:?}");
		}
	}

	/// The prefix rule watches a row that a short prefix certifies and
	/// counts one that needs most of its literals; the additive rule counts a
	/// row whose largest coefficient stands out by the given amount.
	#[test]
	fn hybrid_rules_classify_rows() {
		let ones = [1; 10];
		let prefix = PseudoBooleanHybrid::Prefix(700);
		// `x1 + .. + x10 <= 9` needs two literals, `<= 5` needs six.
		assert_eq!(row_mode_for(&ones, 9, prefix), RowMode::Watched);
		assert_eq!(row_mode_for(&ones, 5, prefix), RowMode::Counting);

		// `5a + b + c + d <= 5`: the largest coefficient exceeds the second
		// by four.
		let row = [5, 1, 1, 1];
		let additive = PseudoBooleanHybrid::Additive;
		assert_eq!(row_mode_for(&row, 5, additive(3)), RowMode::Counting);
		assert_eq!(row_mode_for(&row, 5, additive(5)), RowMode::Watched);
	}

	/// Build an engine in `mode` over `rows`, each given as its terms, its
	/// comparator, and its right-hand side, and post it.
	fn post(
		slv: &mut Solver,
		mode: PseudoBooleanPropagator,
		explanation: LinearExplanation,
		rows: Vec<(Vec<View<IntVal>>, LinComparator, IntVal)>,
	) -> PropagatorId {
		let mut engine = PseudoBooleanEngine::new(slv, mode, PseudoBooleanHybrid::default());
		for (terms, comparator, k) in rows {
			let (terms, k) = PseudoBooleanEngine::normal_form(&terms, k.into()).unwrap();
			match comparator {
				LinComparator::LessEq => engine.add_le_row(&terms, k, explanation),
				LinComparator::Equal => engine.add_eq_row(&terms, k, explanation),
				LinComparator::NotEqual => unreachable!(),
			}
		}
		slv.add_propagator(Box::new(engine), false)
	}

	/// The row `2a + 2b + c + d <= 4`, counting, posted as the only
	/// propagator.
	fn post_2a_2b_c_d_le_4(slv: &mut Solver) -> (PropagatorId, [Decision<bool>; 4]) {
		let lits = bools(slv);
		let [a, b, c, d] = lits.map(View::<bool>::from);
		let id = post(
			slv,
			PseudoBooleanPropagator::Counting,
			LinearExplanation::Tight,
			vec![(vec![a * 2, b * 2, c * 1, d * 1], LinComparator::LessEq, 4)],
		);
		(id, lits)
	}

	/// The row `3a + 3b + 2c + d + e <= 7`, watched, posted as the only
	/// propagator: `a` and `b` certify it with a watch slack of three.
	fn post_3a_3b_2c_d_e_le_7(slv: &mut Solver) -> (PropagatorId, [Decision<bool>; 5]) {
		let lits = bools(slv);
		let [a, b, c, d, e] = lits.map(View::<bool>::from);
		let id = post(
			slv,
			PseudoBooleanPropagator::Watched,
			LinearExplanation::Tight,
			vec![(
				vec![a * 3, b * 3, c * 2, d * 1, e * 1],
				LinComparator::LessEq,
				7,
			)],
		);
		(id, lits)
	}

	/// Two random rows over shared literals, `<=` or `=`, with coefficients
	/// of either sign, have the solutions of the bounds propagator in every
	/// mode of the engine.
	#[test]
	#[traced_test]
	fn random_rows_match_bounds_propagator() {
		let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
		let mut next = move || {
			seed ^= seed << 13;
			seed ^= seed >> 7;
			seed ^= seed << 17;
			seed
		};
		for case in 0..50 {
			// Rows of four to six of six literals, so that the two share some.
			let row = |next: &mut dyn FnMut() -> u64, first: usize| {
				let n = 4 + (next() % 3) as usize;
				let terms = (0..n)
					.map(|i| {
						let c = IntVal::try_from(next() % 5 + 1).unwrap();
						((first + i) % 6, if next() & 1 == 0 { c } else { -c })
					})
					.collect_vec();
				let lo: IntVal = terms.iter().map(|&(_, c)| c.min(0)).sum();
				let hi: IntVal = terms.iter().map(|&(_, c)| c.max(0)).sum();
				let k =
					lo + IntVal::try_from(next() % u64::try_from(hi - lo + 1).unwrap()).unwrap();
				let comparator = if next() & 1 == 0 {
					LinComparator::LessEq
				} else {
					LinComparator::Equal
				};
				(terms, comparator, k)
			};
			let rows = [row(&mut next, 0), row(&mut next, 3)];

			let solutions = |engine: Option<(PseudoBooleanPropagator, LinearExplanation)>| {
				let mut slv = Solver::default();
				let lits = (0..6).map(|_| slv.new_bool_decision()).collect_vec();
				let terms = |row: &[(usize, IntVal)]| {
					row.iter()
						.map(|&(i, c)| View::<bool>::from(lits[i]) * c)
						.collect_vec()
				};
				if let Some((mode, explanation)) = engine {
					let _ = post(
						&mut slv,
						mode,
						explanation,
						rows.iter()
							.map(|(row, comparator, k)| (terms(row), *comparator, *k))
							.collect(),
					);
				} else {
					for (row, comparator, k) in &rows {
						let terms = terms(row);
						if *comparator == LinComparator::Equal {
							let negated = terms.iter().map(|&t| -t).collect_vec();
							IntLinearLessEqBounds::post(
								&mut slv,
								negated,
								-k,
								LinearExplanation::Tight,
							);
						}
						IntLinearLessEqBounds::post(&mut slv, terms, *k, LinearExplanation::Tight);
					}
				}
				let lits = lits.into_iter().map(View::<bool>::from).collect_vec();
				slv.solutions(&lits)
			};
			let expected = solutions(None);
			for mode in [
				PseudoBooleanPropagator::Counting,
				PseudoBooleanPropagator::Watched,
				PseudoBooleanPropagator::Hybrid,
			] {
				for explanation in [LinearExplanation::Tight, LinearExplanation::Lifted] {
					assert_eq!(
						solutions(Some((mode, explanation))),
						expected,
						"case {case} {mode:?} {explanation:?}: {rows:?}"
					);
				}
			}
		}
	}

	/// A literal the solver reports again, as it does at the root after a
	/// restart, is not taken off the counter a second time.
	#[test]
	#[traced_test]
	fn repeated_notification_is_idempotent() {
		let mut slv = Solver::default();
		let (id, [a, ..]) = post_2a_2b_c_d_le_4(&mut slv);

		slv.assign_int_lit(View::from(a), IntLitMeaning::Eq(1));
		slv.assign_int_lit(View::from(a), IntLitMeaning::Eq(1));
		let engine = slv.propagator::<PseudoBooleanEngine>(id).unwrap();
		assert_eq!(engine.row_slack(0), 2);
		assert_eq!(engine.undo_depth(), 1);
		assert!(!slv.propagator_enqueued(id.raw()));
	}

	/// After a backtrack the undo stack is empty, the watch slack counts the
	/// watched literals again, and a scan may run again; the literals watched
	/// by a scan stay watched.
	#[test]
	#[traced_test]
	fn watched_backtrack_restores_watch_slack() {
		let mut slv = Solver::default();
		let (id, [a, b, c, d, e]) = post_3a_3b_2c_d_e_le_7(&mut slv);

		slv.new_decision_level();
		slv.assign_int_lit(View::from(a), IntLitMeaning::Eq(1));
		slv.assign_int_lit(View::from(b), IntLitMeaning::Eq(1));
		{
			let engine = slv.propagator::<PseudoBooleanEngine>(id).unwrap();
			assert_eq!(engine.undo_depth(), 1);
			assert!(engine.row_scan_failed(0));
		}

		slv.backtrack_to(0);
		let engine = slv.propagator::<PseudoBooleanEngine>(id).unwrap();
		assert_eq!(engine.undo_depth(), 0);
		assert_eq!(engine.row_watched(0), vec![b, c, d, e]);
		assert_eq!(engine.row_slack(0), 4);
		assert!(!engine.row_scan_failed(0));
	}

	/// Watched literals becoming true are visited: a scan that restores the
	/// watch slack drops the watch and does not schedule the engine, and one
	/// that exhausts the row keeps it and schedules the engine to propagate
	/// from the slack.
	#[test]
	#[traced_test]
	fn watched_exhaustion_enqueues() {
		let mut slv = Solver::default();
		let (id, [a, b, c, d, e]) = post_3a_3b_2c_d_e_le_7(&mut slv);

		slv.assign_int_lit(View::from(a), IntLitMeaning::Eq(1));
		{
			let engine = slv.propagator::<PseudoBooleanEngine>(id).unwrap();
			assert_eq!(engine.watch_visits(), 1);
			assert_eq!(engine.row_watched(0), vec![b, c, d]);
			assert_eq!(engine.row_slack(0), 3);
			assert!(!engine.row_scan_failed(0));
		}
		assert!(!slv.propagator_enqueued(id.raw()));

		slv.assign_int_lit(View::from(b), IntLitMeaning::Eq(1));
		{
			let engine = slv.propagator::<PseudoBooleanEngine>(id).unwrap();
			assert_eq!(engine.watch_visits(), 2);
			assert_eq!(engine.row_watched(0), vec![b, c, d, e]);
			assert_eq!(engine.row_slack(0), 1);
			assert!(engine.row_scan_failed(0));
		}
		assert!(slv.propagator_enqueued(id.raw()));
		assert_eq!(slv.propagate_next().unwrap(), vec![!View::from(c)]);
	}

	/// Literals outside the watched prefix becoming true are not visited and
	/// do not schedule the engine.
	#[test]
	#[traced_test]
	fn watched_ignores_unwatched_literals() {
		let mut slv = Solver::default();
		let (id, [a, b, c, d, _]) = post_3a_3b_2c_d_e_le_7(&mut slv);
		{
			let engine = slv.propagator::<PseudoBooleanEngine>(id).unwrap();
			assert_eq!(engine.row_watched(0), vec![a, b]);
			assert_eq!(engine.row_slack(0), 3);
		}

		slv.assign_int_lit(View::from(c), IntLitMeaning::Eq(1));
		slv.assign_int_lit(View::from(d), IntLitMeaning::Eq(1));
		let engine = slv.propagator::<PseudoBooleanEngine>(id).unwrap();
		assert_eq!(engine.watch_visits(), 0);
		assert_eq!(engine.row_watched(0), vec![a, b]);
		assert_eq!(engine.row_slack(0), 3);
		assert!(!slv.propagator_enqueued(id.raw()));
	}
}
