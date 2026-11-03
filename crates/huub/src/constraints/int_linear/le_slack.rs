//! Slack-scheduled variant of the bounds propagator for the linear `≤`
//! constraint.
//!
//! Wraps the propagator in the sibling `le_bounds` module and infers exactly
//! what it infers; the only difference is when it runs. An advisor keeps the
//! slack `max - Σ min(term)` up to date from every bound change and schedules
//! the propagator only when that slack drops below the largest span a term
//! still has, so a change that cannot prune anything never costs a run.
//! With `TRACK_MAX` the sum of the maxima is tracked as well, so that an
//! entailed constraint stops scheduling itself altogether.

use std::any::TypeId;

use crate::{
	DeepClone, IntVal,
	actions::{
		DeferReasonActions, InitActions, IntEvent, IntInspectionActions, IntPropCond,
		PostingActions, PropagationActions, ReasoningEngine, Trailed, TrailingActions,
	},
	constraints::{
		BoolSolverActions, IntSolverActions, Propagator,
		int_linear::{
			DoubleIntVal, IntLinearLessEqBounds, IntLinearLessEqBoundsImpl,
			IntLinearLessEqImpBounds, LinearExplanation,
			le_bounds::{CONFLICT, REIF},
			saturate,
		},
	},
	helpers::{
		overflow::{OverflowMode, OverflowPossible},
		true_type::True,
	},
	solver::{self, BoolView, Decision, queue::PriorityLevel},
};

/// Type alias for the half-reified version of the [`IntLinearLessEqSlackImpl`]
/// propagator.
pub type IntLinearLessEqImpSlack<OV, IV, BV, const TRACK_MAX: bool> =
	IntLinearLessEqSlackImpl<OV, IV, BV, TRACK_MAX>;

/// Type alias for the non-reified version of the [`IntLinearLessEqSlackImpl`]
/// propagator.
pub type IntLinearLessEqSlack<OV, IV, const TRACK_MAX: bool> =
	IntLinearLessEqSlackImpl<OV, IV, True, TRACK_MAX>;

/// Bounds consistent propagator for the `int_lin_le` or `int_lin_le_imp`
/// constraint that maintains the slack of the constraint incrementally, so
/// that it is only scheduled when it can actually prune something.
///
/// The slack `max - Σ min(term)` is the amount by which any single term may
/// still grow, so propagation is possible exactly when some term can grow
/// further than the slack allows, and the constraint is violated when the
/// slack is negative. The advisor keeps the slack up to date from the value
/// each bound change replaced, and compares it against `max_span`, which
/// bounds how far any term can still grow.
///
/// The slack is only ever an over-estimate: an advisor is not told about a
/// change until the SAT solver reports the corresponding literal back, so a
/// change that a propagator has already enacted may not be accounted for yet.
/// That is safe because every enacted change is eventually reported, and the
/// advisor decides again on each one, so the last advice for a batch of
/// changes is taken with all of them applied.
///
/// See Harvey and Schimpf, "Bounds consistency techniques for long linear
/// constraints" (2002) for the slack formulation, and Schulte and Stuckey,
/// "Efficient constraint propagation engines" (TOPLAS 2008) for the advisor
/// design.
#[derive(Clone, Debug, DeepClone, Eq, PartialEq)]
pub struct IntLinearLessEqSlackImpl<OV: OverflowMode, IV, BV, const TRACK_MAX: bool> {
	/// The propagator whose scheduling is being made incremental.
	inner: IntLinearLessEqBoundsImpl<OV, IV, BV>,
	/// The slack of the constraint, `max - Σ min(term)`, saturated into the
	/// [`IntVal`] range.
	slack: Trailed<IntVal>,
	/// An upper bound on the largest `max(term) - min(term)` over the terms,
	/// refreshed whenever the propagator runs. [`IntVal::MAX`] marks a span
	/// that did not fit, and is therefore unknown.
	max_span: Trailed<IntVal>,
	/// `max - Σ max(term)`, saturated into the [`IntVal`] range. The constraint
	/// is entailed while this is non-negative. Only maintained when
	/// `TRACK_MAX`.
	max_slack: Trailed<IntVal>,
	/// For each term, the maximum that `max_slack` currently accounts for.
	/// Only kept when `TRACK_MAX`, and empty otherwise.
	///
	/// `max_slack` must never be too large, because the constraint would then
	/// be judged entailed and never run again. An advisor cannot rely on the
	/// old value of a reported change to avoid that: the SAT solver can report
	/// a literal again, for example a root literal after compacting its
	/// variables, and the propagator itself brings `max_slack` up to date
	/// from the current maxima, which already include changes that have been
	/// enacted but are not yet reported. Moving `max_slack` from the maximum
	/// that was accounted for to the current one makes every report idempotent.
	max_accounted: Box<[Trailed<IntVal>]>,
}

impl<const TRACK_MAX: bool>
	IntLinearLessEqImpSlack<OverflowPossible, solver::View<IntVal>, Decision<bool>, TRACK_MAX>
{
	/// Create a new [`IntLinearLessEqImpSlack`] propagator and post it in the
	/// solver.
	///
	/// # Panics
	///
	/// Panics if no terms are given. An empty linear constraint is a constant
	/// comparison rather than a propagation problem, so the caller must
	/// evaluate it directly instead of posting a propagator.
	pub fn post<E>(
		solver: &mut E,
		vars: impl IntoIterator<Item = solver::View<IntVal>>,
		max: impl Into<DoubleIntVal>,
		reification: solver::View<bool>,
		explanation: LinearExplanation,
	) where
		E: PostingActions + ?Sized,
		solver::View<IntVal>: IntInspectionActions<E>,
	{
		let max = max.into();
		let reification = match reification.0 {
			BoolView::Lit(r) => r,
			BoolView::Const(true) => {
				return IntLinearLessEqSlack::<_, _, TRACK_MAX>::post(
					solver,
					vars,
					max,
					explanation,
				);
			}
			BoolView::Const(false) => return,
		};
		let inner = IntLinearLessEqImpBounds::build(solver, vars, max, reification, explanation);
		let prop = Self::new(solver, inner);
		solver.add_propagator(Box::new(prop));
	}
}

impl<const TRACK_MAX: bool>
	IntLinearLessEqSlack<OverflowPossible, solver::View<IntVal>, TRACK_MAX>
{
	/// Create a new [`IntLinearLessEqSlack`] propagator and post it in the
	/// solver.
	///
	/// # Panics
	///
	/// Panics if no terms are given. An empty linear constraint is a constant
	/// comparison rather than a propagation problem, so the caller must
	/// evaluate it directly instead of posting a propagator.
	pub fn post<E>(
		solver: &mut E,
		vars: impl IntoIterator<Item = solver::View<IntVal>>,
		max: impl Into<DoubleIntVal>,
		explanation: LinearExplanation,
	) where
		E: PostingActions + ?Sized,
		solver::View<IntVal>: IntInspectionActions<E>,
	{
		let inner = IntLinearLessEqBounds::build(solver, vars, max, True, explanation);
		let prop = Self::new(solver, inner);
		solver.add_propagator(Box::new(prop));
	}
}

impl<OF, IV, BV, const TRACK_MAX: bool> IntLinearLessEqSlackImpl<OF, IV, BV, TRACK_MAX>
where
	OF: OverflowMode,
{
	/// Create the propagator around `inner`, allocating and seeding its trailed
	/// state from the current bounds of the terms.
	fn new<E>(solver: &mut E, inner: IntLinearLessEqBoundsImpl<OF, IV, BV>) -> Self
	where
		E: PostingActions + ?Sized,
		IV: IntInspectionActions<E>,
	{
		let sum = |bound: fn(&IV, &E) -> IntVal, solver: &E| -> DoubleIntVal {
			inner
				.terms
				.iter()
				.map(|v| DoubleIntVal::from(bound(v, solver)))
				.sum()
		};
		let lb_sum = sum(IV::min, solver);
		let ub_sum = TRACK_MAX.then(|| sum(IV::max, solver));
		let slack = solver.new_trailed(saturate(inner.max.into() - lb_sum));
		let max_slack = solver.new_trailed(match ub_sum {
			Some(ub_sum) => saturate(inner.max.into() - ub_sum),
			None => IntVal::MIN,
		});
		// No propagation has happened yet, so the largest span is not yet
		// known.
		let max_span = solver.new_trailed(IntVal::MAX);
		let max_accounted = if TRACK_MAX {
			inner
				.terms
				.iter()
				.map(|v| solver.new_trailed(v.max(solver)))
				.collect()
		} else {
			Box::default()
		};
		Self {
			inner,
			slack,
			max_span,
			max_slack,
			max_accounted,
		}
	}

	/// Recompute the incrementally maintained slacks from scratch, given the
	/// sum of the minima of all terms.
	///
	/// The maintained slacks are approximations that this restores to their
	/// exact values, and both ways in which they drift are safe:
	///
	/// - They can be *too large*, because an advisor is not told about a change
	///   until the SAT solver reports the corresponding literal back, so a
	///   change a propagator has already enacted may not be accounted for yet.
	///   Every enacted change is eventually reported and the advisor decides
	///   again on each one, so the last advice for a batch of changes is taken
	///   with all of them applied.
	/// - They can be *too small*, because a term whose domain is nearly the
	///   full [`IntVal`] range saturates the slack towards [`IntVal::MIN`].
	///   That only schedules the propagator when it has nothing to do, and this
	///   recompute then restores the exact value.
	fn resync<E>(&self, ctx: &mut E::PropagationContext<'_>, lb_sum: OF::Accumulator)
	where
		E: ReasoningEngine,
		IV: IntSolverActions<E>,
	{
		let _ = ctx.set_trailed(self.slack, saturate(self.inner.max.into() - lb_sum.into()));

		if TRACK_MAX {
			let mut ub_sum = DoubleIntVal::default();
			for (v, &accounted) in self.inner.terms.iter().zip(&self.max_accounted) {
				let max = v.max(ctx);
				let _ = ctx.set_trailed(accounted, max);
				ub_sum += DoubleIntVal::from(max);
			}
			let _ = ctx.set_trailed(self.max_slack, saturate(self.inner.max.into() - ub_sum));
		}
	}

	/// Apply a term's bound change to a trailed `max - Σ bound` value, keeping
	/// it saturated within the [`IntVal`] range.
	fn shift<Ctx: TrailingActions>(
		ctx: &mut Ctx,
		slack: Trailed<IntVal>,
		previous: IntVal,
		current: IntVal,
	) {
		let shifted = DoubleIntVal::from(ctx.trailed(slack))
			- (DoubleIntVal::from(current) - DoubleIntVal::from(previous));
		let _ = ctx.set_trailed(slack, saturate(shifted));
	}

	/// Bring `max_slack` up to date with the current maximum of a term, from
	/// the maximum that it accounted for.
	///
	/// A value that has saturated at [`IntVal::MIN`] only says that the sum of
	/// the maxima is far above the right-hand side; the amount is lost. Moving
	/// it up by the change of one term would make it larger than the exact
	/// value, possibly non-negative, and the constraint would be judged
	/// entailed while terms that still have an enormous maximum can violate it.
	/// It stays saturated until [`Self::resync`] restores the exact value.
	fn account_max<Ctx: TrailingActions>(&self, ctx: &mut Ctx, term: usize, current: IntVal) {
		let accounted = self.max_accounted[term];
		let previous = ctx.trailed(accounted);
		if previous == current {
			return;
		}
		let _ = ctx.set_trailed(accounted, current);
		if ctx.trailed(self.max_slack) != IntVal::MIN {
			Self::shift(ctx, self.max_slack, previous, current);
		}
	}

	/// Whether the current slack allows any term to still be pruned, and the
	/// propagator therefore has to run.
	fn should_enqueue<Ctx: TrailingActions>(&self, ctx: &Ctx) -> bool {
		// Once the sum of the maxima fits under the right-hand side the
		// constraint can no longer be violated, so nothing can be pruned.
		if TRACK_MAX && ctx.trailed(self.max_slack) >= 0 {
			return false;
		}
		let max_span = ctx.trailed(self.max_span);
		max_span == IntVal::MAX || ctx.trailed(self.slack) < max_span
	}
}

impl<OF, BV, E, IV, const TRACK_MAX: bool> Propagator<E>
	for IntLinearLessEqSlackImpl<OF, IV, BV, TRACK_MAX>
where
	OF: OverflowMode,
	E: ReasoningEngine,
	BV: BoolSolverActions<E>,
	IV: IntSolverActions<E>,
	E::Atom: BoolSolverActions<E>,
{
	fn advise_of_int_change(
		&mut self,
		ctx: &mut E::NotificationContext<'_>,
		data: u64,
		event: IntEvent,
		previous: Option<IntVal>,
	) -> bool {
		let term = self.inner.terms[data as usize].clone();
		let Some(previous) = previous else {
			// A term backed by a Boolean is advised through its literal, which
			// is only ever reported as becoming fixed and carries no value
			// to attribute the change to. The two values the term can take
			// are known, though, and the fixing has raised its minimum from
			// the lesser of them to the value taken.
			debug_assert_eq!(event, IntEvent::Fixed);
			let (v0, v1) = (
				term.transform_decision_val(0),
				term.transform_decision_val(1),
			);
			let value = term.min(ctx);
			debug_assert_eq!(value, term.max(ctx));
			Self::shift(ctx, self.slack, v0.min(v1), value);
			if TRACK_MAX {
				self.account_max(ctx, data as usize, value);
			}
			return self.should_enqueue(ctx);
		};
		let previous = term.transform_decision_val(previous);
		match event {
			IntEvent::LowerBound => Self::shift(ctx, self.slack, previous, term.min(ctx)),
			IntEvent::UpperBound => {
				debug_assert!(TRACK_MAX);
				self.account_max(ctx, data as usize, term.max(ctx));
			}
			e => unreachable!("advised of {e:?} by a bound subscription"),
		}
		self.should_enqueue(ctx)
	}

	fn explain(
		&mut self,
		ctx: &mut E::ExplanationContext<'_>,
		lit: E::Atom,
		data: u64,
		reason: &mut E::ReasonSink<'_>,
	) {
		self.inner.explain(ctx, lit, data, reason);
	}

	fn initialize(&mut self, ctx: &mut E::InitializationContext<'_>) {
		ctx.set_priority(PriorityLevel::Low);
		// Run once, so that the largest span of the terms becomes known and the
		// advisor can start suppressing work.
		ctx.enqueue_now(true);
		for (i, v) in self.inner.terms.iter().enumerate() {
			v.advise_when(ctx, IntPropCond::LowerBound, i as u64);
			if TRACK_MAX {
				// A second subscription, rather than `IntPropCond::Bounds`, so
				// that each bound is advised of separately and can be
				// attributed. A term backed by a Boolean has one event for
				// both bounds, and the second subscription is folded into
				// the first, so that the fixing is accounted for once.
				v.advise_when(ctx, IntPropCond::UpperBound, i as u64);
			}
		}
		self.inner.reification.enqueue_when_fixed(ctx);
	}

	#[tracing::instrument(
		name = "int_linear_less_eq_slack",
		target = "solver",
		level = "trace",
		skip(self, ctx)
	)]
	fn propagate(&mut self, ctx: &mut E::PropagationContext<'_>) -> Result<(), E::Conflict> {
		// The maintained slack is brought up to date even when the constraint
		// is switched off, so that it never has to be reasoned about as stale.
		let lb_sum: OF::Accumulator = self
			.inner
			.terms
			.iter()
			.map(|v| OF::Accumulator::from(v.min(ctx)))
			.sum();
		self.resync(ctx, lb_sum);

		let r_val = self.inner.reification.val(ctx);
		if r_val == Some(false) {
			return Ok(());
		}

		if lb_sum > self.inner.max {
			// The minima alone violate the constraint, explained as the inner
			// propagator explains it.
			return if TypeId::of::<BV>() == TypeId::of::<True>() {
				Err(ctx.declare_conflict(|_, reason| reason.defer(CONFLICT)))
			} else {
				self.inner
					.reification
					.fix(ctx, false, |_, reason| reason.defer(REIF))
			};
		}
		if r_val != Some(true) {
			return Ok(());
		}

		let max_span = self.inner.propagate_terms(ctx, lb_sum)?;
		let _ = ctx.set_trailed(self.max_span, max_span);
		Ok(())
	}
}

#[cfg(test)]
mod tests {
	use tracing_test::traced_test;

	use crate::{
		IntSet, IntVal,
		actions::IntInspectionActions,
		constraints::int_linear::{IntLinearLessEqBounds, IntLinearLessEqSlack, LinearExplanation},
		solver::{IntLitMeaning, LiteralStrategy, Solver, View},
	};

	/// Fresh Boolean terms with coefficient one.
	fn bools(slv: &mut Solver, n: usize) -> Vec<View<IntVal>> {
		(0..n)
			.map(|_| View::from(slv.new_bool_decision()) * 1)
			.collect()
	}

	/// Once the sum of the maxima fits under the right-hand side the constraint
	/// is entailed, and a propagator that tracks the maxima must stop
	/// scheduling itself.
	#[test]
	#[traced_test]
	fn slack_entailment_stops_scheduling() {
		let mut slv = Solver::default();
		let a = slv
			.new_int_decision(0..=10)
			.order_literals(LiteralStrategy::Eager)
			.view();
		let b = slv
			.new_int_decision(0..=10)
			.order_literals(LiteralStrategy::Eager)
			.view();
		IntLinearLessEqSlack::<_, _, true>::post(
			&mut slv,
			vec![a, b],
			12,
			LinearExplanation::Tight,
		);
		let _ = slv.propagate_next().unwrap();

		// Dropping both maxima to 5 makes the sum of the maxima 10 <= 12, so
		// the constraint can no longer be violated.
		slv.assign_int_lit(a, IntLitMeaning::Less(6));
		slv.assign_int_lit(b, IntLitMeaning::Less(6));
		assert!(!slv.propagator_enqueued(0));

		// Without the entailment test the remaining slack of 7 would be below
		// the largest span of 5, and the propagator would be scheduled for
		// nothing.
		slv.assign_int_lit(a, IntLitMeaning::GreaterEq(5));
		assert!(!slv.propagator_enqueued(0));
	}

	/// The slack propagator must prune exactly as much as the eager one, also
	/// when a hole in a domain makes a bound land below the value that was
	/// requested.
	#[test]
	#[traced_test]
	fn slack_prunes_across_domain_gaps() {
		for slack in [false, true] {
			let mut slv = Solver::default();
			// `a` has a hole: tightening its maximum to anything below 10
			// collapses it to 0, well below the requested bound.
			let a = slv
				.new_int_decision(IntSet::from_iter([0..=0, 10..=10]))
				.order_literals(LiteralStrategy::Eager)
				.direct_literals(LiteralStrategy::Eager)
				.view();
			let b = slv
				.new_int_decision(0..=10)
				.order_literals(LiteralStrategy::Eager)
				.view();
			if slack {
				IntLinearLessEqSlack::<_, _, true>::post(
					&mut slv,
					vec![a, b],
					8,
					LinearExplanation::Tight,
				);
			} else {
				IntLinearLessEqBounds::post(&mut slv, vec![a, b], 8, LinearExplanation::Tight);
			}
			let propagated = slv.propagate_next().unwrap();

			// `a <= 8` snaps to `a <= 0`, and `b <= 8` is exact.
			assert_eq!(a.bounds(&slv), (0, 0), "slack: {slack}");
			assert_eq!(b.bounds(&slv), (0, 8), "slack: {slack}");
			assert_eq!(propagated.len(), 2, "slack: {slack}");
		}
	}

	/// A term backed by a Boolean is advised of its fixing without a value, and
	/// the advisor has to attribute it from the two values the term can take:
	/// a fixing that leaves enough slack must not schedule the propagator, in
	/// either direction and under either sign of the term, while one that
	/// uses the slack up must.
	#[test]
	#[traced_test]
	fn slack_attributes_boolean_fixings() {
		// Plenty of room: neither a literal fixed true nor one fixed false can
		// let anything be pruned.
		let mut slv = Solver::default();
		let t = bools(&mut slv, 3);
		IntLinearLessEqSlack::<_, _, false>::post(
			&mut slv,
			t.clone(),
			10,
			LinearExplanation::Tight,
		);
		let _ = slv.propagate_next().unwrap();
		slv.assign_int_lit(t[0], IntLitMeaning::Eq(1));
		assert!(!slv.propagator_enqueued(0));
		slv.assign_int_lit(t[1], IntLitMeaning::Eq(0));
		assert!(!slv.propagator_enqueued(0));

		// A row at its bound: a literal fixed true uses the whole slack, and
		// the propagator has to fix the other two false.
		let mut slv = Solver::default();
		let t = bools(&mut slv, 3);
		IntLinearLessEqSlack::<_, _, false>::post(&mut slv, t.clone(), 1, LinearExplanation::Tight);
		let _ = slv.propagate_next().unwrap();
		slv.assign_int_lit(t[2], IntLitMeaning::Eq(0));
		assert!(!slv.propagator_enqueued(0));
		slv.assign_int_lit(t[0], IntLitMeaning::Eq(1));
		assert!(slv.propagator_enqueued(0));
		let propagated = slv.propagate_next().unwrap();
		assert_eq!(propagated.len(), 1);
		assert_eq!(t[1].bounds(&slv), (0, 0));

		// A negated, offset term `3 - 2b` takes the values 3 (b false) and 1 (b
		// true): the fixing that raises the minimum is the one to false.
		for (fixed, enqueued) in [(true, false), (false, true)] {
			let mut slv = Solver::default();
			let b = slv.new_bool_decision();
			let t = View::from(b) * -2 + 3;
			let u = View::from(slv.new_bool_decision()) * 1;
			IntLinearLessEqSlack::<_, _, false>::post(
				&mut slv,
				vec![t, u],
				3,
				LinearExplanation::Tight,
			);
			let _ = slv.propagate_next().unwrap();
			slv.assign_int_lit(t, IntLitMeaning::Eq(if fixed { 1 } else { 3 }));
			assert_eq!(slv.propagator_enqueued(0), enqueued, "b fixed {fixed}");
			if enqueued {
				let propagated = slv.propagate_next().unwrap();
				assert_eq!(propagated.len(), 1);
				assert_eq!(u.bounds(&slv), (0, 0));
			}
		}
	}

	/// With the maxima tracked, a term backed by a Boolean is subscribed once
	/// for both bounds, so its fixing moves the entailment slack exactly once:
	/// a row that is not entailed keeps propagating, and one that is stops
	/// being scheduled.
	#[test]
	#[traced_test]
	fn slack_entailment_attributes_boolean_fixings() {
		// `a + b + c <= 1`: with `a` false the row is not yet entailed, so `b`
		// true has to fix `c` false. Counting the fixing of `a` twice would
		// declare the row entailed and lose that propagation.
		let mut slv = Solver::default();
		let t = bools(&mut slv, 3);
		IntLinearLessEqSlack::<_, _, true>::post(&mut slv, t.clone(), 1, LinearExplanation::Tight);
		let _ = slv.propagate_next().unwrap();
		slv.assign_int_lit(t[0], IntLitMeaning::Eq(0));
		assert!(!slv.propagator_enqueued(0));
		slv.assign_int_lit(t[1], IntLitMeaning::Eq(1));
		assert!(slv.propagator_enqueued(0));
		let propagated = slv.propagate_next().unwrap();
		assert_eq!(propagated.len(), 1);
		assert_eq!(t[2].bounds(&slv), (0, 0));

		// With `a` and `b` false the row is entailed, and `c` true, which would
		// otherwise use up the slack, no longer schedules it.
		let mut slv = Solver::default();
		let t = bools(&mut slv, 3);
		IntLinearLessEqSlack::<_, _, true>::post(&mut slv, t.clone(), 1, LinearExplanation::Tight);
		let _ = slv.propagate_next().unwrap();
		slv.assign_int_lit(t[0], IntLitMeaning::Eq(0));
		slv.assign_int_lit(t[1], IntLitMeaning::Eq(0));
		slv.assign_int_lit(t[2], IntLitMeaning::Eq(1));
		assert!(!slv.propagator_enqueued(0));
	}

	/// The SAT solver can report a literal that is already fixed a second time,
	/// for example the literal CaDiCaL keeps on its root trail when it compacts
	/// its variables, and that must not move the entailment slack again.
	#[test]
	#[traced_test]
	fn slack_entailment_repeated_report_is_idempotent() {
		let mut slv = Solver::default();
		let t = bools(&mut slv, 3);
		IntLinearLessEqSlack::<_, _, true>::post(&mut slv, t.clone(), 1, LinearExplanation::Tight);
		let _ = slv.propagate_next().unwrap();
		slv.assign_int_lit(t[0], IntLitMeaning::Eq(0));
		slv.assign_int_lit(t[0], IntLitMeaning::Eq(0));
		slv.assign_int_lit(t[1], IntLitMeaning::Eq(1));
		assert!(slv.propagator_enqueued(0));
	}

	/// A sum of maxima too large for the [`IntVal`] range saturates the
	/// entailment slack, and lowering the maxima of some terms afterwards must
	/// not make it look entailed while the others can still violate the
	/// constraint.
	#[test]
	#[traced_test]
	fn slack_entailment_stays_saturated() {
		let half = IntVal::MAX / 2;
		let mut slv = Solver::default();
		let t: Vec<_> = (0..5)
			.map(|_| slv.new_int_decision(0..=half).view())
			.collect();
		IntLinearLessEqSlack::<_, _, true>::post(
			&mut slv,
			t.clone(),
			half,
			LinearExplanation::Tight,
		);
		let _ = slv.propagate_next().unwrap();
		for &v in &t[..4] {
			slv.assign_int_lit(v, IntLitMeaning::Less(2));
		}
		// Fixing the last term at its maximum leaves no slack, so the other
		// four have to be pruned to zero.
		slv.assign_int_lit(t[4], IntLitMeaning::GreaterEq(half));
		assert!(slv.propagator_enqueued(0));
	}

	/// A change that leaves enough slack for every term must not schedule the
	/// propagator, while one that does not must schedule it.
	#[test]
	#[traced_test]
	fn slack_skips_scheduling_when_idle() {
		let mut slv = Solver::default();
		let a = slv
			.new_int_decision(0..=2)
			.order_literals(LiteralStrategy::Eager)
			.view();
		let b = slv
			.new_int_decision(0..=2)
			.order_literals(LiteralStrategy::Eager)
			.view();
		IntLinearLessEqSlack::<_, _, false>::post(
			&mut slv,
			vec![a, b],
			100,
			LinearExplanation::Tight,
		);
		// Run once so that the largest span is known.
		let _ = slv.propagate_next().unwrap();
		assert!(!slv.propagator_enqueued(0));

		// Plenty of slack is left, so raising a minimum cannot prune anything.
		slv.assign_int_lit(a, IntLitMeaning::GreaterEq(1));
		assert!(!slv.propagator_enqueued(0));

		// Once the slack drops below the largest span, the propagator has to
		// run.
		let mut slv2 = Solver::default();
		let x = slv2
			.new_int_decision(0..=10)
			.order_literals(LiteralStrategy::Eager)
			.view();
		let y = slv2
			.new_int_decision(0..=10)
			.order_literals(LiteralStrategy::Eager)
			.view();
		IntLinearLessEqSlack::<_, _, false>::post(
			&mut slv2,
			vec![x, y],
			12,
			LinearExplanation::Tight,
		);
		let _ = slv2.propagate_next().unwrap();
		assert!(!slv2.propagator_enqueued(0));
		slv2.assign_int_lit(x, IntLitMeaning::GreaterEq(6));
		assert!(slv2.propagator_enqueued(0));
	}
}
