//! Bounds-consistent propagator for the linear `≤` constraint.
//!
//! Enforces `x[i] <= max - Σ_{j ≠ i} min(x[j])` on every term whenever the
//! minimum of any term rises, and fixes the reification to `false`, or fails,
//! once the sum of the minima exceeds `max`. Reasons are deferred: the clause
//! is built from the terms' minimum literals only when conflict analysis asks
//! for it, either tight, from the minima as they are, or lifted, with the
//! minima weakened as far as the inference allows (see
//! [`LinearExplanation`]).
//!
//! This is the propagator the linear constraint lowers to by default; the
//! slack-scheduled variant in the sibling `le_slack` module wraps it to run it
//! less often, and reaches into its fields to do so.

use std::any::TypeId;

use itertools::Itertools;

use crate::{
	DeepClone, IntVal,
	actions::{
		BoolPropagationActions, DeferReasonActions, InitActions, IntInspectionActions, IntPropCond,
		PostingActions, PropagationActions, ReasonActions, ReasoningEngine,
	},
	constraints::{
		BoolSolverActions, IntSolverActions, Propagator,
		int_linear::{
			DoubleIntVal, LinearExplanation, LinearPropagation, LinearScheduling,
			le_slack::{IntLinearLessEqImpSlack, IntLinearLessEqSlack},
			saturate,
		},
	},
	helpers::{
		overflow::{OverflowMode, OverflowPossible},
		true_type::True,
	},
	lower::LoweringContext,
	solver::{
		self, BoolView, Decision, IntLitMeaning, queue::PriorityLevel, view::integer::IntView,
	},
};

/// Data of a deferred reason for a conflict: the sum of the minima exceeds the
/// right-hand side of a constraint without a reification.
pub(super) const CONFLICT: u64 = u64::MAX;
/// Data of a deferred reason for the reification being `false`: the sum of the
/// minima exceeds the right-hand side.
pub(super) const REIF: u64 = u64::MAX - 1;

/// Type alias for the non-reified version of the [`IntLinearLessEqBoundsImpl`]
/// propagator.
pub type IntLinearLessEqBounds<OV, IV> = IntLinearLessEqBoundsImpl<OV, IV, True>;

/// Bounds consistent propagator for the `int_lin_le` or `int_lin_le_imp`
/// constraint.
#[derive(Clone, Debug, DeepClone, Eq, Hash, PartialEq)]
pub struct IntLinearLessEqBoundsImpl<OV: OverflowMode, IV, BV> {
	/// Variables that are being summed
	pub(super) terms: Vec<IV>,
	/// Maximum value of the sum can take
	pub(super) max: OV::Accumulator,
	/// Reified variable, if any
	pub(super) reification: BV,
	/// The terms in the order in which a lifted explanation weakens them, by
	/// increasing coefficient, so that as many of them as possible are left
	/// out. Empty when the explanations are tight.
	pub(super) lift_order: Vec<u32>,
}

/// Type alias for the reified version of the [`IntLinearLessEqBoundsImpl`]
/// propagator.
pub type IntLinearLessEqImpBounds<OV, IV, BV> = IntLinearLessEqBoundsImpl<OV, IV, BV>;

impl IntLinearLessEqBounds<OverflowPossible, solver::View<IntVal>> {
	/// Create a new [`IntLinearLessEqBounds`] propagator and post it in the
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
		let prop = Self::build(solver, vars, max, True, explanation);
		solver.add_propagator(Box::new(prop));
	}
}

impl<OF, IV, BV> IntLinearLessEqBoundsImpl<OF, IV, BV>
where
	OF: OverflowMode,
{
	/// Enforce `x[i] <= max - sum_{j != i} x[j].min` on every term, given the
	/// sum of the minima of all terms.
	///
	/// Returns the largest `x[i].max - x[i].min` left over the terms, saturated
	/// into the [`IntVal`] range, which bounds how much any single term can
	/// still grow. Terms are re-read after they are tightened, so a maximum
	/// that a hole in the domain pushed below the requested bound is reported
	/// as the smaller span it really is.
	pub(super) fn propagate_terms<E>(
		&self,
		ctx: &mut E::PropagationContext<'_>,
		lb_sum: OF::Accumulator,
	) -> Result<IntVal, E::Conflict>
	where
		E: ReasoningEngine,
		IV: IntSolverActions<E>,
		E::Atom: BoolSolverActions<E>,
	{
		let slack = self.max - lb_sum;
		let mut max_span: DoubleIntVal = 0;
		for (j, v) in self.terms.iter().enumerate() {
			let (min, mut max) = v.bounds(ctx);
			// A term that cannot grow beyond the slack has nothing to prune.
			if DoubleIntVal::from(max) - DoubleIntVal::from(min) > slack.into() {
				let ub = slack + min.into();
				match ub.try_into() {
					Ok(ub) => v.tighten_max(ctx, ub, |_, rsn| rsn.defer(j as u64))?,
					Err(_) if ub < IntVal::MIN.into() => v
						.lit(ctx, IntLitMeaning::Less(IntVal::MIN))
						.require(ctx, |_, rsn| rsn.defer(j as u64))?,
					Err(_) => {
						debug_assert!(ub > max.into());
					}
				}
				max = v.max(ctx);
			}
			max_span = max_span.max(DoubleIntVal::from(max) - DoubleIntVal::from(min));
		}
		Ok(saturate(max_span))
	}

	/// The amount by which a lifted explanation may weaken the minima it is
	/// made of and still be implied by the constraint.
	///
	/// The explanation of the literal `lit`, inferred for the term `i`, needs
	/// the minima of the other terms to sum to at least `max` less the bound
	/// the literal states, and the explanation of the minima exceeding `max`
	/// needs all of them to sum to at least `max + 1`. The budget is what the
	/// minima sum to beyond that. A propagated literal was made for the bound
	/// `max - Σ_{j ≠ i} min(x[j])`, but it may state a weaker one, when the
	/// coefficient of the term rounds the bound, or a stronger one, when a hole
	/// in the domain of the term let the bound snap further; a stronger bound
	/// is explained by the domain rather than by the minima, so it leaves
	/// nothing to weaken.
	fn compute_budget<E>(
		&self,
		ctx: &E::ExplanationContext<'_>,
		explained: Option<(usize, E::Atom)>,
	) -> DoubleIntVal
	where
		E: ReasoningEngine,
		IV: IntSolverActions<E>,
	{
		let max: DoubleIntVal = self.max.into();
		let (skip, needed) = match explained {
			None => (None, max + 1),
			Some((i, lit)) => {
				let stated: DoubleIntVal = match self.terms[i].lit_meaning(ctx, lit) {
					Some(IntLitMeaning::Less(v)) => DoubleIntVal::from(v) - 1,
					Some(IntLitMeaning::Eq(v)) => v.into(),
					meaning => {
						debug_assert!(
							false,
							"the propagated literal bounds the term from above, not {meaning:?}"
						);
						return 0;
					}
				};
				(Some(i), max - stated)
			}
		};
		let sum: DoubleIntVal = self
			.terms
			.iter()
			.enumerate()
			.filter(|&(j, _)| Some(j) != skip)
			.map(|(_, t)| DoubleIntVal::from(t.min(ctx)))
			.sum();
		let budget = sum - needed;
		debug_assert!(
			skip.is_some() || budget >= 0,
			"the minima do not exceed the right-hand side"
		);
		budget.max(0)
	}

	/// Push the minimum literals that explain an inference of the constraint:
	/// the literal `explained`, inferred for the term it names, whose own
	/// minimum is then left out, or the minima exceeding the right-hand side.
	///
	/// A tight explanation pushes the minimum literal of every term. A lifted
	/// one may weaken the minima by the budget of the inference in total and
	/// still have the clause implied by the constraint: a term whose
	/// coefficient fits in the budget is left out of the clause altogether,
	/// and an integer term is asked for the weakest existing literal that
	/// covers its share. The terms are visited by increasing coefficient, so
	/// that the budget leaves out as many of them as possible. Every literal
	/// pushed holds in the state the explanation is made in, because it is
	/// implied by the term's minimum.
	pub(super) fn push_minima<E>(
		&self,
		ctx: &E::ExplanationContext<'_>,
		reason: &mut E::ReasonSink<'_>,
		explained: Option<(usize, E::Atom)>,
	) where
		E: ReasoningEngine,
		IV: IntSolverActions<E>,
	{
		let skip = explained.as_ref().map(|(i, _)| *i);
		reason.reserve(self.terms.len() - skip.is_some() as usize);
		if self.lift_order.is_empty() {
			for (j, t) in self.terms.iter().enumerate() {
				if Some(j) != skip {
					reason.push(t.min_lit(ctx));
				}
			}
			return;
		}
		let mut budget = self.compute_budget::<E>(ctx, explained);
		for &j in &self.lift_order {
			let j = j as usize;
			if Some(j) == skip {
				continue;
			}
			let t = &self.terms[j];
			if budget == 0 {
				reason.push(t.min_lit(ctx));
				continue;
			}
			let min = t.min(ctx);
			let request = saturate(DoubleIntVal::from(min) - budget);
			let (lit, meaning) = t.lit_relaxed(ctx, IntLitMeaning::GreaterEq(request));
			let IntLitMeaning::GreaterEq(bound) = meaning else {
				unreachable!("a relaxed lower bound is a lower bound, not {meaning:?}")
			};
			// The literal found may be weaker than the budget allows, when the
			// literal asked for does not exist and no literal between it and
			// the minimum does either; the minimum literal always exists.
			let cost = DoubleIntVal::from(min) - DoubleIntVal::from(bound);
			debug_assert!(cost >= 0, "a relaxed lower bound is below the minimum");
			if cost <= budget {
				budget -= cost;
				reason.push(lit);
			} else {
				reason.push(t.min_lit(ctx));
			}
		}
	}
}

impl<BV> IntLinearLessEqBoundsImpl<OverflowPossible, solver::View<IntVal>, BV> {
	/// Collect the terms that are not yet fixed, folding the value of every
	/// fixed term into the right-hand side.
	///
	/// # Panics
	///
	/// Panics if no unfixed terms are left. An empty linear constraint is a
	/// constant comparison rather than a propagation problem, so the caller
	/// must evaluate it directly instead of posting a propagator.
	pub(super) fn build<E>(
		solver: &E,
		vars: impl IntoIterator<Item = solver::View<IntVal>>,
		max: impl Into<DoubleIntVal>,
		reification: BV,
		explanation: LinearExplanation,
	) -> Self
	where
		E: PostingActions + ?Sized,
		solver::View<IntVal>: IntInspectionActions<E>,
	{
		let mut max = max.into();
		let terms = vars
			.into_iter()
			.filter(|v| {
				if let Some(c) = v.val(solver) {
					max -= DoubleIntVal::from(c);
					false
				} else {
					true
				}
			})
			.collect_vec();
		assert!(
			!terms.is_empty(),
			"a linear propagator must be given at least one term"
		);
		let lift_order = match explanation {
			LinearExplanation::Tight => Vec::new(),
			LinearExplanation::Lifted => {
				let coefficient = |v: &solver::View<IntVal>| match v.0 {
					IntView::Const(_) => 0,
					IntView::Linear(lin) => lin.scale.get().unsigned_abs(),
					IntView::Bool(lin) => lin.scale.get().unsigned_abs(),
				};
				// A stable sort keeps the terms of one coefficient in their
				// order.
				let mut order = (0..terms.len() as u32).collect_vec();
				order.sort_by_key(|&j| coefficient(&terms[j as usize]));
				order
			}
		};
		Self {
			terms,
			max,
			reification,
			lift_order,
		}
	}
}

impl<OF, BV, E, IV> Propagator<E> for IntLinearLessEqBoundsImpl<OF, IV, BV>
where
	OF: OverflowMode,
	E: ReasoningEngine,
	BV: BoolSolverActions<E>,
	IV: IntSolverActions<E>,
	E::Atom: BoolSolverActions<E>,
{
	#[tracing::instrument(
		name = "int_linear_less_eq_bounds",
		target = "solver",
		level = "trace",
		skip(self, ctx, reason)
	)]
	fn explain(
		&mut self,
		ctx: &mut E::ExplanationContext<'_>,
		lit: E::Atom,
		data: u64,
		reason: &mut E::ReasonSink<'_>,
	) {
		let const_true: bool = TypeId::of::<BV>() == TypeId::of::<True>();
		match data {
			// The sum of the minima exceeded the right-hand side. The engine
			// heads the clause with the negated reification, or with nothing
			// for a conflict, so only the minima are pushed; `lit` is then the
			// constant `true`, and is not consulted.
			CONFLICT | REIF => {
				debug_assert!(data == REIF || const_true);
				self.push_minima::<E>(ctx, reason, None);
			}
			i => {
				let i = i as usize;
				debug_assert!(i < self.terms.len());
				self.push_minima::<E>(ctx, reason, Some((i, lit)));
				if !const_true {
					reason.push(self.reification.clone().into());
				}
			}
		}
	}

	fn initialize(&mut self, ctx: &mut E::InitializationContext<'_>) {
		ctx.set_priority(PriorityLevel::Low);
		for v in self.terms.iter() {
			v.enqueue_when(ctx, IntPropCond::LowerBound);
		}
		self.reification.enqueue_when_fixed(ctx);
	}

	// propagation rule: x[i] <= rhs - sum_{j != i} x[j].min
	#[tracing::instrument(
		name = "int_linear_less_eq_bounds",
		target = "solver",
		level = "trace",
		skip(self, ctx)
	)]
	fn propagate(&mut self, ctx: &mut E::PropagationContext<'_>) -> Result<(), E::Conflict> {
		// If the reified variable is false, skip propagation
		let r_val = self.reification.val(ctx);
		if r_val == Some(false) {
			return Ok(());
		}

		// Compute the sum of the lower bounds of all terms
		let lb_sum = self
			.terms
			.iter()
			.map(|v| OF::Accumulator::from(v.min(ctx)))
			.sum();

		if lb_sum > self.max {
			// The minima alone violate the constraint, which is explained
			// from all of them rather than by failing to bound one term, so
			// that the whole excess is available to the explanation.
			return if TypeId::of::<BV>() == TypeId::of::<True>() {
				Err(ctx.declare_conflict(|_, reason| reason.defer(CONFLICT)))
			} else {
				self.reification
					.fix(ctx, false, |_, reason| reason.defer(REIF))
			};
		}

		// skip the remaining propagation if the reified variable is not
		// assigned to true
		if r_val != Some(true) {
			return Ok(());
		}

		let _ = self.propagate_terms(ctx, lb_sum)?;
		Ok(())
	}
}

impl IntLinearLessEqImpBounds<OverflowPossible, solver::View<IntVal>, Decision<bool>> {
	/// Create a new [`IntLinearLessEqImpBounds`] propagator and post it in the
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
				return IntLinearLessEqBounds::post(solver, vars, max, explanation);
			}
			BoolView::Const(false) => return,
		};
		let prop = Self::build(solver, vars, max, reification, explanation);
		solver.add_propagator(Box::new(prop));
	}
}

/// Post the bounds consistent propagator for `terms <= rhs` scheduled and
/// explained as `propagation` says, half-reified by `r` when one is given.
pub(crate) fn post_less_eq(
	slv: &mut LoweringContext<'_>,
	terms: Vec<solver::View<IntVal>>,
	rhs: impl Into<DoubleIntVal>,
	r: Option<solver::View<bool>>,
	propagation: LinearPropagation,
) {
	let rhs = rhs.into();
	let e = propagation.explanation;
	match (propagation.scheduling, r) {
		(LinearScheduling::Eager, None) => IntLinearLessEqBounds::post(slv, terms, rhs, e),
		(LinearScheduling::Slack, None) => {
			IntLinearLessEqSlack::<_, _, false>::post(slv, terms, rhs, e);
		}
		(LinearScheduling::SlackEntailment, None) => {
			IntLinearLessEqSlack::<_, _, true>::post(slv, terms, rhs, e);
		}
		(LinearScheduling::Eager, Some(r)) => {
			IntLinearLessEqImpBounds::<_, _, Decision<bool>>::post(slv, terms, rhs, r, e);
		}
		(LinearScheduling::Slack, Some(r)) => {
			IntLinearLessEqImpSlack::<_, _, Decision<bool>, false>::post(slv, terms, rhs, r, e);
		}
		(LinearScheduling::SlackEntailment, Some(r)) => {
			IntLinearLessEqImpSlack::<_, _, Decision<bool>, true>::post(slv, terms, rhs, r, e);
		}
	}
}

#[cfg(test)]
mod tests {
	use std::num::NonZero;

	use expect_test::expect;
	use tracing_test::traced_test;

	use crate::{
		IntVal,
		actions::IntDecisionActions,
		constraints::int_linear::{
			IntLinearLessEqBounds, IntLinearLessEqImpBounds, LinearExplanation,
		},
		solver::{Decision, IntLitMeaning, LiteralStrategy, Solver, View},
	};

	/// A lifted explanation leaves out the terms the inference does not need:
	/// a Boolean term covered by the rounding of a propagated bound, and the
	/// lightest terms covered by the excess of a conflict or of a reification
	/// fixed to `false`; a tight one states the minimum of every other term.
	#[test]
	#[traced_test]
	fn lifted_explanations() {
		let not = |l: Decision<bool>| !View::<bool>::from(l);
		for explanation in [LinearExplanation::Tight, LinearExplanation::Lifted] {
			let lifted = explanation == LinearExplanation::Lifted;

			// `a + 2x <= 7` with `a` gives `x <= 3`, which holds without `a`.
			let mut slv = Solver::default();
			let a = slv.new_bool_decision();
			let x = slv
				.new_int_decision(0..=5)
				.order_literals(LiteralStrategy::Eager)
				.view();
			let terms = vec![View::from(a), x * NonZero::new(2).unwrap()];
			IntLinearLessEqBounds::post(&mut slv, terms, 7, explanation);
			slv.assign_int_lit(View::from(a), IntLitMeaning::Eq(1));
			let propagated = slv.propagate_next().unwrap();
			let x_le_3 = x.lit(&mut slv, IntLitMeaning::Less(4));
			assert_eq!(propagated, vec![x_le_3]);
			let expected = if lifted {
				vec![x_le_3]
			} else {
				vec![x_le_3, not(a)]
			};
			assert_eq!(slv.reason_clause(x_le_3), expected, "{explanation:?}");

			// `3a + 2b + 2c <= 4` with all three: the sum exceeds the bound by
			// three, so a lifted explanation may weaken by two, which leaves
			// out the first of the two terms of weight two.
			let mut slv = Solver::default();
			let (a, b, c) = (
				slv.new_bool_decision(),
				slv.new_bool_decision(),
				slv.new_bool_decision(),
			);
			let terms = vec![
				View::<IntVal>::from(a) * NonZero::new(3).unwrap(),
				View::<IntVal>::from(b) * NonZero::new(2).unwrap(),
				View::<IntVal>::from(c) * NonZero::new(2).unwrap(),
			];
			IntLinearLessEqBounds::post(&mut slv, terms, 4, explanation);
			assert!(slv.propagate_next().unwrap().is_empty());
			for &l in &[a, b, c] {
				slv.assign_int_lit(View::from(l), IntLitMeaning::Eq(1));
			}
			let conflict = slv.propagate_next().unwrap_err();
			let expected = if lifted {
				vec![not(c), not(a)]
			} else {
				vec![not(a), not(b), not(c)]
			};
			assert_eq!(slv.conflict_clause(&conflict), expected, "{explanation:?}");

			// `r -> 2a + 2b <= 1` with both: `r` is fixed to `false` and
			// explained like the conflict, headed by the negated `r`.
			let mut slv = Solver::default();
			let r = slv.new_bool_decision();
			let (a, b) = (slv.new_bool_decision(), slv.new_bool_decision());
			let terms = vec![
				View::<IntVal>::from(a) * NonZero::new(2).unwrap(),
				View::<IntVal>::from(b) * NonZero::new(2).unwrap(),
			];
			IntLinearLessEqImpBounds::<_, _, Decision<bool>>::post(
				&mut slv,
				terms,
				1,
				r.into(),
				explanation,
			);
			let _ = slv.propagate_next().unwrap();
			slv.assign_int_lit(View::from(a), IntLitMeaning::Eq(1));
			slv.assign_int_lit(View::from(b), IntLitMeaning::Eq(1));
			assert_eq!(slv.propagate_next().unwrap(), vec![not(r)]);
			let expected = if lifted {
				vec![not(r), not(b)]
			} else {
				vec![not(r), not(a), not(b)]
			};
			assert_eq!(slv.reason_clause(not(r)), expected, "{explanation:?}");
		}
	}

	#[test]
	#[traced_test]
	fn test_linear_ge_sat() {
		let mut slv = Solver::default();
		let a = slv
			.new_int_decision(1..=2)
			.order_literals(LiteralStrategy::Eager)
			.view();
		let b = slv
			.new_int_decision(1..=2)
			.order_literals(LiteralStrategy::Eager)
			.view();
		let c = slv
			.new_int_decision(1..=2)
			.order_literals(LiteralStrategy::Eager)
			.view();

		IntLinearLessEqBounds::post(
			&mut slv,
			vec![a * NonZero::new(-2).unwrap(), -b, -c],
			-6,
			LinearExplanation::Tight,
		);

		slv.expect_solutions(
			&[a, b, c],
			expect![[r#"
			1, 2, 2
			2, 1, 1
			2, 1, 2
			2, 2, 1
			2, 2, 2"#]],
		);
	}

	#[test]
	#[traced_test]
	fn test_linear_le_sat() {
		let mut slv = Solver::default();
		let a = slv
			.new_int_decision(1..=2)
			.order_literals(LiteralStrategy::Eager)
			.view();
		let b = slv
			.new_int_decision(1..=2)
			.order_literals(LiteralStrategy::Eager)
			.view();
		let c = slv
			.new_int_decision(1..=2)
			.order_literals(LiteralStrategy::Eager)
			.view();

		IntLinearLessEqBounds::post(
			&mut slv,
			vec![a * NonZero::new(2).unwrap(), b, c],
			6,
			LinearExplanation::Tight,
		);

		slv.expect_solutions(
			&[a, b, c],
			expect![[r#"
			1, 1, 1
			1, 1, 2
			1, 2, 1
			1, 2, 2
			2, 1, 1"#]],
		);
	}
}
