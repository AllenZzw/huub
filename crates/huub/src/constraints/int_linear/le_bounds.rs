//! Bounds-consistent propagator for the linear `≤` constraint.
//!
//! Enforces `x[i] <= max - Σ_{j ≠ i} min(x[j])` on every term whenever the
//! minimum of any term rises, and fixes the reification to `false` once the
//! sum of the minima exceeds `max`. Reasons are deferred: the clause is built
//! from the terms' minimum literals only when conflict analysis asks for it.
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
		PostingActions, ReasonActions, ReasoningEngine,
	},
	constraints::{
		BoolSolverActions, IntSolverActions, Propagator,
		int_linear::{
			DoubleIntVal, LinearScheduling,
			le_slack::{IntLinearLessEqImpSlack, IntLinearLessEqSlack},
			saturate,
		},
	},
	helpers::{
		overflow::{OverflowMode, OverflowPossible},
		true_type::True,
	},
	lower::LoweringContext,
	solver::{self, BoolView, Decision, IntLitMeaning, queue::PriorityLevel},
};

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
	) where
		E: PostingActions + ?Sized,
		solver::View<IntVal>: IntInspectionActions<E>,
	{
		let prop = Self::build(solver, vars, max, True);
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
		Self {
			terms,
			max,
			reification,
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
		_: E::Atom,
		data: u64,
		reason: &mut E::ReasonSink<'_>,
	) {
		let i = data as usize;
		let const_true: bool = TypeId::of::<BV>() == TypeId::of::<True>();
		debug_assert!(i <= self.terms.len());
		debug_assert!(!const_true || i < self.terms.len());

		reason.reserve(self.terms.len() - const_true as usize);
		for (j, t) in self.terms.iter().enumerate() {
			if j != i {
				reason.push(t.min_lit(ctx));
			}
		}
		if !const_true && i < self.terms.len() {
			reason.push(self.reification.clone().into());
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

		if TypeId::of::<BV>() != TypeId::of::<True>() {
			// Propagate the reified variable if the sum of lower bounds is
			// greater than the right-hand-side value
			if lb_sum > self.max {
				self.reification.fix(ctx, false, |ctx, reason| {
					reason.extend(self.terms.iter().map(|v| v.min_lit(ctx)));
				})?;
			}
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
	) where
		E: PostingActions + ?Sized,
		solver::View<IntVal>: IntInspectionActions<E>,
	{
		let max = max.into();
		let reification = match reification.0 {
			BoolView::Lit(r) => r,
			BoolView::Const(true) => {
				return IntLinearLessEqBounds::post(solver, vars, max);
			}
			BoolView::Const(false) => return,
		};
		let prop = Self::build(solver, vars, max, reification);
		solver.add_propagator(Box::new(prop));
	}
}

/// Post the bounds consistent propagator for `terms <= rhs` selected by
/// `scheduling`, half-reified by `r` when one is given.
pub(crate) fn post_less_eq(
	slv: &mut LoweringContext<'_>,
	terms: Vec<solver::View<IntVal>>,
	rhs: impl Into<DoubleIntVal>,
	r: Option<solver::View<bool>>,
	scheduling: LinearScheduling,
) {
	let rhs = rhs.into();
	match (scheduling, r) {
		(LinearScheduling::Eager, None) => IntLinearLessEqBounds::post(slv, terms, rhs),
		(LinearScheduling::Slack, None) => {
			IntLinearLessEqSlack::<_, _, false>::post(slv, terms, rhs);
		}
		(LinearScheduling::SlackEntailment, None) => {
			IntLinearLessEqSlack::<_, _, true>::post(slv, terms, rhs);
		}
		(LinearScheduling::Eager, Some(r)) => {
			IntLinearLessEqImpBounds::<_, _, Decision<bool>>::post(slv, terms, rhs, r);
		}
		(LinearScheduling::Slack, Some(r)) => {
			IntLinearLessEqImpSlack::<_, _, Decision<bool>, false>::post(slv, terms, rhs, r);
		}
		(LinearScheduling::SlackEntailment, Some(r)) => {
			IntLinearLessEqImpSlack::<_, _, Decision<bool>, true>::post(slv, terms, rhs, r);
		}
	}
}

#[cfg(test)]
mod tests {
	use std::num::NonZero;

	use expect_test::expect;
	use tracing_test::traced_test;

	use crate::{
		constraints::int_linear::IntLinearLessEqBounds,
		solver::{LiteralStrategy, Solver},
	};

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

		IntLinearLessEqBounds::post(&mut slv, vec![a * NonZero::new(-2).unwrap(), -b, -c], -6);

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

		IntLinearLessEqBounds::post(&mut slv, vec![a * NonZero::new(2).unwrap(), b, c], 6);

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
