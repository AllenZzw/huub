//! Value-consistent propagator for the linear `≠` constraint.
//!
//! Watches every term for becoming fixed and, once all but one are, removes
//! from the last term the single value that would make the sum equal to the
//! forbidden constant. With a reification the propagator also waits on the
//! reification literal, and fixes it to `false` when every term is fixed and
//! the sum does hit the constant. The reason for either inference is the
//! value literal of every other term.

use std::any::TypeId;

use crate::{
	DeepClone, IntVal,
	actions::{
		BoolInspectionActions, InitActions, IntDecisionActions, IntEvent, IntInspectionActions,
		IntPropCond, PostingActions, PropagationContext, ReasonActions, ReasoningEngine, Trailed,
		TrailingActions,
	},
	constraints::{
		BoolSolverActions, IntSolverActions, Propagator,
		int_linear::{DoubleIntVal, IntLinear},
	},
	helpers::{
		overflow::{OverflowImpossible, OverflowMode, OverflowPossible},
		true_type::True,
	},
	solver::{self, BoolView, Decision, queue::PriorityLevel},
};

/// Type alias for the reified version of the [`IntLinearNotEqValueImpl`]
/// propagator.
pub type IntLinearNotEqImpValue<OF, IV, BV> = IntLinearNotEqValueImpl<OF, IV, BV>;

/// Type alias for the non-reified version of the [`IntLinearNotEqValueImpl`]
/// propagator.
pub type IntLinearNotEqValue<OF, IV> = IntLinearNotEqValueImpl<OF, IV, True>;

/// Value consistent propagator for the `int_lin_ne` or `int_lin_ne_imp`
/// constraint.
#[derive(Clone, Debug, DeepClone, Eq, Hash, PartialEq)]
pub struct IntLinearNotEqValueImpl<OF: OverflowMode, IV, BV> {
	/// Decision variables in the summation
	terms: Vec<IV>,
	/// Number of decision variables that have been not yet been fixed to a
	/// single value
	num_free: Trailed<usize>,
	/// The value the summation should not equal
	violation: OF::Accumulator,
	/// Reified variable, if any
	reification: BV,
}

impl IntLinearNotEqImpValue<OverflowPossible, solver::View<IntVal>, Decision<bool>> {
	/// Create a new [`IntLinearNotEqImpValue`] propagator and post it in the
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
		violation: impl Into<DoubleIntVal>,
		reification: solver::View<bool>,
	) where
		E: PostingActions + ?Sized,
		solver::View<IntVal>: IntInspectionActions<E>,
		solver::View<bool>: BoolInspectionActions<E>,
	{
		let mut violation = violation.into();
		let reification = match reification.val(solver) {
			None => {
				let BoolView::Lit(r) = reification.0 else {
					unreachable!()
				};
				r
			}
			Some(true) => {
				return IntLinearNotEqValue::<OverflowPossible, _>::post(solver, vars, violation);
			}
			Some(false) => return,
		};

		let vars: Vec<_> = vars
			.into_iter()
			.filter(|&v| {
				if let Some(c) = v.val(solver) {
					violation -= DoubleIntVal::from(c);
					false
				} else {
					true
				}
			})
			.collect();
		assert!(
			!vars.is_empty(),
			"`IntLinearNotEqImpValue::post` must be given at least one term"
		);

		let num_free = solver.new_trailed(vars.len() + 1);

		if IntLinear::can_overflow(solver, &vars) || IntVal::try_from(violation).is_err() {
			solver.add_propagator(Box::new(IntLinearNotEqImpValue::<OverflowPossible, _, _> {
				terms: vars.clone(),
				violation,
				num_free,
				reification,
			}));
		} else {
			solver.add_propagator(Box::new(
				IntLinearNotEqImpValue::<OverflowImpossible, _, _> {
					terms: vars.clone(),
					violation: violation as IntVal,
					num_free,
					reification,
				},
			));
		}
	}
}

impl IntLinearNotEqValue<OverflowPossible, solver::View<IntVal>> {
	/// Create a new [`IntLinearNotEqImpValue`] propagator and post it in the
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
		violation: impl Into<DoubleIntVal>,
	) where
		E: PostingActions + ?Sized,
		solver::View<IntVal>: IntInspectionActions<E>,
	{
		let mut violation = violation.into();
		let vars: Vec<_> = vars
			.into_iter()
			.filter(|&v| {
				if let Some(c) = v.val(solver) {
					violation -= DoubleIntVal::from(c);
					false
				} else {
					true
				}
			})
			.collect();
		assert!(
			!vars.is_empty(),
			"`IntLinearNotEqValue::post` must be given at least one term"
		);

		let num_free = solver.new_trailed(vars.len());

		if IntLinear::can_overflow(solver, &vars) || IntVal::try_from(violation).is_err() {
			solver.add_propagator(Box::new(IntLinearNotEqValue::<OverflowPossible, _> {
				terms: vars.clone(),
				violation,
				num_free,
				reification: True,
			}));
		} else {
			solver.add_propagator(Box::new(IntLinearNotEqValue::<OverflowImpossible, _> {
				terms: vars.clone(),
				violation: violation as IntVal,
				num_free,
				reification: True,
			}));
		}
	}
}

impl<OF, IV, BV> IntLinearNotEqValueImpl<OF, IV, BV>
where
	OF: OverflowMode,
{
	/// Increment the number of decision variables that are fixed, returning
	/// whether the propagator should now be enqueued.
	fn decrement_num_free<Ctx>(&self, ctx: &mut Ctx) -> bool
	where
		Ctx: TrailingActions,
	{
		let num_free = ctx.trailed(self.num_free);
		debug_assert!(num_free >= 1);
		let num_free = num_free - 1;
		ctx.set_trailed(self.num_free, num_free);
		num_free <= 1
	}

	/// Helper function to construct the reason for propagation given the index
	/// of the variable in the list of variables to sum or the length of the
	/// list, if explaining the reification.
	fn reason<Ctx>(&self, data: usize) -> impl FnOnce(&mut Ctx, &mut Ctx::ReasonSink<'_>) + '_
	where
		Ctx: PropagationContext + ?Sized,
		IV: IntDecisionActions<Ctx>,
		BV: Clone + Into<Ctx::Atom> + 'static,
	{
		move |ctx, reason| {
			reason.extend(self.terms.iter().enumerate().filter_map(|(i, v)| {
				if data != i {
					Some(v.val_lit(ctx).unwrap())
				} else {
					None
				}
			}));
			if TypeId::of::<BV>() != TypeId::of::<True>() && data != self.terms.len() {
				reason.push(self.reification.clone().into());
			}
		}
	}
}

impl<OF, BV, IV, E> Propagator<E> for IntLinearNotEqValueImpl<OF, IV, BV>
where
	OF: OverflowMode,
	E: ReasoningEngine,
	E::Atom: BoolSolverActions<E> + From<bool>,
	IV: IntSolverActions<E>,
	BV: BoolSolverActions<E>,
{
	fn advise_of_bool_change(&mut self, ctx: &mut E::NotificationContext<'_>, _data: u64) -> bool {
		debug_assert_ne!(TypeId::of::<BV>(), TypeId::of::<True>());
		debug_assert_eq!(_data, self.terms.len() as u64);
		debug_assert!(self.reification.val(ctx).is_some());

		self.decrement_num_free(ctx)
	}

	fn advise_of_int_change(
		&mut self,
		ctx: &mut E::NotificationContext<'_>,
		_data: u64,
		_event: IntEvent,
		_: Option<IntVal>,
	) -> bool {
		debug_assert!(self.terms[_data as usize].val(ctx).is_some());
		debug_assert_eq!(_event, IntEvent::Fixed);
		self.decrement_num_free(ctx)
	}
	fn initialize(&mut self, ctx: &mut E::InitializationContext<'_>) {
		ctx.set_priority(PriorityLevel::High);
		for (i, v) in self.terms.iter().enumerate() {
			v.advise_when(ctx, IntPropCond::Fixed, i as u64);
		}
		self.reification
			.advise_when_fixed(ctx, self.terms.len() as u64);
	}

	#[tracing::instrument(
		name = "int_linear_not_eq_value",
		target = "solver",
		level = "trace",
		skip(self, ctx)
	)]
	fn propagate(&mut self, ctx: &mut E::PropagationContext<'_>) -> Result<(), E::Conflict> {
		let r_fixed = match self.reification.val(ctx) {
			Some(false) => return Ok(()),
			Some(true) => true,
			None => false,
		};

		let mut sum = OF::Accumulator::from(0);
		let mut unfixed = None;
		for (i, v) in self.terms.iter().enumerate() {
			if let Some(val) = v.val(ctx) {
				sum += val.into();
			} else if unfixed.is_some() {
				debug_assert!(false, "propagator shouldn't have been scheduled");
				return Ok(());
			} else {
				unfixed = Some((i, v));
			}
		}
		if let Some((i, v)) = unfixed {
			if !r_fixed {
				debug_assert!(false, "propagator shouldn't have been scheduled");
				return Ok(());
			}
			let val = self.violation - sum;
			if let Ok(val) = val.try_into() {
				v.remove_val(ctx, val, self.reason(i))?;
			}
			Ok(())
		} else if sum == self.violation {
			self.reification
				.fix(ctx, false, self.reason(self.terms.len()))
		} else {
			Ok(())
		}
	}
}

#[cfg(test)]
mod tests {
	use std::num::NonZero;

	use expect_test::expect;
	use tracing_test::traced_test;

	use crate::{
		constraints::int_linear::IntLinearNotEqValue,
		solver::{LiteralStrategy, Solver},
	};

	#[test]
	#[traced_test]
	fn test_linear_ne_sat() {
		let mut slv = Solver::default();
		let a = slv
			.new_int_decision(1..=2)
			.order_literals(LiteralStrategy::Eager)
			.direct_literals(LiteralStrategy::Eager)
			.view();
		let b = slv
			.new_int_decision(1..=2)
			.order_literals(LiteralStrategy::Eager)
			.direct_literals(LiteralStrategy::Eager)
			.view();
		let c = slv
			.new_int_decision(1..=2)
			.order_literals(LiteralStrategy::Eager)
			.direct_literals(LiteralStrategy::Eager)
			.view();

		IntLinearNotEqValue::post(&mut slv, vec![a * NonZero::new(2).unwrap(), b, c], 6);

		slv.expect_solutions(
			&[a, b, c],
			expect![[r#"
		1, 1, 1
		1, 1, 2
		1, 2, 1
		2, 1, 2
		2, 2, 1
		2, 2, 2"#]],
		);
	}
}
