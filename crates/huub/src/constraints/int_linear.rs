//! Structures and algorithms  for the integer linear constraint, including
//! `int_lin_eq`, `int_lin_le`, `int_lin_ne` and their reification. These
//! constraint enforce a condition on the sum of (linear transformations of)
//! integer decision variables.

use std::{any::TypeId, num::NonZero};

use itertools::{Either, Itertools};
use pindakaas::propositional_logic::Formula;

use crate::{
	DeepClone, IntVal,
	actions::{
		BoolAnalyzeActions, BoolInitActions, BoolInspectionActions, BoolPropagationActions,
		BoolSimplificationActions, DeferReasonActions, InitActions, IntAnalyzeActions,
		IntDecisionActions, IntEvent, IntInitActions, IntInspectionActions, IntPropCond,
		IntPropagationActions, IntSimplificationActions, PostingActions, PropagationActions,
		PropagationContext, ReasonActions, ReasoningContext, ReasoningEngine,
		SimplificationActions, Trailed, TrailingActions,
	},
	constraints::{
		BoolModelActions, BoolSolverActions, Constraint, IntModelActions, IntSolverActions,
		NO_REASON, Propagator, SimplificationStatus, reason_ty,
	},
	helpers::{
		overflow::{OverflowImpossible, OverflowMode, OverflowPossible},
		true_type::True,
	},
	lower::{LoweringContext, LoweringError},
	model::{self, expressions::proposition::PropositionConstraint},
	solver::{
		self, BoolView, Decision, IntLitMeaning, Polarity, queue::PriorityLevel,
		view::integer::IntView,
	},
	views::{LinearBoolView, LinearView},
};

/// A type with twice the bit width of [`IntVal`], allowing for large
/// intermediate value computation.
type DoubleIntVal = i128;

/// Representation of an integer equality constraint that cannot be unified.
///
/// This constraint enforces that two integer decisions take the same value.
#[derive(Clone, Debug, DeepClone, Eq, Hash, PartialEq)]
pub(crate) struct IntEq {
	/// The two integer decisions that must be equal.
	pub(crate) vars: [model::View<IntVal>; 2],
}

/// Representation of an integer linear constraint within a model.
///
/// This constraint enforces that a sum of (linear transformations of) integer
/// decision variables is less than, equal, or not equal to a constant value, or
/// the implication or reification or whether this is so.
#[derive(Clone, Debug, DeepClone, Eq, Hash, PartialEq)]
pub struct IntLinear<OF: OverflowMode> {
	/// The integer linear terms that are being summed.
	pub(crate) terms: Vec<model::View<IntVal>>,
	/// The operator that is used to compare the sum to the right-hand side.
	pub(crate) comparator: LinComparator,
	/// The constant right-hand side value.
	pub(crate) rhs: OF::Accumulator,
	/// Boolean decision variable that (half-)reifies the constraint, if any.
	pub(crate) reif: Option<Reification>,
}

/// Type alias for the non-reified version of the [`IntLinearLessEqBoundsImpl`]
/// propagator.
pub type IntLinearLessEqBounds<OV, IV> = IntLinearLessEqBoundsImpl<OV, IV, True>;

/// Bounds consistent propagator for the `int_lin_le` or `int_lin_le_imp`
/// constraint.
#[derive(Clone, Debug, DeepClone, Eq, Hash, PartialEq)]
pub struct IntLinearLessEqBoundsImpl<OV: OverflowMode, IV, BV> {
	/// Variables that are being summed
	terms: Vec<IV>,
	/// Maximum value of the sum can take
	max: OV::Accumulator,
	/// Reified variable, if any
	reification: BV,
}

/// Type alias for the reified version of the [`IntLinearLessEqBoundsImpl`]
/// propagator.
pub type IntLinearLessEqImpBounds<OV, IV, BV> = IntLinearLessEqBoundsImpl<OV, IV, BV>;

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

/// Possible operators that can be used for in a linear constraint.
#[derive(Clone, Copy, Debug, DeepClone, Eq, Hash, PartialEq)]
pub(crate) enum LinComparator {
	/// Sum is equal to the constant
	Equal,
	/// Sum is less than or equal to the constant
	LessEq,
	/// Sum is not equal to the constant
	NotEqual,
}

/// The result of normalizing the terms of an [`IntLinear`] constraint.
enum Normalization<OF: OverflowMode> {
	/// No assignment of the terms can satisfy the constraint.
	Inconsistent,
	/// The terms, whose offsets have been folded into the right-hand side value
	/// and whose coefficients have been divided by their greatest common
	/// divisor, together with that value.
	Normalized(Vec<solver::View<IntVal>>, OF::Accumulator),
	/// Every assignment of the terms satisfies the constraint.
	Tautology,
}

/// The result of normalizing the right-hand side value of a linear constraint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NormalizedRhs {
	/// No assignment of the terms can satisfy the constraint.
	Inconsistent,
	/// Every assignment of the terms satisfies the constraint.
	Tautology,
	/// The value that the divided terms are compared against.
	Value(DoubleIntVal),
}

/// Reification possibilities for a linear constraint.
#[derive(Clone, Copy, Debug, DeepClone, Eq, Hash, PartialEq)]
pub(crate) enum Reification {
	/// The constraint is half-reified by the given [`BoolDecision`].
	ImpliedBy(model::View<bool>),
	/// The constraint is reified by the given [`BoolDecision`].
	ReifiedBy(model::View<bool>),
}

/// The greatest common divisor of two values, computed using the Euclidean
/// algorithm.
///
/// The arguments are magnitudes, and `gcd(0, v)` is `v`, so the function can be
/// folded over a sequence of coefficients starting from zero.
fn gcd(mut a: u64, mut b: u64) -> u64 {
	while b != 0 {
		(a, b) = (b, a % b);
	}
	a
}

/// Fold the total offset of a linear constraint's terms into its right-hand
/// side value, and divide the result by the common divisor of its coefficients.
///
/// Once the offsets are gone the sum of the terms only ever takes multiples of
/// the divisor, which decides two of the three comparators outright when the
/// divisor does not divide the value: the equality cannot hold, and the
/// disequality cannot fail. Bounds propagation sees neither, because it only
/// compares the value against the interval that the terms span.
fn normalize_rhs(
	rhs: DoubleIntVal,
	offset: DoubleIntVal,
	divisor: IntVal,
	comparator: LinComparator,
) -> NormalizedRhs {
	let value = rhs - offset;
	if divisor <= 1 {
		return NormalizedRhs::Value(value);
	}
	let divisor = DoubleIntVal::from(divisor);
	if value.rem_euclid(divisor) != 0 {
		match comparator {
			LinComparator::Equal => return NormalizedRhs::Inconsistent,
			LinComparator::NotEqual => return NormalizedRhs::Tautology,
			// Rounding towards negative infinity is what `<=` needs, since
			// `g·k <= c` exactly when `k <= ⌊c/g⌋`. Matched exhaustively rather
			// than through a wildcard, because a comparator that rounded the
			// other way would need the ceiling and should not reach this
			// silently.
			LinComparator::LessEq => {}
		}
	}
	NormalizedRhs::Value(value.div_euclid(divisor))
}

impl<E> Constraint<E> for IntEq
where
	E: ReasoningEngine,
	for<'a> E::PropagationContext<'a>: SimplificationActions<Target = E>,
	model::View<IntVal>: IntModelActions<E>,
	model::View<bool>: BoolModelActions<E>,
{
	fn simplify(
		&mut self,
		ctx: &mut E::PropagationContext<'_>,
	) -> Result<SimplificationStatus, E::Conflict> {
		self.propagate(ctx)?;
		// Note that one variable might be fixed and not the other one. Gaps in
		// domains or linear view might require multiple rounds of propagation
		// to reach a fixpoint.
		if self.vars.iter().all(|v| v.val(ctx).is_some()) {
			Ok(SimplificationStatus::Subsumed)
		} else {
			Ok(SimplificationStatus::NoFixpoint)
		}
	}

	fn to_solver(&self, actions: &mut LoweringContext<'_>) -> Result<(), LoweringError> {
		let lin = IntLinear::<OverflowPossible> {
			terms: vec![self.vars[0], -self.vars[1]],
			comparator: LinComparator::Equal,
			rhs: 0,
			reif: None,
		};
		<_ as Constraint<E>>::to_solver(&lin, actions)
	}
}

impl<E> Propagator<E> for IntEq
where
	E: ReasoningEngine,
	model::View<IntVal>: IntSolverActions<E>,
{
	fn initialize(&mut self, ctx: &mut E::InitializationContext<'_>) {
		ctx.set_priority(PriorityLevel::Highest);

		for iv in self.vars {
			iv.enqueue_when(ctx, IntPropCond::Bounds);
		}
	}

	fn propagate(&mut self, ctx: &mut E::PropagationContext<'_>) -> Result<(), E::Conflict> {
		// Channel bounds of self.vars[0] to self.vars[1]
		self.vars[0].tighten_min(ctx, self.vars[1].min(ctx), |ctx, reason| {
			reason.push(self.vars[1].min_lit(ctx));
		})?;
		self.vars[0].tighten_max(ctx, self.vars[1].max(ctx), |ctx, reason| {
			reason.push(self.vars[1].max_lit(ctx));
		})?;

		// Channel bounds of self.vars[1] to self.vars[0]
		self.vars[1].tighten_min(ctx, self.vars[0].min(ctx), |ctx, reason| {
			reason.push(self.vars[0].min_lit(ctx));
		})?;
		self.vars[1].tighten_max(ctx, self.vars[0].max(ctx), |ctx, reason| {
			reason.push(self.vars[0].max_lit(ctx));
		})?;
		Ok(())
	}
}

impl<OF: OverflowMode> IntLinear<OF> {
	/// Internal method to negate the linear constraint.
	fn negate<Ctx>(self, ctx: &mut Ctx) -> Result<Self, Ctx::Conflict>
	where
		Ctx: PropagationContext + ?Sized,
		model::View<IntVal>: IntPropagationActions<Ctx>,
	{
		Ok(match self.comparator {
			LinComparator::Equal => Self {
				comparator: LinComparator::NotEqual,
				..self
			},
			LinComparator::LessEq => Self {
				terms: self
					.terms
					.into_iter()
					.map(|v| v.bounding_neg(ctx))
					.try_collect()?,
				rhs: -self.rhs - 1.into(),
				..self
			},
			LinComparator::NotEqual => Self {
				comparator: LinComparator::Equal,
				..self
			},
		})
	}

	/// Move the constant part of every term into the right-hand side value, and
	/// divide the coefficients that remain by their greatest common divisor.
	///
	/// The coefficients that reach lowering are not the ones that
	/// simplification normalized. A two-valued decision becomes a scaled
	/// Boolean view, and unification can turn an integer decision into a
	/// scaled view of another decision, so view extraction manufactures offsets
	/// and common divisors that the model never saw. Anything that reasons
	/// about coefficients therefore has to establish the invariant here rather
	/// than rely on simplification.
	///
	/// Bounds propagation is indifferent to the offsets, since one shifts a
	/// view's bounds consistently, but everything that compares or groups terms
	/// depends on them being gone: two views over the same decision only look
	/// alike once their constant parts have been accounted for.
	fn normalize(
		&self,
		slv: &LoweringContext<'_>,
		terms: Vec<solver::View<IntVal>>,
	) -> Normalization<OF> {
		let term_offset = |t: &solver::View<IntVal>| match t.0 {
			IntView::Const(val) => val,
			IntView::Linear(lin) => lin.offset,
			IntView::Bool(lin) => lin.offset,
		};

		let mut offset: DoubleIntVal = 0;
		let mut divisor = 0;
		for t in &terms {
			offset += DoubleIntVal::from(term_offset(t));
			// The running divisor never grows, so a single unit coefficient
			// settles it for the whole constraint, which is the common case by a
			// wide margin.
			if divisor != 1 {
				let scale = match t.0 {
					IntView::Const(_) => continue,
					IntView::Linear(lin) => lin.scale,
					IntView::Bool(lin) => lin.scale,
				};
				divisor = gcd(divisor, scale.get().unsigned_abs());
			}
		}

		// A divisor that is not representable as a coefficient cannot be divided
		// out, but the offsets can still be folded. The divisor is still zero
		// when no term carries a coefficient at all, which dividing by would be
		// a panic rather than a no-op.
		let divisor = IntVal::try_from(divisor).unwrap_or(1).max(1);
		if offset == 0 && divisor <= 1 {
			return Normalization::Normalized(terms, self.rhs);
		}

		let value = match normalize_rhs(self.rhs.into(), offset, divisor, self.comparator) {
			NormalizedRhs::Inconsistent => return Normalization::Inconsistent,
			NormalizedRhs::Tautology => return Normalization::Tautology,
			NormalizedRhs::Value(value) => value,
		};
		let Ok(value) = IntVal::try_from(value) else {
			return Normalization::Normalized(terms, self.rhs);
		};

		let wide_divisor = DoubleIntVal::from(divisor);
		let mut normalized = Vec::with_capacity(terms.len());
		for t in &terms {
			// Taking the constant part out of a term shifts its bounds, so a
			// range that was representable need not stay so. Dividing only ever
			// shrinks them, and the division is exact because the bound less the
			// offset is a coefficient times a value of the decision.
			let shift = DoubleIntVal::from(term_offset(t));
			let (min, max) = t.bounds(slv);
			let min = (DoubleIntVal::from(min) - shift).div_euclid(wide_divisor);
			let max = (DoubleIntVal::from(max) - shift).div_euclid(wide_divisor);
			if IntVal::try_from(min).is_err() || IntVal::try_from(max).is_err() {
				return Normalization::Normalized(terms, self.rhs);
			}

			normalized.push(solver::View(match t.0 {
				// The value of a constant term has been folded into the
				// right-hand side value already.
				IntView::Const(_) => IntView::Const(0),
				IntView::Linear(lin) => IntView::Linear(LinearView::new(
					NonZero::new(lin.scale.get() / divisor).unwrap(),
					0,
					lin.var,
				)),
				IntView::Bool(lin) => IntView::Bool(LinearBoolView::new(
					NonZero::new(lin.scale.get() / divisor).unwrap(),
					0,
					lin.var,
				)),
			}));
		}

		// Folding the offsets into the right-hand side value moves value out of
		// the terms, so the sum of the normalized terms is not covered by the
		// overflow check that chose `OF` for this constraint.
		if !OF::HANDLE_OVERFLOW && IntLinear::<OverflowPossible>::can_overflow(slv, &normalized) {
			return Normalization::Normalized(terms, self.rhs);
		}
		Normalization::Normalized(normalized, OF::Accumulator::from(value))
	}
}

impl IntLinear<OverflowPossible> {
	/// Returns whether the given terms that are summed in integer linear
	/// expressions can overflow.
	///
	/// Note that the order of the terms matters. If the terms are reordered,
	/// then the result of this method may change.
	pub(crate) fn can_overflow<Ctx, IV>(ctx: &Ctx, terms: &[IV]) -> bool
	where
		Ctx: ReasoningContext + ?Sized,
		IV: IntInspectionActions<Ctx>,
	{
		let mut acc_min: IntVal = 0;
		let mut acc_max: IntVal = 0;
		for iv in terms {
			let (lb, ub) = iv.bounds(ctx);
			if let Some(min) = acc_min.checked_sub(lb) {
				acc_min = min;
			} else {
				return true;
			}
			if let Some(max) = acc_max.checked_add(ub) {
				acc_max = max;
			} else {
				return true;
			}
		}
		false
	}
}

impl<E, OF> Constraint<E> for IntLinear<OF>
where
	E: ReasoningEngine,
	for<'a> E::PropagationContext<'a>: SimplificationActions<Target = E>,
	model::View<IntVal>: IntModelActions<E>,
	model::View<bool>: BoolModelActions<E>,
	OF: OverflowMode,
{
	fn analyze(&self, ctx: &mut E::InitializationContext<'_>) {
		match self.reif {
			// A half-reified constraint is vacuously satisfied when the
			// implication literal is false.
			Some(Reification::ImpliedBy(r)) => r.polarity(ctx, Polarity::Negative),
			// For an `int_lin_le` constraint (sum <= rhs), making each term
			// smaller makes the constraint easier to satisfy.
			None if self.comparator == LinComparator::LessEq => {
				for t in &self.terms {
					t.polarity(ctx, Polarity::Negative);
				}
			}
			_ => {}
		}
	}

	fn simplify(
		&mut self,
		ctx: &mut E::PropagationContext<'_>,
	) -> Result<SimplificationStatus, E::Conflict> {
		// If the reification of the constraint is known, simplify to
		// non-reified version
		if let Some(Reification::ImpliedBy(r) | Reification::ReifiedBy(r)) = self.reif {
			match r.val(ctx) {
				Some(true) => {
					let mut lin = self.clone();
					lin.reif = None;
					ctx.post_constraint(lin);
					return Ok(SimplificationStatus::Subsumed);
				}
				Some(false) => {
					if matches!(self.reif.unwrap(), Reification::ReifiedBy(_)) {
						let mut lin = self.clone().negate(ctx)?;
						lin.reif = None;
						ctx.post_constraint(lin);
					}
					return Ok(SimplificationStatus::Subsumed);
				}
				None => {}
			}
		}

		// Filter known values from the terms
		let (vals, terms): (Vec<_>, _) =
			self.terms.iter().partition_map(|&var| match var.val(ctx) {
				Some(val) => Either::Left(val),
				None => Either::Right(var),
			});
		self.terms = terms;
		self.rhs -= vals.into_iter().map(OF::Accumulator::from).sum();

		// Perform single-term domain changes and any possible unification
		match *self.terms.as_slice() {
			[var] if self.reif.is_none() => {
				match (self.comparator, self.rhs.try_into()) {
					(LinComparator::Equal, Ok(rhs)) => var.fix(ctx, rhs, NO_REASON)?,
					(LinComparator::Equal, Err(_)) => {
						return Err(ctx.declare_conflict(NO_REASON));
					}
					(LinComparator::LessEq, Ok(rhs)) => {
						var.tighten_max(ctx, rhs, NO_REASON)?;
					}
					(LinComparator::LessEq, Err(_)) if self.rhs < IntVal::MIN.into() => {
						return Err(ctx.declare_conflict(NO_REASON));
					}
					(LinComparator::LessEq, Err(_)) => {
						debug_assert!(self.rhs > IntVal::MAX.into());
					}
					(LinComparator::NotEqual, Ok(rhs)) => {
						var.remove_val(ctx, rhs, NO_REASON)?;
					}
					(LinComparator::NotEqual, Err(_)) => {}
				}
				return Ok(SimplificationStatus::Subsumed);
			}
			[var] => {
				let lit = match (self.comparator, self.rhs.try_into()) {
					(LinComparator::Equal, Ok(rhs)) => var.eq(rhs),
					(LinComparator::Equal, Err(_)) => false.into(),
					(LinComparator::LessEq, Ok(rhs)) => var.leq(rhs),
					(LinComparator::LessEq, Err(_)) if self.rhs < IntVal::MIN.into() => {
						false.into()
					}
					(LinComparator::LessEq, Err(_)) => {
						debug_assert!(self.rhs > IntVal::MAX.into());
						true.into()
					}
					(LinComparator::NotEqual, Ok(rhs)) => var.ne(rhs),
					(LinComparator::NotEqual, Err(_)) => false.into(),
				};
				match self.reif.unwrap() {
					Reification::ImpliedBy(r) => {
						let _ = ctx.post_constraint(PropositionConstraint(Formula::Implies(
							Box::new(r.into()),
							Box::new(lit.into()),
						)));
					}
					Reification::ReifiedBy(r) => r.unify(ctx, lit)?,
				}
				return Ok(SimplificationStatus::Subsumed);
			}
			[a, b] if self.comparator == LinComparator::Equal && self.reif.is_none() => {
				match self.rhs.try_into() {
					Ok(rhs) => {
						let b = b.bounding_neg(ctx)?.bounding_add(ctx, rhs)?;
						a.unify(ctx, b)?;
					}
					Err(_) => {
						// TODO: might be incorrect
						return Err(ctx.declare_conflict(NO_REASON));
					}
				}
				return Ok(SimplificationStatus::Subsumed);
			}
			_ => {}
		}

		// Collect variable bounds and create their sums
		let lb = self.terms.iter().map(|v| v.min(ctx)).collect_vec();
		let ub = self.terms.iter().map(|v| v.max(ctx)).collect_vec();

		let lb_sum: OF::Accumulator = lb.iter().copied().map(OF::Accumulator::from).sum();
		let ub_sum: OF::Accumulator = ub.iter().copied().map(OF::Accumulator::from).sum();

		// Check if the constraint is already known to be true or false
		let known_result = match self.comparator {
			LinComparator::Equal if lb_sum > self.rhs || ub_sum < self.rhs => Some(false),
			LinComparator::Equal if lb_sum == ub_sum => {
				debug_assert_eq!(lb_sum, self.rhs);
				Some(true)
			}
			LinComparator::LessEq if ub_sum <= self.rhs => Some(true),
			LinComparator::LessEq if lb_sum > self.rhs => Some(false),
			LinComparator::NotEqual if lb_sum > self.rhs || ub_sum < self.rhs => Some(true),
			LinComparator::NotEqual if lb_sum == ub_sum => {
				debug_assert_eq!(lb_sum, self.rhs);
				Some(false)
			}
			_ => None,
		};
		let fail_reason = reason_ty::<E::PropagationContext<'_>, _>(|ctx, reason| {
			reason.extend(self.terms.iter().map(|v| match self.comparator {
				LinComparator::Equal if lb_sum > self.rhs => v.min_lit(ctx),
				LinComparator::Equal if ub_sum < self.rhs => v.max_lit(ctx),
				LinComparator::LessEq => v.min_lit(ctx),
				LinComparator::NotEqual => v.val_lit(ctx).unwrap(),
				_ => unreachable!(),
			}));
		});

		if let Some(satisfied) = known_result {
			return match self.reif {
				Some(Reification::ImpliedBy(r)) => {
					if !satisfied {
						r.fix(ctx, false, fail_reason)?;
					}
					Ok(SimplificationStatus::Subsumed)
				}
				Some(Reification::ReifiedBy(r)) if satisfied => {
					r.require(ctx, |ctx, reason| {
						reason.extend(self.terms.iter().flat_map(|v| match self.comparator {
							LinComparator::NotEqual if lb_sum > self.rhs => {
								vec![v.min_lit(ctx)]
							}
							LinComparator::NotEqual if ub_sum < self.rhs => {
								vec![v.max_lit(ctx)]
							}
							LinComparator::LessEq => vec![v.max_lit(ctx)],
							LinComparator::NotEqual => {
								vec![v.min_lit(ctx), v.max_lit(ctx)]
							}
							_ => unreachable!(),
						}));
					})?;
					Ok(SimplificationStatus::Subsumed)
				}
				Some(Reification::ReifiedBy(r)) => {
					debug_assert!(!satisfied);
					r.fix(ctx, false, fail_reason)?;
					Ok(SimplificationStatus::Subsumed)
				}
				None if !satisfied => Err(ctx.declare_conflict(fail_reason)),
				None => Ok(SimplificationStatus::Subsumed),
			};
		} else if self.comparator == LinComparator::NotEqual {
			// No further bounds propagation possible
			return Ok(SimplificationStatus::NoFixpoint);
		}

		// The difference between the right-hand-side value and the sum of the
		// lower bounds. The current lower bound plus this difference is an
		// upper bound for each variable.
		let lb_diff = self.rhs - lb_sum;
		// Propagate the upper bounds of the variables
		for (i, v) in self.terms.iter().enumerate() {
			let lb_i = lb[i].into();
			let new_ub = lb_diff + lb_i;
			let reason = reason_ty::<E::PropagationContext<'_>, _>(|ctx, reason| {
				reason.extend(
					self.terms
						.iter()
						.enumerate()
						.filter(|&(j, _)| j != i)
						.map(|(_, w)| w.min_lit(ctx)),
				);
			});
			if let Some(Reification::ReifiedBy(r) | Reification::ImpliedBy(r)) = self.reif {
				if lb_i > new_ub {
					r.fix(ctx, false, reason)?;
					return Ok(SimplificationStatus::Subsumed);
				}
			} else {
				match new_ub.try_into() {
					Ok(new_ub) => v.tighten_max(ctx, new_ub, reason)?,
					Err(_) if new_ub < IntVal::MIN.into() => {
						return Err(ctx.declare_conflict(NO_REASON));
					}
					Err(_) => {
						debug_assert!(new_ub > IntVal::MAX.into());
					}
				}
			}
		}

		// For equality constraints, propagate the lower bounds of the variables
		if self.comparator == LinComparator::Equal {
			if lb_sum == ub_sum {
				assert_eq!(lb_sum, self.rhs);
				return Ok(SimplificationStatus::Subsumed);
			}

			// The amount the sum of the upper bounds exceeds the
			// right-hand-side value (negated). Used to propagate lower
			// bounds of each variable.
			let ub_diff = self.rhs - ub_sum;
			for (i, v) in self.terms.iter().enumerate() {
				let ub_i = ub[i].into();
				let new_lb = ub_diff + ub_i;
				let reason = reason_ty::<E::PropagationContext<'_>, _>(|ctx, reason| {
					reason.extend(
						self.terms
							.iter()
							.enumerate()
							.filter(|&(j, _)| j != i)
							.map(|(_, &w)| w.max_lit(ctx)),
					);
				});
				if let Some(Reification::ReifiedBy(r) | Reification::ImpliedBy(r)) = self.reif {
					if ub_i < new_lb {
						r.fix(ctx, false, reason)?;
						return Ok(SimplificationStatus::Subsumed);
					}
				} else {
					match new_lb.try_into() {
						Ok(new_lb) => v.tighten_min(ctx, new_lb, reason)?,
						Err(_) if new_lb > IntVal::MAX.into() => {
							return Err(ctx.declare_conflict(NO_REASON));
						}
						Err(_) => {
							debug_assert!(new_lb < IntVal::MAX.into());
						}
					}
				}

				// We create a negated view in [`Self::to_solver`], ensure that
				// it is correctly bounded.
				let _ = v.bounding_neg(ctx)?;
			}
		}
		Ok(SimplificationStatus::NoFixpoint)
	}

	fn to_solver(&self, slv: &mut LoweringContext<'_>) -> Result<(), LoweringError> {
		use Reification::*;

		// Linear constraints should otherwise have been simplified.
		debug_assert!(
			self.terms.len() > 1,
			"`IntLinear` must have at least two terms"
		);

		let terms = self.terms.iter().map(|&v| slv.solver_view(v)).collect_vec();
		let r = self.reif.as_ref().map(|&r| {
			slv.solver_view(match r {
				ImpliedBy(r) | ReifiedBy(r) => r,
			})
		});
		let full_reif = matches!(self.reif, Some(ReifiedBy(_)));

		// Fold the term offsets into the right-hand side value and divide out any
		// common divisor that view extraction introduced, before anything
		// inspects the coefficients.
		let (terms, rhs) = match self.normalize(slv, terms) {
			Normalization::Normalized(terms, rhs) => (terms, rhs),
			Normalization::Inconsistent => {
				return match r {
					Some(r) => slv.add_clause([!r]),
					None => Err(slv.declare_conflict(NO_REASON).into()),
				};
			}
			Normalization::Tautology => {
				return match r {
					Some(r) if full_reif => slv.add_clause([r]),
					_ => Ok(()),
				};
			}
		};

		let negate_terms = |terms: &[solver::View<IntVal>]| terms.iter().map(|&v| -v).collect_vec();

		match (self.comparator, r) {
			(LinComparator::Equal, None) => {
				// coeffs * vars >= c <=> -coeffs * vars <= -c
				IntLinearLessEqBounds::post(slv, negate_terms(&terms), -rhs);
				// coeffs * vars <= c
				IntLinearLessEqBounds::post(slv, terms.clone(), rhs);
			}
			(LinComparator::Equal, Some(r)) => {
				if full_reif {
					IntLinearNotEqImpValue::<_, _, Decision<bool>>::post(
						slv,
						terms.clone(),
						rhs,
						!r,
					);
				}
				IntLinearLessEqImpBounds::<_, _, Decision<bool>>::post(
					slv,
					negate_terms(&terms),
					-rhs,
					r,
				);
				IntLinearLessEqImpBounds::<_, _, Decision<bool>>::post(slv, terms, rhs, r);
			}
			(LinComparator::LessEq, None) => {
				IntLinearLessEqBounds::post(slv, terms, rhs);
			}
			(LinComparator::LessEq, Some(r)) => {
				if full_reif {
					IntLinearLessEqImpBounds::<_, _, Decision<bool>>::post(
						slv,
						negate_terms(&terms),
						-(rhs + 1.into()),
						!r,
					);
				}
				IntLinearLessEqImpBounds::<_, _, Decision<bool>>::post(slv, terms, rhs, r);
			}
			(LinComparator::NotEqual, None) => {
				IntLinearNotEqValue::post(slv, terms, rhs);
			}
			(LinComparator::NotEqual, Some(r)) => {
				if full_reif {
					IntLinearLessEqImpBounds::<_, _, Decision<bool>>::post(
						slv,
						terms.clone(),
						rhs,
						!r,
					);
					IntLinearLessEqImpBounds::<_, _, Decision<bool>>::post(
						slv,
						negate_terms(&terms),
						-rhs,
						!r,
					);
				}
				IntLinearNotEqImpValue::<_, _, Decision<bool>>::post(slv, terms, rhs, r);
			}
		}
		Ok(())
	}
}

impl<E, OF> Propagator<E> for IntLinear<OF>
where
	E: ReasoningEngine,
	model::View<IntVal>: IntSolverActions<E>,
	model::View<bool>: BoolSolverActions<E>,
	OF: OverflowMode,
{
	fn initialize(&mut self, ctx: &mut E::InitializationContext<'_>) {
		for &iv in &self.terms {
			iv.enqueue_when(ctx, IntPropCond::Bounds);
		}
		if let Some(Reification::ImpliedBy(r) | Reification::ReifiedBy(r)) = self.reif {
			r.enqueue_when_fixed(ctx);
		}
	}

	fn propagate(&mut self, _: &mut E::PropagationContext<'_>) -> Result<(), E::Conflict> {
		unreachable!()
	}
}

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
		let mut max = max.into();
		let vars: Vec<solver::View<IntVal>> = vars
			.into_iter()
			.filter(|v| {
				if let Some(c) = v.val(solver) {
					max -= DoubleIntVal::from(c);
					false
				} else {
					true
				}
			})
			.collect();
		assert!(
			!vars.is_empty(),
			"`IntLinearLessEqBounds::post` must be given at least one term"
		);

		solver.add_propagator(Box::new(Self {
			terms: vars.clone(),
			max,
			reification: True,
		}));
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

		// propagate the upper bound of the variables
		for (j, v) in self.terms.iter().enumerate() {
			let ub = (self.max - lb_sum) + v.min(ctx).into();
			match ub.try_into() {
				Ok(ub) => v.tighten_max(ctx, ub, |_, rsn| rsn.defer(j as u64))?,
				Err(_) if ub < IntVal::MIN.into() => v
					.lit(ctx, IntLitMeaning::Less(IntVal::MIN))
					.require(ctx, |_, rsn| rsn.defer(j as u64))?,
				Err(_) => {
					debug_assert!(ub > v.max(ctx).into());
				}
			}
		}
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
		let mut max = max.into();
		let reification = match reification.0 {
			BoolView::Lit(r) => r,
			BoolView::Const(true) => {
				return IntLinearLessEqBounds::post(solver, vars, max);
			}
			BoolView::Const(false) => return,
		};
		let vars: Vec<_> = vars
			.into_iter()
			.filter(|v| {
				if let Some(c) = v.val(solver) {
					max -= DoubleIntVal::from(c);
					false
				} else {
					true
				}
			})
			.collect();
		assert!(
			!vars.is_empty(),
			"`IntLinearLessEqImpBounds::post` must be given at least one term"
		);

		solver.add_propagator(Box::new(Self {
			terms: vars.clone(),
			max,
			reification,
		}));
	}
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
		IntVal,
		constraints::int_linear::{
			DoubleIntVal, IntLinearLessEqBounds, IntLinearNotEqValue, LinComparator, NormalizedRhs,
			gcd, normalize_rhs,
		},
		model::{Model, view::View},
		solver::{LiteralStrategy, Solver},
	};

	#[test]
	fn double_int_val() {
		assert_eq!(size_of::<DoubleIntVal>(), 2 * size_of::<IntVal>());
	}

	#[test]
	fn test_constraint_rewriting() {
		// Regression test for GitHub issue 233, where a `int_lin_le_reif` known
		// to be false was rewritten incorrectly. It allowed `a` to be 2.
		let mut prb = Model::default();
		let a = prb.new_int_decision(1..=2);
		let r: View<bool> = false.into();

		prb.linear(-a).le(-2).reified_by(r).post().unwrap();

		prb.expect_solutions(&[a], expect![[r#"1"#]]);
	}

	#[test]
	fn test_gcd() {
		assert_eq!(gcd(0, 0), 0);
		// Zero is the identity, so that the function can be folded from zero.
		assert_eq!(gcd(0, 7), 7);
		assert_eq!(gcd(7, 0), 7);
		assert_eq!(gcd(12, 18), 6);
		assert_eq!(gcd(18, 12), 6);
		assert_eq!(gcd(7, 13), 1);
		// The magnitude of `IntVal::MIN` is not representable as an `IntVal`.
		assert_eq!(gcd(IntVal::MIN.unsigned_abs(), 0), 1 << 63);
	}

	#[test]
	#[traced_test]
	fn test_linear_eq_indivisible() {
		// The sum of the terms steps by two, so it can never equal three. Note
		// that the bounds of the terms do not reveal this.
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();

		prb.linear(a * 2 + b * 2 + c * 2).eq(3).post().unwrap();

		let res: Result<(Solver, _), _> = prb.lower().to_solver();
		assert!(res.is_err());
	}

	#[test]
	#[traced_test]
	fn test_linear_eq_indivisible_reified() {
		// A reification of the same constraint must be false, and must leave the
		// terms themselves unconstrained.
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();
		let r = prb.new_bool_decision();

		prb.linear(a * 2 + b * 2 + c * 2)
			.eq(3)
			.reified_by(r)
			.post()
			.unwrap();

		prb.expect_solutions(
			&[a, b, c, r],
			expect![[r#"
    false, false, false, false
    false, false, true, false
    false, true, false, false
    false, true, true, false
    true, false, false, false
    true, false, true, false
    true, true, false, false
    true, true, true, false"#]],
		);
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
	fn test_linear_ge_unsat() {
		let mut prb = Model::default();
		let a = prb.new_int_decision(1..=2);
		let b = prb.new_int_decision(1..=2);
		let c = prb.new_int_decision(1..=2);

		assert!(prb.linear(a * 2 + b + c).ge(10).post().is_err());
	}

	#[test]
	#[traced_test]
	fn test_linear_le_common_divisor() {
		// Dividing by two rounds the bound down to `a + b + c <= 2`, which forbids
		// exactly the assignment that makes the original sum six.
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();

		prb.linear(a * 2 + b * 2 + c * 2).le(5).post().unwrap();

		prb.expect_solutions(
			&[a, b, c],
			expect![[r#"
    false, false, false
    false, false, true
    false, true, false
    false, true, true
    true, false, false
    true, false, true
    true, true, false"#]],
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

	#[test]
	#[traced_test]
	fn test_linear_le_unsat() {
		let mut prb = Model::default();
		let a = prb.new_int_decision(1..=4);
		let b = prb.new_int_decision(1..=4);
		let c = prb.new_int_decision(1..=4);

		assert!(prb.linear(a * 2 + b + c).le(3).post().is_err());
	}

	#[test]
	#[traced_test]
	fn test_linear_ne_indivisible() {
		// The sum can never equal three, so the constraint holds vacuously.
		let mut prb = Model::default();
		let a = prb.new_bool_decision();
		let b = prb.new_bool_decision();
		let c = prb.new_bool_decision();

		prb.linear(a * 2 + b * 2 + c * 2).ne(3).post().unwrap();

		prb.expect_solutions(
			&[a, b, c],
			expect![[r#"
    false, false, false
    false, false, true
    false, true, false
    false, true, true
    true, false, false
    true, false, true
    true, true, false
    true, true, true"#]],
		);
	}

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

	#[test]
	fn test_normalize_rhs() {
		use LinComparator::{Equal, LessEq, NotEqual};

		// `3(x + 1) + 6y ⋈ 20`: the terms carry a total offset of three and a
		// common divisor of three, leaving `c = 17`. The offset has to reach the
		// right-hand side before the divisibility is read off it — on the
		// coefficients alone `20 mod 3 = 2` would give the right answer here for
		// the wrong reason.
		assert_eq!(normalize_rhs(20, 3, 3, Equal), NormalizedRhs::Inconsistent);
		assert_eq!(normalize_rhs(20, 3, 3, NotEqual), NormalizedRhs::Tautology);
		// `⌊17/3⌋ = 5`.
		assert_eq!(normalize_rhs(20, 3, 3, LessEq), NormalizedRhs::Value(5));

		// `21 − 3 = 18` is a multiple of three, so every comparator divides
		// exactly and none of them is decided.
		for cmp in [Equal, LessEq, NotEqual] {
			assert_eq!(normalize_rhs(21, 3, 3, cmp), NormalizedRhs::Value(6));
		}

		// A unit divisor folds the offset and divides by nothing, which is the
		// common case.
		for cmp in [Equal, LessEq, NotEqual] {
			assert_eq!(normalize_rhs(20, 3, 1, cmp), NormalizedRhs::Value(17));
			assert_eq!(normalize_rhs(20, 0, 1, cmp), NormalizedRhs::Value(20));
		}

		// The division rounds towards negative infinity rather than towards
		// zero, which is what `<=` needs.
		assert_eq!(normalize_rhs(0, 1, 3, LessEq), NormalizedRhs::Value(-1));
		assert_eq!(normalize_rhs(-8, 0, 3, LessEq), NormalizedRhs::Value(-3));
		assert_eq!(normalize_rhs(0, 1, 3, Equal), NormalizedRhs::Inconsistent);
	}

	#[test]
	#[traced_test]
	fn test_offsets_fold_into_the_rhs() {
		// `x + (y + 3) <= 5`, that is `x + y <= 2`.
		//
		// The fold cannot be observed from outside: an offset shifts a view's
		// bounds consistently, so the propagator accepts the same assignments
		// either way. This pins the equivalence, and [`test_normalize_rhs`] pins
		// the arithmetic that the fold actually performs.
		let mut prb = Model::default();
		let x = prb.new_int_decision(0..=5);
		let y = prb.new_int_decision(0..=5);

		prb.linear(x + (y + 3)).le(5).post().unwrap();

		prb.expect_solutions(
			&[x, y],
			expect![[r#"
    0, 0
    0, 1
    0, 2
    1, 0
    1, 1
    2, 0"#]],
		);
	}

	#[test]
	#[traced_test]
	fn test_reified_linear_ge_sat() {
		let mut prb = Model::default();
		let r = prb.new_bool_decision();
		let a = prb.new_int_decision(1..=2);
		let b = prb.new_int_decision(1..=2);
		let c = prb.new_int_decision(1..=2);

		prb.linear(a * 2 + b + c)
			.ge(7)
			.implied_by(r)
			.post()
			.unwrap();

		let (mut slv, map): (Solver, _) = prb.lower().to_solver().unwrap();
		let a = map.get_any(&mut slv, a.into());
		let b = map.get_any(&mut slv, b.into());
		let c = map.get_any(&mut slv, c.into());
		let r = map.get_any(&mut slv, r.into());
		slv.expect_solutions(
			&[r, a, b, c],
			expect![[r#"
		false, 1, 1, 1
		false, 1, 1, 2
		false, 1, 2, 1
		false, 1, 2, 2
		false, 2, 1, 1
		false, 2, 1, 2
		false, 2, 2, 1
		false, 2, 2, 2
		true, 2, 1, 2
		true, 2, 2, 1
		true, 2, 2, 2"#]],
		);
	}

	#[test]
	#[traced_test]
	fn test_reified_linear_le_sat() {
		let mut prb = Model::default();
		let r = prb.new_bool_decision();
		let a = prb.new_int_decision(1..=2);
		let b = prb.new_int_decision(1..=2);
		let c = prb.new_int_decision(1..=2);

		prb.linear(a * 2 + b + c)
			.le(5)
			.implied_by(r)
			.post()
			.unwrap();

		let (mut slv, map): (Solver, _) = prb.lower().to_solver().unwrap();
		let a = map.get_any(&mut slv, a.into());
		let b = map.get_any(&mut slv, b.into());
		let c = map.get_any(&mut slv, c.into());
		let r = map.get_any(&mut slv, r.into());
		slv.expect_solutions(
			&[r, a, b, c],
			expect![[r#"
		false, 1, 1, 1
		false, 1, 1, 2
		false, 1, 2, 1
		false, 1, 2, 2
		false, 2, 1, 1
		false, 2, 1, 2
		false, 2, 2, 1
		false, 2, 2, 2
		true, 1, 1, 1
		true, 1, 1, 2
		true, 1, 2, 1"#]],
		);
	}

	#[test]
	#[traced_test]
	fn test_reified_linear_ne_sat() {
		let mut prb = Model::default();
		let r = prb.new_bool_decision();
		let a = prb.new_int_decision(1..=2);
		let b = prb.new_int_decision(1..=2);
		let c = prb.new_int_decision(1..=2);

		prb.linear(a * 2 + b + c)
			.ne(6)
			.implied_by(r)
			.post()
			.unwrap();

		let (mut slv, map): (Solver, _) = prb.lower().to_solver().unwrap();
		let a = map.get_any(&mut slv, a.into());
		let b = map.get_any(&mut slv, b.into());
		let c = map.get_any(&mut slv, c.into());
		let r = map.get_any(&mut slv, r.into());
		slv.expect_solutions(
			&[r, a, b, c],
			expect![[r#"
		false, 1, 1, 1
		false, 1, 1, 2
		false, 1, 2, 1
		false, 1, 2, 2
		false, 2, 1, 1
		false, 2, 1, 2
		false, 2, 2, 1
		false, 2, 2, 2
		true, 1, 1, 1
		true, 1, 1, 2
		true, 1, 2, 1
		true, 2, 1, 2
		true, 2, 2, 1
		true, 2, 2, 2"#]],
		);
	}
}
