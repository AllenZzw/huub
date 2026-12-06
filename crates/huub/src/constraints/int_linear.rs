//! Structures and algorithms for the integer linear constraint, including
//! `int_lin_eq`, `int_lin_le`, `int_lin_ne`, and their reification. These
//! constraints enforce a condition on the sum of (linear transformations of)
//! integer decision variables.
//!
//! The module follows the lowering of one constraint, one submodule per step:
//!
//! 1. This file holds the [`IntLinear`] model constraint and its normalisation:
//!    offsets folded into the right-hand side, fixed terms dropped, a common
//!    divisor taken out.
//! 2. `collect` gathers the terms that share a coefficient into sum decisions,
//!    each defined by its own equality.
//! 3. `split` cuts a long residual row into a chain of exact partial sums. It
//!    runs after gathering and before the shape dispatch by default, so every
//!    piece is then encoded or propagated like any other row. When the
//!    fallback-only mode is selected, it runs only after the row's encoder and
//!    the pseudo-Boolean engine have declined it.
//! 4. `shape` reads the shape of each residual row and dispatches it: the two
//!    special equalities in `unique` (the two-term row with one solution per
//!    value) and `injective` (the three-term row that packs two decisions into
//!    one), the all-Boolean shapes that `encode` states as clauses, the count
//!    of literals into a decision, and everything else.
//! 5. The propagators the rest lowers to each live in a private submodule and
//!    are re-exported here: [`IntLinearLessEqBounds`] (bounds consistency for
//!    `≤`), [`IntLinearLessEqSlack`] (the same inference, scheduled by the
//!    slack of the constraint), [`IntLinearNotEqValue`] (value consistency for
//!    `≠`), together with their reified variants, [`IntLinearInjectiveBounds`]
//!    and [`IntLinearInjectiveDomain`] for the injective row, and the
//!    crate-private `PseudoBooleanEngine`, the one propagator that holds every
//!    plain Boolean row the lowering is configured to give it (`pb`).
//!
//! `census` is instrumentation that records which arm each row took.

pub(crate) mod census;
mod collect;
pub(crate) mod encode;
mod injective;
mod le_bounds;
mod le_slack;
mod ne_value;
mod pb;
mod shape;
mod split;
mod unique;

use std::num::NonZero;

use itertools::{Either, Itertools};
use pindakaas::propositional_logic::Formula;

pub use crate::constraints::int_linear::{
	injective::{IntLinearInjectiveBounds, IntLinearInjectiveDomain},
	le_bounds::{IntLinearLessEqBounds, IntLinearLessEqBoundsImpl, IntLinearLessEqImpBounds},
	le_slack::{IntLinearLessEqImpSlack, IntLinearLessEqSlack, IntLinearLessEqSlackImpl},
	ne_value::{IntLinearNotEqImpValue, IntLinearNotEqValue, IntLinearNotEqValueImpl},
	pb::{PseudoBooleanHybrid, PseudoBooleanPropagator},
};
pub(crate) use crate::constraints::int_linear::{pb::PseudoBooleanEngine, unique::IntEq};
use crate::{
	DeepClone, IntVal,
	actions::{
		BoolAnalyzeActions, BoolInitActions, BoolInspectionActions, BoolPropagationActions,
		BoolSimplificationActions, IntAnalyzeActions, IntDecisionActions, IntInitActions,
		IntInspectionActions, IntPropCond, IntPropagationActions, IntSimplificationActions,
		PropagationActions, PropagationContext, ReasoningContext, ReasoningEngine,
		SimplificationActions,
	},
	constraints::{
		BoolModelActions, BoolSolverActions, Constraint, IntModelActions, IntSolverActions,
		NO_REASON, Propagator, SimplificationStatus, int_linear::shape::lower_normalized,
		reason_ty,
	},
	helpers::overflow::{OverflowMode, OverflowPossible},
	lower::{CollectTerms, LoweringContext, LoweringError, SplitLinear},
	model::{self, expressions::proposition::PropositionConstraint},
	solver::{self, Polarity, view::integer::IntView},
	views::{LinearBoolView, LinearView},
};

/// A type with twice the bit width of [`IntVal`], allowing for large
/// intermediate value computation.
type DoubleIntVal = i128;

/// Representation of an integer linear constraint within a model.
///
/// This constraint enforces that a sum of (linear transformations of) integer
/// decision variables is less than or equal to, equal to, or not equal to a
/// constant value, or the implication or reification of whether this is so.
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
	/// Strategy used to decide when the bounds consistent propagators for this
	/// constraint are scheduled, or [`None`] to take the one lowering is
	/// configured with.
	pub(crate) scheduling: Option<LinearScheduling>,
	/// Strategy used to explain what the bounds consistent propagators for this
	/// constraint infer, or [`None`] to take the one lowering is configured
	/// with.
	pub(crate) explanation: Option<LinearExplanation>,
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
			// settles it for the whole constraint, which is the common case by
			// a wide margin.
			if divisor != 1 {
				let scale = match t.0 {
					IntView::Const(_) => continue,
					IntView::Linear(lin) => lin.scale,
					IntView::Bool(lin) => lin.scale,
				};
				divisor = gcd(divisor, scale.get().unsigned_abs());
			}
		}

		// A divisor that is not representable as a coefficient cannot be
		// divided out, but the offsets can still be folded. The divisor is
		// still zero when no term carries a coefficient at all, which
		// dividing by would be a panic rather than a no-op.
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
			// shrinks them, and the division is exact because the bound less
			// the offset is a coefficient times a value of the decision.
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
							debug_assert!(new_lb < IntVal::MIN.into());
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

		// Simplification by folding the term offsets into the right-hand side
		// value and dividing out the common divisor that view extraction
		// introduced.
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

		let rhs: DoubleIntVal = rhs.into();
		let propagation = LinearPropagation {
			scheduling: self.scheduling.unwrap_or(slv.linear_scheduling()),
			explanation: self.explanation.unwrap_or(slv.linear_explanation()),
		};
		let collect_policy = slv.collect_terms();
		if collect_policy == CollectTerms::Off {
			// Lower the constraint as it is, without collecting terms into
			// sums.
			census::with_origin("model", || {
				lower_residual(slv, terms, self.comparator, rhs, r, full_reif, propagation)
			})
		} else {
			// Collect the terms that share a coefficient into sum decisions.
			let collected = match collect_policy {
				CollectTerms::EqualBool => collect::equal_bool(slv, terms, rhs, slv.collect_min()),
				CollectTerms::EqualAll => collect::equal_all(slv, terms, rhs, slv.collect_min()),
				CollectTerms::Off => {
					unreachable!("the rule that collects nothing was handled above")
				}
			};
			census::with_origin("definition", || {
				for definition in &collected.definitions {
					lower_normalized(
						slv,
						definition.terms(),
						LinComparator::Equal,
						0,
						None,
						false,
						LoweringMode {
							propagation,
							split_fallback: None,
						},
					)?;
				}
				Ok::<_, LoweringError>(())
			})?;
			let origin = if collected.definitions.is_empty() {
				"model"
			} else {
				"residual"
			};
			census::with_origin(origin, || {
				lower_residual(
					slv,
					collected.terms,
					self.comparator,
					collected.rhs,
					r,
					full_reif,
					propagation,
				)
			})
		}
	}
}

/// Lower a residual row after like-term gathering.
///
/// With [`SplitLinear::All`], first rewrite the row as a chain of shorter rows
/// when it is longer than the limit. The rewrite runs before shape
/// classification, so every row it creates is encoded or propagated like any
/// other row. It is not applied to the definitional rows that gathering
/// creates, nor to the rows the rewrite creates itself.
///
/// With [`SplitLinear::Fallback`], the row is first offered to its ordinary
/// encoder and to the pseudo-Boolean engine, and only split when neither takes
/// it. [`SplitLinear::Off`] leaves the row as it is.
fn lower_residual(
	slv: &mut LoweringContext<'_>,
	terms: Vec<solver::View<IntVal>>,
	comparator: LinComparator,
	rhs: DoubleIntVal,
	r: Option<solver::View<bool>>,
	full_reif: bool,
	propagation: LinearPropagation,
) -> Result<(), LoweringError> {
	match slv.split_linear() {
		SplitLinear::Fallback(limit) => {
			return lower_normalized(
				slv,
				terms,
				comparator,
				rhs,
				r,
				full_reif,
				LoweringMode {
					propagation,
					split_fallback: Some(limit),
				},
			);
		}
		SplitLinear::All(limit) => {
			if let Some(chain) = split::Split::new(slv, &terms, comparator, rhs, limit) {
				census::with_origin("split-definition", || {
					for definition in &chain.definitions {
						lower_normalized(
							slv,
							definition.terms(),
							LinComparator::Equal,
							0,
							None,
							false,
							LoweringMode {
								propagation,
								split_fallback: None,
							},
						)?;
					}
					Ok::<_, LoweringError>(())
				})?;
				return census::with_origin("split-residual", || {
					lower_normalized(
						slv,
						chain.terms,
						comparator,
						chain.rhs,
						r,
						full_reif,
						LoweringMode {
							propagation,
							split_fallback: None,
						},
					)
				});
			}
		}
		SplitLinear::Off => {}
	}
	lower_normalized(
		slv,
		terms,
		comparator,
		rhs,
		r,
		full_reif,
		LoweringMode {
			propagation,
			split_fallback: None,
		},
	)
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

/// Possible operators that can be used in a linear constraint.
#[derive(Clone, Copy, Debug, DeepClone, Eq, Hash, PartialEq)]
pub(crate) enum LinComparator {
	/// Sum is equal to the constant.
	Equal,
	/// Sum is less than or equal to the constant.
	LessEq,
	/// Sum is not equal to the constant.
	NotEqual,
}

/// Strategy used to decide when the bounds consistent propagator for a linear
/// constraint is scheduled during the search.
///
/// The strategies differ only in how often the propagator runs, never in what
/// it infers when it does.
#[derive(Clone, Copy, Debug, DeepClone, Default, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum LinearScheduling {
	/// Schedule the propagator whenever the minimum of any of its terms
	/// changes.
	#[default]
	Eager,
	/// Track the slack of the constraint, and schedule the propagator only when
	/// the slack is small enough for one of its terms to be pruned.
	Slack,
	/// As [`LinearScheduling::Slack`], but additionally track the maxima of the
	/// terms, so that the propagator is no longer scheduled once the constraint
	/// is entailed. This filters more, at the cost of watching both bounds of
	/// every term instead of one.
	SlackEntailment,
}

/// Strategy used to explain what the bounds consistent propagator for a linear
/// constraint infers.
///
/// The strategies differ only in the clause an inference is explained with,
/// never in what is inferred.
#[derive(Clone, Copy, Debug, DeepClone, Default, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum LinearExplanation {
	/// Explain an inference by the current minimum of every other term.
	#[default]
	Tight,
	/// Weaken the minima in the explanation as far as the inference allows, and
	/// leave out the terms whose minimum is not needed at all, so that the
	/// clause holds in more states of the search than the one it was made in.
	Lifted,
}

/// How the bounds consistent propagators of a linear constraint are scheduled
/// and how they explain what they infer.
#[derive(Clone, Copy, Debug, DeepClone, Default, Eq, Hash, PartialEq)]
pub(crate) struct LinearPropagation {
	/// When the propagators are scheduled.
	pub(crate) scheduling: LinearScheduling,
	/// How the propagators explain their inferences.
	pub(crate) explanation: LinearExplanation,
}

/// How a normalized row is lowered: its propagator settings, and the split
/// limit when the split rewrite waits until encoding has declined.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LoweringMode {
	/// The scheduling and explanation of the row's propagators.
	pub(crate) propagation: LinearPropagation,
	/// The split limit when splitting is restricted to rows that no encoder or
	/// pseudo-Boolean engine took, or [`None`] when it must not run here.
	pub(crate) split_fallback: Option<usize>,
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
	/// The constraint is half-reified by the given Boolean view.
	ImpliedBy(model::View<bool>),
	/// The constraint is reified by the given Boolean view.
	ReifiedBy(model::View<bool>),
}

/// The decision beneath a linear term, as the term reads it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct TermPart {
	/// The greatest value the decision takes.
	max: IntVal,
	/// The least value the decision takes.
	min: IntVal,
	/// The constant the term adds to the scaled decision.
	offset: IntVal,
	/// The coefficient the term multiplies the decision by.
	scale: IntVal,
}

impl TermPart {
	/// The number of values between the decision's bounds, less one.
	///
	/// Saturating, because an unbounded decision spans more than [`IntVal`] can
	/// hold and every caller only reads this as "wide".
	fn span(&self) -> IntVal {
		self.max.saturating_sub(self.min)
	}

	/// The value the term takes when its decision takes the given one, or
	/// [`None`] when that lies outside [`IntVal`].
	fn value(&self, decision: DoubleIntVal) -> Option<IntVal> {
		(DoubleIntVal::from(self.scale) * decision + DoubleIntVal::from(self.offset))
			.try_into()
			.ok()
	}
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

/// Clamp an accumulated value into the [`IntVal`] range, so that it can be
/// stored in a [`Trailed`] value.
///
/// Clamping is only correct because both quantities that are stored this way
/// are slacks: clamping at [`IntVal::MAX`] under-estimates the slack, which
/// only leads to a propagator being scheduled when it has nothing to do, and
/// clamping at [`IntVal::MIN`] leaves a negative slack negative.
fn saturate(val: DoubleIntVal) -> IntVal {
	val.clamp(IntVal::MIN.into(), IntVal::MAX.into()) as IntVal
}

/// The decision beneath a term, as the term reads it, or [`None`] when the term
/// is a constant.
fn term_part(slv: &LoweringContext<'_>, t: &solver::View<IntVal>) -> Option<TermPart> {
	match t.0 {
		IntView::Const(_) => None,
		// A Boolean term is `s·b + o` over a two-valued decision, so it takes
		// part on the same footing as an integer one. Its span is always one,
		// which is what makes the uniqueness test free whenever the other
		// coefficient exceeds one.
		IntView::Bool(v) => Some(TermPart {
			max: 1,
			min: 0,
			offset: v.offset,
			scale: v.scale.get(),
		}),
		IntView::Linear(v) => {
			let (min, max) = v.var.bounds(slv);
			Some(TermPart {
				max,
				min,
				offset: v.offset,
				scale: v.scale.get(),
			})
		}
	}
}

#[cfg(test)]
mod tests {
	use expect_test::expect;
	use itertools::Itertools;
	use tracing_test::traced_test;

	use crate::{
		IntSet, IntVal,
		actions::BoolSimplificationActions,
		constraints::int_linear::{
			DoubleIntVal, LinComparator, LinearExplanation, LinearScheduling, NormalizedRhs,
			PseudoBooleanEngine, PseudoBooleanPropagator, gcd, normalize_rhs,
		},
		lower::{EncodeLevel, SplitLinear},
		model::{Model, view::View},
		solver::{self, Solver, Status},
	};

	#[test]
	fn double_int_val() {
		assert_eq!(size_of::<DoubleIntVal>(), 2 * size_of::<IntVal>());
	}

	/// The scheduling that lowering is configured with is taken by every
	/// constraint that does not choose one itself, and a constraint's own
	/// choice wins over it.
	#[test]
	#[traced_test]
	fn test_linear_scheduling_option() {
		for (option, own, expected) in [
			(LinearScheduling::Eager, None, "Bounds"),
			(LinearScheduling::Slack, None, "Slack"),
			(LinearScheduling::SlackEntailment, None, "Slack"),
			(
				LinearScheduling::Slack,
				Some(LinearScheduling::Eager),
				"Bounds",
			),
			(
				LinearScheduling::Eager,
				Some(LinearScheduling::Slack),
				"Slack",
			),
		] {
			let mut prb = Model::default();
			let x = prb.new_int_decision(0..=5);
			let y = prb.new_int_decision(0..=5);
			prb.linear(x + y)
				.le(5)
				.maybe_scheduling(own)
				.post()
				.unwrap();
			let (slv, _): (Solver, _) = prb.lower().linear_scheduling(option).to_solver().unwrap();
			let propagators = propagator_names(&slv);
			assert_eq!(propagators.len(), 1, "{option:?} {own:?}");
			assert!(
				propagators[0].contains(expected),
				"{option:?} {own:?}: {}",
				propagators[0]
			);
		}
	}

	/// A row that repeats a decision has no normal form, and stays on the
	/// bounds propagator when two of its decisions were unified.
	#[test]
	#[traced_test]
	fn pb_engine_refuses_repeated_decision() {
		let mut slv: Solver = Solver::default();
		let d = slv.new_bool_decision();
		let twice = [solver::View::<bool>::from(d) * 1; 2];
		assert_eq!(PseudoBooleanEngine::normal_form(&twice, 1), None);

		// `x + y + z <= 1` is an at-most-one row, which the engine takes unless
		// `x` and `y` are the same decision.
		let mut prb = Model::default();
		let x = prb.new_bool_decision();
		let y = prb.new_bool_decision();
		let z = prb.new_bool_decision();
		x.unify(&mut prb, y).unwrap();
		prb.linear(x * 1 + y * 1 + z * 1).le(1).post().unwrap();
		let (slv, _): (Solver, _) = prb
			.lower()
			.pb_propagator(PseudoBooleanPropagator::Counting)
			.to_solver()
			.unwrap();
		let propagators = propagator_names(&slv);
		assert_eq!(propagators.len(), 1, "{propagators:?}");
		assert!(propagators[0].contains("Bounds"), "{propagators:?}");
	}

	/// The plain Boolean rows share one engine, posted last, while the bounds
	/// propagator is posted per row, and a `!=` row keeps its own propagator
	/// either way.
	#[test]
	#[traced_test]
	fn pb_propagator_posts_one_engine() {
		for (option, expected, count) in [
			(PseudoBooleanPropagator::Bounds, "Bounds", 2),
			(PseudoBooleanPropagator::Counting, "PseudoBooleanEngine", 1),
		] {
			let mut prb = Model::default();
			let x = prb.new_bool_decision();
			let y = prb.new_bool_decision();
			let z = prb.new_bool_decision();
			prb.linear(x * 2 + y * 1 + z * 1).le(2).post().unwrap();
			prb.linear(x * 1 + y * 1 + z * 1).ne(1).post().unwrap();
			prb.linear(x * 1 + y * 1 + z * 1).le(1).post().unwrap();
			let (slv, _): (Solver, _) = prb.lower().pb_propagator(option).to_solver().unwrap();
			let propagators = propagator_names(&slv);
			let rows = propagators.iter().filter(|p| p.contains(expected)).count();
			let not_eq = propagators.iter().filter(|p| p.contains("NotEq")).count();
			assert_eq!(propagators.len(), count + 1, "{option:?}: {propagators:?}");
			assert_eq!(rows, count, "{option:?}: {propagators:?}");
			assert_eq!(not_eq, 1, "{option:?}: {propagators:?}");
			assert!(
				propagators.last().unwrap().contains(expected),
				"{option:?}: {propagators:?}"
			);
		}
	}

	/// The propagator the plain Boolean rows are given must not change what is
	/// inferred, so every setting has to admit the same solutions.
	#[test]
	#[traced_test]
	fn pb_propagator_preserves_solutions() {
		for option in [
			PseudoBooleanPropagator::Bounds,
			PseudoBooleanPropagator::Counting,
			PseudoBooleanPropagator::Watched,
			PseudoBooleanPropagator::Hybrid,
		] {
			let mut prb = Model::default();
			let x = prb.new_bool_decision();
			let y = prb.new_bool_decision();
			let z = prb.new_bool_decision();
			let w = prb.new_bool_decision();
			prb.linear(x * 2 + y * 1 + z * 1).le(2).post().unwrap();
			prb.linear(x * 1 + y * 1 + w * 1).eq(1).post().unwrap();
			let (mut slv, map): (Solver, _) =
				prb.lower().pb_propagator(option).to_solver().unwrap();
			let vars = [x, y, z, w].map(|v| map.get(&mut slv, v));
			slv.expect_solutions(
				&vars,
				expect![[r#"
    false, false, false, true
    false, false, true, true
    false, true, false, false
    false, true, true, false
    true, false, false, false"#]],
			);
		}
	}

	/// The `Debug` names of the propagators of `slv`, in posting order.
	fn propagator_names(slv: &Solver) -> Vec<String> {
		slv.engine
			.borrow()
			.propagators
			.iter()
			.map(|p| format!("{p:?}"))
			.collect_vec()
	}

	/// The scheduling strategy must not change what the propagator infers, only
	/// how often it runs, so every strategy has to admit the same solutions.
	#[test]
	#[traced_test]
	fn scheduling_preserves_solutions() {
		for scheduling in [
			LinearScheduling::Eager,
			LinearScheduling::Slack,
			LinearScheduling::SlackEntailment,
		] {
			let mut prb = Model::default();
			let r = prb.new_bool_decision();
			let a = prb.new_int_decision(1..=4);
			let b = prb.new_int_decision(1..=4);
			// A two-valued domain is backed by a Boolean, whose advisor arrives
			// through the literal path without a value to attribute the change
			// to.
			let c = prb.new_int_decision(1..=2);

			// A `le`, a `ge` (negated terms) and a half-reified `le`, so that
			// both the plain and the reified propagator are covered in both
			// directions.
			prb.linear(a * 2 + b + c)
				.le(9)
				.scheduling(scheduling)
				.post()
				.unwrap();
			prb.linear(a + b * 3 - c)
				.ge(2)
				.scheduling(scheduling)
				.post()
				.unwrap();
			prb.linear(a + b + c)
				.le(6)
				.implied_by(r)
				.scheduling(scheduling)
				.post()
				.unwrap();

			prb.expect_solutions(
				&[r.into(), a, b, c],
				expect![[r#"
    0, 1, 1, 1
    0, 1, 1, 2
    0, 1, 2, 1
    0, 1, 2, 2
    0, 1, 3, 1
    0, 1, 3, 2
    0, 1, 4, 1
    0, 1, 4, 2
    0, 2, 1, 1
    0, 2, 1, 2
    0, 2, 2, 1
    0, 2, 2, 2
    0, 2, 3, 1
    0, 2, 3, 2
    0, 2, 4, 1
    0, 3, 1, 1
    0, 3, 1, 2
    0, 3, 2, 1
    1, 1, 1, 1
    1, 1, 1, 2
    1, 1, 2, 1
    1, 1, 2, 2
    1, 1, 3, 1
    1, 1, 3, 2
    1, 1, 4, 1
    1, 2, 1, 1
    1, 2, 1, 2
    1, 2, 2, 1
    1, 2, 2, 2
    1, 2, 3, 1
    1, 3, 1, 1
    1, 3, 1, 2
    1, 3, 2, 1"#]],
			);

			// Weighted Boolean terms, which the advisor attributes from the two
			// values each can take, in a plain and a reified row.
			let mut prb = Model::default();
			let r = prb.new_bool_decision();
			let x = prb.new_bool_decision();
			let y = prb.new_bool_decision();
			let z = prb.new_bool_decision();
			prb.linear(x * 2 + y * 1 + z * 1)
				.le(2)
				.scheduling(scheduling)
				.post()
				.unwrap();
			prb.linear(x * 1 + y * 2 - z * 1)
				.ge(1)
				.implied_by(r)
				.scheduling(scheduling)
				.post()
				.unwrap();
			prb.expect_solutions(
				&[r, x, y, z],
				expect![[r#"
    false, false, false, false
    false, false, false, true
    false, false, true, false
    false, false, true, true
    false, true, false, false
    true, false, true, false
    true, false, true, true
    true, true, false, false"#]],
			);
		}
	}

	/// The explanation strategy must not change what the propagators infer,
	/// only the clauses they learn from, so under every scheduling both
	/// strategies have to admit the same solutions: with scaled and negated
	/// terms, Boolean terms of weight two, a hole in a domain, and a reified
	/// row, which is where the lifted explanation differs.
	#[test]
	#[traced_test]
	fn explanation_preserves_solutions() {
		for scheduling in [
			LinearScheduling::Eager,
			LinearScheduling::Slack,
			LinearScheduling::SlackEntailment,
		] {
			for explanation in [LinearExplanation::Tight, LinearExplanation::Lifted] {
				let mut prb = Model::default();
				let r = prb.new_bool_decision();
				let a = prb.new_int_decision(IntSet::from_iter([0..=1, 4..=5]));
				let b = prb.new_int_decision(0..=3);
				let x = prb.new_bool_decision();
				let y = prb.new_bool_decision();
				prb.linear(a * 3 + b * 2 + x * 2 + y * 1)
					.le(13)
					.scheduling(scheduling)
					.explanation(explanation)
					.post()
					.unwrap();
				prb.linear(a - b * 2 + y * 2)
					.ge(-1)
					.scheduling(scheduling)
					.explanation(explanation)
					.post()
					.unwrap();
				prb.linear(a * 1 + b * 1 + x * 2)
					.le(4)
					.implied_by(r)
					.scheduling(scheduling)
					.explanation(explanation)
					.post()
					.unwrap();
				prb.expect_solutions(
					&[r.into(), a, b, x.into(), y.into()],
					expect![[r#"
    0, 0, 0, 0, 0
    0, 0, 0, 0, 1
    0, 0, 0, 1, 0
    0, 0, 0, 1, 1
    0, 0, 1, 0, 1
    0, 0, 1, 1, 1
    0, 1, 0, 0, 0
    0, 1, 0, 0, 1
    0, 1, 0, 1, 0
    0, 1, 0, 1, 1
    0, 1, 1, 0, 0
    0, 1, 1, 0, 1
    0, 1, 1, 1, 0
    0, 1, 1, 1, 1
    0, 1, 2, 0, 1
    0, 1, 2, 1, 1
    0, 4, 0, 0, 0
    0, 4, 0, 0, 1
    1, 0, 0, 0, 0
    1, 0, 0, 0, 1
    1, 0, 0, 1, 0
    1, 0, 0, 1, 1
    1, 0, 1, 0, 1
    1, 0, 1, 1, 1
    1, 1, 0, 0, 0
    1, 1, 0, 0, 1
    1, 1, 0, 1, 0
    1, 1, 0, 1, 1
    1, 1, 1, 0, 0
    1, 1, 1, 0, 1
    1, 1, 1, 1, 0
    1, 1, 1, 1, 1
    1, 1, 2, 0, 1
    1, 4, 0, 0, 0
    1, 4, 0, 0, 1"#]],
				);
			}
		}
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
		// A reification of the same constraint must be false, and must leave
		// the terms themselves unconstrained.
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
		// Dividing by two rounds the bound down to `a + b + c <= 2`, which
		// forbids exactly the assignment that makes the original sum six.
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
	fn test_normalize_rhs() {
		use LinComparator::{Equal, LessEq, NotEqual};

		// `3(x + 1) + 6y ⋈ 20`: the terms carry a total offset of three and a
		// common divisor of three, leaving `c = 17`. The offset has to reach
		// the right-hand side before the divisibility is read off it — on the
		// coefficients alone `20 mod 3 = 2` would give the right answer here
		// for the wrong reason.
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
		// either way. This pins the equivalence, and [`test_normalize_rhs`]
		// pins the arithmetic that the fold actually performs.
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

	/// Enumerate the solutions of nine Boolean terms under one comparator and
	/// one reification, with the split limit as given.
	fn split_solutions(
		comparator: LinComparator,
		reif: u8,
		split: Option<usize>,
	) -> Vec<Vec<solver::Value>> {
		split_solutions_with(&[1; 9], comparator, reif, split, false)
	}

	/// Enumerate the solutions of Boolean terms with the given coefficients
	/// under one comparator and one reification, with the split limit and mode
	/// as given.
	fn split_solutions_with(
		coefficients: &[IntVal],
		comparator: LinComparator,
		reif: u8,
		split: Option<usize>,
		split_fallback: bool,
	) -> Vec<Vec<solver::Value>> {
		let mut prb = Model::default();
		let lits = prb.new_bool_decisions(coefficients.len());
		let mut sum = lits[0] * coefficients[0] + lits[1] * coefficients[1];
		for (&lit, &coefficient) in lits[2..].iter().zip(&coefficients[2..]) {
			sum += lit * coefficient;
		}
		let r = (reif > 0).then(|| prb.new_bool_decision());
		let lin = prb.linear(sum);
		let lin = match comparator {
			LinComparator::Equal => lin.eq(4),
			LinComparator::LessEq => lin.le(4),
			LinComparator::NotEqual => lin.ne(4),
		};
		match (reif, r) {
			(0, _) => lin.post().unwrap(),
			(1, Some(r)) => lin.implied_by(r).post().unwrap(),
			(2, Some(r)) => lin.reified_by(r).post().unwrap(),
			_ => unreachable!(),
		}

		let split = match (split, split_fallback) {
			(None, _) => SplitLinear::Off,
			(Some(limit), false) => SplitLinear::All(limit),
			(Some(limit), true) => SplitLinear::Fallback(limit),
		};
		let (mut slv, map): (Solver, _) = prb.lower().split_linear(split).to_solver().unwrap();
		let mut vars: Vec<solver::AnyView> = lits
			.iter()
			.map(|&lit| map.get_any(&mut slv, lit.into()))
			.collect();
		if let Some(r) = r {
			vars.push(map.get_any(&mut slv, r.into()));
		}
		let mut solns = Vec::new();
		let status = slv
			.solve()
			.all_solutions(vars.clone())
			.collect_solutions_in(vars, &mut solns)
			.satisfy();
		assert_eq!(status, Status::Complete);
		solns.sort();
		solns
	}

	/// The builder default leaves the rewrite off.
	#[test]
	fn test_split_long_linear_defaults_off() {
		let mut prb = Model::default();
		let lits = prb.new_bool_decisions(9);
		let mut sum = lits[0] * 1 + lits[1] * 1;
		for &lit in &lits[2..] {
			sum += lit;
		}
		prb.linear(sum).le(4).post().unwrap();
		let (slv, _): (Solver, _) = prb.lower().to_solver().unwrap();
		assert_eq!(slv.init_statistics().int_decisions, 0);
	}

	/// A disequality is not split.
	#[test]
	fn test_split_long_linear_leaves_disequality_alone() {
		let mut prb = Model::default();
		let lits = prb.new_bool_decisions(9);
		let mut sum = lits[0] * 1 + lits[1] * 1;
		for &lit in &lits[2..] {
			sum += lit;
		}
		prb.linear(sum).ne(4).post().unwrap();
		let (slv, _): (Solver, _) = prb
			.lower()
			.split_linear(SplitLinear::All(8))
			.to_solver()
			.unwrap();
		assert_eq!(slv.init_statistics().int_decisions, 0);
	}

	/// The rewrite runs before shape classification, so a long row that the
	/// clause encoder would otherwise take is split first.
	#[test]
	fn test_split_long_linear_precedes_encoding() {
		let mut prb = Model::default();
		let lits = prb.new_bool_decisions(9);
		let mut sum = lits[0] * 1 + lits[1] * 1;
		for &lit in &lits[2..] {
			sum += lit;
		}
		prb.linear(sum).le(8).post().unwrap();
		let (slv, _): (Solver, _) = prb
			.lower()
			.encode(EncodeLevel::Clause)
			.split_linear(SplitLinear::All(8))
			.to_solver()
			.unwrap();
		assert_eq!(slv.init_statistics().int_decisions, 1);
	}

	/// A fallback-only split leaves a row that the encoder takes alone.
	#[test]
	fn test_split_fallback_leaves_encoded_row_alone() {
		let mut prb = Model::default();
		let lits = prb.new_bool_decisions(9);
		let mut sum = lits[0] * 1 + lits[1] * 1;
		for &lit in &lits[2..] {
			sum += lit;
		}
		prb.linear(sum).le(8).post().unwrap();
		let (slv, _): (Solver, _) = prb
			.lower()
			.encode(EncodeLevel::Clause)
			.split_linear(SplitLinear::Fallback(8))
			.to_solver()
			.unwrap();
		assert_eq!(slv.init_statistics().int_decisions, 0);
	}

	/// A fallback-only split applies to a row that the encoder declines.
	#[test]
	fn test_split_fallback_splits_propagated_row() {
		let mut prb = Model::default();
		let lits = prb.new_bool_decisions(9);
		let mut sum = lits[0] * 1 + lits[1] * 1;
		for &lit in &lits[2..] {
			sum += lit;
		}
		prb.linear(sum).le(4).post().unwrap();
		let (slv, _): (Solver, _) = prb
			.lower()
			.encode(EncodeLevel::None)
			.split_linear(SplitLinear::Fallback(8))
			.to_solver()
			.unwrap();
		assert_eq!(slv.init_statistics().int_decisions, 1);
	}

	/// A fallback-only split applies when a per-row limit is what makes the
	/// encoder decline.
	#[test]
	fn test_split_fallback_splits_after_row_limit() {
		let mut prb = Model::default();
		let lits = prb.new_bool_decisions(9);
		let mut sum = lits[0] * 1 + lits[1] * 1;
		for &lit in &lits[2..] {
			sum += lit;
		}
		prb.linear(sum).le(4).post().unwrap();
		let (slv, _): (Solver, _) = prb
			.lower()
			.encode(EncodeLevel::Cardinality)
			.maybe_encode_max_terms(Some(8))
			.split_linear(SplitLinear::Fallback(8))
			.to_solver()
			.unwrap();
		assert_eq!(slv.init_statistics().int_decisions, 1);
	}

	/// A fallback-only split leaves a row that the pseudo-Boolean engine takes
	/// alone.
	#[test]
	fn test_split_fallback_leaves_pb_engine_row_alone() {
		let mut prb = Model::default();
		let lits = prb.new_bool_decisions(9);
		let mut sum = lits[0] * 1 + lits[1] * 1;
		for &lit in &lits[2..] {
			sum += lit;
		}
		prb.linear(sum).le(4).post().unwrap();
		let (slv, _): (Solver, _) = prb
			.lower()
			.encode(EncodeLevel::None)
			.pb_propagator(PseudoBooleanPropagator::Counting)
			.split_linear(SplitLinear::Fallback(8))
			.to_solver()
			.unwrap();
		assert_eq!(slv.init_statistics().int_decisions, 0);
	}

	/// A fallback-only split preserves the solution set of `<=`, `=`, half-
	/// reified, and fully reified rows.
	#[test]
	fn test_split_fallback_preserves_solutions() {
		for comparator in [LinComparator::LessEq, LinComparator::Equal] {
			for reif in 0..=2 {
				assert_eq!(
					split_solutions_with(&[1; 9], comparator, reif, None, false),
					split_solutions_with(&[1; 9], comparator, reif, Some(8), true),
					"{comparator:?}, reification {reif}"
				);
			}
		}
	}

	/// A fallback-only split does not run again on the row it creates.
	#[test]
	fn test_split_fallback_does_not_split_again() {
		let mut prb = Model::default();
		let lits = prb.new_bool_decisions(20);
		let mut sum = lits[0] * 1 + lits[1] * 1;
		for &lit in &lits[2..] {
			sum += lit;
		}
		prb.linear(sum).le(4).post().unwrap();
		let (slv, _): (Solver, _) = prb
			.lower()
			.encode(EncodeLevel::None)
			.split_linear(SplitLinear::Fallback(8))
			.to_solver()
			.unwrap();
		assert_eq!(slv.init_statistics().int_decisions, 2);
	}

	/// A row of at most the limit is untouched, and a longer row gains
	/// `ceil(n / limit) - 1` partial sums.
	#[test]
	fn test_split_long_linear_partial_sum_count() {
		let auxiliary_count = |terms: usize, split: SplitLinear| {
			let mut prb = Model::default();
			let lits = prb.new_bool_decisions(terms);
			let mut sum = lits[0] * 1 + lits[1] * 1;
			for &lit in &lits[2..] {
				sum += lit;
			}
			prb.linear(sum).le(4).post().unwrap();
			let (slv, _): (Solver, _) = prb.lower().split_linear(split).to_solver().unwrap();
			slv.init_statistics().int_decisions
		};

		assert_eq!(auxiliary_count(8, SplitLinear::All(8)), 0);
		assert_eq!(auxiliary_count(9, SplitLinear::All(8)), 1);
		assert_eq!(auxiliary_count(20, SplitLinear::All(8)), 2);
		assert_eq!(auxiliary_count(9, SplitLinear::Off), 0);
	}

	/// The split rewrite preserves the solution set of `<=`, `=`, half-reified,
	/// and fully reified rows.
	#[test]
	fn test_split_long_linear_preserves_solutions() {
		for comparator in [LinComparator::LessEq, LinComparator::Equal] {
			for reif in 0..=2 {
				assert_eq!(
					split_solutions(comparator, reif, None),
					split_solutions(comparator, reif, Some(8)),
					"{comparator:?}, reification {reif}"
				);
			}
		}
	}

	/// The same equivalence with mixed-sign weights, where a group's bounds are
	/// no longer its term count.
	#[test]
	fn test_split_long_linear_preserves_weighted_solutions() {
		let coefficients = [2, -3, 5, -7, 11, -13, 17, -19, 23];
		for comparator in [LinComparator::LessEq, LinComparator::Equal] {
			assert_eq!(
				split_solutions_with(&coefficients, comparator, 0, None, false),
				split_solutions_with(&coefficients, comparator, 0, Some(8), false),
				"{comparator:?}"
			);
		}
	}

	/// The same equivalence when the terms are ordinary integer decisions with
	/// small, mixed-sign domains rather than Boolean literals.
	#[test]
	fn test_split_long_linear_preserves_integer_solutions() {
		fn solutions(split: SplitLinear) -> Vec<Vec<solver::Value>> {
			let mut prb = Model::default();
			let x = prb.new_int_decision(0..=2);
			let y = prb.new_int_decision(5..=6);
			let z = prb.new_int_decision(-1..=0);
			let w = prb.new_int_decision(0..=1);
			prb.linear(x * 2 - y * 3 + z + w).le(-11).post().unwrap();
			let (mut slv, map): (Solver, _) = prb.lower().split_linear(split).to_solver().unwrap();
			assert_eq!(
				slv.init_statistics().int_decisions,
				if split == SplitLinear::Off { 1 } else { 2 }
			);
			let vars: Vec<solver::AnyView> = [x, y, z, w]
				.iter()
				.map(|&v| map.get_any(&mut slv, v.into()))
				.collect();
			let mut solns = Vec::new();
			let status = slv
				.solve()
				.all_solutions(vars.clone())
				.collect_solutions_in(vars, &mut solns)
				.satisfy();
			assert_eq!(status, Status::Complete);
			solns.sort();
			solns
		}

		assert_eq!(solutions(SplitLinear::Off), solutions(SplitLinear::All(2)));
	}

	/// The split is applied to the residual after gathering, and the count
	/// definitions that gathering creates are not split again.
	#[test]
	fn test_split_long_linear_runs_after_collect() {
		let mut prb = Model::default();
		let lits = prb.new_bool_decisions(29);
		let coefficients = [
			2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 5, 7, 11, 13, 17, 19, 23,
			29, 31,
		];
		let mut sum = lits[0] * coefficients[0] + lits[1] * coefficients[1];
		for (&lit, &coefficient) in lits[2..].iter().zip(&coefficients[2..]) {
			sum += lit * coefficient;
		}
		prb.linear(sum).le(100).post().unwrap();

		let (slv, _): (Solver, _) = prb
			.lower()
			.encode_count(false)
			.collect_terms(crate::lower::CollectTerms::EqualBool)
			.collect_min(4)
			.split_linear(SplitLinear::All(8))
			.to_solver()
			.unwrap();
		assert_eq!(slv.init_statistics().int_decisions, 3);
	}

	/// Count the integer decisions after lowering the row `x + y + z <= 0`,
	/// where `x` and `y` have the given domains and `z` is Boolean.
	fn split_int_decisions(
		x_domain: impl Into<IntSet>,
		y_domain: impl Into<IntSet>,
		split: SplitLinear,
	) -> usize {
		let mut prb = Model::default();
		let x = prb.new_int_decision(x_domain);
		let y = prb.new_int_decision(y_domain);
		let z = prb.new_bool_decision();
		prb.linear(x + y + z).le(0).post().unwrap();
		let (slv, _): (Solver, _) = prb.lower().split_linear(split).to_solver().unwrap();
		slv.init_statistics().int_decisions
	}

	/// A term whose minimum is [`IntVal::MIN`] would overflow when lowering
	/// negates it, so the row stays unsplit and keeps its original integer
	/// decision.
	#[test]
	fn test_split_long_linear_skips_min_term_bound() {
		assert_eq!(
			split_int_decisions(IntVal::MIN..=0, 0..=1, SplitLinear::All(1)),
			split_int_decisions(IntVal::MIN..=0, 0..=1, SplitLinear::Off),
		);
	}

	/// The same guard applies to a partial sum that reaches [`IntVal::MIN`]
	/// even though none of its individual terms does.
	#[test]
	fn test_split_long_linear_skips_min_partial_sum() {
		assert_eq!(
			split_int_decisions(
				IntVal::MIN / 2..=0,
				IntVal::MIN / 2..=0,
				SplitLinear::All(1)
			),
			split_int_decisions(IntVal::MIN / 2..=0, IntVal::MIN / 2..=0, SplitLinear::Off),
		);
	}

	/// A row whose partial sums would leave [`IntVal`] is left as it is.
	#[test]
	fn test_split_long_linear_skips_overflow() {
		let mut prb = Model::default();
		let lits = prb.new_bool_decisions(9);
		let coefficients = [
			IntVal::MAX,
			IntVal::MAX - 1,
			IntVal::MAX - 2,
			IntVal::MAX - 3,
			IntVal::MAX - 4,
			IntVal::MAX - 5,
			IntVal::MAX - 6,
			IntVal::MAX - 7,
			IntVal::MAX - 8,
		];
		let mut sum = lits[0] * coefficients[0] + lits[1] * coefficients[1];
		for (&lit, &coefficient) in lits[2..].iter().zip(&coefficients[2..]) {
			sum += lit * coefficient;
		}
		prb.linear(sum).le(IntVal::MAX).post().unwrap();
		let (slv, _): (Solver, _) = prb
			.lower()
			.split_linear(SplitLinear::All(8))
			.to_solver()
			.unwrap();
		assert_eq!(slv.init_statistics().int_decisions, 0);
	}
}
