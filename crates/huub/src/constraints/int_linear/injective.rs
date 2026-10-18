//! Specialised handling of the injective ternary linear equality.
//!
//! The shape is `xy = d·x + s·y` where the values `s·y` takes span fewer than
//! `d`: every value of `xy` comes from at most one pair `(x, y)`, which is what
//! the flattening of a two-dimensional array lookup produces. Everything here
//! works on the normal form
//!
//! ```text
//! v = d·x + y,    y ⊆ 0..d
//! ```
//!
//! into which `NormalForm::from_terms` brings a normalized three-term
//! equality: `x` is the decision under the widest coefficient, read with the
//! sign that makes that coefficient positive; `y` is the remaining term shifted
//! so that its least initial value is zero; `v` is the unit term shifted by the
//! constant that makes the equality exact. Then `x = v div d` and `y = v mod d`
//! in floor semantics.
//!
//! Three treatments of the row live here, chosen by
//! [`InjectivePropagation`](crate::lower::InjectivePropagation):
//!
//! - [`IntLinearInjectiveBounds`] does what the two bounds propagators of the
//!   row do, in one propagator with six constant-time bound updates and the
//!   fewest literals each bound can be explained with.
//! - [`IntLinearInjectiveDomain`] is domain consistent: one pass reads the
//!   values `v` still takes, removes each whose parts `x` or `y` no longer
//!   take, and then removes every value of `x` and of `y` that no remaining `v`
//!   reaches. Reasons for a removal from `v` are the one literal that excludes
//!   the part; reasons for a removal from `x` or `y` are deferred and rebuilt
//!   from the state as it was just before the removal.
//! - `encode_injective` states the row as clauses over the equality literals of
//!   the three terms, the support encoding of a functional constraint whose
//!   value literal is its own tuple selector, so that unit propagation removes
//!   what the domain propagator removes. It is only offered for a packed term
//!   of at most `ENCODE_LIMIT` values.

use std::{cmp::Reverse, num::NonZero};

use crate::{
	DeepClone, IntVal,
	actions::{
		DeferReasonActions, InitActions, IntDecisionActions, IntInspectionActions, IntPropCond,
		PostingActions, ReasonActions, ReasoningContext, ReasoningEngine,
	},
	constraints::{
		BoolSolverActions, IntSolverActions, NO_REASON, Propagator,
		int_linear::{DoubleIntVal, LinComparator, TermPart, census, term_part},
	},
	lower::{InjectivePropagation, LoweringContext, LoweringError},
	solver::{self, IntLitMeaning, queue::PriorityLevel, view::integer::IntView},
};

/// The greatest number of values the packed term may range over for the row
/// to be encoded into clauses or given to the domain consistent propagator.
///
/// The clause encoding creates one equality literal and two binary clauses
/// per value of `v`, and the domain propagator visits every value of `v` on
/// each call. The lookups this shape comes from index arrays of at most a few
/// thousand cells; a packed term wider than that is a lexicographic objective
/// or similar, where holes are not worth the cost.
pub(crate) const ENCODE_LIMIT: DoubleIntVal = 4096;

/// The greatest number of values `x` or `y` may range over for the domain
/// consistent propagator to be posted.
///
/// The propagator keeps one support flag per value of each, and an explanation
/// of a removal from one visits every value of the other inside its bounds.
const MAX_RANGE: DoubleIntVal = 1 << 16;

/// The role bit of a deferred reason for a removal from `x`.
const ROLE_X: u64 = 0;

/// The role bit of a deferred reason for a removal from `y`.
const ROLE_Y: u64 = 1;

/// Bounds propagator for the injective ternary linear equality `v = d·x + y`,
/// where `y` takes values in `0..d`.
///
/// It enforces exactly the bounds the two linear bounds propagators of the
/// row enforce, which are bounds consistent for it, but as one propagator
/// with six constant-time updates. Its reasons are the fewest literals each
/// bound follows from: a bound of `v` needs a bound of `x` and of `y`, a bound
/// of `y` needs a bound of `v` and of `x`, but a bound of `x` follows from
/// the bound of `v` alone unless the current bound of `y` sharpens it, since
/// `y` is confined to `0..d` from the start.
#[derive(Clone, Debug, DeepClone)]
pub struct IntLinearInjectiveBounds<IV> {
	/// The multiplier of `x`, at least two.
	d: IntVal,
	/// The packed term.
	v: IV,
	/// The term under the multiplier.
	x: IV,
	/// The term that selects within a row of the multiplier.
	y: IV,
}

/// Domain consistent propagator for the injective ternary linear equality
/// `v = d·x + y`, where `y` takes values in `0..d`.
///
/// See the module documentation for the shape and the pass.
#[derive(Clone, Debug, DeepClone)]
pub struct IntLinearInjectiveDomain<IV> {
	/// The multiplier of `x`, at least two.
	d: IntVal,
	/// Scratch: whether the value of `x` at each index from `x_min` is
	/// reached by a value `v` still takes.
	support_x: Vec<bool>,
	/// Scratch: whether each value of `y` is reached by a value `v` still
	/// takes.
	support_y: Vec<bool>,
	/// The packed term.
	v: IV,
	/// The term under the multiplier.
	x: IV,
	/// The least value `x` took when the propagator was posted, which indexes
	/// `support_x` and the deferred reasons.
	x_min: IntVal,
	/// The term that selects within a row of the multiplier.
	y: IV,
	/// Whether each value in `0..d` was one `y` took when the propagator was
	/// posted, up to the greatest such value.
	y_init: Vec<bool>,
}

/// The normal form `v = d·x + y` of an injective ternary row, with `y` in
/// `0..d`, as views over the solver's decisions.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NormalForm {
	/// The multiplier of `x`, at least two.
	pub(crate) d: IntVal,
	/// The packed term.
	pub(crate) v: solver::View<IntVal>,
	/// The term under the multiplier.
	pub(crate) x: solver::View<IntVal>,
	/// The term that selects within a row of the multiplier.
	pub(crate) y: solver::View<IntVal>,
}

/// State a normalized three-term equality that takes the injective shape as
/// clauses over the equality literals of its terms, returning whether it was
/// encoded.
///
/// On the normal form `v = d·x + y`, every value `a` of `v` with parts
/// `p = a div d` and `q = a mod d` gets `[v = a] → [x = p]` and
/// `[v = a] → [y = q]`, or the unit `¬[v = a]` when a part is not a value the
/// other term takes; every value `p` of `x` gets the support clause
/// `[x = p] → ⋁ [v = d·p + q]` over the values `q` of `y`, and every value of
/// `y` its support clause over the values of `x`. Unit propagation on these,
/// with the channelling between a decision's equality and order literals,
/// removes what [`IntLinearInjectiveDomain`] removes.
///
/// Nothing is encoded, and `false` returned, when the row does not fit the
/// normal form, when `v` ranges over more than `ENCODE_LIMIT` values, or
/// when the clauses do not fit in the count budget. The caller is then
/// expected to leave the row to the bounds propagators.
pub(crate) fn encode_injective(
	slv: &mut LoweringContext<'_>,
	terms: &[solver::View<IntVal>],
	roles: InjectiveRoles,
	rhs: DoubleIntVal,
) -> Result<bool, LoweringError> {
	let Some(NormalForm { d, v, x, y }) = NormalForm::from_terms(slv, terms, roles, rhs) else {
		return Ok(false);
	};
	if !row_fits(slv, x, y, v, d) {
		return Ok(false);
	}
	let (v_min, v_max) = v.bounds(slv);
	if DoubleIntVal::from(v_max) - DoubleIntVal::from(v_min) + 1 > ENCODE_LIMIT {
		return Ok(false);
	}
	let x_values = x.domain(slv).iter().flatten().collect::<Vec<_>>();
	let y_values = y.domain(slv).iter().flatten().collect::<Vec<_>>();
	let v_values = v.domain(slv).iter().flatten().collect::<Vec<_>>();
	// The count is asked for before any literal is created, since asking a
	// term for an equality literal creates it.
	let most = 2 * v_values.len() + x_values.len() + y_values.len();
	if !slv.count_clauses_fit(most) {
		return Ok(false);
	}
	let mut clauses = 0;
	for &a in &v_values {
		let p = a.div_euclid(d);
		let q = a.rem_euclid(d);
		let v_eq = v.lit(slv, IntLitMeaning::Eq(a));
		if !x.in_domain(slv, p) || !y.in_domain(slv, q) {
			slv.add_clause([!v_eq])?;
			clauses += 1;
			continue;
		}
		let x_eq = x.lit(slv, IntLitMeaning::Eq(p));
		slv.add_clause([!v_eq, x_eq])?;
		let y_eq = y.lit(slv, IntLitMeaning::Eq(q));
		slv.add_clause([!v_eq, y_eq])?;
		clauses += 2;
	}
	for &p in &x_values {
		let mut clause = vec![!x.lit(slv, IntLitMeaning::Eq(p))];
		for &q in &y_values {
			let a = d * p + q;
			if v.in_domain(slv, a) {
				clause.push(v.lit(slv, IntLitMeaning::Eq(a)));
			}
		}
		slv.add_clause(clause)?;
		clauses += 1;
	}
	for &q in &y_values {
		let mut clause = vec![!y.lit(slv, IntLitMeaning::Eq(q))];
		for &p in &x_values {
			let a = d * p + q;
			if v.in_domain(slv, a) {
				clause.push(v.lit(slv, IntLitMeaning::Eq(a)));
			}
		}
		slv.add_clause(clause)?;
		clauses += 1;
	}
	slv.spend_count_clauses(clauses);
	Ok(true)
}

/// The literal that excludes `value` from `term`, which does not take it: the
/// bound literal when the value lies outside the bounds, the disequality
/// literal of the hole otherwise, or [`None`] for a value the initial domain
/// never held, whose exclusion needs no reason.
///
/// A hole inside the bounds that a removal made carries the literal of that
/// removal; the values between the bounds that have no literal are exactly the
/// ones the initial domain skipped.
fn excluded_lit<Ctx, IV>(term: &IV, ctx: &Ctx, value: IntVal) -> Option<Ctx::Atom>
where
	Ctx: ReasoningContext + ?Sized,
	IV: IntInspectionActions<Ctx>,
{
	let (min, max) = term.bounds(ctx);
	if value < min {
		Some(term.min_lit(ctx))
	} else if value > max {
		Some(term.max_lit(ctx))
	} else {
		term.try_lit(ctx, IntLitMeaning::NotEq(value))
	}
}

/// Whether `v = d·x + y` is a row the treatments here accept: `d` at least
/// two, `y` within `0..d`, and every value `d·x + y` representable, so that
/// the bound arithmetic cannot leave the [`IntVal`] range.
fn row_fits<E>(
	solver: &E,
	x: solver::View<IntVal>,
	y: solver::View<IntVal>,
	v: solver::View<IntVal>,
	d: IntVal,
) -> bool
where
	E: PostingActions + ?Sized,
	solver::View<IntVal>: IntInspectionActions<E>,
{
	if d < 2 {
		return false;
	}
	let (x_min, x_max) = x.bounds(solver);
	let (y_min, y_max) = y.bounds(solver);
	if y_min < 0 || y_max >= d {
		return false;
	}
	let (v_min, v_max) = v.bounds(solver);
	if v_min > v_max {
		return false;
	}
	let fits = |p: IntVal, q: IntVal| {
		IntVal::try_from(DoubleIntVal::from(d) * DoubleIntVal::from(p) + DoubleIntVal::from(q))
			.is_ok()
	};
	fits(x_min, 0) && fits(x_max, d - 1)
}

impl<IV> IntLinearInjectiveBounds<IV> {
	/// One round of the six bound updates, returning whether any bound moved.
	fn propagate_round<E>(&self, ctx: &mut E::PropagationContext<'_>) -> Result<bool, E::Conflict>
	where
		E: ReasoningEngine,
		IV: IntSolverActions<E>,
	{
		let d = self.d;
		let wide = DoubleIntVal::from(d);
		// Every value `d·x + y` fits an `IntVal` by the check at posting, and
		// the bounds only move inwards, so the conversions cannot fail.
		let packed = |p: IntVal, q: IntVal| {
			IntVal::try_from(wide * DoubleIntVal::from(p) + DoubleIntVal::from(q))
				.expect("a packed value fits")
		};
		let mut changed = false;

		let (x_min, x_max) = self.x.bounds(ctx);
		let (y_min, y_max) = self.y.bounds(ctx);
		let (v_min, v_max) = self.v.bounds(ctx);
		let lo = packed(x_min, y_min);
		if lo > v_min {
			self.v.tighten_min(ctx, lo, |ctx, reason| {
				reason.push(self.x.min_lit(ctx));
				reason.push(self.y.min_lit(ctx));
			})?;
			changed = true;
		}
		let hi = packed(x_max, y_max);
		if hi < v_max {
			self.v.tighten_max(ctx, hi, |ctx, reason| {
				reason.push(self.x.max_lit(ctx));
				reason.push(self.y.max_lit(ctx));
			})?;
			changed = true;
		}

		// A bound of `v` bounds `x` on its own, because `y` never leaves
		// `0..d`; the current bound of `y` sharpens that by one when the
		// remainder of the bound of `v` lies beyond it, and only then is the
		// literal of `y` part of the reason. The bounds of `v` lie within the
		// packed range after the updates above, so the quotients fit.
		let (v_min, v_max) = self.v.bounds(ctx);
		let quotient = |value: DoubleIntVal| IntVal::try_from(value).expect("a quotient fits");
		let from_v = quotient(DoubleIntVal::from(v_min).div_euclid(wide));
		let with_y = quotient(
			(DoubleIntVal::from(v_min) - DoubleIntVal::from(y_max) + wide - 1).div_euclid(wide),
		);
		if with_y > x_min {
			let needs_y = with_y > from_v;
			self.x.tighten_min(ctx, with_y, |ctx, reason| {
				reason.push(self.v.min_lit(ctx));
				if needs_y {
					reason.push(self.y.max_lit(ctx));
				}
			})?;
			changed = true;
		}
		let from_v = quotient(DoubleIntVal::from(v_max).div_euclid(wide));
		let with_y =
			quotient((DoubleIntVal::from(v_max) - DoubleIntVal::from(y_min)).div_euclid(wide));
		if with_y < x_max {
			let needs_y = with_y < from_v;
			self.x.tighten_max(ctx, with_y, |ctx, reason| {
				reason.push(self.v.max_lit(ctx));
				if needs_y {
					reason.push(self.y.min_lit(ctx));
				}
			})?;
			changed = true;
		}

		// With `x` bounded, the bounds of `v` bound `y` within the rows of
		// `x`; the results lie in `0..d` once they bite, so they fit.
		let (x_min, x_max) = self.x.bounds(ctx);
		let lo = DoubleIntVal::from(v_min) - wide * DoubleIntVal::from(x_max);
		if lo > DoubleIntVal::from(y_min) {
			self.y.tighten_min(ctx, quotient(lo), |ctx, reason| {
				reason.push(self.v.min_lit(ctx));
				reason.push(self.x.max_lit(ctx));
			})?;
			changed = true;
		}
		let hi = DoubleIntVal::from(v_max) - wide * DoubleIntVal::from(x_min);
		if hi < DoubleIntVal::from(y_max) {
			self.y.tighten_max(ctx, quotient(hi), |ctx, reason| {
				reason.push(self.v.max_lit(ctx));
				reason.push(self.x.min_lit(ctx));
			})?;
			changed = true;
		}
		Ok(changed)
	}
}

impl IntLinearInjectiveBounds<solver::View<IntVal>> {
	/// Create the propagator for `v = d·x + y` and post it in the solver,
	/// returning whether it was posted.
	///
	/// Nothing is posted, and `false` returned, when the row does not fit:
	/// `d` below two, a value of `y` outside `0..d`, or a value `d·x + y` that
	/// does not fit an `IntVal`. The caller is then expected to leave the row
	/// to the bounds propagators.
	pub fn post<E>(
		solver: &mut E,
		x: solver::View<IntVal>,
		y: solver::View<IntVal>,
		v: solver::View<IntVal>,
		d: IntVal,
	) -> bool
	where
		E: PostingActions + ?Sized,
		solver::View<IntVal>: IntInspectionActions<E>,
	{
		if !row_fits(solver, x, y, v, d) {
			return false;
		}
		solver.add_propagator(Box::new(Self { d, v, x, y }));
		true
	}

	/// Bring a normalized three-term equality that takes the injective shape
	/// into the normal form and post the propagator on it, returning whether
	/// it was posted. See `NormalForm::from_terms` for the refused rows.
	pub(crate) fn post_terms<E>(
		solver: &mut E,
		terms: &[solver::View<IntVal>],
		roles: InjectiveRoles,
		rhs: DoubleIntVal,
	) -> bool
	where
		E: PostingActions + ?Sized,
		solver::View<IntVal>: IntInspectionActions<E>,
	{
		match NormalForm::from_terms(solver, terms, roles, rhs) {
			Some(NormalForm { d, v, x, y }) => Self::post(solver, x, y, v, d),
			None => false,
		}
	}
}

impl<E, IV> Propagator<E> for IntLinearInjectiveBounds<IV>
where
	E: ReasoningEngine,
	IV: IntSolverActions<E>,
	E::Atom: BoolSolverActions<E>,
{
	fn initialize(&mut self, ctx: &mut E::InitializationContext<'_>) {
		ctx.set_priority(PriorityLevel::Low);
		self.x.enqueue_when(ctx, IntPropCond::Bounds);
		self.y.enqueue_when(ctx, IntPropCond::Bounds);
		self.v.enqueue_when(ctx, IntPropCond::Bounds);
		ctx.enqueue_now(true);
	}

	#[tracing::instrument(
		name = "int_linear_injective_bounds",
		target = "solver",
		level = "trace",
		skip(self, ctx)
	)]
	fn propagate(&mut self, ctx: &mut E::PropagationContext<'_>) -> Result<(), E::Conflict> {
		// Each round tightens a bound or ends the loop, so the rounds are
		// bounded by the widths of the domains; in practice two or three
		// suffice, and they spare the queue a round trip per bound.
		while self.propagate_round::<E>(ctx)? {}
		Ok(())
	}
}

impl IntLinearInjectiveDomain<solver::View<IntVal>> {
	/// Create the propagator for `v = d·x + y` and post it in the solver,
	/// returning whether it was posted.
	///
	/// Nothing is posted, and `false` returned, when the row does not fit the
	/// propagator: `d` below two, a value of `y` outside `0..d`, `v` ranging
	/// over more than `ENCODE_LIMIT` values, `x` or `y` over more than
	/// `MAX_RANGE`, or a value `d·x + y` that does not fit an `IntVal`. The
	/// caller is then expected to leave the row to the bounds propagators.
	pub fn post<E>(
		solver: &mut E,
		x: solver::View<IntVal>,
		y: solver::View<IntVal>,
		v: solver::View<IntVal>,
		d: IntVal,
	) -> bool
	where
		E: PostingActions + ?Sized,
		solver::View<IntVal>: IntInspectionActions<E>,
	{
		if !row_fits(solver, x, y, v, d) {
			return false;
		}
		let (x_min, x_max) = x.bounds(solver);
		let (_, y_max) = y.bounds(solver);
		let (v_min, v_max) = v.bounds(solver);
		if DoubleIntVal::from(v_max) - DoubleIntVal::from(v_min) + 1 > ENCODE_LIMIT {
			return false;
		}
		let range_x = DoubleIntVal::from(x_max) - DoubleIntVal::from(x_min) + 1;
		if range_x > MAX_RANGE || DoubleIntVal::from(y_max) >= MAX_RANGE {
			return false;
		}
		let mut y_init = vec![false; (y_max + 1) as usize];
		for q in y.domain(solver).iter().flatten() {
			y_init[q as usize] = true;
		}
		solver.add_propagator(Box::new(Self {
			d,
			support_x: vec![false; range_x as usize],
			support_y: vec![false; y_init.len()],
			v,
			x,
			x_min,
			y,
			y_init,
		}));
		true
	}

	/// Bring a normalized three-term equality that takes the injective shape
	/// into the normal form and post the propagator on it, returning whether
	/// it was posted. See `NormalForm::from_terms` for the refused rows.
	pub(crate) fn post_terms<E>(
		solver: &mut E,
		terms: &[solver::View<IntVal>],
		roles: InjectiveRoles,
		rhs: DoubleIntVal,
	) -> bool
	where
		E: PostingActions + ?Sized,
		solver::View<IntVal>: IntInspectionActions<E>,
	{
		match NormalForm::from_terms(solver, terms, roles, rhs) {
			Some(NormalForm { d, v, x, y }) => Self::post(solver, x, y, v, d),
			None => false,
		}
	}
}

impl<E, IV> Propagator<E> for IntLinearInjectiveDomain<IV>
where
	E: ReasoningEngine,
	IV: IntSolverActions<E>,
	E::Atom: BoolSolverActions<E>,
{
	#[tracing::instrument(
		name = "int_linear_injective_domain",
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
		let d = DoubleIntVal::from(self.d);
		let (v_min, v_max) = self.v.bounds(ctx);
		// The bound literals of `v` justify every value outside its bounds at
		// once; each is pushed at most once.
		let mut v_below = false;
		let mut v_above = false;
		let mut exclude_v = |ctx: &mut E::ExplanationContext<'_>,
		                     reason: &mut E::ReasonSink<'_>,
		                     value: DoubleIntVal| {
			if value < DoubleIntVal::from(v_min) {
				if !v_below {
					v_below = true;
					reason.push(self.v.min_lit(ctx));
				}
			} else if value > DoubleIntVal::from(v_max) {
				if !v_above {
					v_above = true;
					reason.push(self.v.max_lit(ctx));
				}
			} else {
				let value = IntVal::try_from(value).expect("a value between the bounds fits");
				debug_assert!(!self.v.in_domain(ctx, value));
				// A hole inside the bounds carries its own literal; a value the
				// initial domain never held needs no reason and has none.
				if let Some(lit) = self.v.try_lit(ctx, IntLitMeaning::NotEq(value)) {
					reason.push(lit);
				}
			}
		};
		let offset = IntVal::try_from(data >> 1).expect("the packed value index fits");
		match data & 1 {
			ROLE_X => {
				let p = DoubleIntVal::from(self.x_min) + DoubleIntVal::from(offset);
				let (y_min, y_max) = self.y.bounds(ctx);
				reason.push(self.y.min_lit(ctx));
				reason.push(self.y.max_lit(ctx));
				for q in y_min..=y_max {
					if !self.y_init[q as usize] {
						continue;
					}
					if self.y.in_domain(ctx, q) {
						exclude_v(ctx, reason, d * p + DoubleIntVal::from(q));
					} else if let Some(lit) = self.y.try_lit(ctx, IntLitMeaning::NotEq(q)) {
						reason.push(lit);
					}
				}
			}
			_ => {
				let q = DoubleIntVal::from(offset);
				let (x_min, x_max) = self.x.bounds(ctx);
				reason.push(self.x.min_lit(ctx));
				reason.push(self.x.max_lit(ctx));
				for p in x_min..=x_max {
					if self.x.in_domain(ctx, p) {
						exclude_v(ctx, reason, d * DoubleIntVal::from(p) + q);
					} else if let Some(lit) = self.x.try_lit(ctx, IntLitMeaning::NotEq(p)) {
						reason.push(lit);
					}
				}
			}
		}
	}

	fn initialize(&mut self, ctx: &mut E::InitializationContext<'_>) {
		ctx.set_priority(PriorityLevel::Low);
		self.x.enqueue_when(ctx, IntPropCond::Domain);
		self.y.enqueue_when(ctx, IntPropCond::Domain);
		self.v.enqueue_when(ctx, IntPropCond::Domain);
		ctx.enqueue_now(true);
	}

	#[tracing::instrument(
		name = "int_linear_injective_domain",
		target = "solver",
		level = "trace",
		skip(self, ctx)
	)]
	fn propagate(&mut self, ctx: &mut E::PropagationContext<'_>) -> Result<(), E::Conflict> {
		self.support_x.fill(false);
		self.support_y.fill(false);
		let d = self.d;
		for value in self.v.domain(ctx).iter().flatten() {
			let p = value.div_euclid(d);
			let q = value.rem_euclid(d);
			// The values `y` never took are a fact of the model.
			if !self.y_init.get(q as usize).copied().unwrap_or(false) {
				self.v.remove_val(ctx, value, NO_REASON)?;
				continue;
			}
			if !self.x.in_domain(ctx, p) {
				let lit = excluded_lit(&self.x, ctx, p);
				self.v
					.remove_val(ctx, value, |_, reason| reason.extend(lit))?;
				continue;
			}
			if !self.y.in_domain(ctx, q) {
				let lit = excluded_lit(&self.y, ctx, q);
				self.v
					.remove_val(ctx, value, |_, reason| reason.extend(lit))?;
				continue;
			}
			self.support_x[(p - self.x_min) as usize] = true;
			self.support_y[q as usize] = true;
		}
		for p in self.x.domain(ctx).iter().flatten() {
			let index = (p - self.x_min) as usize;
			if !self.support_x[index] {
				let data = ((index as u64) << 1) | ROLE_X;
				self.x.remove_val(ctx, p, |_, reason| reason.defer(data))?;
			}
		}
		for q in self.y.domain(ctx).iter().flatten() {
			if !self.support_y[q as usize] {
				let data = ((q as u64) << 1) | ROLE_Y;
				self.y.remove_val(ctx, q, |_, reason| reason.defer(data))?;
			}
		}
		Ok(())
	}
}

impl NormalForm {
	/// Bring a normalized three-term equality `t₀ + t₁ + t₂ = rhs` that takes
	/// the injective shape into the normal form `v = d·x + y`.
	///
	/// `roles` names which term is `x`, `y`, and `xy`; the terms may carry
	/// any signs and offsets. [`None`] is returned when a term is a constant,
	/// when `y` is fixed, or when a shift that makes the equality exact does
	/// not fit an `IntVal`. Whether the result is a row the treatments accept
	/// is a separate check, made when one is posted.
	pub(crate) fn from_terms<E>(
		solver: &E,
		terms: &[solver::View<IntVal>],
		roles: InjectiveRoles,
		rhs: DoubleIntVal,
	) -> Option<Self>
	where
		E: PostingActions + ?Sized,
		solver::View<IntVal>: IntInspectionActions<E>,
	{
		let coefficient = |t: &solver::View<IntVal>| match t.0 {
			IntView::Const(_) => None,
			IntView::Linear(lin) => {
				Some((lin.scale.get(), lin.offset, solver::View::from(lin.var)))
			}
			IntView::Bool(lin) => Some((lin.scale.get(), lin.offset, solver::View::from(lin.var))),
		};
		let (scale_x, offset_x, x_decision) = coefficient(&terms[roles.x])?;
		let (scale_xy, _, _) = coefficient(&terms[roles.xy])?;
		if scale_xy.abs() != 1 || terms[roles.y].val(solver).is_some() {
			return None;
		}
		// The sign that reads the packed term as `-xy`, so that the equality
		// becomes `xy = d·x + y + constant` once it is multiplied through.
		let sigma = NonZero::new(-scale_xy).unwrap();
		let x = if scale_x.signum() == sigma.get() {
			x_decision
		} else {
			-x_decision
		};
		let d = scale_x.abs();
		let signed_y = terms[roles.y] * sigma;
		let y_min = signed_y.min(solver);
		let y = signed_y + y_min.checked_neg()?;
		let packed = -(terms[roles.xy] * sigma);
		// `σ·rhs = d·x + σ·offset_x + y + y_min − packed`, so the packed term
		// less the constant part is `d·x + y`.
		let shift_v = DoubleIntVal::from(sigma.get()) * rhs
			- DoubleIntVal::from(sigma.get()) * DoubleIntVal::from(offset_x)
			- DoubleIntVal::from(y_min);
		let shift_v = IntVal::try_from(shift_v).ok()?;
		let (packed_min, packed_max) = packed.bounds(solver);
		let shifted =
			|b: IntVal| IntVal::try_from(DoubleIntVal::from(b) + DoubleIntVal::from(shift_v));
		if shifted(packed_min).is_err() || shifted(packed_max).is_err() {
			return None;
		}
		Some(Self {
			d,
			v: packed + shift_v,
			x,
			y,
		})
	}
}

/// Which term of an injective ternary equality plays which part, as indices
/// into the terms.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct InjectiveRoles {
	/// The term under the widest coefficient.
	pub(crate) x: usize,
	/// The term with a unit coefficient that the other two pack into.
	pub(crate) xy: usize,
	/// The term whose scaled values span fewer than the widest coefficient.
	pub(crate) y: usize,
}

/// The injective ternary shape among three terms, judged from their parts,
/// with the part each term plays, or [`None`] when they do not take it.
///
/// The shape is `xy = d·x + s·y` where the values `s·y` takes span fewer than
/// `d`: `x` carries the widest coefficient, `xy` a unit one, and `y` whatever
/// is left. Where both remaining terms are units the narrower one is `y`. A
/// scaled `y` arises when the model layer narrows a decision to two values,
/// which the solver then carries as a Boolean view with the step of the two
/// values as its scale. Signs do not matter, since negating a term keeps the
/// sum injective, and neither does the right-hand side, which is an offset on
/// `xy`.
pub(crate) fn injective_parts(
	parts: [TermPart; 3],
	comparator: LinComparator,
) -> Option<(census::Injective, InjectiveRoles)> {
	if comparator != LinComparator::Equal {
		return None;
	}
	let mut parts = [(0, parts[0]), (1, parts[1]), (2, parts[2])];
	parts.sort_by_key(|(_, p)| Reverse(p.scale.unsigned_abs()));
	let [(ix, x), (ia, a), (ib, b)] = parts;
	let d = IntVal::try_from(x.scale.unsigned_abs()).ok()?;
	if d == 1 {
		return None;
	}
	let unit = |p: &TermPart| p.scale.unsigned_abs() == 1;
	let ((iy, y), (ixy, xy)) = match (unit(&a), unit(&b)) {
		(true, true) if a.span() <= b.span() => ((ia, a), (ib, b)),
		(true, true) => ((ib, b), (ia, a)),
		(true, false) => ((ib, b), (ia, a)),
		(false, true) => ((ia, a), (ib, b)),
		(false, false) => return None,
	};
	let span_y = IntVal::try_from(y.scale.unsigned_abs())
		.ok()?
		.saturating_mul(y.span());
	if span_y >= d {
		return None;
	}
	Some((
		census::Injective {
			d,
			dom_x: x.span().saturating_add(1),
			dom_xy: xy.span().saturating_add(1),
			span_y,
		},
		InjectiveRoles {
			x: ix,
			xy: ixy,
			y: iy,
		},
	))
}

/// The injective ternary shape `xy = d·x + y` among the given terms, which is
/// what the flattening of a multi-dimensional array lookup produces, with the
/// part each term plays, or [`None`] when the terms do not take it.
///
/// The shape is recorded in the census and, when the lowering asks for it,
/// posted as [`IntLinearInjectiveDomain`]; otherwise it is left to the
/// propagators like any other three-term constraint.
pub(crate) fn injective_ternary(
	slv: &LoweringContext<'_>,
	terms: &[solver::View<IntVal>],
	comparator: LinComparator,
) -> Option<(census::Injective, InjectiveRoles)> {
	let [t0, t1, t2] = terms else {
		return None;
	};
	let parts = [
		term_part(slv, t0)?,
		term_part(slv, t1)?,
		term_part(slv, t2)?,
	];
	injective_parts(parts, comparator)
}

/// Give an injective ternary row to the treatment the lowering asks for, and
/// report whether it took the row.
///
/// Only a plain row is taken. A reified one, and a row the treatment refuses,
/// is left to the bounds propagators like every other three-term row.
pub(crate) fn lower_injective(
	slv: &mut LoweringContext<'_>,
	terms: &[solver::View<IntVal>],
	roles: InjectiveRoles,
	rhs: DoubleIntVal,
	r: Option<solver::View<bool>>,
) -> Result<bool, LoweringError> {
	if r.is_some() {
		return Ok(false);
	}
	Ok(match slv.injective() {
		InjectivePropagation::Bounds => false,
		InjectivePropagation::TernaryBounds => {
			IntLinearInjectiveBounds::post_terms(slv, terms, roles, rhs)
		}
		InjectivePropagation::Domain => {
			IntLinearInjectiveDomain::post_terms(slv, terms, roles, rhs)
		}
		InjectivePropagation::Clauses => encode_injective(slv, terms, roles, rhs)?,
	})
}

#[cfg(test)]
mod tests {
	use std::num::NonZero;

	use expect_test::expect;
	use itertools::Itertools;
	use tracing_test::traced_test;

	use crate::{
		IntSet, IntVal,
		actions::{IntDecisionActions, IntInspectionActions},
		constraints::{
			int_linear::{
				IntLinearInjectiveBounds, IntLinearInjectiveDomain, IntLinearLessEqBounds,
				LinComparator,
				LinearExplanation::Tight,
				TermPart, census,
				injective::{InjectiveRoles, injective_parts},
			},
			int_unique::IntUniqueDomain,
		},
		lower::InjectivePropagation,
		model::{Model, deserialize::AnyView as ModelView},
		solver::{self, IntLitMeaning, LiteralStrategy, Solver, Status},
	};

	/// Removing a value of `x` removes the whole row of `v` it indexes, with
	/// the one literal of that removal as the reason.
	#[test]
	#[traced_test]
	fn block() {
		let (mut slv, x, y, v) = solver_with(
			IntSet::from(0..=2),
			IntSet::from(0..=9),
			IntSet::from(0..=29),
		);
		assert!(IntLinearInjectiveDomain::post(&mut slv, x, y, v, 10));
		slv.assign_int_lit(x, IntLitMeaning::NotEq(1));
		let propagated = slv.propagate_next().unwrap();

		assert_eq!(v.domain(&slv), IntSet::from_iter([0..=9, 20..=29]));
		assert_eq!(x.domain(&slv), IntSet::from_iter([0..=0, 2..=2]));
		assert_eq!(y.domain(&slv), IntSet::from(0..=9));
		assert_eq!(propagated.len(), 10);
		for value in 10..=19 {
			let lit = v.lit(&mut slv, IntLitMeaning::NotEq(value));
			assert!(propagated.contains(&lit), "missing {lit:?}");
		}
	}

	/// Every solution of `v = d·x + y` over the initial domains, sorted.
	fn expected_solutions(d: IntVal, x: &IntSet, y: &IntSet, v: &IntSet) -> Vec<Vec<IntVal>> {
		let mut solns = Vec::new();
		for p in x.iter().flatten() {
			for q in y.iter().flatten() {
				let value = d * p + q;
				if v.iter().flatten().contains(&value) {
					solns.push(vec![p, q, value]);
				}
			}
		}
		solns.sort();
		solns
	}

	/// Explanations under conflict analysis: two rows share `x` and pack their
	/// own `y`, the four selectors and keys must differ, and the least `x`
	/// that admits it is only proved through the reasons the propagator
	/// builds.
	#[test]
	#[traced_test]
	fn explanations() {
		let d = 4;
		let x = IntSet::from(0..=3);
		let y = IntSet::from(0..=3);
		let v1 = IntSet::from_iter([1..=1, 4..=5, 9..=9, 14..=14]);
		let v2 = IntSet::from_iter([1..=3, 6..=6, 9..=9, 13..=15]);
		let mut brute: Option<IntVal> = None;
		for p in x.iter().flatten() {
			for q1 in y.iter().flatten() {
				for q2 in y.iter().flatten() {
					let k1 = d * p + q1;
					let k2 = d * p + q2;
					let keys = [q1, q2, k1, k2];
					if v1.iter().flatten().contains(&k1)
						&& v2.iter().flatten().contains(&k2)
						&& keys.iter().unique().count() == keys.len()
					{
						brute = Some(brute.map_or(p, |b| b.min(p)));
					}
				}
			}
		}
		let (mut slv, vx, vy1, vv1) = solver_with(x, y.clone(), v1);
		let mut decision = |dom: IntSet| {
			slv.new_int_decision(dom)
				.order_literals(LiteralStrategy::Eager)
				.direct_literals(LiteralStrategy::Eager)
				.view()
		};
		let vy2 = decision(y);
		let vv2 = decision(v2);
		assert!(IntLinearInjectiveDomain::post(&mut slv, vx, vy1, vv1, d));
		assert!(IntLinearInjectiveDomain::post(&mut slv, vx, vy2, vv2, d));
		IntUniqueDomain::post(&mut slv, vec![vy1, vy2, vv1, vv2]);
		let (status, opt) = slv.solve().minimize(vx);
		assert_eq!(status, Status::Complete);
		assert_eq!(opt, brute);
	}

	/// One pass removes the values of `x` and `y` that no value of `v` reaches,
	/// holes included: the interior values `6` and `8` of `y` go, which a
	/// bounds propagator could never remove.
	#[test]
	#[traced_test]
	fn holes() {
		let (mut slv, x, y, v) = solver_with(
			IntSet::from(0..=2),
			IntSet::from(0..=9),
			IntSet::from_iter([5..=5, 17..=17]),
		);
		assert!(IntLinearInjectiveDomain::post(&mut slv, x, y, v, 10));
		let propagated = slv.propagate_next().unwrap();

		assert_eq!(x.domain(&slv), IntSet::from(0..=1));
		assert_eq!(y.domain(&slv), IntSet::from_iter([5..=5, 7..=7]));
		assert_eq!(v.domain(&slv), IntSet::from_iter([5..=5, 17..=17]));
		for lit in [
			x.lit(&mut slv, IntLitMeaning::Less(2)),
			y.lit(&mut slv, IntLitMeaning::NotEq(6)),
			y.lit(&mut slv, IntLitMeaning::NotEq(8)),
		] {
			assert!(propagated.contains(&lit), "missing {lit:?}");
		}
	}

	/// The domain propagator and the two bounds propagators agree on every
	/// solution set of the oracle instances.
	#[test]
	#[traced_test]
	fn matches_bounds() {
		for d in [2, 3, 7] {
			let x = IntSet::from_iter([-2..=0, 2..=3]);
			let y = IntSet::from_iter([0..=0, (d - 1)..=(d - 1)]);
			let v = IntSet::from_iter([-2 * d..=d, (2 * d + 1)..=(4 * d)]);
			let solve = |domain: bool| {
				let (mut slv, vx, vy, vv) = solver_with(x.clone(), y.clone(), v.clone());
				if domain {
					assert!(IntLinearInjectiveDomain::post(&mut slv, vx, vy, vv, d));
				} else {
					let scale = NonZero::new(d).unwrap();
					IntLinearLessEqBounds::post(&mut slv, [vx * scale, vy, -vv], 0, Tight);
					IntLinearLessEqBounds::post(&mut slv, [-(vx * scale), -vy, vv], 0, Tight);
				}
				let mut solns = Vec::new();
				let vars = vec![vx, vy, vv];
				let status = slv
					.solve()
					.all_solutions(vars.clone())
					.collect_solutions_in(vars, &mut solns)
					.satisfy();
				assert_eq!(status, Status::Complete);
				solns.sort();
				solns
			};
			assert_eq!(solve(true), solve(false), "d = {d}");
		}
	}

	/// Against brute force: every combination of multiplier, width of `y`, and
	/// holes in all three domains has exactly the solutions of `v = d·x + y`.
	#[test]
	#[traced_test]
	fn oracle() {
		let with_holes = |lo: IntVal, hi: IntVal, step: IntVal| {
			IntSet::from_iter((lo..=hi).filter(|v| v % step != 1).map(|v| v..=v))
		};
		for d in [2, 3, 5, 10] {
			for y_max in [0, 1, d - 1] {
				let x = with_holes(-3, 4, 3);
				let y = with_holes(0, y_max, 4);
				let v = with_holes(-3 * d, 5 * d, 5);
				let (mut slv, vx, vy, vv) = solver_with(x.clone(), y.clone(), v.clone());
				assert!(IntLinearInjectiveDomain::post(&mut slv, vx, vy, vv, d));
				let mut solns = Vec::new();
				let vars = vec![vx, vy, vv];
				let status = slv
					.solve()
					.all_solutions(vars.clone())
					.collect_solutions_in(vars, &mut solns)
					.satisfy();
				assert_eq!(status, Status::Complete);
				solns.sort();
				assert_eq!(
					solns,
					expected_solutions(d, &x, &y, &v),
					"d = {d}, y_max = {y_max}"
				);
			}
		}
	}

	/// Run the first `propagators` propagators until none is enqueued,
	/// returning every literal they propagated.
	fn propagate_all(slv: &mut Solver, propagators: u32) -> Vec<solver::View<bool>> {
		let mut propagated = Vec::new();
		while (0..propagators).any(|p| slv.propagator_enqueued(p)) {
			propagated.extend(slv.propagate_next().unwrap());
		}
		propagated
	}

	/// The rows the propagators refuse fall back to the caller: a multiplier
	/// below two and a `y` outside `0..d` for both; for the domain propagator
	/// also a packed term wider than the encoding limit and a range of `x`
	/// beyond its own limit, which the bounds propagator takes.
	#[test]
	#[traced_test]
	fn refused() {
		let (mut slv, x, y, v) = solver_with(
			IntSet::from(0..=2),
			IntSet::from(0..=9),
			IntSet::from(0..=29),
		);
		for post in [
			IntLinearInjectiveDomain::post::<Solver>,
			IntLinearInjectiveBounds::post::<Solver>,
		] {
			assert!(!post(&mut slv, x, y, v, 1));
			assert!(!post(&mut slv, x, y, v, 9));
			assert!(!post(&mut slv, x, y + 1, v, 10));
		}
		let (mut slv, x, y, v) = solver_with(
			IntSet::from(0..=2),
			IntSet::from(0..=9),
			IntSet::from(0..=4096),
		);
		assert!(!IntLinearInjectiveDomain::post(&mut slv, x, y, v, 10));
		assert!(IntLinearInjectiveBounds::post(&mut slv, x, y, v, 10));
		let (mut slv, x, y, v) = solver_with(
			IntSet::from(0..=(1 << 16)),
			IntSet::from(0..=9),
			IntSet::from(0..=29),
		);
		assert!(!IntLinearInjectiveDomain::post(&mut slv, x, y, v, 10));
		assert!(IntLinearInjectiveBounds::post(&mut slv, x, y, v, 10));
	}

	/// The general shape: a scaled Boolean `y`, a negative coefficient on the
	/// packed term, an offset on `x`, and a non-zero right-hand side. This is
	/// the AVR key of elitserien, `key = 3·contestant + hap` with `hap` a
	/// Boolean view `2·b + 1`, posted through the term interface.
	#[test]
	#[traced_test]
	fn scaled_y() {
		let mut slv: Solver = Solver::default();
		let contestant = slv
			.new_int_decision(1..=14)
			.order_literals(LiteralStrategy::Eager)
			.direct_literals(LiteralStrategy::Eager)
			.view();
		let b = solver::View::<IntVal>::from(slv.new_bool_decision());
		let key = slv
			.new_int_decision(IntSet::from_iter([7..=7, 9..=10, 44..=44]))
			.order_literals(LiteralStrategy::Eager)
			.direct_literals(LiteralStrategy::Eager)
			.view();
		// `-(key + 1) + 3·(contestant + 1) + (2·b + 1) = 2`, that is
		// `key = 3·contestant + 2·b + 1`; the key `44` is reached by no pair.
		let terms = [
			-(key + 1),
			(contestant + 1) * NonZero::new(3).unwrap(),
			b * NonZero::new(2).unwrap() + 1,
		];
		let roles = InjectiveRoles { x: 1, xy: 0, y: 2 };
		assert!(IntLinearInjectiveDomain::post_terms(
			&mut slv, &terms, roles, 2
		));
		slv.expect_solutions(
			&[contestant, b, key],
			expect![[r#"
    2, 0, 7
    2, 1, 9
    3, 0, 10"#]],
		);
	}

	/// A solver with eager literals on three decisions over the given domains.
	fn solver_with(
		x: IntSet,
		y: IntSet,
		v: IntSet,
	) -> (
		Solver,
		solver::View<IntVal>,
		solver::View<IntVal>,
		solver::View<IntVal>,
	) {
		let mut slv: Solver = Solver::default();
		let mut decision = |dom: IntSet| {
			slv.new_int_decision(dom)
				.order_literals(LiteralStrategy::Eager)
				.direct_literals(LiteralStrategy::Eager)
				.view()
		};
		let x = decision(x);
		let y = decision(y);
		let v = decision(v);
		(slv, x, y, v)
	}

	/// The bounds propagator on the worked example of the plan: the least
	/// value of `v` has remainder `20`, beyond the greatest `y`, so `x = 5`
	/// has no support and the bound of `x` is `6`, one above `min v div d`;
	/// that in turn raises `v`. The bound of `x` from `v` alone is explained
	/// with the one literal of `v`.
	#[test]
	#[traced_test]
	fn ternary_bounds() {
		let (mut slv, x, y, v) = solver_with(
			IntSet::from(0..=14),
			IntSet::from(0..=19),
			IntSet::from(125..=300),
		);
		assert!(IntLinearInjectiveBounds::post(&mut slv, x, y, v, 21));
		let propagated = propagate_all(&mut slv, 1);
		assert_eq!(x.domain(&slv), IntSet::from(6..=14));
		assert_eq!(y.domain(&slv), IntSet::from(0..=19));
		assert_eq!(v.domain(&slv), IntSet::from(126..=300));
		assert_eq!(
			propagated,
			vec![
				x.lit(&mut slv, IntLitMeaning::GreaterEq(6)),
				v.lit(&mut slv, IntLitMeaning::GreaterEq(126)),
			]
		);

		// With `x` fixed the bounds of `v` bound `y` within its row.
		slv.assign_int_lit(x, IntLitMeaning::Eq(7));
		let propagated = propagate_all(&mut slv, 1);
		assert_eq!(v.domain(&slv), IntSet::from(147..=166));
		assert_eq!(y.domain(&slv), IntSet::from(0..=19));
		assert_eq!(
			propagated,
			vec![
				v.lit(&mut slv, IntLitMeaning::GreaterEq(147)),
				v.lit(&mut slv, IntLitMeaning::Less(167)),
			]
		);
	}

	/// The explanations of the bounds propagator under conflict analysis, on
	/// the instance of `explanations`.
	#[test]
	#[traced_test]
	fn ternary_bounds_explanations() {
		let d = 4;
		let x = IntSet::from(0..=3);
		let y = IntSet::from(0..=3);
		let v1 = IntSet::from_iter([1..=1, 4..=5, 9..=9, 14..=14]);
		let v2 = IntSet::from_iter([1..=3, 6..=6, 9..=9, 13..=15]);
		let mut brute: Option<IntVal> = None;
		for p in x.iter().flatten() {
			for q1 in y.iter().flatten() {
				for q2 in y.iter().flatten() {
					let k1 = d * p + q1;
					let k2 = d * p + q2;
					let keys = [q1, q2, k1, k2];
					if v1.iter().flatten().contains(&k1)
						&& v2.iter().flatten().contains(&k2)
						&& keys.iter().unique().count() == keys.len()
					{
						brute = Some(brute.map_or(p, |b| b.min(p)));
					}
				}
			}
		}
		let (mut slv, vx, vy1, vv1) = solver_with(x, y.clone(), v1);
		let mut decision = |dom: IntSet| {
			slv.new_int_decision(dom)
				.order_literals(LiteralStrategy::Eager)
				.direct_literals(LiteralStrategy::Eager)
				.view()
		};
		let vy2 = decision(y);
		let vv2 = decision(v2);
		assert!(IntLinearInjectiveBounds::post(&mut slv, vx, vy1, vv1, d));
		assert!(IntLinearInjectiveBounds::post(&mut slv, vx, vy2, vv2, d));
		IntUniqueDomain::post(&mut slv, vec![vy1, vy2, vv1, vv2]);
		let (status, opt) = slv.solve().minimize(vx);
		assert_eq!(status, Status::Complete);
		assert_eq!(opt, brute);
	}

	/// The bounds propagator and the two general bounds propagators reach the
	/// same bounds at the root and the same solution sets, on every instance
	/// of the oracle and on rows where `y` does not span `0..d`.
	#[test]
	#[traced_test]
	fn ternary_bounds_matches_pair() {
		let with_holes = |lo: IntVal, hi: IntVal, step: IntVal| {
			IntSet::from_iter((lo..=hi).filter(|v| v % step != 1).map(|v| v..=v))
		};
		for d in [2, 3, 5, 10, 21] {
			for y_max in [0, 1, (d - 1) / 2, d - 1] {
				let x = with_holes(-3, 4, 3);
				let y = with_holes(0, y_max, 4);
				let v = with_holes(-3 * d + 1, 5 * d - 1, 5);
				let post = |slv: &mut Solver, vx, vy, vv, ternary: bool| {
					if ternary {
						assert!(IntLinearInjectiveBounds::post(slv, vx, vy, vv, d));
					} else {
						let scale = NonZero::new(d).unwrap();
						IntLinearLessEqBounds::post(slv, [vx * scale, vy, -vv], 0, Tight);
						IntLinearLessEqBounds::post(slv, [-(vx * scale), -vy, vv], 0, Tight);
					}
				};
				// The root bounds and the solutions come from separate solvers,
				// since a stepped propagation is not followed by a search. The
				// harness does not re-enqueue a propagator for its own changes,
				// so the two general propagators are driven to their fixpoint
				// by rebuilding the solver on the narrowed domains until
				// nothing moves; the specialised one reaches its fixpoint
				// in one call.
				let within = |set: &IntSet, (lo, hi): (IntVal, IntVal)| {
					IntSet::from_iter(
						set.iter()
							.flatten()
							.filter(|&a| lo <= a && a <= hi)
							.map(|a| a..=a),
					)
				};
				let run = |ternary: bool| {
					let mut doms = (x.clone(), y.clone(), v.clone());
					let mut rounds = 0;
					let bounds = loop {
						rounds += 1;
						let (mut slv, vx, vy, vv) =
							solver_with(doms.0.clone(), doms.1.clone(), doms.2.clone());
						post(&mut slv, vx, vy, vv, ternary);
						propagate_all(&mut slv, if ternary { 1 } else { 2 });
						let bounds = [vx.bounds(&slv), vy.bounds(&slv), vv.bounds(&slv)];
						let next = (
							within(&doms.0, bounds[0]),
							within(&doms.1, bounds[1]),
							within(&doms.2, bounds[2]),
						);
						if next == doms {
							break bounds;
						}
						doms = next;
					};
					// The first round narrows the domains and the second
					// confirms that nothing moves on them.
					if ternary {
						assert!(
							rounds <= 2,
							"the specialised propagator stopped short of its fixpoint"
						);
					}
					let (mut slv, vx, vy, vv) = solver_with(x.clone(), y.clone(), v.clone());
					post(&mut slv, vx, vy, vv, ternary);
					let mut solns = Vec::new();
					let vars = vec![vx, vy, vv];
					let status = slv
						.solve()
						.all_solutions(vars.clone())
						.collect_solutions_in(vars, &mut solns)
						.satisfy();
					assert_eq!(status, Status::Complete);
					solns.sort();
					(bounds, solns)
				};
				let (bounds, solns) = run(true);
				assert_eq!(
					run(false),
					(bounds, solns.clone()),
					"d = {d}, y_max = {y_max}"
				);
				assert_eq!(
					solns,
					expected_solutions(d, &x, &y, &v),
					"d = {d}, y_max = {y_max}"
				);
			}
		}
	}

	/// Every small weighted sum that holds a group of like terms, checked with
	/// the like terms gathered by each rule against the same constraint left
	/// The injective ternary rows a model produces reach the domain consistent
	/// propagator through the lowering option, and agree with the bounds
	/// propagators on every solution: the plain lookup, a scaled `y` with
	/// offsets and a negative packed term, and the same rows reified, which
	/// stay on the bounds propagators.
	#[test]
	fn test_injective_lowering_matches_bounds() {
		let solutions = |scale_x: IntVal,
		                 scale_y: IntVal,
		                 scale_xy: IntVal,
		                 rhs: IntVal,
		                 reified: bool,
		                 injective: InjectivePropagation| {
			let mut prb = Model::default();
			let x = prb.new_int_decision(IntSet::from_iter([0..=1, 3..=4]));
			let y = prb.new_int_decision(IntSet::from_iter([0..=0, 2..=2]));
			let xy = prb.new_int_decision(IntSet::from_iter([-40..=-30, -12..=3, 5..=6, 11..=24]));
			let mut vars = vec![ModelView::from(x), ModelView::from(y), ModelView::from(xy)];
			let r = reified.then(|| prb.new_bool_decision());
			let lin = prb
				.linear(x * scale_x + y * scale_y + xy * scale_xy)
				.eq(rhs);
			if let Some(r) = r {
				vars.push(ModelView::from(r));
				lin.implied_by(r).post().unwrap();
			} else {
				lin.post().unwrap();
			}
			let (mut slv, map): (Solver, _) = prb.lower().injective(injective).to_solver().unwrap();
			// The unreified row is one specialised propagator, no propagator
			// under the clause encoding, or two bounds propagators; the
			// reified row stays on the bounds propagators.
			let propagators = slv.engine.borrow().propagators.len();
			match (injective, reified) {
				(InjectivePropagation::TernaryBounds | InjectivePropagation::Domain, false) => {
					assert_eq!(propagators, 1);
				}
				(InjectivePropagation::Clauses, false) => assert_eq!(propagators, 0),
				_ => assert_eq!(propagators, 2),
			}
			let vars = vars
				.into_iter()
				.map(|v| map.get_any(&mut slv, v))
				.collect_vec();
			let mut solns = Vec::new();
			let status = slv
				.solve()
				.all_solutions(vars.clone())
				.collect_solutions_in(vars, &mut solns)
				.satisfy();
			assert_eq!(status, Status::Complete);
			solns.sort();
			solns
		};
		for (scale_x, scale_y, scale_xy, rhs) in [(5, 1, -1, 0), (-5, 2, 1, 3), (5, -1, -1, -7)] {
			for reified in [false, true] {
				let bounds = solutions(
					scale_x,
					scale_y,
					scale_xy,
					rhs,
					reified,
					InjectivePropagation::Bounds,
				);
				assert!(!bounds.is_empty());
				for injective in [
					InjectivePropagation::TernaryBounds,
					InjectivePropagation::Domain,
					InjectivePropagation::Clauses,
				] {
					let other = solutions(scale_x, scale_y, scale_xy, rhs, reified, injective);
					assert_eq!(
						bounds, other,
						"scale_x = {scale_x}, scale_y = {scale_y}, scale_xy = {scale_xy}, rhs = {rhs}, reified = {reified}, {injective:?}"
					);
				}
			}
		}
	}

	/// A row whose packed term is wider than the encoding limit stays on the
	/// two bounds propagators under the clause encoding and the domain
	/// propagator, and goes to the one specialised bounds propagator.
	#[test]
	#[traced_test]
	fn test_injective_lowering_cap() {
		for (injective, propagators) in [
			(InjectivePropagation::Bounds, 2),
			(InjectivePropagation::TernaryBounds, 1),
			(InjectivePropagation::Domain, 2),
			(InjectivePropagation::Clauses, 2),
		] {
			let mut prb = Model::default();
			let x = prb.new_int_decision(0..=499);
			let y = prb.new_int_decision(0..=9);
			let xy = prb.new_int_decision(0..=4999);
			prb.linear(x * 10 + y - xy).eq(0).post().unwrap();
			let (slv, _): (Solver, _) = prb.lower().injective(injective).to_solver().unwrap();
			assert_eq!(
				slv.engine.borrow().propagators.len(),
				propagators,
				"{injective:?}"
			);
		}
	}

	#[test]
	fn test_injective_parts() {
		let part = |scale: IntVal, min: IntVal, max: IntVal| TermPart {
			max,
			min,
			offset: 0,
			scale,
		};
		// A lookup into a `96 × 20` array flattens to `xy = 20·x + y`, which
		// normalisation states as `xy - 20·x - y = 0`.
		let shape =
			|parts: [TermPart; 3]| injective_parts(parts, LinComparator::Equal).map(|(i, _)| i);
		let roles =
			|parts: [TermPart; 3]| injective_parts(parts, LinComparator::Equal).map(|(_, r)| r);
		let lookup = [part(1, 0, 1919), part(-20, 0, 95), part(-1, 0, 19)];
		assert_eq!(
			shape(lookup),
			Some(census::Injective {
				d: 20,
				dom_x: 96,
				dom_xy: 1920,
				span_y: 19,
			})
		);
		// The terms may come in any order and with any signs.
		let shuffled = [part(20, 0, 95), part(1, 0, 19), part(-1, 0, 1919)];
		assert_eq!(roles(lookup), Some(InjectiveRoles { x: 1, xy: 0, y: 2 }));
		assert_eq!(shape(shuffled), shape(lookup));
		assert_eq!(roles(shuffled), Some(InjectiveRoles { x: 0, xy: 2, y: 1 }));
		// A `y` spanning as many values as `d` reaches the next row, so the
		// sum is no longer injective.
		let wide = [part(1, 0, 1919), part(-20, 0, 95), part(-1, 0, 20)];
		assert_eq!(shape(wide), None);
		// Where both unit terms are narrow the narrower one is `y`.
		let narrow = [part(1, 0, 5), part(-10, 0, 1), part(-1, 0, 3)];
		assert_eq!(shape(narrow).map(|i| (i.span_y, i.dom_xy)), Some((3, 6)));
		// Three unit coefficients are another shape.
		let units = [part(1, 0, 5), part(-1, 0, 1), part(-1, 0, 3)];
		assert_eq!(shape(units), None);
		// A scaled `y` keeps the shape as long as the values it takes stay
		// within one row: `2·y` over `0..3` reaches `6`, below `10`.
		let scaled = [part(1, 0, 5), part(-10, 0, 1), part(-2, 0, 3)];
		assert_eq!(shape(scaled).map(|i| (i.d, i.span_y)), Some((10, 6)));
		// `2·y` over `0..5` reaches `10`, the next row.
		let scaled_wide = [part(1, 0, 5), part(-10, 0, 1), part(-2, 0, 5)];
		assert_eq!(shape(scaled_wide), None);
		// The AVR key of elitserien, `3·contestant + hap`, once the bye value
		// is gone from `hap` and it is a Boolean view `2·b + 1`.
		let avr = [part(3, 1, 14), part(2, 0, 1), part(-1, 4, 45)];
		assert_eq!(
			shape(avr),
			Some(census::Injective {
				d: 3,
				dom_x: 14,
				dom_xy: 42,
				span_y: 2,
			})
		);
		// Two coefficients as wide as each other leave no unit term for `xy`
		// unless the third is one, and then the scaled term reaches the next
		// row.
		let tied = [part(3, 0, 5), part(3, 0, 1), part(-1, 0, 20)];
		assert_eq!(shape(tied), None);
		// Only an equality is the lookup.
		assert_eq!(injective_parts(lookup, LinComparator::LessEq), None);
		assert_eq!(injective_parts(lookup, LinComparator::NotEqual), None);
	}
}
