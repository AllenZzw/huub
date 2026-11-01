//! The two-term linear equality whose domains admit one solution per value
//! of each term, which is a conjunction of equality literals rather than a
//! sum.
//!
//! [`unique_two_term_solution`] recognises the row from the coefficients and
//! the bounds, with Bezout's identity deciding whether a right-hand side is
//! reachable at all, [`encode_unique`] states it as clauses over the two
//! equality literals, and [`IntEq`] is the model constraint that a two-term
//! equality simplifies to when it aliases one decision to another.

use crate::{
	DeepClone, IntVal,
	actions::{
		InitActions, IntDecisionActions, IntInitActions, IntInspectionActions, IntPropCond,
		IntPropagationActions, ReasonActions, ReasoningEngine, SimplificationActions,
	},
	constraints::{
		BoolModelActions, Constraint, IntModelActions, IntSolverActions, NO_REASON, Propagator,
		SimplificationStatus,
		int_linear::{DoubleIntVal, IntLinear, LinComparator, TermPart, gcd, term_part},
	},
	helpers::overflow::OverflowPossible,
	lower::{EncodeLevel, LoweringContext, LoweringError},
	model, solver,
	solver::{IntLitMeaning, queue::PriorityLevel},
};

/// The solutions of a two-term linear equality whose terms' domains admit at
/// most one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum UniqueSolution {
	/// The one assignment that satisfies the equality, as the values the terms
	/// take, in the order the terms are given.
	Assignment([IntVal; 2]),
	/// No assignment of the terms satisfies the equality.
	Unsatisfiable,
}

/// Whether the solutions of `s₁·x₁ + s₂·x₂ = c` that lie in decision spans of
/// `span₁` and `span₂` number at most one.
///
/// Solutions form a lattice in which `x₁` steps by `s₂/g` and `x₂` by `s₁/g`,
/// where `g = gcd(s₁, s₂)`, so at most one lies in the domains exactly when one
/// span is narrower than the corresponding step. The right-hand side does not
/// enter: it decides *which* lattice points exist, not how far apart they are.
///
/// Taking the divisor is what makes this sound. Comparing a span against `s₂`
/// alone declares `2·b₁ + 2·b₂ = 2` to have one solution when it has two.
fn admits_one_solution(s1: IntVal, span1: IntVal, s2: IntVal, span2: IntVal) -> bool {
	let Ok(g) = IntVal::try_from(gcd(s1.unsigned_abs(), s2.unsigned_abs())) else {
		return false;
	};
	span1 < s2.abs() / g || span2 < s1.abs() / g
}

/// The greatest common divisor of two values together with the Bézout
/// coefficient of the first, computed using the extended Euclidean algorithm.
///
/// Returns `(g, u)` such that `a·u ≡ g (mod b)`, with `g` non-negative. The
/// coefficient is bounded by `|b| / 2g`, so double-width arithmetic over
/// [`IntVal`] coefficients cannot overflow here.
fn bezout(a: DoubleIntVal, b: DoubleIntVal) -> (DoubleIntVal, DoubleIntVal) {
	let (mut old_r, mut r) = (a, b);
	let (mut old_u, mut u) = (1, 0);
	while r != 0 {
		let q = old_r.div_euclid(r);
		(old_r, r) = (r, old_r - q * r);
		(old_u, u) = (u, old_u - q * u);
	}
	if old_r < 0 {
		(-old_r, -old_u)
	} else {
		(old_r, old_u)
	}
}

/// The assignment satisfying `t₀ + t₁ = rhs` when the bounds of the two terms
/// admit at most one, judged from the bounds alone.
///
/// Returns [`None`] when uniqueness cannot be established, which is the case
/// the caller must leave to the propagators: a conjunction of equality literals
/// would then exclude solutions rather than restate them.
fn unique_assignment(p0: TermPart, p1: TermPart, rhs: DoubleIntVal) -> Option<UniqueSolution> {
	if !admits_one_solution(p0.scale, p0.span(), p1.scale, p1.span()) {
		return None;
	}

	// Whichever decision's span is narrower than the step its solutions take
	// carries at most one candidate, so solving for that one and deriving the
	// other is what makes the answer unique. Leading with the other decision
	// would leave several candidates to choose between.
	let (g, _) = bezout(p0.scale.into(), p1.scale.into());
	let swapped = DoubleIntVal::from(p0.span()) >= DoubleIntVal::from(p1.scale).abs() / g;
	let (narrow, wide) = if swapped { (p1, p0) } else { (p0, p1) };

	let c = rhs
		.checked_sub(narrow.offset.into())?
		.checked_sub(wide.offset.into())?;
	let (g, u) = bezout(narrow.scale.into(), wide.scale.into());
	// The sum only takes multiples of the common divisor of the coefficients.
	if c % g != 0 {
		return Some(UniqueSolution::Unsatisfiable);
	}
	let step = DoubleIntVal::from(wide.scale).abs() / g;
	// `u·(c/g)` solves the equality for the narrow decision, but neither factor
	// is bounded by the step, so both are reduced before they are multiplied.
	let base = (u.rem_euclid(step) * (c / g).rem_euclid(step)).rem_euclid(step);
	let min = DoubleIntVal::from(narrow.min);
	let val = min + (base - min).rem_euclid(step);
	if val > narrow.max.into() {
		return Some(UniqueSolution::Unsatisfiable);
	}
	let rest = c.checked_sub(DoubleIntVal::from(narrow.scale) * val)?;
	let wide_scale = DoubleIntVal::from(wide.scale);
	debug_assert_eq!(rest % wide_scale, 0, "the step divides the remainder");
	let wide_val = rest / wide_scale;
	if !(DoubleIntVal::from(wide.min)..=wide.max.into()).contains(&wide_val) {
		return Some(UniqueSolution::Unsatisfiable);
	}

	// The caller asks for equality literals on the terms, so the values are
	// those of the terms, which read the decisions back through their own
	// scale and offset.
	let (n, w) = (narrow.value(val)?, wide.value(wide_val)?);
	Some(UniqueSolution::Assignment(if swapped {
		[w, n]
	} else {
		[n, w]
	}))
}

/// State a two-term row whose domains admit at most one solution as clauses
/// over its two equality literals, and report whether it was stated.
///
/// The domains admit at most one solution, so the constraint states a
/// conjunction of two equality literals rather than a sum, and a handful of
/// clauses says all of it. The literals are only asked for once the level
/// admits this shape, because asking for one creates it in the solver; below
/// [`EncodeLevel::UniqueTwoTerm`] the row is left to the propagators.
pub(crate) fn encode_unique(
	slv: &mut LoweringContext<'_>,
	terms: &[solver::View<IntVal>],
	comparator: LinComparator,
	solution: UniqueSolution,
	r: Option<solver::View<bool>>,
	full_reif: bool,
) -> Result<bool, LoweringError> {
	if slv.encode_level() < EncodeLevel::UniqueTwoTerm {
		return Ok(false);
	}
	let assignment = match solution {
		UniqueSolution::Assignment(vals) => Some([
			terms[0].lit(slv, IntLitMeaning::Eq(vals[0])),
			terms[1].lit(slv, IntLitMeaning::Eq(vals[1])),
		]),
		UniqueSolution::Unsatisfiable => None,
	};
	if comparator == LinComparator::Equal {
		match (assignment, r) {
			(Some([e0, e1]), None) => {
				slv.add_clause([e0])?;
				slv.add_clause([e1])?;
			}
			(Some([e0, e1]), Some(r)) => {
				slv.add_clause([!r, e0])?;
				slv.add_clause([!r, e1])?;
				if full_reif {
					slv.add_clause([!e0, !e1, r])?;
				}
			}
			(None, None) => return Err(slv.declare_conflict(NO_REASON).into()),
			(None, Some(r)) => slv.add_clause([!r])?,
		}
	} else {
		match (assignment, r) {
			(Some([e0, e1]), None) => slv.add_clause([!e0, !e1])?,
			(Some([e0, e1]), Some(r)) => {
				slv.add_clause([!r, !e0, !e1])?;
				if full_reif {
					slv.add_clause([r, e0])?;
					slv.add_clause([r, e1])?;
				}
			}
			(None, None) => {}
			(None, Some(r)) => {
				if full_reif {
					slv.add_clause([r])?;
				}
			}
		}
	}
	Ok(true)
}

/// Whether the domains of a two-term constraint admit at most one assignment
/// satisfying the corresponding equality.
pub(crate) fn unique_two_term_solution(
	slv: &LoweringContext<'_>,
	terms: &[solver::View<IntVal>],
	cmp: LinComparator,
	rhs: DoubleIntVal,
) -> Option<UniqueSolution> {
	if cmp == LinComparator::LessEq {
		return None;
	}
	let [t0, t1] = terms else {
		return None;
	};
	let (Some(p0), Some(p1)) = (term_part(slv, t0), term_part(slv, t1)) else {
		return None;
	};
	match unique_assignment(p0, p1, rhs)? {
		// A value the decision no longer admits leaves the equality with no
		// solution at all, which the bounds alone cannot see.
		UniqueSolution::Assignment(vals)
			if !t0.in_domain(slv, vals[0]) || !t1.in_domain(slv, vals[1]) =>
		{
			Some(UniqueSolution::Unsatisfiable)
		}
		solution => Some(solution),
	}
}

/// Representation of an integer equality constraint that cannot be unified.
///
/// This constraint enforces that two integer decisions take the same value.
#[derive(Clone, Debug, DeepClone, Eq, Hash, PartialEq)]
pub(crate) struct IntEq {
	/// The two integer decisions that must be equal.
	pub(crate) vars: [model::View<IntVal>; 2],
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
			scheduling: None,
			explanation: None,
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

#[cfg(test)]
mod tests {
	use expect_test::expect;

	use crate::{
		constraints::int_linear::{
			DoubleIntVal, TermPart,
			unique::{UniqueSolution, admits_one_solution, bezout, unique_assignment},
		},
		lower::EncodeLevel,
		model::{Model, deserialize::AnyView as ModelView},
	};

	#[test]
	fn test_admits_one_solution() {
		// `2·b₁ + 2·b₂ = c` has solutions stepping by one, not two. Comparing a
		// span against the coefficient alone would call this unique when it has
		// two solutions, which is the soundness bug the divisor exists to stop.
		assert!(!admits_one_solution(2, 1, 2, 1));
		// `b₁ + b₂ = c` likewise has two solutions, which is what leaves a
		// two-literal parity to the Boolean shapes rather than this arm.
		assert!(!admits_one_solution(1, 1, 1, 1));
		// `b₁ + 2·b₂ = c` steps by two in `b₁`, which a span of one cannot hold
		// twice.
		assert!(admits_one_solution(1, 1, 2, 1));
		// A sign does not change how far apart the solutions are.
		assert!(admits_one_solution(-1, 1, 2, 1));
		// Unit coefficients over wide decisions are never unique.
		assert!(!admits_one_solution(1, 100, 1, 100));
		// A common divisor is taken from both coefficients, so scaling the
		// whole constraint cannot make it unique: `6x + 4y = 12` over `0..=3`
		// has both `(0, 3)` and `(2, 0)`.
		assert!(!admits_one_solution(6, 3, 4, 3));
		// Narrowing one span far enough does make it unique, since `y` then
		// steps further than its domain reaches.
		assert!(admits_one_solution(6, 2, 4, 2));
	}

	#[test]
	fn test_bezout() {
		let cases: [(DoubleIntVal, DoubleIntVal); 7] =
			[(1, 3), (3, 1), (6, 4), (-6, 4), (6, -4), (7, 13), (5, 5)];
		for (a, b) in cases {
			let (g, u) = bezout(a, b);
			assert!(g > 0);
			assert_eq!(a % g, 0);
			assert_eq!(b % g, 0);
			// The defining property, and the only one the caller relies on.
			assert_eq!((a * u - g).rem_euclid(b.abs()), 0, "a={a} b={b}");
		}
	}

	#[test]
	fn test_unique_assignment() {
		let part = |scale, offset, min, max| TermPart {
			max,
			min,
			offset,
			scale,
		};
		// `x + 3·y = 7` over `x ∈ 0..=2`, `y ∈ 0..=5`. `x` steps by three and
		// spans two, so at most one solution fits, and `(1, 2)` is it.
		let (x, y) = (part(1, 0, 0, 2), part(3, 0, 0, 5));
		assert_eq!(
			unique_assignment(x, y, 7),
			Some(UniqueSolution::Assignment([1, 6]))
		);
		// The order of the terms is the order of the answer.
		assert_eq!(
			unique_assignment(y, x, 7),
			Some(UniqueSolution::Assignment([6, 1]))
		);
		// Uniqueness is established through `y` here rather than `x`, so the
		// narrow decision is the second one.
		let wide = part(1, 0, 0, 100);
		assert_eq!(
			unique_assignment(wide, part(101, 0, 0, 5), 250),
			Some(UniqueSolution::Assignment([48, 202]))
		);
		// A right-hand side no assignment reaches.
		assert_eq!(
			unique_assignment(part(1, 0, 0, 1), y, 8),
			Some(UniqueSolution::Unsatisfiable)
		);
		// The sum steps by two, so an odd right-hand side is out of reach even
		// though it lies between the bounds.
		assert_eq!(
			unique_assignment(part(2, 0, 0, 1), part(4, 0, 0, 5), 7),
			Some(UniqueSolution::Unsatisfiable)
		);
		// Offsets shift the values the terms take without moving the lattice.
		assert_eq!(
			unique_assignment(part(1, 10, 0, 2), part(3, -4, 0, 5), 13),
			Some(UniqueSolution::Assignment([11, 2]))
		);
		// Two unit coefficients over wide domains admit many solutions, which
		// the caller must leave to the propagators.
		assert_eq!(unique_assignment(wide, wide, 50), None);
		// Scaling the whole constraint does not make it unique: `6x + 4y = 12`
		// over `0..=3` has both `(0, 3)` and `(2, 0)`.
		assert_eq!(
			unique_assignment(part(6, 0, 0, 3), part(4, 0, 0, 3), 12),
			None
		);
	}

	#[test]
	fn test_unique_eq_encoding() {
		// `x + 3·y = 7` has the single solution `(1, 2)`, which the encoding
		// must state without excluding or admitting anything else.
		let mut prb = Model::default();
		let x = prb.new_int_decision(0..=2);
		let y = prb.new_int_decision(0..=5);
		prb.linear(x + y * 3).eq(7).post().unwrap();
		prb.expect_solutions_encoded(&[x, y], EncodeLevel::UniqueTwoTerm, expect![[r#"1, 2"#]]);
	}

	#[test]
	fn test_unique_eq_encoding_no_solution() {
		// No assignment reaches eight. An unreified two-term equality never
		// gets as far as lowering to say so: uniqueness needs the span to be
		// narrower than the step, and a window that narrow holds at most one
		// multiple of the step, so bounds propagation refutes exactly the
		// same constraints the lattice does. The branch in `to_solver` guards
		// the paths where view extraction introduces the coefficients
		// afterwards.
		let mut prb = Model::default();
		let x = prb.new_int_decision(0..=1);
		let y = prb.new_int_decision(0..=5);
		assert!(prb.linear(x + y * 3).eq(8).post().is_err());
	}

	#[test]
	fn test_unique_eq_encoding_reified() {
		// The reification must be true exactly on the one solution, and must
		// leave the terms otherwise unconstrained.
		let mut prb = Model::default();
		let x = prb.new_int_decision(0..=2);
		let y = prb.new_int_decision(0..=2);
		let r = prb.new_bool_decision();
		prb.linear(x + y * 3).eq(7).reified_by(r).post().unwrap();
		prb.expect_solutions_encoded(
			&[ModelView::from(x), ModelView::from(y), ModelView::from(r)],
			EncodeLevel::UniqueTwoTerm,
			expect![[r#"
    0, 0, false
    0, 1, false
    0, 2, false
    1, 0, false
    1, 1, false
    1, 2, true
    2, 0, false
    2, 1, false
    2, 2, false"#]],
		);
	}

	#[test]
	fn test_unique_eq_encoding_reified_no_solution() {
		// With no solution the reification is false, and the terms stay free.
		let mut prb = Model::default();
		let x = prb.new_int_decision(0..=1);
		let y = prb.new_int_decision(0..=1);
		let r = prb.new_bool_decision();
		prb.linear(x + y * 3).eq(8).reified_by(r).post().unwrap();
		prb.expect_solutions_encoded(
			&[ModelView::from(x), ModelView::from(y), ModelView::from(r)],
			EncodeLevel::UniqueTwoTerm,
			expect![[r#"
    0, 0, false
    0, 1, false
    1, 0, false
    1, 1, false"#]],
		);
	}

	#[test]
	fn test_unique_ne_encoding() {
		// The disequality forbids the one assignment the equality admits.
		let mut prb = Model::default();
		let x = prb.new_int_decision(0..=2);
		let y = prb.new_int_decision(0..=2);
		prb.linear(x + y * 3).ne(7).post().unwrap();
		prb.expect_solutions_encoded(
			&[x, y],
			EncodeLevel::UniqueTwoTerm,
			expect![[r#"
    0, 0
    0, 1
    0, 2
    1, 0
    1, 1
    2, 0
    2, 1
    2, 2"#]],
		);
	}

	#[test]
	fn test_unique_ne_encoding_no_solution() {
		// The assignment the disequality forbids does not exist, so every
		// assignment satisfies it.
		let mut prb = Model::default();
		let x = prb.new_int_decision(0..=1);
		let y = prb.new_int_decision(0..=1);
		prb.linear(x + y * 3).ne(8).post().unwrap();
		prb.expect_solutions_encoded(
			&[x, y],
			EncodeLevel::UniqueTwoTerm,
			expect![[r#"
    0, 0
    0, 1
    1, 0
    1, 1"#]],
		);
	}

	#[test]
	fn test_unique_ne_encoding_reified() {
		// `r <-> (x + 3y != 7)` is the equality's reification with the literal
		// flipped, so `r` is false exactly on `(1, 2)`.
		let mut prb = Model::default();
		let x = prb.new_int_decision(0..=2);
		let y = prb.new_int_decision(0..=2);
		let r = prb.new_bool_decision();
		prb.linear(x + y * 3).ne(7).reified_by(r).post().unwrap();
		prb.expect_solutions_encoded(
			&[ModelView::from(x), ModelView::from(y), ModelView::from(r)],
			EncodeLevel::UniqueTwoTerm,
			expect![[r#"
    0, 0, true
    0, 1, true
    0, 2, true
    1, 0, true
    1, 1, true
    1, 2, false
    2, 0, true
    2, 1, true
    2, 2, true"#]],
		);
	}

	#[test]
	fn test_unique_two_terms_not_unique() {
		// Two unit coefficients admit many solutions, so this must fall through
		// to the propagators rather than be stated as a conjunction.
		let mut prb = Model::default();
		let x = prb.new_int_decision(0..=3);
		let y = prb.new_int_decision(0..=3);
		prb.linear(x + y).eq(3).post().unwrap();
		prb.expect_solutions(
			&[x, y],
			expect![[r#"
    0, 3
    1, 2
    2, 1
    3, 0"#]],
		);
	}
}
