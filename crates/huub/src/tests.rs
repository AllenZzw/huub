use std::{
	any::{Any, TypeId},
	fmt::Debug,
	num::{NonZero, NonZeroI32},
};

use expect_test::{Expect, expect};
use itertools::Itertools;
use pindakaas::{
	Lit as RawLit,
	propositional_logic::Formula,
	solver::propagation::{ClauseBuilder, Propagator as ExternalPropagator},
};
use tracing_test::traced_test;

use crate::{
	IntSet, IntVal,
	actions::IntDecisionActions,
	constraints::{
		Conflict,
		int_linear::{IntLinearLessEqBounds, IntLinearNotEqValue, LinearExplanation},
	},
	lower::{
		AtMostOneEncoding, CardinalityEncoding, CountEncoding, EncodeLevel, Lowerer, LoweringError,
		LoweringMap, PseudoBooleanEncoding,
	},
	model::{Model, deserialize::AnyView as ModelView, expressions::IntLinearExp},
	solver::{
		AnyView as SolverView, IntLitMeaning, LiteralStrategy, Solver, Status, Valuation, Value,
		branchers::{DecisionSelection, DomainSelection, IntBrancher},
		decision::Decision,
		engine::EngineReason,
		solving_context::SolvingContext,
		view::{View, boolean::BoolView, integer::IntView},
	},
	views::LinearBoolView,
};

#[test]
fn it_works() {
	let mut prb = Model::default();
	let a = prb.new_bool_decision();
	let b = prb.new_bool_decision();

	prb.proposition(Formula::Or(vec![(!a).into(), (!b).into()]))
		.post()
		.unwrap();
	prb.proposition(Formula::Or(vec![a.into(), b.into()]))
		.post()
		.unwrap();

	let (mut slv, map): (Solver, _) = prb.lower().to_solver().unwrap();
	let a = map.get(&mut slv, a);
	let b = map.get(&mut slv, b);

	assert_eq!(
		slv.solve()
			.on_solution(|sol| {
				assert_ne!(a.val(sol), b.val(sol));
			})
			.satisfy(),
		Status::Satisfied
	);
}

/// Test case to check if resolving a multi-step linear alias works properly.
#[test]
fn lin_multi_alias() {
	use crate::actions::{IntInspectionActions, IntSimplificationActions};

	let mut prb = Model::default();
	let x = prb.new_int_decision(1..=10);
	let y = prb.new_int_decision(1..=10);
	let z = prb.new_int_decision(1..=10);
	let x_trans = x * -1 - 1;
	let y_trans = y + 1;
	let z_trans = z + 1;
	assert!(x.unify(&mut prb, y_trans).is_ok());
	assert!(y.unify(&mut prb, z_trans).is_ok());
	assert_eq!(x_trans.min(&prb), -11);
	assert_eq!(x_trans.max(&prb), -4);
}

#[test]
fn test_bounding_add() {
	use crate::actions::IntInspectionActions;

	let mut prb = Model::default();
	let x = prb.new_int_decision(IntVal::MIN..=IntVal::MAX);

	let y = x.bounding_add(&mut prb, 100).unwrap();

	// Check underlying domain
	assert_eq!(x.bounds(&prb), (IntVal::MIN, IntVal::MAX - 100));
	// Check view domain
	assert_eq!(y.bounds(&prb), (IntVal::MIN + 100, IntVal::MAX));
}

#[test]
fn test_bounding_mul() {
	use crate::actions::IntInspectionActions;

	let mut prb = Model::default();
	let x = prb.new_int_decision(IntVal::MIN..=IntVal::MAX);

	let y = x.bounding_mul(&mut prb, 2).unwrap();

	// Check underlying domain
	assert_eq!(x.bounds(&prb), (IntVal::MIN / 2, IntVal::MAX / 2));
	// Check view domain
	assert_eq!(y.bounds(&prb), (IntVal::MIN, IntVal::MAX - 1));
}

#[test]
fn test_bounding_neg() {
	use crate::actions::IntInspectionActions;

	let mut prb = Model::default();
	let x = prb.new_int_decision(IntVal::MIN..=IntVal::MAX);

	let y = x.bounding_neg(&mut prb).unwrap();

	// Check underlying domain
	assert_eq!(x.bounds(&prb), (IntVal::MIN + 1, IntVal::MAX));
	// Check view domain
	assert_eq!(y.bounds(&prb), (IntVal::MIN + 1, IntVal::MAX));
}

#[test]
fn test_bounding_sub() {
	use crate::actions::IntInspectionActions;

	let mut prb = Model::default();
	let x = prb.new_int_decision(IntVal::MIN..=IntVal::MAX);

	let y = x.bounding_sub(&mut prb, 255).unwrap();

	// Check underlying domain
	assert_eq!(x.bounds(&prb), (IntVal::MIN + 255, IntVal::MAX));

	// Check view domain
	assert_eq!(y.bounds(&prb), (IntVal::MIN, IntVal::MAX - 255));
}

/// Tests for when a propagator propagates the same literal twice within the
/// same call.
#[test]
fn test_duplicate_propagation() {
	let mut slv = Solver::default();
	let a = slv
		.new_int_decision(0..=1)
		.order_literals(LiteralStrategy::Eager)
		.view();
	let b = slv
		.new_int_decision(0..=1)
		.order_literals(LiteralStrategy::Eager)
		.view();
	IntLinearLessEqBounds::post(
		&mut slv,
		[
			a * NonZero::new(3).unwrap(),
			b,
			b * NonZero::new(2).unwrap(),
		],
		3,
		LinearExplanation::Tight,
	);
	IntLinearNotEqValue::post(&mut slv, [a * NonZero::new(3).unwrap(), b], 3);
	IntBrancher::new_in(
		&mut slv,
		vec![a, b],
		DecisionSelection::InputOrder,
		DomainSelection::IndomainMax,
	);
	slv.expect_solutions(
		&[a, b],
		expect![[r#"
		0, 0
		0, 1"#]],
	);
}

#[test]
fn test_require_bool_view_over_aliased_int_decision() {
	use crate::actions::IntSimplificationActions;

	let mut prb = Model::default();
	let a = prb.new_bool_decision();
	let x = prb.new_int_decision(1..=2);

	assert!(x.unify(&mut prb, a + 1).is_ok());
	prb.proposition(Formula::Atom(x.eq(1))).post().unwrap();

	let vars = [ModelView::from(a), ModelView::from(x)];
	prb.expect_solutions(
		&vars,
		expect![[r#"
		false, 1"#]],
	);
}

#[traced_test]
#[test]
fn test_unify_int_alias_to_aliased_bool() {
	use crate::{
		actions::{BoolSimplificationActions, IntSimplificationActions},
		model::expressions::linear::IntLinearExp,
	};

	let mut prb = Model::default();
	let y = prb.new_int_decision(1..=3);
	// Both Boolean decisions become aliases for a view on `y`.
	let b = prb.new_bool_decision();
	b.unify(&mut prb, y.eq(2)).unwrap();
	let c = prb.new_bool_decision();
	c.unify(&mut prb, y.eq(3)).unwrap();

	let terms = (0..6).map(|_| prb.new_int_decision(0..=1)).collect_vec();
	let sum = terms.iter().fold(IntLinearExp::from(0), |acc, &t| acc + t);
	prb.linear(sum).eq(3).post().unwrap();

	// Only alias the terms now, so the constraint has already subscribed to
	// the integer decisions that are being replaced.
	for (i, t) in terms.iter().enumerate() {
		t.unify(&mut prb, if i < 3 { b } else { c }).unwrap();
	}
	// Fixing `y` fixes every term of the linear constraint.
	prb.linear(y).eq(2).post().unwrap();

	let (mut slv, _): (Solver, _) = prb.lower().to_solver().unwrap();
	assert_eq!(slv.solve().satisfy(), Status::Satisfied);
}

#[traced_test]
#[test]
fn test_unify_int_impossible() {
	let mut prb = Model::default();
	let a = prb.new_int_decision(1..=5);
	let b = prb.new_int_decision(1..=2);

	prb.linear(a * 2).eq(b * 5).post().unwrap();

	let (mut slv, map): (Solver, _) = prb.lower().to_solver().unwrap();
	let a = map.get(&mut slv, a);
	let b = map.get(&mut slv, b);

	assert_eq!(
		slv.solve()
			.on_solution(|sol| {
				assert_eq!(a.val(sol), 5);
				assert_eq!(b.val(sol), 2);
			})
			.satisfy(),
		Status::Satisfied
	);
}

#[test]
fn test_unify_int_lin_view_domains() {
	let mut prb = Model::default();
	let a = prb.new_int_decision(IntSet::from_iter([1..=1, 3..=3, 5..=5]));
	let b = prb.new_int_decision(1..=3);

	prb.linear(a * 6).eq(b * 2).post().unwrap();

	let (mut slv, map): (Solver, _) = prb.lower().to_solver().unwrap();
	let a = map.get(&mut slv, a);
	let b = map.get(&mut slv, b);
	let vars = vec![a, b];

	let mut solns: Vec<Vec<i64>> = Vec::new();
	let res = slv
		.solve()
		.all_solutions(vars.clone())
		.collect_solutions_in(vars, &mut solns)
		.satisfy();
	assert_eq!(res, Status::Complete);
	assert_eq!(solns, vec![vec![1, 3]]);
}

#[test]
fn test_unify_int_view_for_bool_1() {
	let mut prb = Model::default();
	let a = prb.new_bool_decision();
	let b = prb.new_bool_decision();

	prb.linear(a * 2).eq(b * 2).post().unwrap();

	prb.expect_solutions(
		&[a, b],
		expect![[r#"
		false, false
		true, true"#]],
	);
}

#[test]
fn test_unify_int_view_for_bool_2() {
	let mut prb = Model::default();
	let a = prb.new_bool_decision();
	let b = prb.new_bool_decision();

	prb.linear(a * -2).eq(b * -3).post().unwrap();

	prb.expect_solutions(
		&[a, b],
		expect![[r#"
		false, false"#]],
	);
}

#[test]
fn test_unify_int_view_for_bool_3() {
	let mut prb = Model::default();
	let a = prb.new_bool_decision();
	let b = prb.new_bool_decision();

	prb.linear(a * -2).eq(b * 3).post().unwrap();

	prb.expect_solutions(
		&[a, b],
		expect![[r#"
		false, false"#]],
	);
}

#[test]
fn test_unify_int_view_for_bool_4() {
	let mut prb = Model::default();
	let a = prb.new_bool_decision();
	let b = prb.new_bool_decision();

	prb.linear(a * 2 + b * 3).eq(0).post().unwrap();

	prb.expect_solutions(
		&[a, b],
		expect![[r#"
		false, false"#]],
	);
}

#[test]
fn test_unify_int_view_for_bool_5() {
	let mut prb = Model::default();
	let a = prb.new_bool_decision();
	let b = prb.new_bool_decision();

	prb.linear(a * 2).eq(b * 3).post().unwrap();

	prb.expect_solutions(
		&[a, b],
		expect![[r#"
		false, false"#]],
	);
}

#[test]
fn test_unify_int_view_for_bool_6() {
	let mut prb = Model::default();
	let a = prb.new_bool_decision();
	let b = prb.new_bool_decision();

	assert!(prb.linear(a * 2 + 2).eq(b * 3).post().is_err());
}

impl Model {
	/// Check that the shapes up to `level`, with the at-most-one family stated
	/// by `amo`, keep exactly the solutions of the propagators, and that those
	/// are `count` solutions that `pred` admits.
	///
	/// This is [`Model::expect_solutions_encoded`] for a constraint whose
	/// solutions are too many to write down beside it, which is what the
	/// product encoding takes to reach at all.
	pub(crate) fn assert_solutions_encoded_by<V: Into<ModelView> + Clone>(
		self,
		vars: &[V],
		level: EncodeLevel,
		amo: AtMostOneEncoding,
		count: usize,
		pred: impl Fn(&[Value]) -> bool,
	) {
		let encoded = self.solutions_lowered(vars, level, amo, Lowerer::DEFAULT_ENCODE_PB);
		assert_eq!(
			self.solutions_lowered(
				vars,
				EncodeLevel::None,
				Lowerer::DEFAULT_ENCODE_AMO,
				Lowerer::DEFAULT_ENCODE_PB
			),
			encoded,
			"the encoding at {level:?} by {amo:?} does not have the solutions of the propagators"
		);
		assert_eq!(encoded.len(), count);
		for soln in &encoded {
			assert!(pred(soln), "{soln:?} is not a solution");
		}
	}

	pub(crate) fn expect_solutions<V: Into<ModelView> + Clone>(
		mut self,
		vars: &[V],
		expected: Expect,
	) {
		let (mut slv, map) = self.lower().to_solver().unwrap();
		let vars = vars
			.iter()
			.map(|v| map.get_any(&mut slv, v.clone().into()))
			.collect_vec();
		slv.expect_solutions(&vars, expected);
	}

	/// [`Model::expect_solutions_encoded`] with the count of literals into a
	/// decision stated as a network, and no level of the ladder selected.
	pub(crate) fn expect_solutions_count_encoded<V: Into<ModelView> + Clone>(
		self,
		vars: &[V],
		expected: Expect,
	) {
		assert_eq!(
			self.solutions_lowered(
				vars,
				EncodeLevel::None,
				Lowerer::DEFAULT_ENCODE_AMO,
				Lowerer::DEFAULT_ENCODE_PB
			),
			self.solutions_lowered_count(vars),
			"the encoding of the count does not have the solutions of the propagators"
		);
		self.expect_solutions(vars, expected);
	}

	/// Check the solutions of the model against `expected` twice: once with
	/// every Boolean linear shape left to its propagator, and once with the
	/// shapes up to `level` encoded into clauses instead.
	///
	/// Both runs share the one expectation, so the encoding is held to the
	/// solution set that the propagators produce rather than only to a value
	/// written down beside it.
	pub(crate) fn expect_solutions_encoded<V: Into<ModelView> + Clone>(
		self,
		vars: &[V],
		level: EncodeLevel,
		expected: Expect,
	) {
		self.expect_solutions_encoded_with(
			vars,
			level,
			Lowerer::DEFAULT_ENCODE_AMO,
			Lowerer::DEFAULT_ENCODE_CARD,
			Lowerer::DEFAULT_ENCODE_PB,
			expected,
		);
	}

	/// [`Model::expect_solutions_encoded`] with every family stated by the
	/// given encoding, at `level`.
	pub(crate) fn expect_solutions_encoded_with<V: Into<ModelView> + Clone>(
		self,
		vars: &[V],
		level: EncodeLevel,
		amo: AtMostOneEncoding,
		card: CardinalityEncoding,
		pb: PseudoBooleanEncoding,
		expected: Expect,
	) {
		assert_eq!(
			self.solutions_lowered_with(
				vars,
				EncodeLevel::None,
				Lowerer::DEFAULT_ENCODE_AMO,
				Lowerer::DEFAULT_ENCODE_CARD,
				Lowerer::DEFAULT_ENCODE_PB
			),
			self.solutions_lowered_with(vars, level, amo, card, pb),
			"the encoding at {level:?} by {amo:?}, {card:?}, and {pb:?} does not have the solutions of the propagators"
		);
		self.expect_solutions(vars, expected);
	}

	/// [`Model::expect_solutions_encoded`] at the pseudo-Boolean level, with
	/// the weighted shapes stated by `pb`.
	pub(crate) fn expect_solutions_encoded_pb<V: Into<ModelView> + Clone>(
		self,
		vars: &[V],
		pb: PseudoBooleanEncoding,
		expected: Expect,
	) {
		self.expect_solutions_encoded_with(
			vars,
			EncodeLevel::PseudoBoolean,
			Lowerer::DEFAULT_ENCODE_AMO,
			Lowerer::DEFAULT_ENCODE_CARD,
			pb,
			expected,
		);
	}

	/// The sorted solutions over `vars` of the model lowered with the shapes up
	/// to `level` encoded, the at-most-one family among them by `amo` and the
	/// weighted shapes by `pb`.
	pub(crate) fn solutions_lowered<V: Into<ModelView> + Clone>(
		&self,
		vars: &[V],
		level: EncodeLevel,
		amo: AtMostOneEncoding,
		pb: PseudoBooleanEncoding,
	) -> Vec<Vec<Value>> {
		self.solutions_lowered_with(vars, level, amo, Lowerer::DEFAULT_ENCODE_CARD, pb)
	}

	/// [`Model::solutions_lowered`] with the cardinality shapes stated by
	/// `card`.
	fn solutions_lowered_with<V: Into<ModelView> + Clone>(
		&self,
		vars: &[V],
		level: EncodeLevel,
		amo: AtMostOneEncoding,
		card: CardinalityEncoding,
		pb: PseudoBooleanEncoding,
	) -> Vec<Vec<Value>> {
		let lowered = self
			.clone()
			.lower()
			.encode(level)
			.encode_amo(amo)
			.encode_card(card)
			.encode_pb(pb)
			.to_solver();
		Self::solutions_of(lowered, vars)
	}

	/// The sorted solutions over `vars` of the model lowered with the count of
	/// literals into a decision stated as a network, and nothing else encoded.
	pub(crate) fn solutions_lowered_count<V: Into<ModelView> + Clone>(
		&self,
		vars: &[V],
	) -> Vec<Vec<Value>> {
		self.solutions_lowered_count_with(vars, Lowerer::DEFAULT_ENCODE_COUNT_ENCODING)
	}

	/// The sorted solutions over `vars` of the model lowered with the count of
	/// literals into a decision stated with `encoding`, and nothing else
	/// encoded.
	pub(crate) fn solutions_lowered_count_with<V: Into<ModelView> + Clone>(
		&self,
		vars: &[V],
		encoding: CountEncoding,
	) -> Vec<Vec<Value>> {
		let lowered = self
			.clone()
			.lower()
			.encode_count(true)
			.encode_count_encoding(encoding)
			.to_solver();
		Self::solutions_of(lowered, vars)
	}

	/// The sorted solutions over `vars` of a lowered model, or none when the
	/// lowering was refused.
	fn solutions_of<V: Into<ModelView> + Clone>(
		lowered: Result<(Solver, LoweringMap), LoweringError>,
		vars: &[V],
	) -> Vec<Vec<Value>> {
		// A model that lowering already refuses has no solutions, which is what
		// an encoding of it must be held to as well.
		let Ok((mut slv, map)) = lowered else {
			return Vec::new();
		};
		let vars = vars
			.iter()
			.map(|v| map.get_any(&mut slv, v.clone().into()))
			.collect_vec();
		let mut solns: Vec<Vec<Value>> = Vec::new();
		let status = slv
			.solve()
			.all_solutions(vars.clone())
			.collect_solutions_in(vars, &mut solns)
			.satisfy();
		assert!(
			status == Status::Complete || (status == Status::Unsatisfiable && solns.is_empty()),
			"enumeration ended {status:?} with {} solutions",
			solns.len()
		);
		solns.sort();
		solns
	}
}

impl Solver {
	pub(crate) fn assert_all_solutions<V: Into<SolverView> + Clone>(
		mut self,
		vars: &[V],
		pred: impl Fn(&[Value]) -> bool,
	) {
		let vars: Vec<_> = vars.iter().map(|v| v.clone().into()).collect();
		let status = self
			.solve()
			.all_solutions(vars.clone())
			.on_solution(|sol| {
				let mut soln = Vec::with_capacity(vars.len());
				for var in &vars {
					soln.push(var.val(sol));
				}
				assert!(pred(&soln));
			})
			.satisfy();
		assert_eq!(status, Status::Complete);
	}

	pub(crate) fn assert_unsatisfiable(&mut self) {
		assert_eq!(
			self.solve().on_solution(|_| unreachable!()).satisfy(),
			Status::Unsatisfiable
		);
	}

	/// Assign the literal with the given meaning on an integer view and notify
	/// the engine of the assignment, so that the domain change and any advisors
	/// are processed exactly as they would be during search.
	///
	/// Panics if the literal is constant.
	pub(crate) fn assign_int_lit(&mut self, view: View<IntVal>, meaning: IntLitMeaning) {
		let lit = view.lit(self, meaning);
		let BoolView::Lit(lit) = lit.0 else {
			panic!("the literal for {meaning:?} is constant")
		};
		let (_, mut engine) = self.as_parts_mut();
		ExternalPropagator::notify_assignment(&mut *engine, &[lit.0]);
	}

	/// Backtrack the engine to the decision level `level`, as the SAT solver
	/// does after a conflict: the assignments and trailed values of the levels
	/// above it are undone, the propagator queue is emptied, and the
	/// propagators that asked for it are advised of the backtrack.
	///
	/// The reasons of the undone literals are no longer valid, so
	/// [`Solver::reason_clause`] must not be asked for them afterwards.
	pub(crate) fn backtrack_to(&mut self, level: usize) {
		let (_, mut engine) = self.as_parts_mut();
		ExternalPropagator::notify_backtrack(&mut *engine, level, false);
	}

	pub(crate) fn expect_solutions<V>(mut self, vars: &[V], expected: Expect)
	where
		V: Clone + Into<SolverView> + Valuation,
		V::Val: Any + Debug + Ord,
	{
		let mut solns: Vec<Vec<V::Val>> = Vec::new();
		let status = self
			.solve()
			.all_solutions(vars.iter().map(|v| v.clone().into()))
			.collect_solutions_in(vars.to_vec(), &mut solns)
			.satisfy();
		assert_eq!(status, Status::Complete);
		solns.sort();
		let solns = format!(
			"{}",
			solns.iter().format_with("\n", |sol, f| {
				f(&format_args!(
					"{}",
					sol.iter().format_with(", ", |elt, g| {
						if TypeId::of::<V::Val>() == TypeId::of::<Value>() {
							let elt_any: &dyn Any = elt;
							match elt_any.downcast_ref::<Value>().unwrap() {
								Value::Bool(b) => g(&format_args!("{b}")),
								Value::Int(i) => g(&format_args!("{i}")),
							}
						} else {
							g(&format_args!("{elt:?}"))
						}
					})
				))
			})
		);
		expected.assert_eq(&solns);
	}

	/// Open a new decision level in the engine, as the SAT solver does before
	/// it makes a decision, so that [`Solver::backtrack_to`] can return to the
	/// current state. Every propagated literal must have been drained with
	/// [`Solver::propagate_next`] first.
	pub(crate) fn new_decision_level(&mut self) {
		let (_, mut engine) = self.as_parts_mut();
		ExternalPropagator::notify_new_decision_level(&mut *engine);
	}

	/// Pop the next propagator from the queue and run it exactly once at the
	/// current (root) decision level, without invoking the SAT solver or
	/// search. Returns the literals the propagator propagated, in order, or the
	/// conflict it detected.
	///
	/// Integer propagation updates the engine [`State`](crate::solver::engine)
	/// synchronously (bound moves via `notify_*_bound`, value removals by
	/// assigning the corresponding `NotEq` literal), so the variable domains
	/// reflect everything the propagator inferred as soon as this returns. The
	/// returned literal list lets a test additionally assert *which* literals
	/// were propagated. This method is intended to observe a propagator's
	/// strength (which values it prunes) instead of the final solution set.
	/// The reason of every propagated literal is registered, as the engine
	/// does when it hands the literal to the SAT solver, so that
	/// [`Solver::reason_clause`] can ask for its explanation.
	///
	/// Panics if the propagator queue is empty.
	pub(crate) fn propagate_next(&mut self) -> Result<Vec<View<bool>>, Conflict<Decision<bool>>> {
		let (mut actions, mut engine) = self.as_parts_mut();
		let engine = &mut *engine;
		{
			let mut ctx = SolvingContext::new(&mut actions, &mut engine.state);
			ctx.run_next_propagator(&mut engine.propagators)?;
		}
		let propagated = engine.state.propagation_queue.drain(..).collect_vec();
		for p in &propagated {
			engine.state.register_reason(p.lit, p.reason);
		}
		Ok(propagated
			.into_iter()
			.map(|p| Decision(p.lit).into())
			.collect())
	}

	/// Whether the propagator that was posted with the given index is currently
	/// scheduled to run.
	pub(crate) fn propagator_enqueued(&self, prop: u32) -> bool {
		self.engine.borrow().state.propagator_queue.info[prop as usize].enqueued
	}

	/// The clause that explains the literal `lit`, which a propagator
	/// propagated through [`Solver::propagate_next`]: `lit` itself followed by
	/// the negated reason literals, as the engine would hand it to the SAT
	/// solver during conflict analysis.
	///
	/// Panics if `lit` is constant or was not propagated.
	pub(crate) fn reason_clause(&mut self, lit: View<bool>) -> Vec<View<bool>> {
		let BoolView::Lit(lit) = lit.0 else {
			panic!("a constant literal has no reason")
		};
		let (_, mut engine) = self.as_parts_mut();
		let engine = &mut *engine;
		let reason = engine
			.state
			.reason_map
			.get(&lit.0)
			.copied()
			.expect("the literal was not propagated");
		if let EngineReason::Lazy { .. } = reason {
			engine.state.trail.goto_assign_lit(lit.0);
		}
		let mut clause = Vec::new();
		reason.explain(
			&mut engine.propagators,
			&mut engine.state,
			lit.0,
			ClauseBuilder::new(&mut clause),
		);
		clause.into_iter().map(|l| Decision(l).into()).collect()
	}

	/// The sorted solutions over `vars`, or none when the solver proves that
	/// there is none.
	pub(crate) fn solutions<V>(mut self, vars: &[V]) -> Vec<Vec<V::Val>>
	where
		V: Clone + Into<SolverView> + Valuation,
		V::Val: Ord,
	{
		let mut solns: Vec<Vec<V::Val>> = Vec::new();
		let status = self
			.solve()
			.all_solutions(vars.iter().map(|v| v.clone().into()))
			.collect_solutions_in(vars.to_vec(), &mut solns)
			.satisfy();
		assert!(
			status == Status::Complete || (status == Status::Unsatisfiable && solns.is_empty()),
			"enumeration ended {status:?} with {} solutions",
			solns.len()
		);
		solns.sort();
		solns
	}

	/// The clause of `conflict`, which a propagator detected through
	/// [`Solver::propagate_next`], as the engine would hand it to the SAT
	/// solver: the subject, if any, followed by the negated reason literals.
	pub(crate) fn conflict_clause(
		&mut self,
		conflict: &Conflict<Decision<bool>>,
	) -> Vec<View<bool>> {
		let (_, mut engine) = self.as_parts_mut();
		let engine = &mut *engine;
		let mut clause = Vec::new();
		conflict.explain(
			&mut engine.propagators,
			&mut engine.state,
			ClauseBuilder::new(&mut clause),
		);
		clause.into_iter().map(|l| Decision(l).into()).collect()
	}
}

/// The unit-weighted sum of `lits`, of which there is at least one.
pub(crate) fn sum_of(lits: &[crate::model::view::View<bool>]) -> IntLinearExp {
	lits[1..]
		.iter()
		.fold(IntLinearExp::from(lits[0] * 1), |acc, &l| acc + l * 1)
}

/// The number of literals in `soln` that hold.
pub(crate) fn holding(soln: &[Value]) -> usize {
	soln.iter().filter(|&v| *v == Value::Bool(true)).count()
}

/// A Boolean term with the given coefficient, over a distinct literal.
pub(crate) fn lit(scale: IntVal, index: i32) -> View<IntVal> {
	View(IntView::Bool(LinearBoolView::new(
		NonZero::new(scale).unwrap(),
		0,
		Decision(RawLit::from_raw(NonZeroI32::new(index).unwrap())),
	)))
}
