//! Data structures to store [`Model`] parts for analyses and for the
//! reformulation process of creating a [`Solver`] object from a [`Model`].

use std::{
	any::Any,
	collections::VecDeque,
	error::Error,
	fmt::{self, Debug, Display},
	marker::PhantomData,
	num::NonZeroI32,
};

use bon::Builder;
use itertools::Itertools;
use pindakaas::{
	ClauseDatabase, Lit as RawLit, Unsatisfiable,
	solver::{cadical::Cadical, propagation::ExternalPropagation},
};
use rangelist::IntervalIterator;
use rustc_hash::FxHashSet;
use tracing::warn;

#[cfg(feature = "flatzinc")]
use crate::model::deserialize::flatzinc::{
	FlatZincError, FlatZincLowerData, FlatZincModelMeta, FlatZincSolverMeta,
};
use crate::{
	IntSet, IntVal,
	actions::{
		BoolInspectionActions, ConstructionActions, IntDecisionActions, IntInspectionActions,
		PostingActions, PropagationContext, ReasoningContext, ReasoningEngine, Trailed,
	},
	constraints::{
		BoxedConstraint, BoxedPropagator, Constraint, NO_REASON, Nogood,
		int_array_minimum::IntArrayMinimumBounds,
		int_div::IntDivBounds,
		int_linear::{
			IntEq, IntLinear, LinComparator, LinearExplanation, LinearScheduling,
			PseudoBooleanEngine, PseudoBooleanHybrid, PseudoBooleanPropagator,
		},
		int_mul::IntMulBounds,
		int_pow::IntPowBounds,
	},
	helpers::{
		bytes::Bytes,
		overflow::{OverflowImpossible, OverflowMode, OverflowPossible},
	},
	model::{
		self, ConstraintId, Model,
		decision::{Tier, integer::Domain},
		deserialize::Goal,
		initilization_context::ModelInitContext,
		resolved::Resolved,
		view::integer::IntView,
	},
	solver::{
		self, IntLitMeaning, LiteralStrategy, Polarity, PropagatorId, Solver, engine::Engine,
		view::boolean::BoolView,
	},
	views::LinearBoolView,
};

/// The clausal encoding that the at-most-one family is stated with, once
/// [`EncodeLevel::AtMostOne`] asks for the family to be encoded at all.
///
/// All encodings state the same constraint and define their auxiliary
/// decisions from the literals in both directions, so the choice changes the
/// size of the formula and what the SAT solver can learn over it, but never the
/// solutions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum AtMostOneEncoding {
	/// A ladder of auxiliary decisions, each recording that the literal that
	/// holds, if one does, lies at or after its position: `n + 1` auxiliary
	/// decisions and `4n` clauses for `n` literals.
	Ladder,
	/// The literals placed on a grid of about `sqrt(n)` rows and columns, with
	/// the constraint stated over the rows and over the columns rather than
	/// over the literals: about `4 sqrt(n)` auxiliary decisions and
	/// `2n + 10 sqrt(n)` clauses, which is the smaller network from
	/// twenty-eight literals on and the larger below that.
	Product,
	/// The binary encoding: `ceil(log2 n)` auxiliary decisions that spell out
	/// the position of the literal that holds, and `n ceil(log2 n)` binary
	/// clauses. The auxiliary decisions are unconstrained when no literal
	/// holds.
	Bitwise,
}

/// The clausal encoding that a cardinality constraint with a constant bound is
/// stated with, once [`EncodeLevel::Cardinality`] asks for it to be encoded at
/// all.
///
/// All encodings state the forward direction only, so the choice changes the
/// size of the formula and what the SAT solver can learn over it, but never
/// the solutions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum CardinalityEncoding {
	/// The odd-even merge sorting network, cut to the output that is read.
	Network,
	/// The full odd-even merge sorting network, read at the position of the
	/// bound.
	Sorting,
	/// The totalizer: a balanced tree of unary counters whose outputs are cut
	/// just past the bound.
	Totalizer,
}

/// Whether the Boolean terms of a linear constraint that share a coefficient
/// are gathered into a sum decision before the constraint is lowered.
///
/// A group of `m` terms with coefficient `c` becomes the one term `c·y` with
/// `y` ranging over the sums the group can take, defined by the equality
/// `Σ xᵢ = y`. Over Boolean terms that equality is a count, which is a shape
/// the cardinality networks state into the decision. The residual constraint
/// over the sum decisions and the terms left out is then shorter and, where
/// the coefficients differed only by their groups, no longer pseudo-Boolean.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum CollectTerms {
	/// Leave every constraint as it is.
	Off,
	/// Gather the Boolean terms that share a coefficient, where the group
	/// reaches [`collect_min`](Lowerer::collect_min) terms and the constraint
	/// is not already a count of literals.
	EqualBool,
	/// Gather every term that shares a coefficient, Boolean or integer, where
	/// the group reaches [`collect_min`](Lowerer::collect_min) terms and leaves
	/// some other term in the constraint.
	EqualAll,
}

/// The encoding of a count of Boolean terms against an integer decision, the
/// equality `Σ xᵢ = y` that gathering like terms creates.
///
/// This is separate from [`CardinalityEncoding`], whose encodings are stated
/// for a constant bound. The count against a decision needs its bound read off
/// one side or both, so the full sorting network has no separate variant here:
/// [`CountEncoding::Network`] is the odd-even merge network cut to the outputs
/// that the decision reads.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum CountEncoding {
	/// The odd-even merge network, cut to the outputs that the bound reads.
	Network,
	/// The totalizer: a balanced tree of unary counters.
	Totalizer,
}

/// How much of the Boolean linear constraint population is turned into clauses
/// during lowering, rather than being left to a propagator.
///
/// The levels are cumulative: each one encodes every shape that the levels
/// before it encode, and adds its own. They are therefore ordered, and the
/// variants are declared from least to most encoding so that the derived
/// [`Ord`] agrees with that order — a shape belonging to level `L` is encoded
/// exactly when the selected level is at least `L`.
///
/// Every level past [`EncodeLevel::Clause`] is read under the per-row limits
/// of the lowering ([`Lowerer::encode_max_terms`],
/// [`Lowerer::encode_max_ratio`], and [`Lowerer::encode_max_clauses`]), which
/// leave a constraint the level would encode to its propagators when it is
/// too wide, too dense, or too expensive. The count of literals into a
/// decision is not a level but its own switch, [`Lowerer::encode_count`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum EncodeLevel {
	/// Encode nothing; every Boolean linear constraint is given to a
	/// propagator, which is the behaviour when no level is selected.
	None,
	/// Additionally encode the two-term constraints whose domains admit at most
	/// one solution, which state a conjunction of equality literals rather than
	/// a sum.
	UniqueTwoTerm,
	/// Additionally encode the shapes that are clauses already: those that
	/// need no auxiliary decision and admit no choice of encoding.
	Clause,
	/// Additionally encode the at-most-one family, with the encoding that an
	/// [`AtMostOneEncoding`] selects.
	AtMostOne,
	/// Additionally encode the cardinality constraints whose bound is a
	/// constant, using a cardinality network read in one direction.
	Cardinality,
	/// Additionally encode pseudo-Boolean constraints, with the encoding that
	/// a [`PseudoBooleanEncoding`] selects.
	PseudoBoolean,
}

/// State of the breadth-first walk used to reconstruct the goal polarity in
/// [`GoalPolarity::process`].
#[derive(Debug, Default)]
struct GoalPolarity {
	/// The constraint currently being processed.
	current_con: Option<ConstraintId>,
	/// The queue of decisions still to be processed: the decision, the desired
	/// direction, and the constraint that enqueued it or `None` for the goal
	/// itself.
	queue: VecDeque<(
		Resolved<model::Decision<IntVal>>,
		Polarity,
		Option<ConstraintId>,
	)>,
	/// The (decision, direction) pairs already enqueued.
	visited: FxHashSet<(Resolved<model::Decision<IntVal>>, Polarity)>,
}

/// How a three-term linear equality that packs two decisions into one, the
/// injective ternary `xy = d·x + y`, is propagated.
///
/// The shape is what the flattening of a multi-dimensional array lookup
/// produces: `x` carries the widest coefficient `d`, the values `y` takes span
/// fewer than `d`, and `xy` a unit coefficient, so that every value of `xy`
/// comes from at most one pair `(x, y)`. Bounds propagation on it is exact on
/// the bounds already; what it drops is the holes, which the value-level
/// constraints around such rows (elements, tables, uniqueness over the packed
/// keys) would otherwise feed on.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum InjectivePropagation {
	/// Leave the row to the two bounds propagators, like any other three-term
	/// constraint.
	Bounds,
	/// Post one bounds propagator specialised to the row, which enforces the
	/// same bounds as the two general ones in constant time and explains each
	/// bound with the fewest literals.
	TernaryBounds,
	/// Post a domain consistent propagator on the row, which removes every
	/// value of each term that no pair of values of the other two reaches.
	Domain,
	/// State the row as clauses over the equality literals of its terms, so
	/// that unit propagation removes what the domain consistent propagator
	/// removes; rows whose packed term is too wide stay on the bounds
	/// propagators.
	Clauses,
}

/// Internal type to represent a complete [`Lowerer`] builder.
#[derive(Builder)]
#[builder(
	builder_type(
		name = Lowerer,
		vis = "pub",
		doc {
			/// A builder for the lowering process, which converts a high-level
			/// [`Model`] or a `FlatZinc` instance into a lower-level representation
			/// (typically a [`Solver`]).
			///
			/// This builder allows configuring various SAT solver options and preprocessing
			/// techniques before starting the lowering process.
		},
	),
	start_fn(name = builder_internal, vis = "pub(crate)"),
	finish_fn(name = finish_internal, vis = "")
)]
pub(crate) struct LowererComplete<Origin = ()> {
	/// A origin source from which the model was created, used to define wrapper
	/// methods for the lowering process.
	#[builder(start_fn)]
	origin: Origin,
	/// The least number of terms with one coefficient that
	/// [`collect_terms`](Lowerer::collect_terms) gathers into a sum decision.
	#[builder(default = Lowerer::DEFAULT_COLLECT_MIN)]
	collect_min: usize,
	/// Whether, and which of, the terms of a linear constraint that share a
	/// coefficient are gathered into a sum decision before the constraint is
	/// lowered.
	#[builder(default = Lowerer::DEFAULT_COLLECT_TERMS)]
	collect_terms: CollectTerms,
	/// Whether to enable the globally blocked clause elimination (conditioning)
	#[builder(default = Lowerer::DEFAULT_CONDITIONING)]
	conditioning: bool,
	/// The number of clauses that one lowering states as counting networks
	/// before it leaves the counts that follow to their propagators.
	#[builder(default = Lowerer::DEFAULT_COUNT_BUDGET)]
	count_budget: usize,
	/// How much of the Boolean linear constraint population to turn into
	/// clauses rather than leave to a propagator.
	#[builder(default = Lowerer::DEFAULT_ENCODE)]
	encode: EncodeLevel,
	/// The encoding that the at-most-one family is stated with, when
	/// [`encode`](Lowerer::encode) asks for it to be encoded.
	#[builder(default = Lowerer::DEFAULT_ENCODE_AMO)]
	encode_amo: AtMostOneEncoding,
	/// The encoding that cardinality constraints with a constant bound are
	/// stated with, when [`encode`](Lowerer::encode) asks for them to be
	/// encoded.
	#[builder(default = Lowerer::DEFAULT_ENCODE_CARD)]
	encode_card: CardinalityEncoding,
	/// Whether a count of Boolean terms into an integer decision is stated as
	/// an encoded count rather than left to its propagators, with
	/// [`encode_count_encoding`](Lowerer::encode_count_encoding) selecting the
	/// encoding.
	#[builder(default = Lowerer::DEFAULT_ENCODE_COUNT)]
	encode_count: bool,
	/// The encoding that a count of Boolean terms into an integer decision is
	/// stated with when [`encode_count`](Lowerer::encode_count) is enabled.
	#[builder(default = Lowerer::DEFAULT_ENCODE_COUNT_ENCODING)]
	encode_count_encoding: CountEncoding,
	/// The most clauses that one at-most-one, cardinality, or pseudo-Boolean
	/// constraint may be stated in; one that would take more is left to its
	/// propagators although [`encode`](Lowerer::encode) reaches its level.
	/// Unset, no constraint is refused for its size.
	encode_max_clauses: Option<usize>,
	/// The greatest bound, as a percentage of what the terms can reach, at
	/// which a cardinality or pseudo-Boolean constraint is still encoded; the
	/// at-most-one family counts as a bound of one. Unset, no constraint is
	/// refused for its bound.
	encode_max_ratio: Option<usize>,
	/// The most terms that an at-most-one, cardinality, or pseudo-Boolean
	/// constraint may have and still be encoded. Unset, no constraint is
	/// refused for its width.
	encode_max_terms: Option<usize>,
	/// The encoding that pseudo-Boolean constraints are stated with, when
	/// [`encode`](Lowerer::encode) asks for them to be encoded.
	#[builder(default = Lowerer::DEFAULT_ENCODE_PB)]
	encode_pb: PseudoBooleanEncoding,
	/// How an injective ternary linear equality is propagated.
	#[builder(default = Lowerer::DEFAULT_INJECTIVE)]
	injective: InjectivePropagation,
	/// Whether to enable inprocessing in the SAT solver.
	#[builder(default = Lowerer::DEFAULT_INPROCESSING)]
	inprocessing: bool,
	/// The maximum cardinality of the domain of an integer variable before its
	/// order encoding is created lazily.
	#[builder(default = Lowerer::DEFAULT_INT_EAGER_LIMIT)]
	int_eager_limit: usize,
	/// How the bounds propagator of a linear constraint explains what it
	/// infers, for the constraints that do not choose for themselves.
	#[builder(default = Lowerer::DEFAULT_LINEAR_EXPLANATION)]
	linear_explanation: LinearExplanation,
	/// When the bounds propagator of a linear constraint is scheduled, for the
	/// constraints that do not choose for themselves.
	#[builder(default = Lowerer::DEFAULT_LINEAR_SCHEDULING)]
	linear_scheduling: LinearScheduling,
	/// The rule by which the pseudo-Boolean engine chooses, per row, between
	/// counting and watching, under [`PseudoBooleanPropagator::Hybrid`].
	#[builder(default = Lowerer::DEFAULT_PB_HYBRID)]
	pb_hybrid: PseudoBooleanHybrid,
	/// The propagator that the plain Boolean linear rows which are not stated
	/// as clauses are given: the bounds propagator, one per row, or the
	/// pseudo-Boolean engine that holds all of them.
	#[builder(default = Lowerer::DEFAULT_PB_PROPAGATOR)]
	pb_propagator: PseudoBooleanPropagator,
	/// The number of preprocessing rounds in the SAT solver
	#[builder(default = Lowerer::DEFAULT_PREPROCESSING)]
	preprocessing: usize,
	/// Whether to enable CaDiCaL's light preprocessing.
	#[builder(default = Lowerer::DEFAULT_PREPROCESSING_LIGHT)]
	preprocessing_light: bool,
	/// Whether to enable the failed literal probing in the SAT solver.
	#[builder(default = Lowerer::DEFAULT_PROBING)]
	probing: bool,
	/// The interval in terms of conflicts with the given `reduce_type` between
	/// clause-database reductions in the SAT solver.
	#[builder(default = Lowerer::DEFAULT_REDUCE_INTERVAL)]
	reduce_interval: usize,
	/// Type of method to compute the next size of the learned clause-database
	/// to trigger reduction in the SAT solver.
	#[builder(default = Lowerer::DEFAULT_REDUCE_TYPE)]
	reduce_type: ReduceType,
	/// Whether to enable restarts in the SAT solver.
	#[builder(default = Lowerer::DEFAULT_RESTART)]
	restart: bool,
	/// Whether to enable the global forward subsumption in the SAT solver.
	#[builder(default = Lowerer::DEFAULT_SUBSUMPTION)]
	subsumption: bool,
	/// Whether to enable asking reason eagerly in the SAT solver.
	#[builder(default = Lowerer::DEFAULT_REASON_EAGER)]
	reason_eager: bool,
	/// The greatest number of original terms in one group when a long residual
	/// linear row is rewritten as a chain of partial sums, or [`None`] to leave
	/// every row as it is.
	split_long_linear: Option<usize>,
	/// Whether to split only the rows that no encoder or pseudo-Boolean engine
	/// took, rather than every qualifying residual row.
	#[builder(default = Lowerer::DEFAULT_SPLIT_FALLBACK_ONLY)]
	split_fallback_only: bool,
	/// Whether to enable the bounded variable elimination in the SAT solver.
	#[builder(default = Lowerer::DEFAULT_VARIABLE_ELIMINATION)]
	variable_elimination: bool,
	/// Whether to enable the vivification in the SAT solver.
	#[builder(default = Lowerer::DEFAULT_VIVIFICATION)]
	vivification: bool,
	/// The (optional) intended objective, used to bias the polarity of the
	/// decision variables that compose it.
	///
	/// Use the [`positive_polarity`](Lowerer::positive_polarity) and
	/// [`negative_polarity`](Lowerer::negative_polarity) builder setters rather
	/// than setting this directly.
	objective: Option<Goal<model::View<IntVal>>>,
}

/// Actions that can be performed when reformulating a [`Model`] object into a
/// [`Solver`] object.
trait LoweringActions {
	/// Add a clause over Boolean views to the SAT solver.
	fn add_clause(
		&mut self,
		clause: Vec<solver::View<bool>>,
	) -> Result<(), Nogood<solver::Decision<bool>>>;

	/// Add a propagator to the solver.
	fn add_propagator(&mut self, propagator: BoxedPropagator) -> PropagatorId;

	/// Get the current value of a [`BoolView`], if it has been assigned.
	fn bool_val(&self, bv: solver::Decision<bool>) -> Option<bool>;

	/// Get the set of values from which the integer view is guaranteed to take
	/// a value.
	fn int_domain(&self, var: solver::Decision<IntVal>) -> IntSet;

	/// Check whether a given integer view can take a given value.
	fn int_in_domain(&self, var: solver::Decision<IntVal>, val: IntVal) -> bool;

	/// Get (or create) a literal for the given integer view with the given
	/// meaning.
	fn int_lit(
		&mut self,
		var: solver::Decision<IntVal>,
		meaning: IntLitMeaning,
	) -> solver::View<bool>;

	/// Get the meaning of the given literal with respect to the given integer
	/// view, or `None` if it has no direct meaning.
	fn int_lit_meaning(
		&self,
		var: solver::Decision<IntVal>,
		lit: solver::View<bool>,
	) -> Option<IntLitMeaning>;

	/// Get the maximum value that an integer view is guaranteed to take.
	fn int_max(&self, var: solver::Decision<IntVal>) -> IntVal;

	/// Get the Boolean view that represents that the integer view will take a
	/// value less than or equal to its current upper bound.
	fn int_max_lit(&self, var: solver::Decision<IntVal>) -> solver::View<bool>;

	/// Get the minimum value that an integer view is guaranteed to take.
	fn int_min(&self, var: solver::Decision<IntVal>) -> IntVal;

	/// Get the Boolean view that represents that the integer view will take a
	/// value greater than or equal to its current lower bound.
	fn int_min_lit(&self, var: solver::Decision<IntVal>) -> solver::View<bool>;

	/// Get a Boolean view that represents the given meaning (that is currently
	/// `true`) on the integer view, if it already exists.
	fn int_try_lit(
		&self,
		var: solver::Decision<IntVal>,
		meaning: IntLitMeaning,
	) -> Option<solver::View<bool>>;

	/// Create a new integer decision in the [`Solver`] over the given domain.
	fn new_int_decision(&mut self, domain: IntSet) -> solver::View<IntVal>;

	/// Create a new trailed integer value that will be usable in the
	/// [`Solver`].
	fn new_trailed(&mut self, init: u64) -> Trailed<u64>;

	/// Create a fresh range of Boolean variables in the underlying SAT solver.
	fn new_var_range(&mut self, len: usize) -> pindakaas::VarRange;

	/// Ask a propagator to revise its subscriptions.
	fn update_initialization(&mut self, prop: PropagatorId);
}

/// Context object used during the lowering process that creates a
/// [`Solver`] object from a [`Model`].
pub struct LoweringContext<'a> {
	/// Actions that can be performed by the [`Solver`] object we are
	/// creating.
	///
	/// Note that this is not a [`Solver`] object itself, but rather a
	/// [`LoweringActions`] trait object to avoid generic parameters.
	slv: &'a mut dyn LoweringActions,
	/// The choices that decide how each constraint is lowered.
	options: LoweringOptions,
	/// The mapping from decision variables in the [`Model`] to the
	/// corresponding view in the [`Solver`].
	map: &'a LoweringMap,
	/// Error that captures the clause that caused methods to return
	/// [`Unsatisfiable`].
	pub(crate) error: Option<LoweringError>,
	/// The number of clauses that counting networks may still be stated in,
	/// drawn down by [`LoweringContext::spend_count_clauses`].
	count_budget: usize,
	/// The pseudo-Boolean engine that gathers the plain Boolean linear rows
	/// the lowering gives it, once a first row has been given.
	///
	/// One engine holds every such row, and a [`LoweringActions`] object can
	/// post a propagator but cannot borrow a posted one back to add a row to
	/// it, so the rows are gathered here while the constraints are lowered and
	/// the engine is posted once, after the last of them.
	pb_engine: Option<PseudoBooleanEngine>,
	/// The state of the trailed values in the source [`Model`] object.
	trail: &'a [[u8; 8]],
}

/// Error type used during the reformulation process of creating a [`Solver`],
/// e.g. when creating a [`Solver`] from a [`Model`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LoweringError {
	/// Error used when a conflict is found during the simplification process of
	/// the model.
	Simplification(Nogood<model::View<bool>>),
	/// Error used when a conflict is found by the SAT solver when lowering the
	/// problem.
	Lowering(Nogood<solver::Decision<bool>>),
}

/// A lowering helper that maps decisions in a [`Model`] object to the
/// [`solver::View`] that is used to represent it in a [`Solver`] object.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LoweringMap {
	/// Map of Boolean decisions to Boolean views.
	pub(crate) bool_map: Vec<solver::View<bool>>,
	/// Map of integer decisions to integer views.
	pub(crate) int_map: Vec<solver::View<IntVal>>,
}

/// Helper type to create a [`LoweringMap`] object.
///
/// This type is primarily meant to resolve the order of creation issue when
/// dealing with aliased variables.
pub(crate) struct LoweringMapBuilder {
	/// Map of Boolean decisions to Boolean views.
	pub(crate) bool_map: Vec<Option<solver::View<bool>>>,
	/// The (default) maximum cardinality of the domain of an integer variable
	/// before its order encoding is created lazily.
	pub(crate) int_eager_limit: usize,
	/// Map of integer decisions to integer views.
	pub(crate) int_map: Vec<Option<solver::View<IntVal>>>,
}

/// The choices that decide how each constraint is lowered: what is encoded,
/// with which networks, under what budget, and whether like terms are
/// gathered first.
///
/// One value is read from the [`Lowerer`] and handed to the
/// [`LoweringContext`], so that the constraints see the configuration as one
/// thing rather than as a run of arguments.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct LoweringOptions {
	/// The least number of Boolean terms with one coefficient that
	/// [`LoweringOptions::collect_terms`] gathers into a sum decision.
	pub(crate) collect_min: usize,
	/// Whether the Boolean terms of a linear constraint that share a
	/// coefficient are gathered into a sum decision before it is lowered.
	pub(crate) collect_terms: CollectTerms,
	/// The number of clauses that one lowering states for counting
	/// constraints before it leaves the counts that follow to their
	/// propagators.
	pub(crate) count_budget: usize,
	/// How much of the Boolean linear constraint population to turn into
	/// clauses rather than leave to a propagator.
	pub(crate) encode: EncodeLevel,
	/// The encoding that the at-most-one family is stated with.
	pub(crate) encode_amo: AtMostOneEncoding,
	/// The encoding that cardinality constraints are stated with.
	pub(crate) encode_card: CardinalityEncoding,
	/// Whether a count of Boolean terms into an integer decision is encoded.
	pub(crate) encode_count: bool,
	/// The encoding of a count of Boolean terms into an integer decision.
	pub(crate) encode_count_encoding: CountEncoding,
	/// The most clauses one encoded constraint may be stated in, if limited.
	pub(crate) encode_max_clauses: Option<usize>,
	/// The greatest bound, as a percentage of what the terms can reach, that
	/// is still encoded, if limited.
	pub(crate) encode_max_ratio: Option<usize>,
	/// The most terms an encoded constraint may have, if limited.
	pub(crate) encode_max_terms: Option<usize>,
	/// The encoding that pseudo-Boolean constraints are stated with.
	pub(crate) encode_pb: PseudoBooleanEncoding,
	/// How an injective ternary linear equality is propagated.
	pub(crate) injective: InjectivePropagation,
	/// How the bounds propagator of a linear constraint explains what it
	/// infers, for the constraints that do not choose for themselves.
	pub(crate) linear_explanation: LinearExplanation,
	/// When the bounds propagator of a linear constraint is scheduled, for the
	/// constraints that do not choose for themselves.
	pub(crate) linear_scheduling: LinearScheduling,
	/// The rule by which the pseudo-Boolean engine chooses, per row, between
	/// counting and watching, under [`PseudoBooleanPropagator::Hybrid`].
	pub(crate) pb_hybrid: PseudoBooleanHybrid,
	/// The propagator that the plain Boolean linear rows which are not stated
	/// as clauses are given.
	pub(crate) pb_propagator: PseudoBooleanPropagator,
	/// The greatest number of original terms in one group when a long residual
	/// linear row is rewritten as a chain of partial sums.
	pub(crate) split_long_linear: Option<usize>,
	/// Whether to split only the rows that no encoder or pseudo-Boolean engine
	/// took, rather than every qualifying residual row.
	pub(crate) split_fallback_only: bool,
}

/// The clausal encoding that a pseudo-Boolean constraint is stated with, once
/// [`EncodeLevel::PseudoBoolean`] asks for it to be encoded at all.
///
/// All encodings state the forward direction only and refuse the same sums,
/// so the choice changes the size of the formula and what the SAT solver can
/// learn over it, but never the solutions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum PseudoBooleanEncoding {
	/// The generalized totalizer: a tree over the terms whose every node
	/// carries one decision per sum its literals can reach, so that a node
	/// costs the product of the sums its two children reach.
	Gte,
	/// The generalized modulo totalizer: the same tree, with each sum carried
	/// as a quotient and a remainder by a modulus of about the square root of
	/// the bound, so that a node costs about the bound rather than its square.
	Gmto,
	/// A reduced ordered binary decision diagram over the terms, with a node
	/// per level and interval of remaining slack, so that equal nodes share.
	Bdd,
	/// The sequential weight counter: a grid of one decision per term and sum
	/// up to the bound, so `O(n k)` auxiliary decisions.
	Swc,
}

/// The function CaDiCaL uses to compute the target size of the learned clause
/// database when it is reduced.
///
/// Each variant's discriminant is the integer value that is passed to CaDiCaL's
/// `reduceopt` option.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReduceType {
	/// Percentage-based reduction target (CaDiCaL `reduceopt` value `0`).
	Percent = 0,
	/// Square-root-based reduction target (CaDiCaL `reduceopt` value `1`).
	Sqrt = 1,
	/// Logarithmic reduction target (CaDiCaL `reduceopt` value `2`).
	Log = 2,
}

impl GoalPolarity {
	/// Reconstruct the goal polarity (best-effort) from the intended
	/// optimization `goal`, recording objective-level evidence on the
	/// decisions that compose it.
	///
	/// Starting from the goal decision, it walks breadth-first over the
	/// constraints each visited decision is subscribed to (via
	/// [`Model::subscribed_constraints`]), recording the desired direction onto
	/// the other variables those constraints relate, which are in turn
	/// enqueued.
	///
	/// The relations considered are the (non-reified) linear (in)equalities and
	/// the monotone/antitone relationships of arithmetic constraints such as
	/// multiplication, division, exponentiation, and array minimum.
	fn process(
		model: &mut Model,
		constraints: &[Option<BoxedConstraint>],
		goal: Goal<model::View<IntVal>>,
	) {
		// Record the polarity of the objective itself, and seed the walk from
		// its underlying integer decision.
		let (obj, dir) = match goal {
			Goal::Maximize(obj) => (obj, Polarity::Positive),
			Goal::Minimize(obj) => (obj, Polarity::Negative),
		};
		model.observe_int_polarity(obj, Tier::Objective, dir);
		let IntView::Linear(lin) = obj.resolve_alias(model).into_inner().0 else {
			return;
		};
		let start = Resolved(lin.var);
		let start_dir = if lin.scale.get() < 0 { !dir } else { dir };
		let mut walk = GoalPolarity::default();
		let _ = walk.visited.insert((start.clone(), start_dir));
		walk.queue.push_back((start, start_dir, None));

		let mut constraint_ids: Vec<ConstraintId> = Vec::new();
		while let Some((input, input_polarity, discovering)) = walk.queue.pop_front() {
			// Collect the constraints the decision is involved in
			constraint_ids.clear();
			model.subscribed_constraints(input.0, |con| constraint_ids.push(con));
			constraint_ids.sort_unstable_by_key(|con| con.index());
			constraint_ids.dedup();
			for &con in &constraint_ids {
				// Never enqueue decisions from the constraint that enqueued
				// this decision
				if discovering == Some(con) {
					continue;
				}
				let Some(c) = constraints[con.index()].as_ref() else {
					continue;
				};
				let c: &dyn Constraint<Model> = c.as_ref();
				let c: &dyn Any = c;
				walk.current_con = Some(con);
				walk.process_constraint(model, c, &input, input_polarity);
			}
		}
	}

	/// Process the constraint `con` during the objective walk: derive the
	/// relations it implies and record the direction `input_polarity` of the
	/// visited decision `input` onto the other variables of those relations.
	fn process_constraint(
		&mut self,
		model: &mut Model,
		con: &dyn Any,
		input: &Resolved<model::Decision<IntVal>>,
		input_polarity: Polarity,
	) {
		/// Type alias to abbreviate the integer view type in the downcasts.
		type V = model::View<IntVal>;

		if let Some(lin) = con.downcast_ref::<IntLinear<OverflowImpossible>>() {
			if lin.reif.is_none() && lin.comparator != LinComparator::NotEqual {
				self.record_relation(model, &lin.terms, input, input_polarity);
			}
		} else if let Some(lin) = con.downcast_ref::<IntLinear<OverflowPossible>>() {
			if lin.reif.is_none() && lin.comparator != LinComparator::NotEqual {
				self.record_relation(model, &lin.terms, input, input_polarity);
			}
		} else if let Some(eq) = con.downcast_ref::<IntEq>() {
			// `a = b` expressed as the linear equality `a - b = 0`.
			self.record_relation(model, &[eq.vars[0], -eq.vars[1]], input, input_polarity);
		} else if let Some(mul) = con.downcast_ref::<IntMulBounds<OverflowImpossible, V, V, V>>() {
			self.record_mul(model, mul, input, input_polarity);
		} else if let Some(mul) = con.downcast_ref::<IntMulBounds<OverflowPossible, V, V, V>>() {
			self.record_mul(model, mul, input, input_polarity);
		} else if let Some(pow) = con.downcast_ref::<IntPowBounds<OverflowImpossible, V, V, V>>() {
			self.record_pow(model, pow, input, input_polarity);
		} else if let Some(pow) = con.downcast_ref::<IntPowBounds<OverflowPossible, V, V, V>>() {
			self.record_pow(model, pow, input, input_polarity);
		} else if let Some(div) = con.downcast_ref::<IntDivBounds<V, V, V>>() {
			self.record_div(model, div, input, input_polarity);
		} else if let Some(min) = con.downcast_ref::<IntArrayMinimumBounds<V, V>>() {
			// The minimum is monotone in every element of the array.
			for &el in &min.vars {
				self.record_relation(model, &[min.min, -el], input, input_polarity);
			}
		}
	}

	/// Record the polarity implied by `result = numerator / denominator` for
	/// the related variables of the visited decision.
	fn record_div(
		&mut self,
		model: &mut Model,
		div: &IntDivBounds<model::View<IntVal>, model::View<IntVal>, model::View<IntVal>>,
		input: &Resolved<model::Decision<IntVal>>,
		input_polarity: Polarity,
	) {
		// The denominator must be strictly positive or strictly negative for
		// the division to be monotone in either argument. The result follows
		// the numerator when the denominator is positive, and opposes it when
		// the denominator is negative.
		let (den_lb, den_ub) = div.denominator.bounds(model);
		if den_lb >= 1 {
			self.record_relation(model, &[div.result, -div.numerator], input, input_polarity);
		} else if den_ub <= -1 {
			self.record_relation(model, &[div.result, div.numerator], input, input_polarity);
		} else {
			return;
		}
		// Increasing the denominator moves the result toward zero, i.e. against
		// the sign of the numerator.
		let (num_lb, num_ub) = div.numerator.bounds(model);
		if num_lb >= 0 {
			self.record_relation(model, &[div.result, div.denominator], input, input_polarity);
		} else if num_ub <= 0 {
			self.record_relation(
				model,
				&[div.result, -div.denominator],
				input,
				input_polarity,
			);
		}
	}

	/// Record the polarity implied by `product = factor1 * factor2` for the
	/// related variables of the visited decision.
	///
	/// The product is monotone in a factor when the other factor is
	/// non-negative, and antitone when it is non-positive.
	fn record_mul<OM: OverflowMode>(
		&mut self,
		model: &mut Model,
		mul: &IntMulBounds<OM, model::View<IntVal>, model::View<IntVal>, model::View<IntVal>>,
		input: &Resolved<model::Decision<IntVal>>,
		input_polarity: Polarity,
	) {
		let (f2_lb, f2_ub) = mul.factor2.bounds(model);
		if f2_lb >= 0 {
			self.record_relation(model, &[mul.product, -mul.factor1], input, input_polarity);
		} else if f2_ub <= 0 {
			self.record_relation(model, &[mul.product, mul.factor1], input, input_polarity);
		}
		let (f1_lb, f1_ub) = mul.factor1.bounds(model);
		if f1_lb >= 0 {
			self.record_relation(model, &[mul.product, -mul.factor2], input, input_polarity);
		} else if f1_ub <= 0 {
			self.record_relation(model, &[mul.product, mul.factor2], input, input_polarity);
		}
	}

	/// Record the polarity implied by `result = base ^ exponent` for the
	/// related variables of the visited decision.
	fn record_pow<OM: OverflowMode>(
		&mut self,
		model: &mut Model,
		pow: &IntPowBounds<OM, model::View<IntVal>, model::View<IntVal>, model::View<IntVal>>,
		input: &Resolved<model::Decision<IntVal>>,
		input_polarity: Polarity,
	) {
		let (base_lb, base_ub) = pow.base.bounds(model);
		let (exp_lb, exp_ub) = pow.exponent.bounds(model);
		let fixed_exp = (exp_lb == exp_ub).then_some(exp_lb);

		// The result is monotone in the base for non-negative bases with
		// positive exponents, and for any fixed odd exponent; it is antitone in
		// the base for non-positive bases with a fixed even exponent.
		if (exp_lb >= 1 && base_lb >= 0) || fixed_exp.is_some_and(|k| k >= 1 && k % 2 == 1) {
			self.record_relation(model, &[pow.result, -pow.base], input, input_polarity);
		} else if base_ub <= 0 && fixed_exp.is_some_and(|k| k >= 2 && k % 2 == 0) {
			self.record_relation(model, &[pow.result, pow.base], input, input_polarity);
		}
		// The result is monotone in the exponent when the base is at least one.
		if base_lb >= 1 {
			self.record_relation(model, &[pow.result, -pow.exponent], input, input_polarity);
		}
	}

	/// Record the direction `input_polarity` of the visited decision `input`
	/// onto the other terms of a single relation, given as the terms of a
	/// linear equality (views with opposite coefficient signs are monotone,
	/// views with the same coefficient sign are antitone).
	///
	/// Every (non-`input`) term has a push recorded, so the score accumulates
	/// across all the relations that mention a decision. Integer decisions are
	/// additionally enqueued (once) so the walk continues through them.
	fn record_relation(
		&mut self,
		model: &mut Model,
		terms: &[model::View<IntVal>],
		input: &Resolved<model::Decision<IntVal>>,
		input_polarity: Polarity,
	) {
		// Whether `input`'s coefficient in this relation is negative.
		let Some(input_neg) =
			terms
				.iter()
				.find_map(|t| match t.resolve_alias(model).into_inner().0 {
					IntView::Linear(lin) if &Resolved(lin.var) == input => {
						Some(lin.scale.get() < 0)
					}
					_ => None,
				})
		else {
			return;
		};
		// To push `input` in `input_polarity`, the other terms must be pushed
		// in the opposite direction.
		let term_dir = if input_neg {
			input_polarity
		} else {
			!input_polarity
		};
		for &t in terms {
			match t.resolve_alias(model).into_inner().0 {
				IntView::Linear(lin) => {
					let w = Resolved(lin.var);
					if &w == input {
						continue;
					}
					model.observe_int_polarity(t, Tier::Objective, term_dir);
					// The direction wanted for `w` is `term_dir` folded by
					// `w`'s scale.
					let w_dir = if lin.scale.get() < 0 {
						!term_dir
					} else {
						term_dir
					};
					if self.visited.insert((w.clone(), w_dir)) {
						self.queue.push_back((w, w_dir, self.current_con));
					}
				}
				// Boolean- and constant-backed terms are leaves of the walk.
				_ => model.observe_int_polarity(t, Tier::Objective, term_dir),
			}
		}
	}
}

impl Lowerer {
	/// The default value when [`collect_min`](Lowerer::collect_min) is not
	/// explicitly set.
	///
	/// Two terms with one coefficient are a pair the residual constraint can
	/// carry as they are, and three are where a sum decision and its equality
	/// start to shorten it; four is where the sweep of the like-term rewrite
	/// was run.
	pub const DEFAULT_COLLECT_MIN: usize = 4;
	/// The default value when [`collect_terms`](Lowerer::collect_terms) is not
	/// explicitly set.
	///
	/// Constraints are left as they are: gathering like terms is an opt-in
	/// rewrite, evaluated against this baseline.
	pub const DEFAULT_COLLECT_TERMS: CollectTerms = CollectTerms::Off;
	/// The default value when [`conditioning`](Lowerer::conditioning) is not
	/// explicitly set.
	pub const DEFAULT_CONDITIONING: bool = false;
	/// The default value when [`count_budget`](Lowerer::count_budget) is not
	/// explicitly set.
	///
	/// Nothing in the shape of one counting constraint says whether the model
	/// around it holds one network or six thousand, so what exhausts memory
	/// during lowering is the total. The budget is cumulative over the lowering
	/// for that reason, rather than a limit on any one constraint, and it is
	/// counted in clauses rather than in the literals the networks run over: a
	/// network costs on the order of `n log^2 n` clauses for `n` literals and
	/// narrows with the bound, so one literal count stands for anywhere between
	/// five and a hundred and twenty million clauses.
	///
	/// The value follows from the memory a network costs rather than from where
	/// one pool happens to divide, so that it means the same thing under a
	/// memory budget this pool never saw. Lowering the 2022-2026 MiniZinc
	/// Challenge instances that state such a count, and measuring each against
	/// the same lowering with the budget at zero, puts a thousand clauses at
	/// 137 kilobytes of resident memory at the median and 169 at the worst.
	/// Holding the networks to about four gigabytes at that worst rate is the
	/// value below, which leaves the greater part of a sixteen gigabyte budget
	/// to the search that follows.
	///
	/// The measurement also says why the budget cannot simply admit whatever
	/// lowers: the largest lowering that survived reached 14.4 of those sixteen
	/// gigabytes building its networks, and would have had nothing left to
	/// search with.
	pub const DEFAULT_COUNT_BUDGET: usize = 25_000_000;
	/// The default value when [`encode`](Lowerer::encode) is not explicitly
	/// set.
	pub const DEFAULT_ENCODE: EncodeLevel = EncodeLevel::None;
	/// The default value when [`encode_amo`](Lowerer::encode_amo) is not
	/// explicitly set.
	pub const DEFAULT_ENCODE_AMO: AtMostOneEncoding = AtMostOneEncoding::Ladder;
	/// The default value when [`encode_card`](Lowerer::encode_card) is not
	/// explicitly set.
	pub const DEFAULT_ENCODE_CARD: CardinalityEncoding = CardinalityEncoding::Network;
	/// The default value when [`encode_count`](Lowerer::encode_count) is not
	/// explicitly set.
	///
	/// The count into a decision is the shape that gathering like Boolean
	/// terms creates, so whether to encode it is measured beside that rewrite
	/// rather than as a level of the Boolean ladder, and leaving it to its
	/// propagators is the baseline of that measurement.
	pub const DEFAULT_ENCODE_COUNT: bool = false;
	/// The default value when
	/// [`encode_count_encoding`](Lowerer::encode_count_encoding) is not
	/// explicitly set.
	///
	/// The network is the behaviour of the count encoding before the totalizer
	/// was made selectable.
	pub const DEFAULT_ENCODE_COUNT_ENCODING: CountEncoding = CountEncoding::Network;
	/// The value that [`encode_max_clauses`](Lowerer::encode_max_clauses) has
	/// when it is not explicitly set: no limit.
	pub const DEFAULT_ENCODE_MAX_CLAUSES: Option<usize> = None;
	/// The value that [`encode_max_ratio`](Lowerer::encode_max_ratio) has when
	/// it is not explicitly set: no limit.
	pub const DEFAULT_ENCODE_MAX_RATIO: Option<usize> = None;
	/// The value that [`encode_max_terms`](Lowerer::encode_max_terms) has when
	/// it is not explicitly set: no limit.
	pub const DEFAULT_ENCODE_MAX_TERMS: Option<usize> = None;
	/// The default value when [`encode_pb`](Lowerer::encode_pb) is not
	/// explicitly set.
	pub const DEFAULT_ENCODE_PB: PseudoBooleanEncoding = PseudoBooleanEncoding::Gte;
	/// The default value when [`injective`](Lowerer::injective) is not
	/// explicitly set.
	///
	/// The bounds propagators are the baseline the domain consistent
	/// propagator is measured against; it stays opt-in until that measurement
	/// says otherwise.
	pub const DEFAULT_INJECTIVE: InjectivePropagation = InjectivePropagation::Bounds;
	/// The default value when [`inprocessing`](Lowerer::inprocessing) is not
	/// explicitly set.
	pub const DEFAULT_INPROCESSING: bool = false;
	/// The default value when [`int_eager_limit`](Lowerer::int_eager_limit) is
	/// not explicitly set.
	pub const DEFAULT_INT_EAGER_LIMIT: usize = 255;
	/// The default value when
	/// [`linear_explanation`](Lowerer::linear_explanation) is not explicitly
	/// set.
	///
	/// A tight explanation is the one the propagator has always given; the
	/// lifted one is opt-in until the sweep that compares them is read.
	pub const DEFAULT_LINEAR_EXPLANATION: LinearExplanation = LinearExplanation::Tight;
	/// The default value when
	/// [`linear_scheduling`](Lowerer::linear_scheduling) is not explicitly
	/// set.
	///
	/// Eager scheduling runs the propagator on every change of a minimum; the
	/// slack-based strategies filter those runs and are opt-in until the
	/// sweep that compares them is read.
	pub const DEFAULT_LINEAR_SCHEDULING: LinearScheduling = LinearScheduling::Eager;
	/// The default value when [`pb_hybrid`](Lowerer::pb_hybrid) is not
	/// explicitly set.
	///
	/// RoundingSat's rule with `p = 0.7`, given in per mille: a row is watched
	/// when the prefix of coefficients that certifies it holds at most three
	/// tenths of its literals.
	pub const DEFAULT_PB_HYBRID: PseudoBooleanHybrid = PseudoBooleanHybrid::Prefix(700);
	/// The default value when [`pb_propagator`](Lowerer::pb_propagator) is not
	/// explicitly set.
	///
	/// The bounds propagator is the baseline the pseudo-Boolean engine is
	/// measured against; the engine stays opt-in until that measurement says
	/// otherwise.
	pub const DEFAULT_PB_PROPAGATOR: PseudoBooleanPropagator = PseudoBooleanPropagator::Bounds;
	/// The default value when [`preprocessing`](Lowerer::preprocessing) is not
	/// explicitly set.
	pub const DEFAULT_PREPROCESSING: usize = 0;
	/// The default value when
	/// [`preprocessing_light`](Lowerer::preprocessing_light) is not explicitly
	/// set.
	pub const DEFAULT_PREPROCESSING_LIGHT: bool = false;
	/// The default value when [`probing`](Lowerer::probing) is not explicitly
	/// set.
	pub const DEFAULT_PROBING: bool = false;
	/// The default value when [`reason_eager`](Lowerer::reason_eager) is not
	/// explicitly set.
	pub const DEFAULT_REASON_EAGER: bool = false;
	/// The default value when [`reduce_interval`](Lowerer::reduce_interval) is
	/// not explicitly set.
	pub const DEFAULT_REDUCE_INTERVAL: usize = 100;
	/// The default value when [`reduce_type`](Lowerer::reduce_type) is not
	/// explicitly set.
	pub const DEFAULT_REDUCE_TYPE: ReduceType = ReduceType::Sqrt;
	/// The default value when [`restart`](Lowerer::restart) is not explicitly
	/// set.
	pub const DEFAULT_RESTART: bool = false;
	/// The default value when
	/// [`split_fallback_only`](Lowerer::split_fallback_only) is not explicitly
	/// set.
	///
	/// The split rewrite is applied before shape classification by default;
	/// restricting it to rows that fall back to their propagators is an
	/// experiment of its own.
	pub const DEFAULT_SPLIT_FALLBACK_ONLY: bool = false;
	/// The default value when
	/// [`split_long_linear`](Lowerer::split_long_linear) is not explicitly set.
	///
	/// Splitting a row is an opt-in rewrite, evaluated against the propagation
	/// of the row as it is.
	pub const DEFAULT_SPLIT_LONG_LINEAR: Option<usize> = None;
	/// The default value when [`subsumption`](Lowerer::subsumption) is not
	/// explicitly set.
	pub const DEFAULT_SUBSUMPTION: bool = false;
	/// The default value when
	/// [`variable_elimination`](Lowerer::variable_elimination) is not
	/// explicitly set.
	pub const DEFAULT_VARIABLE_ELIMINATION: bool = false;
	/// The default value when [`vivification`](Lowerer::vivification) is not
	/// explicitly set.
	pub const DEFAULT_VIVIFICATION: bool = false;
}

impl<State: lowerer::State> Lowerer<&mut Model, State> {
	/// Lower the [`Model`] to a [`Solver`].
	///
	/// This method will simplify the model, create the mapping between model
	/// decisions and solver views, and then create the constraint data
	/// structures within the solver.
	pub fn to_solver<Sat>(self) -> Result<(Solver<Sat>, LoweringMap), LoweringError>
	where
		Solver<Sat>: Default,
		Sat: ExternalPropagation + 'static,
		State: lowerer::IsComplete,
	{
		self.finish_internal().into_solver_internal()
	}
}

impl<Origin, State: lowerer::State> Lowerer<Origin, State> {
	/// Indicate that the search should prefer smaller values for the given
	/// objective view (e.g. a minimization objective), biasing the polarity of
	/// the decision variables that compose it toward smaller values at
	/// objective priority.
	///
	/// This is mutually exclusive with
	/// [`positive_polarity`](Lowerer::positive_polarity): both set the same
	/// intended objective.
	pub fn negative_polarity(
		self,
		objective: model::View<IntVal>,
	) -> Lowerer<Origin, lowerer::SetObjective<State>>
	where
		State::Objective: lowerer::IsUnset,
	{
		self.objective(Goal::Minimize(objective))
	}

	/// Indicate that the search should prefer larger values for the given
	/// objective view (e.g. a maximization objective), biasing the polarity of
	/// the decision variables that compose it toward larger values at objective
	/// priority.
	///
	/// This is mutually exclusive with
	/// [`negative_polarity`](Lowerer::negative_polarity): both set the same
	/// intended objective.
	pub fn positive_polarity(
		self,
		objective: model::View<IntVal>,
	) -> Lowerer<Origin, lowerer::SetObjective<State>>
	where
		State::Objective: lowerer::IsUnset,
	{
		self.objective(Goal::Maximize(objective))
	}
}

#[cfg(feature = "flatzinc")]
impl<State: lowerer::State> Lowerer<Result<FlatZincLowerData, FlatZincError>, State> {
	/// Lower the [`FlatZinc`](flatzinc_serde::FlatZinc) instance to a
	/// [`Solver`].
	///
	/// This method will internally create a [`Model`] from the FlatZinc data
	/// and then lower that model to a [`Solver`].
	pub fn to_solver<Sat>(self) -> Result<(Solver<Sat>, FlatZincSolverMeta), FlatZincError>
	where
		Solver<Sat>: Default,
		Sat: ExternalPropagation + 'static,
	{
		let complete = self.finish_internal();
		let FlatZincLowerData { meta, mut model } = complete.origin?;

		let (mut slv, map) = LowererComplete {
			origin: &mut model,
			collect_min: complete.collect_min,
			collect_terms: complete.collect_terms,
			conditioning: complete.conditioning,
			count_budget: complete.count_budget,
			encode: complete.encode,
			encode_amo: complete.encode_amo,
			encode_card: complete.encode_card,
			encode_count: complete.encode_count,
			encode_count_encoding: complete.encode_count_encoding,
			encode_max_clauses: complete.encode_max_clauses,
			encode_max_ratio: complete.encode_max_ratio,
			encode_max_terms: complete.encode_max_terms,
			encode_pb: complete.encode_pb,
			injective: complete.injective,
			inprocessing: complete.inprocessing,
			int_eager_limit: complete.int_eager_limit,
			linear_explanation: complete.linear_explanation,
			linear_scheduling: complete.linear_scheduling,
			pb_hybrid: complete.pb_hybrid,
			pb_propagator: complete.pb_propagator,
			preprocessing: complete.preprocessing,
			preprocessing_light: complete.preprocessing_light,
			probing: complete.probing,
			reduce_interval: complete.reduce_interval,
			reduce_type: complete.reduce_type,
			restart: complete.restart,
			reason_eager: complete.reason_eager,
			split_long_linear: complete.split_long_linear,
			split_fallback_only: complete.split_fallback_only,
			subsumption: complete.subsumption,
			variable_elimination: complete.variable_elimination,
			vivification: complete.vivification,
			// Use the parsed optimization goal to bias polarity, unless an
			// explicit objective was set on the builder.
			objective: complete.objective.or(meta.goal),
		}
		.into_solver_internal()?;
		if let Some(branching) = meta.branching {
			branching.to_solver(&mut slv, &map);
		}
		let names = meta
			.names
			.into_iter()
			.map(|(k, v)| (k, map.get_any(&mut slv, v)))
			.collect();
		let goal = meta.goal.map(|g| match g {
			Goal::Minimize(v) => Goal::Minimize(map.get(&mut slv, v)),
			Goal::Maximize(v) => Goal::Maximize(map.get(&mut slv, v)),
		});
		let assumptions = meta
			.assumptions
			.into_iter()
			.map(|(label, view)| (label, map.get(&mut slv, view)))
			.collect();
		Ok((
			slv,
			FlatZincSolverMeta {
				names,
				stats: meta.stats,
				goal,
				assumptions,
			},
		))
	}
}

#[cfg(feature = "flatzinc")]
impl Lowerer<Result<FlatZincLowerData, FlatZincError>, lowerer::Empty> {
	/// Lower the [`FlatZinc`](flatzinc_serde::FlatZinc) instance to a
	/// [`Model`] with accompanying [`FlatZincModelMeta`] data.
	pub fn to_model(self) -> Result<(Model, FlatZincModelMeta), FlatZincError> {
		self.origin.map(|data| (data.model, data.meta))
	}
}

impl LowererComplete<&mut Model> {
	/// Internal implementation for lowering a model to a solver.
	fn into_solver_internal<Sat>(self) -> Result<(Solver<Sat>, LoweringMap), LoweringError>
	where
		Solver<Sat>: Default,
		Sat: ExternalPropagation + 'static,
	{
		let LowererComplete {
			origin: model,
			collect_min,
			collect_terms,
			conditioning,
			count_budget,
			encode,
			encode_amo,
			encode_card,
			encode_count,
			encode_count_encoding,
			encode_max_clauses,
			encode_max_ratio,
			encode_max_terms,
			encode_pb,
			injective,
			inprocessing,
			int_eager_limit,
			linear_explanation,
			linear_scheduling,
			pb_hybrid,
			pb_propagator,
			preprocessing,
			preprocessing_light,
			probing,
			reduce_interval,
			reduce_type,
			restart,
			subsumption,
			reason_eager,
			split_fallback_only,
			split_long_linear,
			variable_elimination,
			vivification,
			objective,
		} = self;

		let mut slv = Solver::<Sat>::default();
		let any_slv: &mut dyn Any = &mut slv.sat;
		if let Some(r) = any_slv.downcast_mut::<Cadical>() {
			// Set the solver options for preprocessing/inprocessing
			r.set_option("condition", conditioning as i32);
			r.set_option("elim", variable_elimination as i32);
			r.set_option("exteagerreasons", reason_eager as i32);
			r.set_option("inprocessing", inprocessing as i32);
			r.set_limit("preprocessing", preprocessing as i32);
			r.set_option("preprocesslight", preprocessing_light as i32);
			r.set_option("probe", probing as i32);
			r.set_option("reduceint", reduce_interval as i32);
			r.set_option("reduceopt", reduce_type as i32);
			r.set_option("subsume", subsumption as i32);
			r.set_option("vivify", vivification as i32);

			// Set the solver options for search configurations
			// Enable restart if the config is set to true or if there are no
			// user search heuristics are provided
			r.set_option("restart", restart as i32);
		} else {
			warn!(
				target: "solver",
				"ignore vivification and restart options for unknown solver"
			);
		}

		model.propagate()?;

		// Analyze each constraint to record its literal-encoding requirements
		// and polarity evidence onto the model's decision definitions, then
		// reconstruct the objective polarity. The constraints are temporarily
		// taken out of the model so the analyze stage can mutate the decision
		// definitions while iterating.
		let constraints = std::mem::take(&mut model.constraints);
		for (idx, c) in constraints.iter().enumerate() {
			if let Some(c) = c {
				let mut ctx = ModelInitContext::new(model, ConstraintId::new(idx));
				c.analyze(&mut ctx);
			}
		}
		if let Some(obj) = objective {
			GoalPolarity::process(model, &constraints, obj);
		}
		model.constraints = constraints;

		// Create the mapping between model decisions and solver views.
		let mut map_builder = LoweringMapBuilder {
			bool_map: vec![None; model.bool_vars.len()],
			int_eager_limit,
			int_map: vec![None; model.int_vars.len()],
		};

		// Ensure the creation of all integer variables.
		for (idx, _) in model.int_vars.iter().enumerate() {
			map_builder.get_or_create_int(model, &mut slv, model::Decision(idx as u32));
		}

		// Ensure the creation of all Boolean variables.
		for var in 1..=model.bool_vars.len() as u32 {
			let raw = RawLit::from_raw(NonZeroI32::new(var as i32).unwrap());
			map_builder.get_or_create_bool(model, &mut slv, model::Decision(raw).into());
		}

		// Finalize the reformulation map (all variables must be created by now)
		let map = map_builder.finalize();

		// Create constraint data structures within the solver
		let mut ctx = LoweringContext::new(
			&mut slv,
			&map,
			&model.trail,
			LoweringOptions {
				collect_min,
				collect_terms,
				count_budget,
				encode,
				encode_amo,
				encode_card,
				encode_count,
				encode_count_encoding,
				encode_max_clauses,
				encode_max_ratio,
				encode_max_terms,
				encode_pb,
				injective,
				linear_explanation,
				linear_scheduling,
				pb_hybrid,
				pb_propagator,
				split_fallback_only,
				split_long_linear,
			},
		);
		let lowered = model
			.constraints
			.iter()
			.flatten()
			.try_for_each(|c| c.to_solver(&mut ctx));
		ctx.post_pb_engine();
		// Instrumentation; delete with
		// [`census`](crate::constraints::int_linear::census). Run before the
		// error is propagated, so an unsatisfiable model still leaves a
		// complete census behind.
		crate::constraints::int_linear::census::flush();
		lowered?;

		Ok((slv, map))
	}
}

impl<'a> LoweringContext<'a> {
	/// Add a new clause to the resulting [`Solver`].
	pub fn add_clause(
		&mut self,
		clause: impl IntoIterator<Item = impl Into<solver::View<bool>>>,
	) -> Result<(), LoweringError> {
		let clause: Result<Vec<_>, bool> = clause
			.into_iter()
			.filter_map(|lit| match lit.into().0 {
				BoolView::Lit(lit) => Some(Ok(lit.0)),
				BoolView::Const(true) => Some(Err(true)),
				BoolView::Const(false) => None,
			})
			.collect();
		let clause = match clause {
			Err(false) => unreachable!(),
			Err(true) => return Ok(()),
			Ok(clause) if clause.is_empty() => {
				return Err(self.declare_conflict(NO_REASON).into());
			}
			Ok(clause) => clause,
		};
		debug_assert!(self.error.is_none());
		match self.add_clause_from_slice(&clause) {
			Err(Unsatisfiable) => Err(self.error.take().unwrap()),
			Ok(()) => Ok(()),
		}
	}

	/// Encode the given constraint into conjunctive normal form (CNF) using the
	/// given encoder, and add it to the resulting [`Solver`].
	pub fn cnf_encode<C, E>(&mut self, constraint: &C, encoder: &E) -> Result<(), LoweringError>
	where
		C: ?Sized,
		E: pindakaas::Encoder<Self, C> + ?Sized,
	{
		debug_assert!(self.error.is_none());
		let res = pindakaas::Encoder::encode(encoder, self, constraint);
		match res {
			Ok(()) => Ok(()),
			Err(Unsatisfiable) => Err(self.error.take().unwrap()),
		}
	}

	/// Whether a counting network of `clauses` clauses still fits in what the
	/// [`count_budget`](Lowerer::count_budget) leaves.
	///
	/// The caller asks before it builds anything, because asking a term for an
	/// order literal creates that literal, and records the network it went on
	/// to build with [`LoweringContext::spend_count_clauses`].
	pub(crate) fn count_clauses_fit(&self, clauses: usize) -> bool {
		clauses <= self.count_budget
	}

	/// Declare a conflict with the given reason that was encountered during
	/// lowering.
	pub fn declare_conflict(
		&mut self,
		reason: impl FnOnce(&mut Self, &mut <Self as PropagationContext>::ReasonSink<'_>),
	) -> <Self as PropagationContext>::Conflict {
		let mut sink = Vec::new();
		reason(self, &mut sink);
		Nogood::from_solver_views(sink)
	}

	/// The least number of Boolean terms with one coefficient that
	/// [`LoweringContext::collect_terms`] gathers into a sum decision.
	pub(crate) fn collect_min(&self) -> usize {
		self.options.collect_min
	}

	/// Whether the Boolean terms of a linear constraint that share a
	/// coefficient are gathered into a sum decision before it is lowered.
	pub(crate) fn collect_terms(&self) -> CollectTerms {
		self.options.collect_terms
	}

	/// The greatest number of original terms in one group when a long residual
	/// linear row is rewritten as a chain of partial sums, if enabled.
	pub(crate) fn split_long_linear(&self) -> Option<usize> {
		self.options.split_long_linear
	}

	/// Whether to split only the rows that no encoder or pseudo-Boolean engine
	/// took.
	pub(crate) fn split_fallback_only(&self) -> bool {
		self.options.split_fallback_only
	}

	/// The encoding that the at-most-one family is stated with.
	pub(crate) fn encode_amo(&self) -> AtMostOneEncoding {
		self.options.encode_amo
	}

	/// The encoding that cardinality constraints are stated with.
	pub(crate) fn encode_card(&self) -> CardinalityEncoding {
		self.options.encode_card
	}

	/// Whether a count of Boolean terms into an integer decision is stated as
	/// a cardinality network rather than left to its propagators.
	pub(crate) fn encode_count(&self) -> bool {
		self.options.encode_count
	}

	/// The encoding used for a count of Boolean terms into an integer
	/// decision.
	pub(crate) fn encode_count_encoding(&self) -> CountEncoding {
		self.options.encode_count_encoding
	}

	/// The amount of the Boolean linear constraint population that is to be
	/// turned into clauses rather than left to a propagator.
	pub(crate) fn encode_level(&self) -> EncodeLevel {
		self.options.encode
	}

	/// The most clauses one encoded constraint may be stated in, if limited.
	pub(crate) fn encode_max_clauses(&self) -> Option<usize> {
		self.options.encode_max_clauses
	}

	/// The greatest bound, as a percentage of what the terms can reach, that
	/// is still encoded, if limited.
	pub(crate) fn encode_max_ratio(&self) -> Option<usize> {
		self.options.encode_max_ratio
	}

	/// The most terms an encoded constraint may have, if limited.
	pub(crate) fn encode_max_terms(&self) -> Option<usize> {
		self.options.encode_max_terms
	}

	/// The encoding that pseudo-Boolean constraints are stated with.
	pub(crate) fn encode_pb(&self) -> PseudoBooleanEncoding {
		self.options.encode_pb
	}

	/// How an injective ternary linear equality is propagated.
	pub(crate) fn injective(&self) -> InjectivePropagation {
		self.options.injective
	}

	/// How the bounds propagator of a linear constraint explains what it
	/// infers, for the constraints that do not choose for themselves.
	pub(crate) fn linear_explanation(&self) -> LinearExplanation {
		self.options.linear_explanation
	}

	/// When the bounds propagator of a linear constraint is scheduled, for the
	/// constraints that do not choose for themselves.
	pub(crate) fn linear_scheduling(&self) -> LinearScheduling {
		self.options.linear_scheduling
	}

	/// Read a trailed value from the [`Model`] trail.
	pub fn model_trailed<T: Bytes>(&self, i: Trailed<T>) -> T {
		T::from_bytes(self.trail[i.index as usize])
	}

	/// Create a lowering context for a solver, a mapping, a trail snapshot, and
	/// the choices that decide how each constraint is lowered.
	pub(crate) fn new<O: ExternalPropagation>(
		slv: &'a mut Solver<O>,
		map: &'a LoweringMap,
		trail: &'a [[u8; 8]],
		options: LoweringOptions,
	) -> Self {
		Self {
			slv,
			options,
			map,
			error: None,
			count_budget: options.count_budget,
			pb_engine: None,
			trail,
		}
	}

	/// Create a new Boolean decision for the [`Solver`].
	pub fn new_bool_decision(&mut self) -> solver::View<bool> {
		solver::Decision(self.slv.new_var_range(1).start().into()).into()
	}

	/// Create `len` new Boolean decisions for the [`Solver`] at once.
	///
	/// An encoding that needs a run of auxiliary decisions takes them from here
	/// rather than one at a time, because the solver allocates a contiguous
	/// range in a single step.
	pub fn new_bool_decisions(&mut self, len: usize) -> Vec<solver::View<bool>> {
		self.slv
			.new_var_range(len)
			.map(|v| solver::Decision(v.into()).into())
			.collect()
	}

	/// Create a new integer decision for the [`Solver`] over the given domain.
	///
	/// A domain of one or two values is represented as a constant or as a
	/// Boolean view rather than as a full integer decision.
	pub fn new_int_decision(&mut self, domain: impl Into<IntSet>) -> solver::View<IntVal> {
		self.slv.new_int_decision(domain.into())
	}

	/// The rule by which the pseudo-Boolean engine chooses, per row, between
	/// counting and watching, under [`PseudoBooleanPropagator::Hybrid`].
	pub(crate) fn pb_hybrid(&self) -> PseudoBooleanHybrid {
		self.options.pb_hybrid
	}

	/// The propagator that the plain Boolean linear rows which are not stated
	/// as clauses are given.
	pub(crate) fn pb_propagator(&self) -> PseudoBooleanPropagator {
		self.options.pb_propagator
	}

	/// Give the pseudo-Boolean engine the row `Σ aᵢ·ℓᵢ ⋈ k` over the literals
	/// and positive coefficients `terms`, with `comparator` either `<=` or
	/// `=`, explained as `explanation` says.
	///
	/// The engine is created on the first row, as
	/// [`pb_propagator`](Self::pb_propagator) and
	/// [`pb_hybrid`](Self::pb_hybrid) say, and posted by
	/// [`Self::post_pb_engine`] once every constraint has been lowered.
	///
	/// # Panics
	///
	/// Panics if `comparator` is `!=`, which the engine does not hold, or if
	/// the row is one that [`PseudoBooleanEngine::add_le_row`] refuses.
	pub(crate) fn pb_row(
		&mut self,
		terms: &[(solver::Decision<bool>, IntVal)],
		k: IntVal,
		comparator: LinComparator,
		explanation: LinearExplanation,
	) {
		if self.pb_engine.is_none() {
			let (mode, hybrid) = (self.pb_propagator(), self.pb_hybrid());
			let engine = PseudoBooleanEngine::new(self, mode, hybrid);
			self.pb_engine = Some(engine);
		}
		let engine = self.pb_engine.as_mut().unwrap();
		match comparator {
			LinComparator::LessEq => engine.add_le_row(terms, k, explanation),
			LinComparator::Equal => engine.add_eq_row(terms, k, explanation),
			LinComparator::NotEqual => {
				unreachable!("the pseudo-Boolean engine holds no `!=` row")
			}
		}
	}

	/// Post the pseudo-Boolean engine, if a row was given to it, so that it
	/// holds every row given since the context was created.
	pub(crate) fn post_pb_engine(&mut self) {
		if let Some(engine) = self.pb_engine.take() {
			let _ = self.slv.add_propagator(Box::new(engine));
		}
	}

	/// Map a [`model::View`] to its corresponding [`solver::View`].
	pub fn solver_view<T: solver::DefaultView + model::DefaultView>(
		&mut self,
		view: model::View<T>,
	) -> solver::View<T> {
		self.map.get(self.slv, view)
	}

	/// Record that a counting network of `clauses` clauses was encoded, drawing
	/// that much down from the [`count_budget`](Lowerer::count_budget).
	pub(crate) fn spend_count_clauses(&mut self, clauses: usize) {
		self.count_budget -= clauses;
	}
}

impl ClauseDatabase for LoweringContext<'_> {
	fn add_clause_from_slice(&mut self, clause: &[RawLit]) -> Result<(), Unsatisfiable> {
		let clause = clause
			.iter()
			.map(|&l| solver::Decision(l).into())
			.collect_vec();

		match self.slv.add_clause(clause) {
			Ok(()) => Ok(()),
			Err(err) => {
				self.error = Some(err.into());
				Err(Unsatisfiable)
			}
		}
	}

	fn new_var_range(&mut self, len: usize) -> pindakaas::VarRange {
		self.slv.new_var_range(len)
	}
}

impl ConstructionActions for LoweringContext<'_> {
	fn new_trailed<T: Bytes>(&mut self, init: T) -> Trailed<T> {
		let bytes = init.to_bytes();
		let i = u64::from_bytes(bytes);
		let t = LoweringActions::new_trailed(self.slv, i);
		Trailed {
			index: t.index,
			ty: PhantomData,
		}
	}
}

impl Debug for LoweringContext<'_> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		let ptr: *const _ = &self.slv;
		f.debug_struct("LoweringContext")
			.field("slv", &ptr)
			.field("map", &self.map)
			.field("error", &self.error)
			.field("trail", &self.trail)
			.finish()
	}
}

impl PostingActions for LoweringContext<'_> {
	type PropagatorId = PropagatorId;

	fn add_clause(
		&mut self,
		clause: impl IntoIterator<Item = Self::Atom>,
	) -> Result<(), Self::Conflict> {
		let clause = clause.into_iter().collect::<Vec<_>>();
		self.slv.add_clause(clause)
	}

	fn add_propagator(&mut self, propagator: BoxedPropagator) -> PropagatorId {
		self.slv.add_propagator(propagator)
	}

	fn update_initialization(&mut self, prop: PropagatorId) {
		self.slv.update_initialization(prop);
	}
}

impl PropagationContext for LoweringContext<'_> {
	type Conflict = <Solver as PropagationContext>::Conflict;
	type ReasonSink<'a> = Vec<Self::Atom>;
}

impl ReasoningContext for LoweringContext<'_> {
	type Atom = <Engine as ReasoningEngine>::Atom;
}

impl Display for LoweringError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::Simplification(c) => {
				write!(f, "A conflict occurred during simplification: {c:?}")
			}
			Self::Lowering(e) => {
				write!(f, "An error occurred during solver conversion: {e:?}")
			}
		}
	}
}

impl Error for LoweringError {}

impl From<<Engine as ReasoningEngine>::Conflict> for LoweringError {
	fn from(value: <Engine as ReasoningEngine>::Conflict) -> Self {
		Self::Lowering(value.into_solver_nogood())
	}
}

impl From<<Model as ReasoningEngine>::Conflict> for LoweringError {
	fn from(value: <Model as ReasoningEngine>::Conflict) -> Self {
		Self::Simplification(value.into_model_nogood())
	}
}

impl From<Nogood<model::View<bool>>> for LoweringError {
	fn from(value: Nogood<model::View<bool>>) -> Self {
		Self::Simplification(value)
	}
}

impl From<Nogood<solver::Decision<bool>>> for LoweringError {
	fn from(value: Nogood<solver::Decision<bool>>) -> Self {
		Self::Lowering(value)
	}
}

impl LoweringMap {
	/// Lookup the [`solver::View`] to which the given model [`model::View`]
	/// maps.
	///
	/// Model views belong to the modelling layer. Use this method after
	/// [`Model::lower`](crate::model::Model::lower) to obtain the
	/// corresponding solver view before querying solution values.
	///
	/// ```
	/// # use huub::{
	/// # 	model::Model,
	/// # 	solver::{Solver, Status, Valuation},
	/// # };
	/// # let mut model = Model::default();
	/// let model_x = model.new_int_decision(1..=3);
	/// let (mut solver, map): (Solver, _) = model.lower().to_solver()?;
	///
	/// let solver_x = map.get(&mut solver, model_x);
	/// let status = solver
	/// 	.solve()
	/// 	.on_solution(|solution| {
	/// 		assert!((1..=3).contains(&solver_x.val(solution)));
	/// 	})
	/// 	.satisfy();
	/// assert_eq!(status, Status::Satisfied);
	/// # Ok::<(), Box<dyn std::error::Error>>(())
	/// ```
	pub fn get<Ctx, T>(&self, ctx: &mut Ctx, view: model::View<T>) -> solver::View<T>
	where
		Ctx: ReasoningContext<Atom = solver::View<bool>> + ?Sized,
		solver::View<IntVal>: IntDecisionActions<Ctx>,
		T: solver::DefaultView + model::DefaultView,
	{
		let any: &dyn Any = &view;
		if let Some(view) = any.downcast_ref::<model::View<bool>>() {
			let res: Box<dyn Any> = Box::new(self.get_bool(ctx, *view));
			let Ok(res) = res.downcast::<solver::View<T>>() else {
				unreachable!()
			};
			*res
		} else if let Some(view) = any.downcast_ref::<model::View<IntVal>>() {
			let res: Box<dyn Any> = Box::new(self.get_int(ctx, *view));
			let Ok(res) = res.downcast::<solver::View<T>>() else {
				unreachable!()
			};
			*res
		} else {
			unreachable!()
		}
	}

	/// Perform [`Self::get`] for the more general
	/// [`model::deserialize::AnyView`], resulting in a [`solver::AnyView`].
	///
	/// Note that it is generally recommended to use [`Self::get`] when
	/// possible. This method is generally only used when writing general
	/// purpose methods or in combination with deserialization.
	pub fn get_any<Ctx>(&self, ctx: &mut Ctx, view: model::deserialize::AnyView) -> solver::AnyView
	where
		Ctx: ReasoningContext<Atom = solver::View<bool>> + ?Sized,
		solver::View<IntVal>: IntDecisionActions<Ctx>,
	{
		match view {
			model::deserialize::AnyView::Bool(bv) => self.get_bool(ctx, bv).into(),
			model::deserialize::AnyView::Int(iv) => self.get_int(ctx, iv).into(),
		}
	}

	/// Internal method to which mapping `bool` variant views is dispatched.
	fn get_bool<Ctx>(&self, ctx: &mut Ctx, bv: model::View<bool>) -> solver::View<bool>
	where
		Ctx: ReasoningContext<Atom = solver::View<bool>> + ?Sized,
		solver::View<IntVal>: IntDecisionActions<Ctx>,
	{
		use crate::model::view::boolean::BoolView::*;

		let int_lit = |slv: &mut Ctx, iv: model::Decision<IntVal>, lit_meaning: IntLitMeaning| {
			let iv = self.get_int(slv, model::View(IntView::Linear(iv.into())));
			iv.lit(slv, lit_meaning)
		};

		match bv.0 {
			Decision(l) => {
				let bv: solver::View<bool> = self.bool_map[l.idx()];
				if l.is_negated() { !bv } else { bv }
			}
			Const(c) => c.into(),
			IntEq(v, i) => int_lit(ctx, v, IntLitMeaning::Eq(i)),
			IntGreaterEq(v, i) => int_lit(ctx, v, IntLitMeaning::GreaterEq(i)),
			IntLess(v, i) => int_lit(ctx, v, IntLitMeaning::Less(i)),
			IntNotEq(v, i) => int_lit(ctx, v, IntLitMeaning::NotEq(i)),
		}
	}

	/// Lookup the solver [`IntView`] to which the given model [`int::IntView`]
	/// maps.
	fn get_int<Ctx>(&self, ctx: &mut Ctx, iv: model::View<IntVal>) -> solver::View<IntVal>
	where
		Ctx: ReasoningContext<Atom = solver::View<bool>> + ?Sized,
		solver::View<IntVal>: IntDecisionActions<Ctx>,
	{
		use crate::model::view::integer::IntView::*;

		match iv.0 {
			Const(c) => (c).into(),
			Linear(lin) => self.int_map[lin.var.idx()] * lin.scale + lin.offset,
			Bool(lin) => {
				let bv = self.get_bool(ctx, lin.var);
				match bv.0 {
					BoolView::Lit(lit) => LinearBoolView::new(lin.scale, lin.offset, lit).into(),
					BoolView::Const(b) => lin.transform_val(b as IntVal).into(),
				}
			}
		}
	}
}

impl LoweringMapBuilder {
	/// Create the [`LoweringMap`] object ensuring that all variables have
	/// a representation in the [`Solver`].
	pub(crate) fn finalize(self) -> LoweringMap {
		LoweringMap {
			bool_map: self
				.bool_map
				.into_iter()
				.map(|v| v.expect("variable should be resolved before finalize()"))
				.collect(),
			int_map: self
				.int_map
				.into_iter()
				.map(|v| v.expect("variable should be resolved before finalize()"))
				.collect(),
		}
	}

	/// Get the representation of a Boolean decision variable in the [`Solver`]
	/// or create it if it does not yet exist.
	///
	/// Note that this method will function recursively (together with
	/// [`Self::get_or_create_bool`]) to resolve aliased variables.
	pub(crate) fn get_or_create_bool<Sat: ExternalPropagation>(
		&mut self,
		model: &Model,
		slv: &mut Solver<Sat>,
		bv: model::View<bool>,
	) -> solver::View<bool> {
		use crate::model::view::boolean::BoolView::*;

		match bv.0 {
			Decision(lit) => {
				let idx = lit.idx();
				if let Some(v) = self.bool_map[idx] {
					return if lit.is_negated() { !v } else { v };
				}
				let def = &model.bool_vars[idx];
				let view = match def.alias {
					Some(alias) => self.get_or_create_bool(model, slv, alias),
					None => {
						let dcn = slv.new_bool_decision();
						match def.polarity.resolve() {
							Some(Polarity::Positive) => slv.sat.phase(dcn.0),
							Some(Polarity::Negative) => slv.sat.phase(!dcn.0),
							None => {}
						};
						// Register the new solver literal based on a model
						// Boolean decision.
						tracing::trace!(
							target: "reverse_map",
							model = idx as u64,
							lit = i32::from(dcn.0),
							"register solver bool"
						);
						dcn.into()
					}
				};
				self.bool_map[idx] = Some(view);
				if lit.is_negated() { !view } else { view }
			}
			Const(b) => b.into(),
			IntEq(idx, val) => {
				let iv = self.get_or_create_int(model, slv, idx);
				iv.lit(slv, IntLitMeaning::Eq(val))
			}
			IntGreaterEq(idx, val) => {
				let iv = self.get_or_create_int(model, slv, idx);
				iv.lit(slv, IntLitMeaning::GreaterEq(val))
			}
			IntLess(idx, val) => {
				let iv = self.get_or_create_int(model, slv, idx);
				iv.lit(slv, IntLitMeaning::Less(val))
			}
			IntNotEq(idx, val) => {
				let iv = self.get_or_create_int(model, slv, idx);
				iv.lit(slv, IntLitMeaning::NotEq(val))
			}
		}
	}

	/// Get the representation of an integer decision variable in the [`Solver`]
	/// or create it if it does not yet exist.
	///
	/// Note that this method will function recursively (together with
	/// [`Self::get_or_create_bool`]) to resolve aliased variables.
	pub(crate) fn get_or_create_int<Sat: ExternalPropagation>(
		&mut self,
		model: &Model,
		slv: &mut Solver<Sat>,
		iv: model::Decision<IntVal>,
	) -> solver::View<IntVal> {
		use crate::model::view::integer::IntView::*;

		if let Some(v) = self.int_map[iv.idx()] {
			return v;
		}

		let r = iv.resolve_alias(model);
		let view = match r.into_inner().0 {
			Const(c) => c.into(),
			Linear(lin) => {
				let var = Resolved(lin.var);
				let base = match self.int_map[var.idx()] {
					Some(v) => v,
					None => {
						let def = &model.int_vars[var.idx()];
						let Domain::Domain(dom) = &def.domain else {
							unreachable!()
						};
						let direct_enc = if def.eager_direct {
							LiteralStrategy::Eager
						} else {
							LiteralStrategy::Lazy
						};
						let card = dom.card();
						let order_enc = if def.eager_order
							|| def.eager_direct
							|| card.is_some() && card.unwrap() <= self.int_eager_limit
						{
							LiteralStrategy::Eager
						} else {
							LiteralStrategy::Lazy
						};
						// Register solver integer decision based, before its
						// eager literals are created.
						match card {
							Some(1 | 2) => {}
							_ if tracing::enabled!(target: "reverse_map", tracing::Level::TRACE) => {
								let int_var = slv.engine.borrow().state.int_vars.len() as u64;
								tracing::trace!(
									target: "reverse_map",
									model = var.idx() as u64,
									int_var,
									"register solver int"
								);
							}
							_ => {}
						};
						let view = slv
							.new_int_decision(dom.clone())
							.order_literals(order_enc)
							.direct_literals(direct_enc)
							.maybe_polarity(def.polarity.resolve())
							.view();
						match view.0 {
							// Register solver Boolean decision used to
							// represent a model integer decision.
							solver::IntView::Bool(lin) if tracing::enabled!(target: "reverse_map", tracing::Level::TRACE) =>
							{
								tracing::trace!(
									target: "reverse_map",
									model = var.idx() as u64,
									lit = i32::from(lin.var.0),
									geq = lin.offset + lin.scale.get(),
									"register solver bool-backed int"
								);
							}
							_ => {}
						}
						self.int_map[var.idx()] = Some(view);
						view
					}
				};
				base * lin.scale + lin.offset
			}
			Bool(lin) => {
				let bv = self.get_or_create_bool(model, slv, lin.var);
				bv * lin.scale + lin.offset
			}
		};

		self.int_map[iv.idx()] = Some(view);
		view
	}
}

impl<Sat: ExternalPropagation> LoweringActions for Solver<Sat> {
	fn add_clause(
		&mut self,
		clause: Vec<solver::View<bool>>,
	) -> Result<(), <Solver as PropagationContext>::Conflict> {
		self.add_clause(clause)
	}

	fn add_propagator(&mut self, propagator: BoxedPropagator) -> PropagatorId {
		self.add_propagator(propagator, true)
	}

	fn bool_val(&self, bv: solver::Decision<bool>) -> Option<bool> {
		bv.val(self)
	}

	fn int_domain(&self, var: solver::Decision<IntVal>) -> IntSet {
		var.domain(self)
	}

	fn int_in_domain(&self, var: solver::Decision<IntVal>, val: IntVal) -> bool {
		var.in_domain(self, val)
	}

	fn int_lit(
		&mut self,
		var: solver::Decision<IntVal>,
		meaning: IntLitMeaning,
	) -> solver::View<bool> {
		var.lit(self, meaning)
	}

	fn int_lit_meaning(
		&self,
		var: solver::Decision<IntVal>,
		lit: solver::View<bool>,
	) -> Option<IntLitMeaning> {
		var.lit_meaning(self, lit)
	}

	fn int_max(&self, var: solver::Decision<IntVal>) -> IntVal {
		var.max(self)
	}

	fn int_max_lit(&self, var: solver::Decision<IntVal>) -> solver::View<bool> {
		var.max_lit(self)
	}

	fn int_min(&self, var: solver::Decision<IntVal>) -> IntVal {
		var.min(self)
	}

	fn int_min_lit(&self, var: solver::Decision<IntVal>) -> solver::View<bool> {
		var.min_lit(self)
	}

	fn int_try_lit(
		&self,
		var: solver::Decision<IntVal>,
		meaning: IntLitMeaning,
	) -> Option<solver::View<bool>> {
		var.try_lit(self, meaning)
	}

	fn new_int_decision(&mut self, domain: IntSet) -> solver::View<IntVal> {
		self.new_int_decision(domain).view()
	}

	fn new_trailed(&mut self, init: u64) -> Trailed<u64> {
		ConstructionActions::new_trailed(self, init)
	}

	fn new_var_range(&mut self, len: usize) -> pindakaas::VarRange {
		self.engine.borrow_mut().state.statistics.auxiliary_literals += len as u64;
		self.sat.new_var_range(len)
	}

	fn update_initialization(&mut self, prop: PropagatorId) {
		self.update_initialization(prop);
	}
}

impl PropagationContext for dyn LoweringActions + '_ {
	type Conflict = <Solver as PropagationContext>::Conflict;
	type ReasonSink<'a> = <Solver as PropagationContext>::ReasonSink<'a>;
}

impl ReasoningContext for dyn LoweringActions + '_ {
	type Atom = <Engine as ReasoningEngine>::Atom;
}

impl BoolInspectionActions<LoweringContext<'_>> for solver::Decision<bool> {
	fn val(&self, ctx: &LoweringContext<'_>) -> Option<bool> {
		ctx.slv.bool_val(*self)
	}
}

impl BoolInspectionActions<dyn LoweringActions + '_> for solver::Decision<bool> {
	fn val(&self, ctx: &dyn LoweringActions) -> Option<bool> {
		ctx.bool_val(*self)
	}
}

impl IntDecisionActions<LoweringContext<'_>> for solver::Decision<IntVal> {
	fn lit(&self, ctx: &mut LoweringContext<'_>, meaning: IntLitMeaning) -> solver::View<bool> {
		ctx.slv.int_lit(*self, meaning)
	}
}

impl IntDecisionActions<dyn LoweringActions + '_> for solver::Decision<IntVal> {
	fn lit(
		&self,
		ctx: &mut (dyn LoweringActions + '_),
		meaning: IntLitMeaning,
	) -> solver::View<bool> {
		ctx.int_lit(*self, meaning)
	}
}

impl IntInspectionActions<LoweringContext<'_>> for solver::Decision<IntVal> {
	fn bounds(&self, ctx: &LoweringContext<'_>) -> (IntVal, IntVal) {
		let lb = self.min(ctx);
		let ub = self.max(ctx);
		(lb, ub)
	}

	fn domain(&self, ctx: &LoweringContext<'_>) -> IntSet {
		ctx.slv.int_domain(*self)
	}

	fn in_domain(&self, ctx: &LoweringContext<'_>, val: IntVal) -> bool {
		ctx.slv.int_in_domain(*self, val)
	}

	fn lit_meaning(
		&self,
		ctx: &LoweringContext<'_>,
		lit: solver::View<bool>,
	) -> Option<IntLitMeaning> {
		ctx.slv.int_lit_meaning(*self, lit)
	}

	fn max(&self, ctx: &LoweringContext<'_>) -> IntVal {
		ctx.slv.int_max(*self)
	}

	fn max_lit(&self, ctx: &LoweringContext<'_>) -> solver::View<bool> {
		ctx.slv.int_max_lit(*self)
	}

	fn min(&self, ctx: &LoweringContext<'_>) -> IntVal {
		ctx.slv.int_min(*self)
	}

	fn min_lit(&self, ctx: &LoweringContext<'_>) -> solver::View<bool> {
		ctx.slv.int_min_lit(*self)
	}

	fn try_lit(
		&self,
		ctx: &LoweringContext<'_>,
		meaning: IntLitMeaning,
	) -> Option<solver::View<bool>> {
		ctx.slv.int_try_lit(*self, meaning)
	}

	fn val(&self, ctx: &LoweringContext<'_>) -> Option<IntVal> {
		let (lb, ub) = self.bounds(ctx);
		if lb == ub { Some(lb) } else { None }
	}
}

impl IntInspectionActions<dyn LoweringActions + '_> for solver::Decision<IntVal> {
	fn bounds(&self, ctx: &dyn LoweringActions) -> (IntVal, IntVal) {
		let lb = self.min(ctx);
		let ub = self.max(ctx);
		(lb, ub)
	}

	fn domain(&self, ctx: &dyn LoweringActions) -> IntSet {
		ctx.int_domain(*self)
	}

	fn in_domain(&self, ctx: &dyn LoweringActions, val: IntVal) -> bool {
		ctx.int_in_domain(*self, val)
	}

	fn lit_meaning(
		&self,
		ctx: &dyn LoweringActions,
		lit: solver::View<bool>,
	) -> Option<IntLitMeaning> {
		ctx.int_lit_meaning(*self, lit)
	}

	fn max(&self, ctx: &dyn LoweringActions) -> IntVal {
		ctx.int_max(*self)
	}

	fn max_lit(&self, ctx: &dyn LoweringActions) -> solver::View<bool> {
		ctx.int_max_lit(*self)
	}

	fn min(&self, ctx: &dyn LoweringActions) -> IntVal {
		ctx.int_min(*self)
	}

	fn min_lit(&self, ctx: &dyn LoweringActions) -> solver::View<bool> {
		ctx.int_min_lit(*self)
	}

	fn try_lit(
		&self,
		ctx: &dyn LoweringActions,
		meaning: IntLitMeaning,
	) -> Option<solver::View<bool>> {
		ctx.int_try_lit(*self, meaning)
	}

	fn val(&self, ctx: &dyn LoweringActions) -> Option<IntVal> {
		let (lb, ub) = self.bounds(ctx);
		if lb == ub { Some(lb) } else { None }
	}
}

#[cfg(test)]
mod tests {
	use crate::{
		IntVal,
		model::{
			Model, View,
			view::{boolean::BoolView, integer::IntView},
		},
		solver::{Polarity, Solver, Status, Valuation},
		views::LinearView,
	};

	/// Helper to find the model storage index of the integer decision backing
	/// the given (unscaled) model view.
	fn int_decision_index(v: View<IntVal>) -> usize {
		let IntView::Linear(LinearView { var, .. }) = v.0 else {
			panic!("expected a linear view")
		};
		var.idx()
	}

	/// `r -> (a + b <= 1)` is vacuously satisfied when `r` is false, so the
	/// constraint analysis prefers `r` to be false.
	#[test]
	fn polarity_halfreified_prefers_false() {
		let mut model = Model::default();
		let a = model.new_int_decision(0..=5);
		let b = model.new_int_decision(0..=5);
		let r = model.new_bool_decision();
		model.linear(a + b).le(1).implied_by(r).post().unwrap();

		let BoolView::Decision(l) = r.0 else {
			panic!("expected a Boolean decision view")
		};
		let ri = l.idx();
		let (_slv, _map): (Solver, _) = model.lower().to_solver().unwrap();
		assert_eq!(
			model.bool_vars[ri].polarity.resolve(),
			Some(Polarity::Negative)
		);
	}

	/// Minimizing `-x` should prefer larger `x`; the negative scale of the
	/// objective view must be folded so that `x` receives a positive polarity.
	#[test]
	fn polarity_objective_negative_scale() {
		let mut model = Model::default();
		let x = model.new_int_decision(1..=10);
		let (mut slv, map): (Solver, _) = model.lower().negative_polarity(-x).to_solver().unwrap();
		let sx = map.get(&mut slv, x);
		let mut found = None;
		let status = slv
			.solve()
			.on_solution(|sol| {
				found = Some(Valuation::val(&sx, sol));
			})
			.satisfy();
		assert_eq!(status, Status::Satisfied);
		assert_eq!(found, Some(10));
	}

	/// `a - b + c - x = 0` (relates x to a, b, c) and `d + e - c = 0` (relates
	/// c to d, e). Maximizing x (positive polarity) should prefer a, c, d and
	/// e large and b small, walking from x through c into d and e, and folding
	/// the negative coefficient of b. Posted as plain equalities (no
	/// `defines_var` / `.define()`) to exercise the variable-to-linear map on
	/// a user-built model.
	#[test]
	fn polarity_objective_recursive_reconstruction() {
		let mut model = Model::default();
		let a = model.new_int_decision(1..=5);
		let b = model.new_int_decision(1..=5);
		let c = model.new_int_decision(1..=8);
		let d = model.new_int_decision(1..=5);
		let e = model.new_int_decision(1..=5);
		let x = model.new_int_decision(-100..=100);
		model.linear(a - b + c - x).eq(0).post().unwrap();
		model.linear(d + e - c).eq(0).post().unwrap();

		// Resolve each view to its decision index before lowering borrows
		// `model`.
		let idx = int_decision_index;
		let (ai, bi, ci, di, ei) = (idx(a), idx(b), idx(c), idx(d), idx(e));

		let (_slv, _map): (Solver, _) = model.lower().positive_polarity(x).to_solver().unwrap();

		let pol = |i: usize| model.int_vars[i].polarity.resolve();
		assert_eq!(pol(ai), Some(Polarity::Positive), "a");
		assert_eq!(pol(bi), Some(Polarity::Negative), "b");
		assert_eq!(pol(ci), Some(Polarity::Positive), "c");
		assert_eq!(pol(di), Some(Polarity::Positive), "d");
		assert_eq!(pol(ei), Some(Polarity::Positive), "e");
	}

	/// `a + b - z <= 0` (i.e. `a + b <= z`): increasing `a` or `b` forces
	/// `z` upward, so maximizing `z` prefers `a` and `b` large. Note that
	/// the objective-level signal dominates the constraint-level preference
	/// for smaller terms in the inequality.
	#[test]
	fn polarity_objective_through_leq() {
		let mut model = Model::default();
		let a = model.new_int_decision(1..=5);
		let b = model.new_int_decision(1..=5);
		let z = model.new_int_decision(1..=20);
		model.linear(a + b - z).le(0).post().unwrap();

		let (ai, bi) = (int_decision_index(a), int_decision_index(b));
		let (_slv, _map): (Solver, _) = model.lower().positive_polarity(z).to_solver().unwrap();

		let pol = |i: usize| model.int_vars[i].polarity.resolve();
		assert_eq!(pol(ai), Some(Polarity::Positive), "a");
		assert_eq!(pol(bi), Some(Polarity::Positive), "b");
	}

	/// `z = min(a, b)` is monotone in both elements of the array, so
	/// maximizing `z` prefers `a` and `b` large.
	#[test]
	fn polarity_objective_through_minimum() {
		let mut model = Model::default();
		let a = model.new_int_decision(1..=5);
		let b = model.new_int_decision(1..=5);
		let z = model.new_int_decision(1..=5);
		model.minimum(vec![a, b]).result(z).post().unwrap();

		let (ai, bi) = (int_decision_index(a), int_decision_index(b));
		let (_slv, _map): (Solver, _) = model.lower().positive_polarity(z).to_solver().unwrap();

		let pol = |i: usize| model.int_vars[i].polarity.resolve();
		assert_eq!(pol(ai), Some(Polarity::Positive), "a");
		assert_eq!(pol(bi), Some(Polarity::Positive), "b");
	}

	/// `m = a * b` with non-negative factors is monotone in both factors,
	/// so maximizing `m` prefers `a` and `b` large.
	#[test]
	fn polarity_objective_through_mul() {
		let mut model = Model::default();
		let a = model.new_int_decision(1..=5);
		let b = model.new_int_decision(1..=5);
		let m = model.new_int_decision(1..=25);
		model.mul(a, b).result(m).post().unwrap();

		let (ai, bi) = (int_decision_index(a), int_decision_index(b));
		let (_slv, _map): (Solver, _) = model.lower().positive_polarity(m).to_solver().unwrap();

		let pol = |i: usize| model.int_vars[i].polarity.resolve();
		assert_eq!(pol(ai), Some(Polarity::Positive), "a");
		assert_eq!(pol(bi), Some(Polarity::Positive), "b");
	}
}
