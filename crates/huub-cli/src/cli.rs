//! Command-line argument definitions and parsing helpers.
//!
//! This module depends on nothing but `clap` and `humantime`, so that the
//! `xtask` crate can compile it directly (through `#[path]`) to generate the
//! shell completions and the MiniZinc solver configuration without building the
//! solver. Anything that requires the `huub` library lives elsewhere in this
//! crate, including the solver defaults that the `DEFAULT_*` constants below
//! repeat; `crate::tests::solver_backed_defaults` asserts that the two agree.

use std::{
	error::Error,
	ffi::OsString,
	fmt::{self, Debug, Display, Write},
	io,
	path::PathBuf,
	time::Duration,
};

use clap::{
	ArgAction, Args, ColorChoice, Parser, ValueEnum,
	builder::{BoolishValueParser, StyledStr, styling::Styles},
};

/// Long description for the command-line interface.
const CLI_LONG_ABOUT: &str = r#"Create a Huub Solver instance tailored to a given FlatZinc JSON input file and solve the problem.

Huub is a Lazy Clause Generation (LCG) solver with a focus on modularity and maintainability in addition to speed. LCG solvers are a class of solvers that can be used to solve decision and optimization problems. They are characterized by their ability to dynamically add new Boolean variables and clauses to a Boolean Satisfiability (SAT) solver during the search process. This allows the solver to exploit the SAT solver's ability to learn from failures during the search process, without having to encode the full problem into Boolean variables and clauses.

Head to https://huub.solutions/ for more information about Huub."#;
/// Help heading used for behaviour flags.
const CLI_SECTION_BEHAVIOUR: &str = "Behaviour Options";
/// Help heading used for standard FlatZinc flags.
const CLI_SECTION_FLATZINC_STD: &str = "Standard FlatZinc Options";
/// Help heading used for initialization flags.
const CLI_SECTION_INIT: &str = "Initialization Options";
/// Help heading used for preprocessing and inprocessing flags.
const CLI_SECTION_PROCESSING: &str = "Preprocessing/Inprocessing Options";
/// Help heading used for search flags.
const CLI_SECTION_SEARCH: &str = "Search Options";
/// Default value for the `--collect-min` flag.
const DEFAULT_COLLECT_MIN: usize = 4;
/// Default value for the `--cadical-conditioning` flag.
const DEFAULT_CONDITIONING: bool = false;
/// Default value for the `--count-budget` flag.
const DEFAULT_COUNT_BUDGET: usize = 25_000_000;
/// Default value for the `--cadical-inprocessing` flag.
const DEFAULT_INPROCESSING: bool = false;
/// Default value for the `--int-eager-limit` flag.
const DEFAULT_INT_EAGER_LIMIT: usize = 255;
/// Default value for the `--cadical-preprocessing` flag.
const DEFAULT_PREPROCESSING: usize = 0;
/// Default value for the `--cadical-preprocessing-light` flag.
const DEFAULT_PREPROCESSING_LIGHT: bool = false;
/// Default value for the `--cadical-probing` flag.
const DEFAULT_PROBING: bool = false;
/// Default value for the `--cadical-reason-eager` flag.
const DEFAULT_REASON_EAGER: bool = false;
/// Default value for the `--cadical-reduce-interval` flag.
const DEFAULT_REDUCE_INTERVAL: usize = 100;
/// Default value for the `--restart` flag.
const DEFAULT_RESTART: bool = false;
/// Default value for the `--cadical-subsumption` flag.
const DEFAULT_SUBSUMPTION: bool = false;
/// Default value for the `--cadical-variable-elimination` flag.
const DEFAULT_VARIABLE_ELIMINATION: bool = false;
/// Default value for the `--cadical-vivify` flag.
const DEFAULT_VIVIFICATION: bool = false;

/// CaDiCaL-specific solver options.
///
/// These options configure preprocessing and inprocessing behaviour of the
/// CaDiCaL SAT solver. They have no effect when a different SAT backend is
/// used.
#[derive(Args, Debug)]
pub(crate) struct CadicalOptions {
	/// Control globally blocked clause elimination (conditioning).
	#[arg(long = "cadical-conditioning", action = ArgAction::Set, value_parser = BoolishValueParser::new(), value_name = "bool", default_value_t = DEFAULT_CONDITIONING, help_heading = CLI_SECTION_PROCESSING)]
	pub(crate) conditioning: bool,
	/// Control SAT inprocessing during search.
	#[arg(long = "cadical-inprocessing", action = ArgAction::Set, value_parser = BoolishValueParser::new(), value_name = "bool", default_value_t = DEFAULT_INPROCESSING, help_heading = CLI_SECTION_PROCESSING)]
	pub(crate) inprocessing: bool,
	/// Run the given number of SAT preprocessing rounds before search.
	#[arg(
		long = "cadical-preprocessing",
		value_name = "usize",
		default_value_t = DEFAULT_PREPROCESSING,
		help_heading = CLI_SECTION_PROCESSING
	)]
	pub(crate) preprocessing: usize,
	/// Whether to enable CaDiCaL's light preprocessing.
	#[arg(long = "cadical-preprocessing-light", action = ArgAction::Set, value_parser = BoolishValueParser::new(), value_name = "bool", default_value_t = DEFAULT_PREPROCESSING_LIGHT, help_heading = CLI_SECTION_PROCESSING)]
	pub(crate) preprocessing_light: bool,
	/// Control failed-literal probing in the SAT solver.
	#[arg(long = "cadical-probing", action = ArgAction::Set, value_parser = BoolishValueParser::new(), value_name = "bool", default_value_t = DEFAULT_PROBING, help_heading = CLI_SECTION_PROCESSING)]
	pub(crate) probing: bool,
	/// Request explanation clauses for all literals propagated at the conflict
	/// level.
	#[arg(long = "cadical-reason-eager", action = ArgAction::Set, value_parser = BoolishValueParser::new(), value_name = "bool", default_value_t = DEFAULT_REASON_EAGER, help_heading = CLI_SECTION_PROCESSING)]
	pub(crate) reason_eager: bool,
	/// Set the interval (in conflicts) between clause-database reductions.
	#[arg(long = "cadical-reduce-interval", value_name = "usize", default_value_t = DEFAULT_REDUCE_INTERVAL, help_heading = CLI_SECTION_PROCESSING)]
	pub(crate) reduce_interval: usize,
	/// Set the function used to compute the target size of the learned clause
	/// database when it is reduced.
	#[arg(long = "cadical-reduce-type", value_enum, value_name = "type", default_value_t = CliReduceType::Sqrt, help_heading = CLI_SECTION_PROCESSING)]
	pub(crate) reduce_type: CliReduceType,
	/// Control global forward subsumption in the SAT solver.
	#[arg(long = "cadical-subsumption", action = ArgAction::Set, value_parser = BoolishValueParser::new(), value_name = "bool", default_value_t = DEFAULT_SUBSUMPTION, help_heading = CLI_SECTION_PROCESSING)]
	pub(crate) subsumption: bool,
	/// Control bounded variable elimination in the SAT solver.
	#[arg(long = "cadical-variable-elimination", action = ArgAction::Set, value_parser = BoolishValueParser::new(), value_name = "bool", default_value_t = DEFAULT_VARIABLE_ELIMINATION, help_heading = CLI_SECTION_PROCESSING)]
	pub(crate) variable_elimination: bool,
	/// Control clause vivification.
	#[arg(long = "cadical-vivify", action = ArgAction::Set, value_parser = BoolishValueParser::new(), value_name = "bool", default_value_t = DEFAULT_VIVIFICATION, help_heading = CLI_SECTION_PROCESSING)]
	pub(crate) vivification: bool,
}

/// FlatZinc command line interface for the Huub solver
///
/// This interface is intended to connect Huub with MiniZinc.
#[derive(Parser)]
#[command(
	name = "huub",
	version,
	about = "Create a Huub Solver instance tailored to a given FlatZinc JSON input file and solve the problem.",
	long_about = CLI_LONG_ABOUT,
	after_help = cli_examples(),
	disable_help_flag = true,
	disable_version_flag = true,
	disable_help_subcommand = true,
)]
pub struct Cli<'a> {
	/// Path to the FlatZinc JSON input file.
	#[arg(value_name = "FILE")]
	pub(crate) path: PathBuf,
	/// Output all (satisfiable) solutions.
	#[arg(short = 'a', long, help_heading = CLI_SECTION_FLATZINC_STD)]
	pub(crate) all_solutions: bool,
	/// Output all optimal solutions.
	///
	/// For MiniZinc compatibility, this option is also available under the
	/// (invalid short flag) alias `-a-o`.
	#[arg(long, help_heading = CLI_SECTION_FLATZINC_STD)]
	pub(crate) all_optimal: bool,
	/// Output intermediate solutions.
	#[arg(short = 'i', long, help_heading = CLI_SECTION_FLATZINC_STD)]
	pub(crate) intermediate_solutions: bool,
	/// Do not follow search annotations strictly, using Huub's determined
	/// search strategy instead.
	#[arg(short = 'f', long, help_heading = CLI_SECTION_FLATZINC_STD)]
	pub(crate) free_search: bool,
	/// Print MiniZinc-compatible solving statistics.
	#[arg(short = 's', long, help_heading = CLI_SECTION_FLATZINC_STD)]
	pub(crate) statistics: bool,
	/// Stop solving after the given time limit.
	#[arg(
		short = 't',
		long,
		value_parser = parse_time_limit,
		value_name = "duration",
		help_heading = CLI_SECTION_FLATZINC_STD
	)]
	pub(crate) time_limit: Option<Duration>,
	/// Increase tracing verbosity, repeat for more detail.
	#[arg(
		short = 'v',
		long,
		action = ArgAction::Count,
		help_heading = CLI_SECTION_FLATZINC_STD
	)]
	pub(crate) verbose: u8,

	/// Tracing targets enabled at the selected verbosity level.
	#[arg(long, value_name = "target", help_heading = CLI_SECTION_BEHAVIOUR)]
	pub(crate) trace_target: Vec<String>,
	/// Tracing targets disabled at the selected verbosity level.
	#[arg(long, value_name = "target", help_heading = CLI_SECTION_BEHAVIOUR)]
	pub(crate) no_trace_target: Vec<String>,
	/// Output log messages to a file instead of standard error.
	#[arg(long, value_name = "FILE", help_heading = CLI_SECTION_BEHAVIOUR)]
	pub(crate) log_file: Option<PathBuf>,
	/// Control ANSI color in tracing output.
	#[arg(
		long,
		value_name = "enum",
		default_value_t = ColorChoice::Auto,
		help_heading = CLI_SECTION_BEHAVIOUR
	)]
	pub(crate) color: ColorChoice,

	/// Turn Boolean linear constraints into clauses rather than leaving them to
	/// a propagator, up to and including the given level.
	///
	/// The levels are cumulative, so each one also encodes every shape that the
	/// levels before it encode.
	#[arg(long, value_enum, value_name = "level", default_value_t = CliEncodeLevel::None, help_heading = CLI_SECTION_INIT)]
	pub(crate) encode: CliEncodeLevel,
	/// State the at-most-one family with the given encoding, once `--encode`
	/// reaches the level that encodes it.
	#[arg(long, value_enum, value_name = "encoding", default_value_t = CliAtMostOneEncoding::Ladder, help_heading = CLI_SECTION_INIT)]
	pub(crate) encode_amo: CliAtMostOneEncoding,
	/// State a cardinality constraint, a count of Boolean terms against a
	/// constant, with the given encoding, once `--encode` reaches the level
	/// that encodes it. A count against a decision is `--encode-count`.
	#[arg(long, value_enum, value_name = "encoding", default_value_t = CliCardinalityEncoding::Network, help_heading = CLI_SECTION_INIT)]
	pub(crate) encode_card: CliCardinalityEncoding,
	/// State pseudo-Boolean constraints with the given encoding, once
	/// `--encode` reaches the level that encodes them.
	#[arg(long, value_enum, value_name = "encoding", default_value_t = CliPseudoBooleanEncoding::Gte, help_heading = CLI_SECTION_INIT)]
	pub(crate) encode_pb: CliPseudoBooleanEncoding,
	/// State a count of Boolean terms against an integer decision, `Σ xᵢ = y`
	/// as the like-term rewrite creates it, with the encoding selected by
	/// `--encode-count-encoding`, rather than leaving it to its propagators, at
	/// any `--encode` level. It does not read `--encode-card`, which is for a
	/// count against a constant.
	#[arg(long, help_heading = CLI_SECTION_INIT)]
	pub(crate) encode_count: bool,
	/// State a count of Boolean terms against an integer decision with the
	/// given encoding, once `--encode-count` enables it.
	#[arg(long, value_enum, value_name = "encoding", default_value_t = CliCountEncoding::Network, help_heading = CLI_SECTION_INIT)]
	pub(crate) encode_count_encoding: CliCountEncoding,
	/// Leave an at-most-one, cardinality, or pseudo-Boolean constraint with
	/// more terms than this to its propagators, although `--encode` reaches
	/// its level.
	#[arg(long, value_name = "terms", help_heading = CLI_SECTION_INIT)]
	pub(crate) encode_max_terms: Option<usize>,
	/// Leave a cardinality or pseudo-Boolean constraint whose bound is more
	/// than this percentage of what its terms can reach to its propagators;
	/// the at-most-one family counts as a bound of one.
	#[arg(long, value_name = "percent", help_heading = CLI_SECTION_INIT)]
	pub(crate) encode_max_ratio: Option<usize>,
	/// Leave an at-most-one, cardinality, or pseudo-Boolean constraint that
	/// would be stated in more clauses than this to its propagators.
	#[arg(long, value_name = "clauses", help_heading = CLI_SECTION_INIT)]
	pub(crate) encode_max_clauses: Option<usize>,
	/// Total number of clauses that counting constraints may be encoded into,
	/// after which the counts that follow are left to their propagators.
	#[arg(long, value_name = "clauses", default_value_t = DEFAULT_COUNT_BUDGET, help_heading = CLI_SECTION_INIT)]
	pub(crate) count_budget: usize,
	/// Gather the terms of a linear constraint that share a coefficient into a
	/// sum decision, defined by its own equality, before the constraint is
	/// encoded or given to a propagator.
	#[arg(long, value_enum, value_name = "rule", default_value_t = CliCollectTerms::Off, help_heading = CLI_SECTION_INIT)]
	pub(crate) collect_terms: CliCollectTerms,
	/// Least number of terms with one coefficient that `--collect-terms`
	/// gathers into a sum decision.
	#[arg(long, value_name = "terms", default_value_t = DEFAULT_COLLECT_MIN, help_heading = CLI_SECTION_INIT)]
	pub(crate) collect_min: usize,
	/// How a long residual linear row is rewritten as a chain of exact partial
	/// sums, before shape classification (`all`) or only after its encoder and
	/// the pseudo-Boolean engine decline it (`fallback`).
	#[arg(long, value_enum, value_name = "mode", default_value_t = CliSplitLinear::None, help_heading = CLI_SECTION_INIT)]
	pub(crate) split_linear: CliSplitLinear,
	/// The greatest number of original terms in one piece of a split linear
	/// row. The experiment compares 8, 16, and 32; required when
	/// `--split-linear` is `all` or `fallback`.
	#[arg(long, value_name = "terms", required_if_eq_any = [("split_linear", "all"), ("split_linear", "fallback")], help_heading = CLI_SECTION_INIT)]
	pub(crate) split_linear_limit: Option<usize>,
	/// How a three-term linear equality that packs two decisions into one,
	/// `xy = d·x + y` with `y` spanning fewer than `d` values, is handled: by
	/// the two general bounds propagators, by one constant-time bounds
	/// propagator specialised to it, by a domain consistent propagator that
	/// also removes the holes, or as clauses over the equality literals of
	/// its terms when the packed term has at most 4,096 values.
	#[arg(long, value_enum, value_name = "consistency", default_value_t = CliInjectivePropagation::Bounds, help_heading = CLI_SECTION_INIT)]
	pub(crate) injective: CliInjectivePropagation,
	/// When the bounds propagator of a linear constraint is scheduled: on
	/// every change of a minimum, only when the slack has become small enough
	/// for a term to be pruned, or additionally never again once the
	/// constraint is entailed.
	#[arg(long, value_enum, value_name = "strategy", default_value_t = CliLinearScheduling::Eager, help_heading = CLI_SECTION_INIT)]
	pub(crate) linear_scheduling: CliLinearScheduling,
	/// How the bounds propagator of a linear constraint explains what it
	/// infers: by the current minimum of every other term, or lifted, with
	/// those minima weakened as far as the inference allows and the terms
	/// that are not needed left out.
	#[arg(long, value_enum, value_name = "strategy", default_value_t = CliLinearExplanation::Tight, help_heading = CLI_SECTION_INIT)]
	pub(crate) linear_explanation: CliLinearExplanation,
	/// Which propagator holds the plain Boolean linear constraints that are
	/// not stated as clauses: the bounds propagator of every linear
	/// constraint, one per row, or the pseudo-Boolean engine that holds all of
	/// them, with every row counting, every row watched, or the choice made per
	/// row by the rule of `--pb-hybrid`.
	#[arg(long, value_enum, value_name = "propagator", default_value_t = CliPseudoBooleanPropagator::Bounds, help_heading = CLI_SECTION_INIT)]
	pub(crate) pb_propagator: CliPseudoBooleanPropagator,
	/// The rule by which the pseudo-Boolean engine chooses, per row, between
	/// counting and watching under `--pb-propagator hybrid`. `prefix:<p>`
	/// watches a row when the prefix of coefficients that certifies it holds
	/// at most a fraction `1 - p` of its literals, with `p` a decimal between
	/// 0 and 1; `additive:<c>` counts a row when its largest coefficient
	/// exceeds its second largest by at least the non-negative integer `c`.
	#[arg(long, value_name = "rule", value_parser = parse_pb_hybrid, default_value = "prefix:0.7", help_heading = CLI_SECTION_INIT)]
	pub(crate) pb_hybrid: CliPseudoBooleanHybrid,
	/// Maximum domain size for eagerly creating order literals.
	#[arg(long, value_name = "usize", default_value_t = DEFAULT_INT_EAGER_LIMIT, help_heading = CLI_SECTION_INIT)]
	pub(crate) int_eager_limit: usize,

	/// Control whether the solver may restart, overwritten by `-f`.
	#[arg(long, action = ArgAction::Set, value_parser = BoolishValueParser::new(), value_name = "bool", default_value_t = DEFAULT_RESTART, help_heading = CLI_SECTION_SEARCH)]
	pub(crate) restart: bool,
	/// Set the overarching search strategy used by the solver, overwritten by
	/// `-f`.
	#[arg(long, value_enum, value_name = "strategy", default_value_t = CliSearchStrategy::Branchers, help_heading = CLI_SECTION_SEARCH)]
	pub(crate) search_strategy: CliSearchStrategy,
	/// Set the search trigger used by the solver, required if
	/// `--search-strategy` is “transition” or “interleaved”.
	#[arg(long, value_enum, value_name = "trigger", default_value_t = CliSearchTrigger::Conflicts, hide_default_value = true, required_if_eq_any = [("search_strategy", "transition"), ("search_strategy", "interleaved")], help_heading = CLI_SECTION_SEARCH)]
	pub(crate) search_trigger: CliSearchTrigger,
	/// Set the required trigger interval (i.e. count) for search strategy
	/// “transition” or “interleaved”.
	///
	/// The interval is interpreted in units of the search trigger.
	/// For example, `--search-trigger conflicts --search-interval 100` triggers
	/// after/every 100 conflicts, while `--search-trigger restarts
	/// --search-interval 2` triggers after/every 2 restarts.
	#[arg(long, default_value_t = 1, value_name = "u64", hide_default_value = true, required_if_eq_any = [("search_strategy", "transition"), ("search_strategy", "interleaved")], help_heading = CLI_SECTION_SEARCH)]
	pub(crate) search_interval: u64,

	/// CaDiCaL-specific solver options.
	#[command(flatten)]
	pub(crate) cadical: CadicalOptions,

	// --- API options, not set through CLI ---
	/// Output stream for (intermediate) solutions and statistics.
	#[arg(skip = default_stdout())]
	pub(crate) stdout: Box<dyn io::Write + 'a>,

	// --- Standard Clap Flags (hidden from --help), handled by Clap ---
	/// Print help information.
	#[arg(short = 'h', long = "help", action = clap::ArgAction::Help, hide = true)]
	pub(crate) help: Option<bool>,
	/// Print version information.
	#[arg(short = 'V', long = "version", action = clap::ArgAction::Version, hide = true)]
	pub(crate) version: Option<bool>,
}

/// At-most-one encodings exposed through the CLI.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum CliAtMostOneEncoding {
	/// A ladder of auxiliary decisions, one per literal.
	Ladder,
	/// The literals on a grid, with the constraint stated over its rows and
	/// its columns.
	Product,
	/// The binary encoding, with one auxiliary decision per bit of a literal's
	/// index.
	Bitwise,
}

/// Cardinality encodings exposed through the CLI.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum CliCardinalityEncoding {
	/// An odd-even merge sorting network cut to the output that is read.
	Network,
	/// A full odd-even merge sorting network, read at one output.
	Sorting,
	/// A tree of unary counters, with outputs cut just above the bound.
	Totalizer,
}

/// Rules for gathering like terms exposed through the CLI.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum CliCollectTerms {
	/// Leave every constraint as it is.
	Off,
	/// Gather the Boolean terms that share a coefficient into a count.
	EqualBool,
	/// Gather every term that shares a coefficient, Boolean or integer, into
	/// a sum.
	EqualAll,
}

/// Count-equation encodings exposed through the CLI.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum CliCountEncoding {
	/// An odd-even merge network cut to the outputs that the bound reads.
	Network,
	/// A tree of unary counters.
	Totalizer,
}

/// Boolean linear encoding levels exposed through the CLI.
///
/// The levels are cumulative, in the order in which they are declared here.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum CliEncodeLevel {
	/// Encode nothing, leaving every Boolean linear constraint to a
	/// propagator.
	None,
	/// Additionally encode the two-term constraints whose domains admit at most
	/// one solution.
	UniqueTwoTerm,
	/// Additionally encode the shapes that are clauses already, needing no
	/// auxiliary decision and admitting no choice of encoding.
	Clause,
	/// Additionally encode the at-most-one family, with the encoding that
	/// `--encode-amo` selects.
	AtMostOne,
	/// Additionally encode the cardinality constraints whose bound is a
	/// constant, using a cardinality network read in one direction.
	Cardinality,
	/// Additionally encode pseudo-Boolean constraints, with the encoding that
	/// `--encode-pb` selects.
	PseudoBoolean,
}

/// Propagation of the injective ternary linear equality exposed through the
/// CLI.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum CliInjectivePropagation {
	/// Leave the row to the bounds propagators.
	Bounds,
	/// Post one constant-time bounds propagator specialised to the ternary
	/// row.
	TernaryBounds,
	/// Post a domain consistent propagator on the row.
	Domain,
	/// State the row as clauses over the equality literals of its terms, when
	/// the packed term is narrow enough.
	Clauses,
}

/// Explanations of the linear bounds propagators exposed through the CLI.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum CliLinearExplanation {
	/// Explain an inference by the current minimum of every other term.
	Tight,
	/// Weaken those minima as far as the inference allows, and leave out the
	/// terms that are not needed at all.
	Lifted,
}

/// Scheduling of the linear bounds propagators exposed through the CLI.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum CliLinearScheduling {
	/// Run the propagator whenever the minimum of one of its terms changes.
	Eager,
	/// Run the propagator only when the slack has become small enough for one
	/// of its terms to be pruned.
	Slack,
	/// As `slack`, and never again once the constraint is entailed.
	SlackEntailment,
}

/// Pseudo-Boolean encodings exposed through the CLI.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum CliPseudoBooleanEncoding {
	/// The generalized totalizer, with one decision per reachable sum at
	/// every node of a tree over the terms.
	Gte,
	/// The generalized modulo totalizer, which carries each sum as a quotient
	/// and a remainder by a modulus of about the square root of the bound.
	Gmto,
	/// A reduced ordered binary decision diagram with shared nodes.
	Bdd,
	/// The sequential weight counter, a grid of one decision per term and
	/// partial sum.
	Swc,
}

/// Rules of the pseudo-Boolean engine for choosing, per row, between counting
/// and watching, exposed through the CLI.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CliPseudoBooleanHybrid {
	/// Watch a row when the prefix of coefficients that certifies it holds at
	/// most a fraction `1 - p` of its literals, with `p` given in per mille.
	Prefix(u32),
	/// Count a row when its largest coefficient exceeds its second largest by
	/// at least the given amount.
	Additive(i64),
}

/// Propagators for the plain Boolean linear constraints exposed through the
/// CLI.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum CliPseudoBooleanPropagator {
	/// The bounds propagator of every linear constraint, one per row.
	Bounds,
	/// The pseudo-Boolean engine, with every row counting.
	Counting,
	/// The pseudo-Boolean engine, with every row watched.
	Watched,
	/// The pseudo-Boolean engine, choosing per row by the rule of
	/// `--pb-hybrid`.
	Hybrid,
}

/// Clause-database reduction target functions exposed through the CLI.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum CliReduceType {
	/// Percentage-based reduction target.
	Prct,
	/// Square-root-based reduction target.
	Sqrt,
	/// Logarithmic reduction target.
	Log,
}

/// Search strategy options exposed through the CLI.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum CliSearchStrategy {
	/// Use the user provided branchers for all search decisions until they are
	/// exhausted, and only then defer to the SAT solver to make search
	/// decisions.
	Branchers,
	/// Always defer to the SAT solver to make search decisions, ignoring any
	/// user provided branchers.
	Sat,
	/// Transition from “branchers” to “sat” when the given trigger condition is
	/// met.
	Transition,
	/// Interleave “branchers” and “sat” search strategies, switching between
	/// them each time the trigger condition is met.
	Interleaved,
}

/// Trigger counters that can drive search-strategy transitions.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum CliSearchTrigger {
	/// Switch after the given number of conflicts have been encountered.
	Conflicts,
	/// Switch after the given number of restarts have been encountered.
	Restarts,
}

/// Splitting modes for long residual linear rows exposed through the CLI.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum CliSplitLinear {
	/// Leave every row as it is.
	None,
	/// Split every qualifying residual row before shape classification.
	All,
	/// Split only a row that no encoder or pseudo-Boolean engine took.
	Fallback,
}

/// Reasons for which a value of the `--pb-hybrid` flag is refused.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum PbHybridParseError {
	/// The amount after `additive:` is not a non-negative integer.
	InvalidAdditive(String),
	/// The fraction after `prefix:` is not a decimal between 0 and 1.
	InvalidPrefix(String),
	/// The value names neither of the two rules.
	UnknownRule(String),
}

/// Build the styled examples block shown after the generated help output.
fn cli_examples() -> StyledStr {
	let styles = Styles::default();
	let header = styles.get_header();
	let context = styles.get_context();
	let literal = styles.get_literal();
	let prompt = context.bold().dimmed();
	let mut styled = StyledStr::new();
	let _ = write!(
		styled,
		r#"{header}Examples:{header:#}

      {context}Solve with a ten-minute time limit.{context:#}
      {prompt}${prompt:#} {literal}huub --time-limit 10min inst3.fzn.json{literal:#}

      {context}Solve an instance and stream intermediate solutions into MiniZinc for formatting.{context:#}
      {prompt}${prompt:#} {literal}huub -i schedule.fzn.json | minizinc --ozn-file schedule.ozn{literal:#}"#
	);
	styled
}

/// Create the default stdout writer for the CLI.
fn default_stdout<'a>() -> Box<dyn io::Write + 'a> {
	Box::new(io::stdout())
}

/// Parse the rule of the `--pb-hybrid` flag, `prefix:<p>` with the decimal
/// `p` rounded to per mille or `additive:<c>`.
fn parse_pb_hybrid(s: &str) -> Result<CliPseudoBooleanHybrid, PbHybridParseError> {
	if let Some(fraction) = s.strip_prefix("prefix:") {
		let p: f64 = fraction
			.parse()
			.ok()
			.filter(|p| (0.0..=1.0).contains(p))
			.ok_or_else(|| PbHybridParseError::InvalidPrefix(fraction.to_owned()))?;
		Ok(CliPseudoBooleanHybrid::Prefix((p * 1000.0).round() as u32))
	} else if let Some(amount) = s.strip_prefix("additive:") {
		let c: i64 = amount
			.parse()
			.ok()
			.filter(|c| *c >= 0)
			.ok_or_else(|| PbHybridParseError::InvalidAdditive(amount.to_owned()))?;
		Ok(CliPseudoBooleanHybrid::Additive(c))
	} else {
		Err(PbHybridParseError::UnknownRule(s.to_owned()))
	}
}

/// Parse time duration for the time limit flag.
fn parse_time_limit(s: &str) -> Result<Duration, humantime::DurationError> {
	if let Ok(ms) = s.parse() {
		Ok(Duration::from_millis(ms))
	} else {
		humantime::parse_duration(s)
	}
}

impl<'a> Cli<'a> {
	/// Set the writer that is used for the standard (solution) output.
	pub fn with_stdout<'new, W: io::Write + 'new>(self, stdout: W) -> Cli<'new> {
		Cli {
			help: self.help,
			version: self.version,
			path: self.path,
			all_solutions: self.all_solutions,
			all_optimal: self.all_optimal,
			intermediate_solutions: self.intermediate_solutions,
			free_search: self.free_search,
			statistics: self.statistics,
			time_limit: self.time_limit,
			verbose: self.verbose,
			trace_target: self.trace_target,
			no_trace_target: self.no_trace_target,
			encode: self.encode,
			encode_amo: self.encode_amo,
			encode_card: self.encode_card,
			encode_pb: self.encode_pb,
			encode_count: self.encode_count,
			encode_count_encoding: self.encode_count_encoding,
			encode_max_terms: self.encode_max_terms,
			encode_max_ratio: self.encode_max_ratio,
			encode_max_clauses: self.encode_max_clauses,
			count_budget: self.count_budget,
			collect_terms: self.collect_terms,
			collect_min: self.collect_min,
			split_linear: self.split_linear,
			split_linear_limit: self.split_linear_limit,
			injective: self.injective,
			linear_scheduling: self.linear_scheduling,
			linear_explanation: self.linear_explanation,
			pb_propagator: self.pb_propagator,
			pb_hybrid: self.pb_hybrid,
			int_eager_limit: self.int_eager_limit,
			restart: self.restart,
			search_strategy: self.search_strategy,
			search_trigger: self.search_trigger,
			search_interval: self.search_interval,
			cadical: self.cadical,
			log_file: self.log_file,
			color: self.color,
			stdout: Box::new(stdout),
		}
	}
}

impl Cli<'static> {
	/// Parse a CLI instance from command-line arguments.
	pub fn try_parse_from<I, T>(args: I) -> Result<Self, clap::Error>
	where
		I: IntoIterator<Item = T>,
		T: Into<OsString> + Clone,
	{
		let mut seen_double_dash = false;
		let args = args.into_iter().map(|arg| {
			let arg: OsString = arg.into();
			if seen_double_dash {
				return arg;
			}
			if arg == "--" {
				seen_double_dash = true;
				return arg;
			}
			if arg == "-a-o" {
				"--all-optimal".into()
			} else {
				arg
			}
		});
		<Self as Parser>::try_parse_from(args)
	}
}

impl Debug for Cli<'_> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.debug_struct("Cli")
			.field("path", &self.path)
			.field("all_solutions", &self.all_solutions)
			.field("all_optimal", &self.all_optimal)
			.field("intermediate_solutions", &self.intermediate_solutions)
			.field("free_search", &self.free_search)
			.field("statistics", &self.statistics)
			.field("time_limit", &self.time_limit)
			.field("verbose", &self.verbose)
			.field("trace_target", &self.trace_target)
			.field("no_trace_target", &self.no_trace_target)
			.field("encode", &self.encode)
			.field("encode_amo", &self.encode_amo)
			.field("encode_card", &self.encode_card)
			.field("encode_pb", &self.encode_pb)
			.field("encode_count", &self.encode_count)
			.field("encode_count_encoding", &self.encode_count_encoding)
			.field("encode_max_terms", &self.encode_max_terms)
			.field("encode_max_ratio", &self.encode_max_ratio)
			.field("encode_max_clauses", &self.encode_max_clauses)
			.field("count_budget", &self.count_budget)
			.field("collect_terms", &self.collect_terms)
			.field("collect_min", &self.collect_min)
			.field("split_linear", &self.split_linear)
			.field("split_linear_limit", &self.split_linear_limit)
			.field("injective", &self.injective)
			.field("linear_scheduling", &self.linear_scheduling)
			.field("linear_explanation", &self.linear_explanation)
			.field("pb_propagator", &self.pb_propagator)
			.field("pb_hybrid", &self.pb_hybrid)
			.field("int_eager_limit", &self.int_eager_limit)
			.field("restart", &self.restart)
			.field("search_strategy", &self.search_strategy)
			.field("search_trigger", &self.search_trigger)
			.field("search_interval", &self.search_interval)
			.field("cadical", &self.cadical)
			.field("log_file", &self.log_file)
			.field("color", &self.color)
			.finish_non_exhaustive()
	}
}

impl Display for PbHybridParseError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			PbHybridParseError::InvalidAdditive(amount) => write!(
				f,
				"invalid amount '{amount}' for 'additive', expected a non-negative integer"
			),
			PbHybridParseError::InvalidPrefix(fraction) => write!(
				f,
				"invalid fraction '{fraction}' for 'prefix', expected a decimal between 0 and 1"
			),
			PbHybridParseError::UnknownRule(rule) => write!(
				f,
				"unknown rule '{rule}', expected 'prefix:<p>' or 'additive:<c>'"
			),
		}
	}
}

impl Error for PbHybridParseError {}

#[cfg(test)]
mod tests {
	use std::{path::PathBuf, time::Duration};

	use clap::ColorChoice;

	use crate::cli::{
		Cli, CliCountEncoding, CliPseudoBooleanHybrid, CliPseudoBooleanPropagator, CliReduceType,
		CliSplitLinear,
	};

	#[test]
	fn bool_args() {
		let cli = Cli::try_parse_from([
			"huub",
			"--restart",
			"on",
			"--cadical-conditioning",
			"1",
			"--cadical-inprocessing",
			"false",
			"--cadical-reason-eager",
			"true",
			"--cadical-probing",
			"off",
			"--cadical-variable-elimination",
			"0",
			"--cadical-vivify",
			"1",
			"--cadical-subsumption",
			"on",
			"instance.fzn.json",
		])
		.unwrap();

		assert!(cli.restart);
		assert!(cli.cadical.conditioning);
		assert!(!cli.cadical.inprocessing);
		assert!(cli.cadical.reason_eager);
		assert!(!cli.cadical.probing);
		assert!(!cli.cadical.variable_elimination);
		assert!(cli.cadical.vivification);
		assert!(cli.cadical.subsumption);

		let err =
			Cli::try_parse_from(["huub", "--restart", "maybe", "instance.fzn.json"]).unwrap_err();
		let rendered = err.to_string();

		assert!(rendered.contains("invalid value 'maybe'"));
	}

	#[test]
	fn count_encoding_arg() {
		let cli = Cli::try_parse_from([
			"huub",
			"--encode-count-encoding",
			"totalizer",
			"instance.fzn.json",
		])
		.unwrap();
		assert_eq!(cli.encode_count_encoding, CliCountEncoding::Totalizer);
	}

	#[test]
	fn color_arg() {
		let cli = Cli::try_parse_from(["huub", "--color", "auto", "instance.fzn.json"]).unwrap();
		assert_eq!(cli.color, ColorChoice::Auto);

		let cli = Cli::try_parse_from(["huub", "--color", "always", "instance.fzn.json"]).unwrap();
		assert_eq!(cli.color, ColorChoice::Always);

		let cli = Cli::try_parse_from(["huub", "--color", "never", "instance.fzn.json"]).unwrap();
		assert_eq!(cli.color, ColorChoice::Never);
	}

	#[test]
	fn duration_args() {
		let cli =
			Cli::try_parse_from(["huub", "--time-limit", "1500", "instance.fzn.json"]).unwrap();

		assert_eq!(cli.time_limit, Some(Duration::from_millis(1500)));

		let cli =
			Cli::try_parse_from(["huub", "--time-limit", "10min", "instance.fzn.json"]).unwrap();
		assert_eq!(cli.time_limit, Some(Duration::from_mins(10)));

		let cli =
			Cli::try_parse_from(["huub", "--time-limit", "1h30min", "instance.fzn.json"]).unwrap();
		assert_eq!(
			cli.time_limit,
			Some(Duration::from_hours(1) + Duration::from_mins(30))
		);
	}

	#[test]
	fn minizinc_all_optimal_alias() {
		let cli = Cli::try_parse_from(["huub", "-a-o", "instance.fzn.json"]).unwrap();
		assert!(cli.all_optimal);
		assert!(!cli.all_solutions);

		let cli = Cli::try_parse_from(["huub", "--", "-a-o"]).unwrap();
		assert_eq!(cli.path, PathBuf::from("-a-o"));
		assert!(!cli.all_optimal);
		assert!(!cli.all_solutions);
	}

	#[test]
	fn pb_args() {
		let cli = Cli::try_parse_from(["huub", "instance.fzn.json"]).unwrap();
		assert_eq!(cli.pb_propagator, CliPseudoBooleanPropagator::Bounds);
		assert_eq!(cli.pb_hybrid, CliPseudoBooleanHybrid::Prefix(700));

		let cli = Cli::try_parse_from([
			"huub",
			"--pb-propagator",
			"watched",
			"--pb-hybrid",
			"prefix:0.7",
			"instance.fzn.json",
		])
		.unwrap();
		assert_eq!(cli.pb_propagator, CliPseudoBooleanPropagator::Watched);
		assert_eq!(cli.pb_hybrid, CliPseudoBooleanHybrid::Prefix(700));

		let cli = Cli::try_parse_from(["huub", "--pb-hybrid", "additive:3", "instance.fzn.json"])
			.unwrap();
		assert_eq!(cli.pb_hybrid, CliPseudoBooleanHybrid::Additive(3));
	}

	#[test]
	fn pb_hybrid_errors() {
		for value in ["bogus", "prefix:1.5", "additive:-1"] {
			let err = Cli::try_parse_from(["huub", "--pb-hybrid", value, "instance.fzn.json"])
				.unwrap_err();
			assert!(err.to_string().contains(value), "{err}");
		}
	}

	#[test]
	fn reduce_args() {
		let cli = Cli::try_parse_from([
			"huub",
			"--cadical-reduce-type",
			"prct",
			"--cadical-reduce-interval",
			"250",
			"instance.fzn.json",
		])
		.unwrap();

		assert_eq!(cli.cadical.reduce_type, CliReduceType::Prct);
		assert_eq!(cli.cadical.reduce_interval, 250);

		for (input, expected) in [
			("prct", CliReduceType::Prct),
			("sqrt", CliReduceType::Sqrt),
			("log", CliReduceType::Log),
		] {
			let cli =
				Cli::try_parse_from(["huub", "--cadical-reduce-type", input, "instance.fzn.json"])
					.unwrap();
			assert_eq!(cli.cadical.reduce_type, expected);
		}

		let err = Cli::try_parse_from([
			"huub",
			"--cadical-reduce-type",
			"bogus",
			"instance.fzn.json",
		])
		.unwrap_err();
		assert!(err.to_string().contains("invalid value 'bogus'"));
	}

	#[test]
	fn split_linear_arg() {
		let cli = Cli::try_parse_from(["huub", "instance.fzn.json"]).unwrap();
		assert_eq!(cli.split_linear, CliSplitLinear::None);
		assert_eq!(cli.split_linear_limit, None);

		let cli = Cli::try_parse_from([
			"huub",
			"--split-linear",
			"all",
			"--split-linear-limit",
			"16",
			"instance.fzn.json",
		])
		.unwrap();
		assert_eq!(cli.split_linear, CliSplitLinear::All);
		assert_eq!(cli.split_linear_limit, Some(16));

		let cli = Cli::try_parse_from([
			"huub",
			"--split-linear",
			"fallback",
			"--split-linear-limit",
			"8",
			"instance.fzn.json",
		])
		.unwrap();
		assert_eq!(cli.split_linear, CliSplitLinear::Fallback);
		assert_eq!(cli.split_linear_limit, Some(8));

		let err = Cli::try_parse_from(["huub", "--split-linear", "all", "instance.fzn.json"])
			.unwrap_err();
		assert!(err.to_string().contains("--split-linear-limit"));
	}

	#[test]
	fn string_args() {
		let cli = Cli::try_parse_from([
			"huub",
			"--trace-target",
			"brancher",
			"--no-trace-target",
			"solver",
			"--log-file",
			"huub.log",
			"instance.fzn.json",
		])
		.unwrap();

		assert_eq!(cli.trace_target, vec!["brancher".to_owned()]);
		assert_eq!(cli.no_trace_target, vec!["solver".to_owned()]);
		assert_eq!(cli.log_file.unwrap().to_string_lossy(), "huub.log");
	}

	#[test]
	fn verbose_count_arg() {
		let cli = Cli::try_parse_from(["huub", "instance.fzn.json"]).unwrap();
		assert_eq!(cli.verbose, 0);

		let cli = Cli::try_parse_from(["huub", "-v", "instance.fzn.json"]).unwrap();
		assert_eq!(cli.verbose, 1);

		let cli = Cli::try_parse_from(["huub", "-vv", "instance.fzn.json"]).unwrap();
		assert_eq!(cli.verbose, 2);

		let cli = Cli::try_parse_from(["huub", "-v", "-v", "instance.fzn.json"]).unwrap();
		assert_eq!(cli.verbose, 2);
	}
}
