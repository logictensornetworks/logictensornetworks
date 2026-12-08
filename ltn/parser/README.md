# ltn.parser

Reads logic written as text into LTN objects. The examples below use the default TensorFlow backend. Install it together with the parser's `lark` dependency:

```bash
pip install "ltn[tensorflow,parser]"
```

For PyTorch, install `ltn[torch,parser]` and select it before accessing `Grounding`; see [Using backends](../../docs/backends.md) for an executable example. Parsing alone needs only `ltn[parser]` and does not load either tensor framework.

## TPTP

[TPTP](https://tptp.org) is a library of problems for theorem provers, and the text format they are written in. `ltn.parser.tptp` reads its FOF and CNF languages and a monomorphic subset of its typed language TFF (each symbol has one fixed type; no generic types), with finite typed domains. Evaluation uses fuzzy LTN semantics over finite grounding domains; high satisfaction is not a classical theorem-proving certificate.

The [companion tutorial](../../tutorials/5-parser_and_tptp.ipynb) compares native and parsed formulas using the same custom groundings, then demonstrates training, queries and refutation. The [typed-formula tutorial](../../tutorials/6-typed_formulas.ipynb) adds separate domains and compares native/text values, gradients and learning.

For a small problem:

```python
from ltn.parser import Grounding, tptp

problem = tptp.parse("""
    fof(socrates, axiom, man(socrates)).
    fof(mortals, axiom, ! [X] : ( man(X) => mortal(X) )).
""")
grounding = Grounding(problem)
grounding.train(500)
print(float(grounding.evaluate("mortal(socrates)").tensor))
```

This prints a truth value close to 1, for example `0.9999988079071045`. The groundings start out random, so the value changes a little from run to run.

`Grounding` gives every symbol a default: constants are trainable embeddings, functions and predicates are MLPs, and propositions are trainable truth values. Replace any of them before training, for example with `grounding.predicates["man"] = ...`. Variables range over the constants of the problem, and also over function terms with `Grounding(problem, herbrand_depth=1)`. If a FOF/CNF problem has no constants, give its variables something to range over with `Grounding(problem, extra_individuals=1)` or more.

For FOF/CNF, every quantified variable uses the same domain by default, including constants occurring only in conjectures. `evaluate(individuals=...)` replaces that shared domain for one evaluation; it does not assign separate domains to variables or change the domain used by `sat()` and `train()`.

There is no dedicated `ltn.diag` syntax, but paired quantification can be expressed using a domain of aligned tuples and custom projection functions: `! [XY] : similar(first(XY), second(XY))`. Both projections depend on `XY`, so the predicate evaluates the supplied pairs. The [paired-data example](../../tutorials/5-parser_and_tptp.ipynb#Paired-quantification-with-a-tuple-domain) compares this encoding with native `ltn.diag` using the existing evaluation override.

TFF type annotations select separate domains as described below. Independent domains for variables of the same type, guarded quantification with `mask=`, and per-call quantifier `p=` and `stable=` overrides still require the native API. The shared operator objects can be replaced before training. Queries must be closed formulas: use `! [X] : p(X)` rather than `p(X)`.

For FOF/CNF, adding a function used in Herbrand expansion requires both its grounding in `grounding.functions` and its arity in `problem.functions`. TFF functions also need a parsed type declaration giving their argument and result types. Replacing the grounding of an existing function uses its declared signature.

Herbrand terms are evaluated only when a quantified variable needs the domain. Ground formulas and empty axiom selections do not call functions merely to construct unused individuals.

`grounding.train()` calls models in training mode, so dropout and batch normalization behave as they do during native Keras or PyTorch training. Evaluation, `sat()`, and refutation use inference mode; pass `training=True` to `evaluate()` or `sat()` when building your own training loop. PyTorch module modes are restored after each call.

For a custom training loop, `grounding.trainable_variables` collects the trainable constants, including trainable `ltn.Constant`s placed directly in `grounding.domains`, propositions and model weights once each. These are native TensorFlow variables or PyTorch parameters; fixed constants and propositions are excluded. Use a Keras optimizer on TensorFlow or a `torch.optim` optimizer on PyTorch, including when passing `optimizer=` to `train()` or `refute()`.

`grounding.sat()` aggregates the explicit axioms and the implicit distinctness constraint described below into one truth value, and `grounding.train()` maximizes it. It returns 1 when neither contributes a constraint. A CNF problem usually puts its conjecture in `negated_conjecture` clauses, which are not explicit axioms. To train on every clause, pass `statements=problem.statements`.

With the default stable aggregator, an explicit `$true` axiom has satisfaction about `0.9999`; an unconstrained problem returns exactly `1.0`.

`grounding.refute(formula, q=0.95)` searches for a grounding whose axiom satisfaction is at least `q` while the formula's truth value is below `q`. It changes the grounding and returns the final axiom satisfaction and formula truth value. Start from a fresh grounding: saturated models can have poor search gradients. A counterexample refutes the consequence for the configured LTN problem and threshold; an unsuccessful local search proves nothing.

Ordinary equality, such as `a = b`, defaults to smooth similarity, `exp(-squared_distance(a, b))`, rather than a crisp identity test.

For FOF/CNF problems, the reader interprets numbers and distinct objects such as `"Apple"` as themselves. An equation between two of them is true or false according to their values, so `"Apple" != "Microsoft"` and `1/2 = 0.5` are true. These comparisons also work in FOF/CNF queries when the literals do not occur in the problem, without adding individuals to the domain. Other uses of a literal, such as `p(2)`, still need a grounding for it.

In `Problem.values`, distinct objects store their character strings with quotes removed and escaped quotes and backslashes decoded. Constant names retain their original TPTP spelling, and distinct objects remain separate from numeric values.

In FOF/CNF, the default embeddings of numeric literals encode their identities, not their magnitudes or numeric features: `p(2)` does not automatically receive `[2.0]`. Replace the constants and models when grounding actual numeric data. Defined arithmetic symbols such as `$less` and `$sum` are unsupported.

Queries reuse existing numeric groundings by value: if the problem contains `p(1)`, queries such as `p(1.0)` and `p(2/2)` use the same `Constant`, without adding names or individuals to the problem. A query such as `p(2)` still fails unless that value has a grounding.

This also applies to manually added groundings: after adding `grounding.constants["2"]`, a query such as `p(2.0)` uses that same constant. The query does not register another name or add the value to the quantifier domain.

Equal values such as `1` and `1.0` share one `Constant`. To change their grounding, assign to the shared tensor or replace every alias with the same `Constant` object. Replacing only one alias with a different object raises `ValueError` when the grounding is used. This check also covers aliases added directly to `grounding.constants` and runs before cached training and refutation. Adding an alias does not add it to `problem.values` or the quantifier domain.

`sat()` includes the implicit axiom that different interpreted values in the problem are unequal, so that training keeps them apart. This applies even when those values occur only in conjectures, so a problem without explicit axioms can have satisfaction below 1.

LTN evaluates a formula on every combination of the individuals that its variables range over, so a formula with v variables over n individuals builds a tensor with n^v entries. With different typed domains, the size is the product of their lengths. Problems with many constants and variables can run out of memory: about a third of the problems in the TPTP library would need more than a million entries.

On TensorFlow, each `grounding.train` call normally builds a new graph, which takes a while on a large problem. `grounding.train(10, reuse_graph=True)` keeps the graph and optimizer between calls. A retained graph sees new values of constants and weights, but ignores replacement predicates, connectives, domains and the other structural changes listed in the docstring of `Grounding.train`; rebuild it after those changes.

On PyTorch, training runs eagerly and builds a fresh autograd graph each step. `reuse_graph=True` retains the step callable and optimizer state; it does not cache or compile an autograd graph. Eager steps read the current grounding, but replacing trainable parameter objects requires a new optimizer. On both backends, preserving optimizer state can change training results. An explicit `statements` list matching the default axioms reuses the same step and optimizer.

### Typed formulas and domains

Monomorphic TFF assigns each symbol one type signature and each quantified variable one individual type. For example, this rule has separate sample and target domains:

```tptp
tff(sample_type, type, sample: $tType).
tff(target_type, type, target: $tType).
tff(matches_type, type, matches: (sample * target) > $o).
tff(rule, axiom, ! [X: sample] : ? [Y: target] : matches(X,Y)).
```

The [typed-formula tutorial](../../tutorials/6-typed_formulas.ipynb) supplies the data and predicate for this rule, checks native/text values and gradients, and trains the sample embeddings.

Pass domains to `Grounding(problem, domains={"sample": samples, "target": targets})`, or assign them through `grounding.domains` before evaluation or training. Each value is a list of constant names or LTN terms without free variables, such as `ltn.Constant`s. A named constant must have the requested type; an undeclared name has the default type `$i`. Trainable `ltn.Constant`s placed directly in these lists are included in `grounding.trainable_variables`. Lists preserve repeated individuals and their contribution to quantification.

Without an explicit domain, each user type ranges over its declared constants, including declarations without an accompanying axiom. `$i` uses the existing `grounding.domain`; `grounding.domains["$i"]` can override it. `extra_individuals` adds individuals only to `$i`. `grounding.individuals(sort="sample")` returns the sample domain, including function terms up to `herbrand_depth`. Here and in the code, a sort is a type name.

Type names select domains, not tensor shapes. Default groundings still use vectors of `embedding_size`; supply suitable constant tensors and custom predicates/functions for other feature shapes. Individuals in one domain must have compatible shapes for stacking. Different types may have different feature shapes and domain lengths.

`evaluate()`, `sat()`, `train()` and `refute()` use these typed domains. `evaluate(individuals=...)` replaces only the `$i` domain for that evaluation; named types continue to use their configured domains. Queries on a typed problem accept typed quantifiers, such as `! [X: sample] : ...`, and are checked against the problem's declarations without adding symbols or domain members. The standalone `tptp.parse_formula()` function continues to read FOF queries.

A domain is built only when a formula quantifies over it. For TensorFlow gradients, call `evaluate(..., tape=tape)` or `sat(tape=tape)` inside an active tape. On PyTorch, omit `tape=` and differentiate the returned native tensor with `.backward()` or `torch.autograd.grad`; reevaluate the formula each training step. `train()` handles this for the selected backend automatically.

With `herbrand_depth > 0`, functions receive only individuals of their argument types, and their outputs extend only the result type's domain. Only the domains needed by a quantified formula and their dependencies are constructed. A used domain with no individuals raises `ValueError` naming the type; a quantifier that doesn't use its variable, such as `! [X: sample] : $true`, needs no domain. After changing domain membership or replacing its objects, call `train()` once without `reuse_graph=True`; assignments to existing trainable tensors remain visible. On PyTorch, use a new optimizer if the trainable parameters change.

The supported type system includes user types, `$i` individuals, `$o` predicate results, typed constants/functions/predicates, and typed quantifiers. `$iType` and `$oType` are accepted aliases. Untyped symbols and variables receive the standard `$i` defaults. Declarations must precede their use; an earlier default signature cannot be changed by a later incompatible declaration. Type declarations stay available as `problem.with_role("type")` but do not contribute to `sat()`.

`$distinct(a,b,c)` is supported as an explicit addition: it expands to pairwise inequalities combined with the configured fuzzy conjunction. Its arguments must have the same type. This does not enable the other constructs of TPTP's extended typed language, TXF.

The TFF subset excludes numeric types and numeric literals, arithmetic operators and conversions, polymorphism (TPTP's TF1: generic types) and parameterized types, and constructs of the extended typed language TXF such as built-in tuples, Boolean terms, conditionals and local definitions. Higher-order languages remain unsupported. Unsupported constructs raise `NotImplementedError`; malformed syntax and invalid typing raise `SyntaxError`.

Files mixing FOF/CNF and TFF share a type-checked signature in statement order. Numeric literals are excluded from these mixed typed problems too; standalone FOF/CNF retains the interpreted-value behavior above. Finite domains, fuzzy connectives, configured equality and local optimization remain LTN semantics rather than a classical TFF proof procedure.

For pairing, a user type can contain aligned tuple tensors, with projection functions (like `first` and `second`) that pick a component. Two variables with the same type still range independently over the same domain: a type annotation does not select a separate minibatch or overlapping subset for each variable.

### Files

`tptp.parse_file` reads a file and the files it includes. An include is looked up next to the file that has it, then in the folder given as `root`, which defaults to the environment variable `TPTP`. Problems in the TPTP library include axiom files by names such as `'Axioms/GRP003-0.ax'`, so pass the folder of the library:

```python
problem = tptp.parse_file("TPTP-v9.3.1/Problems/GRP/GRP001-1.p", root="TPTP-v9.3.1")
```

The statements of an included file take the place of its include, every time. So a file that is included twice, for example by the problem and again by one of its axiom files, gives its statements twice, and `sat()` counts repeated axioms twice. Repeated identical type declarations are allowed and do not become satisfaction terms.

### Errors

`tptp.parse` and `tptp.parse_file` raise `SyntaxError` if the text is not valid TPTP, and `NotImplementedError` if it is valid TPTP that the reader doesn't support, such as excluded TFF constructs, the `thf` language, or a formula nested too deeply for Python's recursion limit. Invalid type declarations and symbol uses also raise `SyntaxError`. `tptp.parse` also refuses `include`, which needs `parse_file`, and `parse_file` raises `FileNotFoundError` if it can't find an included file. Queries that need a symbol with no grounding raise `ValueError`; comparisons between two interpreted literals need no grounding.

Annotations are discarded after their syntax is parsed. Formula data in annotations supports `$fof`, `$cnf` and `$fot`; `$tff` and `$thf` formula data still raises `NotImplementedError`.

## Adding a syntax

Each syntax only has to turn text into the syntax tree:

- `tree.py` -- the syntax tree, which all syntaxes share,
- `grounding.py` -- turns a syntax tree into LTN objects, whatever syntax it was read from,
- `tptp.py` and `tptp.lark` -- the TPTP parser and its grammar.

To add a syntax, add a module with a `parse(text)` function that returns a `Problem`, and a function that reads a single formula, which `Grounding` uses for queries given as text. Don't import the syntax from `ltn/parser/__init__.py`, so that only people who use it need its dependencies.

For typed formulas, provide explicit type and symbol declarations (`TypeDecl` with `Signature`) and one sort per variable in `Quant.sorts`. The shared tree uses `$i`, `$o` and `$tType` for individuals, truth values and type declarations; `Statement.language` is metadata and does not select validation rules. Other declared sort names have no built-in meaning: a plain typed `Problem` can use a declared `$int` as an ordinary sort without interpreting it numerically.

A reader can specialize `Problem._prepare_formula` and `Problem._check_sort` to supply its language's defaults and restrictions. TPTP keeps its defaults and numeric exclusions in its private `_TFFProblem`. The public `prepare_formula` method applies the reader's defaults and restrictions, validates typed queries and expands `Distinct` to pairwise inequalities without changing the problem's signature. `Grounding` uses it for raw syntax-tree queries as well as parsed text.

If the syntax has constants that it interprets as themselves, like TPTP's numbers, set their `Fn.value`. `Problem` collects these in `Problem.values`, and queries can resolve other spellings of the same value. Equal values share a grounding within a sort; different sorts may use different tensors for the same value. Implicit distinctness compares values within each sort and aggregates all resulting pairs. Also supply the optional `Problem.interpret_constant` callback to recognize interpreted aliases added directly to `grounding.constants`: given a valid constant name, it returns its interpreted value, or `None` for an uninterpreted name. This lets alias validation cover names outside the parsed problem without extending its domain.
