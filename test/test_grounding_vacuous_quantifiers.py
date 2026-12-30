"""Quantification over unused variables does not need a grounding domain."""

import pytest

pytest.importorskip("lark")
import ltn
from ltn.parser import Grounding, fol, tptp


@pytest.mark.parametrize(
    "formula, equivalent",
    [
        ("! [X] : $true", "$true"),
        ("? [X] : $false", "$false"),
        ("! [X,Y] : p", "p"),
        ("! [X] : (p & ? [X] : q)", "p & q"),
        ("? [X] : ! [X] : p", "p"),
    ],
)
def test_unused_quantifiers_evaluate_without_constants(formula: str, equivalent: str) -> None:
    grounding = Grounding(tptp.parse(f"fof(test, axiom, {formula})."))
    assert grounding.domain == []
    result = grounding.evaluate(formula)
    assert result.free_vars == []
    assert float(result.tensor) == pytest.approx(float(grounding.evaluate(equivalent).tensor))


def test_quantified_proposition_trains_without_constants() -> None:
    grounding = Grounding(tptp.parse("fof(test, axiom, ! [X] : (? [X] : p))."))
    before = float(grounding.propositions["p"].tensor)
    grounding.train(2)
    assert float(grounding.propositions["p"].tensor) > before
    assert float(grounding.evaluate("! [X] : p").tensor) == pytest.approx(
        float(grounding.propositions["p"].tensor)
    )


def test_inner_quantifier_that_uses_its_variable_still_needs_a_domain() -> None:
    formula = "! [X] : (? [X] : p(X))"
    problem = tptp.parse(f"fof(test, axiom, {formula}).")
    with pytest.raises(ValueError, match="extra_individuals"):
        Grounding(problem).sat()
    grounding = Grounding(problem, extra_individuals=2)
    assert float(grounding.evaluate(formula).tensor) == pytest.approx(
        float(grounding.evaluate("? [X] : p(X)").tensor)
    )


def test_unused_named_domain_preserves_product_multiplicity() -> None:
    domain = [ltn.Constant([a], False) for a in (0.0, 1.0)]
    rule = "forall x: Sample. p"
    grounding = Grounding(fol.parse(rule), domains={"Sample": domain})
    grounding.propositions["p"] = ltn.Proposition(0.6, False)
    product = ltn.Wrapper_Quantifier(ltn.fuzzy_ops.Aggreg_Prod(), "forall")
    grounding.quantifiers["!"] = product
    expected = product(ltn.Variable("x", [0.0, 1.0]), grounding.propositions["p"])
    assert float(grounding.evaluate(rule).tensor) == pytest.approx(0.36)
    assert float(grounding.evaluate(rule).tensor) == pytest.approx(float(expected.tensor))


def test_omitted_domain_does_not_make_an_unused_binder_vacuously_true() -> None:
    rule = "forall x: Sample. p"
    grounding = Grounding(fol.parse(rule))
    grounding.propositions["p"] = ltn.Proposition(0.6, False)
    grounding.quantifiers["!"] = ltn.Wrapper_Quantifier(ltn.fuzzy_ops.Aggreg_Prod(), "forall")
    assert float(grounding.evaluate(rule).tensor) == pytest.approx(0.6)
    assert float(grounding.evaluate("exists x: Sample. p").tensor) == pytest.approx(0.6)
    grounding.domains["Sample"].extend([ltn.Constant([a], False) for a in (0.0, 1.0)])
    assert float(grounding.evaluate(rule).tensor) == pytest.approx(0.36)
    grounding.domains["Sample"].clear()
    assert float(grounding.evaluate(rule).tensor) == 1.0
    assert float(grounding.evaluate("exists x: Sample. p").tensor) == 0.0
    grounding.domains["Sample"] = []
    assert float(grounding.evaluate(rule).tensor) == 1.0
    assert float(grounding.evaluate("exists x: Sample. p").tensor) == 0.0


def test_removing_the_last_individual_makes_a_domain_explicitly_empty() -> None:
    rule = "forall x: Sample. p"
    grounding = Grounding(fol.parse(rule))
    sample = grounding.domains["Sample"]
    assert float(grounding.evaluate(rule).tensor) == 0.5
    individual = ltn.Constant([0.0], False)
    sample.append(individual)
    assert sample.pop() is individual
    assert float(grounding.evaluate(rule).tensor) == 1.0


def test_empty_named_domain_uses_quantifier_identity() -> None:
    grounding = Grounding(fol.parse("forall x: Sample. p"), domains={"Sample": []})
    assert float(grounding.evaluate("forall x: Sample. p").tensor) == 1.0
    assert float(grounding.evaluate("exists x: Sample. p").tensor) == 0.0


def test_unused_typed_binder_counts_terms_without_running_models() -> None:
    problem = tptp.parse("""
        tff(s, type, sample: $tType).
        tff(a_t, type, a: sample).
        tff(f_t, type, f: sample > sample).
        tff(p_t, type, p: $o).
        tff(q, axiom, ! [X:sample] : p).
    """)
    grounding = Grounding(problem, herbrand_depth=1)

    def unexpected_call(values: object) -> object:
        raise AssertionError("An unused binder should only count generated individuals.")

    grounding.functions["f"] = ltn.Function.Lambda(unexpected_call)
    grounding.quantifiers["!"] = ltn.Wrapper_Quantifier(ltn.fuzzy_ops.Aggreg_Prod(), "forall")
    result = grounding.evaluate(problem.with_role("axiom")[0].formula, training=True)
    assert float(result.tensor) == pytest.approx(0.25)
