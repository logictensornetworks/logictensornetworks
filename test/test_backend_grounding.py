"""Parser groundings retain native PyTorch gradients and optimizer behavior."""

import importlib.util
import os
import pathlib
import subprocess
import sys
import textwrap
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "Install torch to test its backend")
@unittest.skipUnless(importlib.util.find_spec("lark"), "Install ltn[parser] to test groundings")
class TestTorchGrounding(unittest.TestCase):
    def run_torch(self, code: str) -> None:
        """Select Torch in a fresh process, independently of other tests' backend selection."""
        prefix = """
            import sys
            import torch
            import ltn
            from ltn.parser import Grounding, tptp
            torch.manual_seed(17)
        """
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                textwrap.dedent(prefix)
                + textwrap.dedent(code)
                + '\nassert "tensorflow" not in sys.modules\n',
            ],
            cwd=pathlib.Path(__file__).resolve().parents[1],
            env={**os.environ, "LTN_BACKEND": "torch"},
            text=True,
            capture_output=True,
            timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_typed_domains_match_native_values_gradients_and_sgd(self) -> None:
        self.run_torch('''
            problem = tptp.parse("""
                tff(s,type,sample:$tType). tff(l,type,label:$tType).
                tff(p,type,p:(sample*label)>$o).
                tff(rule,axiom, ![X:sample]: ?[Y:label]: p(X,Y)).
            """)
            samples = [ltn.Constant([0.2,0.4], True), ltn.Constant([0.6,-0.1], True)]
            labels = [ltn.Constant([v], True) for v in (-0.5,0.3,1.0)]
            g = Grounding(problem, domains={"sample":samples, "label":labels})
            g.predicates["p"] = ltn.Predicate.Lambda(
                lambda args: torch.sigmoid(args[0].sum(dim=1) - args[1][:,0]))
            params = [c.tensor for c in samples + labels]
            assert {id(p) for p in g.trainable_variables} == {id(p) for p in params}
            actual = g.evaluate(problem.with_role("axiom")[0].formula)
            x = ltn.Variable("X", torch.stack([c.tensor for c in samples]))
            y = ltn.Variable("Y", torch.stack([c.tensor for c in labels]))
            native = g.quantifiers["!"](x, g.quantifiers["?"](y, g.predicates["p"]([x,y])))
            torch.testing.assert_close(actual.tensor, native.tensor)
            for a,b in zip(torch.autograd.grad(actual.tensor, params),
                           torch.autograd.grad(native.tensor, params)):
                assert a.abs().sum() > 0
                torch.testing.assert_close(a,b)
            before = g.sat()
            grads = torch.autograd.grad(1-before, params)
            expected = [p.detach()-0.1*d for p,d in zip(params,grads)]
            result = g.train(1, optimizer=torch.optim.SGD(params,lr=0.1))
            assert abs(result-before.item()) < 1e-6
            for p,value in zip(params,expected):
                torch.testing.assert_close(p,value)
        ''')

    def test_refutation_uses_typed_domains_and_returns_final_values(self) -> None:
        self.run_torch('''
            problem = tptp.parse("""
                tff(s,type,sample:$tType). tff(p,type,p:sample>$o).
                tff(rule,axiom, ![X:sample]: p(X)).
            """)
            values = [ltn.Constant([v],True) for v in (0.2,0.7)]
            g = Grounding(problem, domains={"sample":values})
            g.predicates["p"] = ltn.Predicate.Lambda(lambda x:torch.sigmoid(x[:,0]))
            params = [c.tensor for c in values]
            query = "? [X:sample] : p(X)"
            loss = g.evaluate(query).tensor + torch.nn.functional.elu(
                10*(0.7-g.sat()), alpha=0.05)
            expected = [p.detach()-0.02*d for p,d in zip(
                params,torch.autograd.grad(loss,params))]
            sat,truth = g.refute(query,q=0.7,steps=1,
                                optimizer=torch.optim.SGD(params,lr=0.02))
            for p,value in zip(params,expected):
                torch.testing.assert_close(p,value)
            assert abs(sat-g.sat().item()) < 1e-6
            assert abs(truth-g.evaluate(query).tensor.item()) < 1e-6
        ''')

    def test_default_models_train_and_reused_optimizer_keeps_state(self) -> None:
        self.run_torch("""
            g = Grounding(tptp.parse("fof(rule,axiom, ![X]:p(f(X)))."),
                          extra_individuals=2,embedding_size=2)
            before = g.sat().item()
            g.train(10)
            assert g.sat().item() > before
            problem = tptp.parse("fof(rule,axiom,p).")
            full, split = Grounding(problem), Grounding(problem)
            full.train(4,reuse_graph=True)
            split.train(2,reuse_graph=True)
            split.train(2,reuse_graph=True)
            torch.testing.assert_close(full.propositions["p"].tensor,
                                       split.propositions["p"].tensor)
            split.train(2,optimizer=torch.optim.SGD(split.trainable_variables,lr=10))
            assert 0 <= split.propositions["p"].tensor.item() <= 1
            empty = Grounding(tptp.parse("fof(trivial,axiom,$true)."))
            assert empty.train(2) > 0.99
        """)

    def test_models_created_by_first_forward_are_trained_and_refuted(self) -> None:
        self.run_torch("""
            class LazyPredicate(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.layer = None
                def forward(self,x):
                    if self.layer is None:
                        self.layer = torch.nn.Linear(x.shape[-1],1)
                        torch.nn.init.zeros_(self.layer.weight)
                        torch.nn.init.zeros_(self.layer.bias)
                    return torch.sigmoid(self.layer(x))
            for role in ("axiom","conjecture"):
                g = Grounding(tptp.parse(f"fof(rule,{role},p(a))."),embedding_size=1)
                g.constants["a"] = ltn.Constant([1.0],False)
                model = LazyPredicate()
                g.predicates["p"] = ltn.Predicate(model)
                assert list(model.parameters()) == []
                if role == "axiom":
                    g.train(1,reuse_graph=True)
                    first = g.evaluate("p(a)").tensor.item()
                    g.train(1,reuse_graph=True)
                    assert g.evaluate("p(a)").tensor.item() > first > 0.5
                else:
                    g.refute("p(a)",steps=1)
                    assert g.evaluate("p(a)").tensor.item() < 0.5
                assert list(model.parameters())
            g = Grounding(tptp.parse("fof(fact,axiom,s). fof(goal,conjecture,p(a))."))
            lazy = torch.nn.LazyLinear(1)
            g.predicates["p"] = ltn.Predicate(torch.nn.Sequential(lazy,torch.nn.Sigmoid()))
            g.train(1,reuse_graph=True)
            assert torch.nn.parameter.is_lazy(lazy.weight)
            assert g.propositions["s"].tensor.item() > 0.5
        """)

    def test_supplied_optimizer_does_not_update_fixed_native_constants(self) -> None:
        self.run_torch("""
            for role in ("axiom", "conjecture"):
                g = Grounding(tptp.parse(f"fof(rule,{role},p(a,b))."),embedding_size=1)
                fixed = torch.nn.Parameter(torch.tensor([0.2]))
                g.constants["a"] = ltn.Constant(fixed,False)
                g.constants["b"] = ltn.Constant([0.4],True)
                learned = g.constants["b"].tensor
                g.predicates["p"] = ltn.Predicate.Lambda(
                    lambda args:torch.sigmoid(args[0][:,0]+args[1][:,0]))
                # A supplied optimizer can retain a parameter after its LTN value is frozen.
                optimizer = torch.optim.SGD([fixed,learned],lr=0.1,weight_decay=0.01)
                fixed.grad = torch.ones_like(fixed)
                before = learned.detach().clone()
                if role == "axiom":
                    g.train(1,optimizer=optimizer)
                    assert learned.item() > before.item()
                else:
                    g.refute("p(a,b)",steps=1,optimizer=optimizer)
                    assert learned.item() < before.item()
                torch.testing.assert_close(fixed,torch.tensor([0.2]))
                assert fixed.grad is None
                g.constants["b"] = ltn.Constant(learned,False)
                assert g.trainable_variables == []
                before = learned.detach().clone()
                fixed.grad = torch.ones_like(fixed)
                learned.grad = torch.ones_like(learned)
                if role == "axiom":
                    g.train(1,optimizer=optimizer)
                else:
                    g.refute("p(a,b)",steps=1,optimizer=optimizer)
                torch.testing.assert_close(fixed,torch.tensor([0.2]))
                torch.testing.assert_close(learned,before)
                assert fixed.grad is None and learned.grad is None
        """)

    def test_fixed_propositions_keep_external_autograd_history(self) -> None:
        self.run_torch("""
            g = Grounding(tptp.parse("fof(rule,axiom,p & q)."))
            fixed = torch.nn.Parameter(torch.tensor(0.2))
            g.propositions["p"] = ltn.Proposition(fixed,False)
            learned = g.propositions["q"].tensor
            external = fixed.square()
            before = learned.detach().clone()
            g.train(1,optimizer=torch.optim.SGD(g.trainable_variables,lr=0.1))
            assert learned.item() > before.item()
            torch.testing.assert_close(fixed,torch.tensor(0.2))
            fixed.grad = None
            external.backward()
            torch.testing.assert_close(fixed.grad,torch.tensor(0.4))
            g.propositions["q"] = ltn.Proposition(learned,False)
            assert g.trainable_variables == []
            external = fixed.square()
            before = learned.detach().clone()
            g.train(1,optimizer=torch.optim.SGD([fixed,learned],lr=0.1))
            torch.testing.assert_close(fixed,torch.tensor(0.2))
            torch.testing.assert_close(learned,before)
            external.backward()
            torch.testing.assert_close(fixed.grad,torch.tensor(0.4))
        """)

    def test_model_modes_are_restored_and_refutation_uses_inference(self) -> None:
        self.run_torch("""
            g = Grounding(tptp.parse("fof(rule,axiom, ![X]:p(X))."),extra_individuals=2)
            g.constants[g.domain[0]] = ltn.Constant([1.0],False)
            g.constants[g.domain[1]] = ltn.Constant([3.0],False)
            norm = torch.nn.BatchNorm1d(1,momentum=0.5)
            model = torch.nn.Sequential(norm,torch.nn.Sigmoid())
            model.eval()
            g.predicates["p"] = ltn.Predicate(model)
            g.train(1,optimizer=torch.optim.SGD(model.parameters(),lr=0))
            torch.testing.assert_close(norm.running_mean,torch.tensor([1.0]))
            assert not model.training and not norm.training
            before = norm.running_mean.clone()
            model.train()
            norm.eval()
            g.sat()
            g.evaluate("! [X] : p(X)")
            g.refute("! [X] : p(X)",steps=1,
                     optimizer=torch.optim.SGD(model.parameters(),lr=0))
            torch.testing.assert_close(norm.running_mean,before)
            assert model.training and not norm.training
        """)

    def test_interpreted_aliases_share_parameters_and_distinctness_has_gradients(self) -> None:
        self.run_torch("""
            g = Grounding(tptp.parse("fof(goal,conjecture,p(1)&p(1.0)&p(2))."),
                          embedding_size=1)
            g.constants["1"] = g.constants["1.0"] = ltn.Constant([0.2],True)
            g.constants["2"] = ltn.Constant([0.8],True)
            g.predicates["p"] = ltn.Predicate.Lambda(lambda x:torch.sigmoid(x[:,0]))
            params = g.trainable_variables
            assert len(params) == 2 and params[0] is not params[1]
            torch.testing.assert_close(g.evaluate("p(2/2)").tensor,
                                       g.evaluate("p(1)").tensor)
            sat = g.sat()
            for gradient in torch.autograd.grad(sat,params):
                assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
            g.train(1,optimizer=torch.optim.SGD(params,lr=0.1))
            assert g.sat().item() > sat.item()
        """)

    def test_typed_herbrand_terms_retain_gradients_without_building_unused_domains(self) -> None:
        self.run_torch('''
            problem = tptp.parse("""
                tff(s,type,source:$tType). tff(t,type,target:$tType).
                tff(a,type,a:source). tff(f,type,f:source>target).
                tff(p,type,p:target>$o).
            """)
            g = Grounding(problem,embedding_size=1,herbrand_depth=1)
            g.constants["a"] = ltn.Constant([0.3],True)
            calls = []
            def successor(x):
                calls.append(1)
                return x+0.2
            g.functions["f"] = ltn.Function.Lambda(successor)
            g.predicates["p"] = ltn.Predicate.Lambda(lambda x:torch.sigmoid(x[:,0]))
            assert g.sat().item() == 1 and calls == []
            actual = g.evaluate("! [Y:target] : p(Y)").tensor
            x = ltn.Variable("Y",(g.constants["a"].tensor+0.2).unsqueeze(0))
            expected = g.quantifiers["!"](x,g.predicates["p"](x)).tensor
            torch.testing.assert_close(actual,expected)
            param = g.constants["a"].tensor
            torch.testing.assert_close(torch.autograd.grad(actual,param)[0],
                                       torch.autograd.grad(expected,param)[0])
            assert len(calls) == 1
        ''')
