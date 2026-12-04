"""Data isolation and LTN semantics for the ranking precision experiment."""

import importlib.util
import os
import pathlib
import subprocess
import sys
import textwrap
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "This benchmark requires PyTorch")
class TestLearningPrecisionTask(unittest.TestCase):
    def run_torch(self, code: str) -> None:
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            cwd=pathlib.Path(__file__).resolve().parents[1],
            env={**os.environ, "LTN_BACKEND": "torch"},
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_fixed_data_has_disjoint_entities_and_balanced_teacher_labels(self) -> None:
        self.run_torch("""
            import numpy as np
            from benchmarks.learning_precision_task import make_data
            options = dict(seed=17,train_size=32,validation_size=12,test_size=16,
                           label_count=64,validation_count=32,test_count=48)
            data = make_data(**options)
            np.random.seed(199)
            other = make_data(**options)
            ids = [set(data[f"{split}_entity_ids"]) for split in ("train","validation","test")]
            assert not (ids[0]&ids[1] or ids[0]&ids[2] or ids[1]&ids[2])
            assert len(ids[0]|ids[1]|ids[2]) == 60
            for key in data:
                np.testing.assert_array_equal(data[key],other[key])
            for split in ("train","validation","test"):
                features = data[split]
                pairs = data[f"{split}_pair_indices"]
                labels = data[f"{split}_labels"]
                scores = features @ data["teacher"]
                np.testing.assert_array_equal(labels,scores[pairs[:,1]]>scores[pairs[:,0]])
                assert features.dtype == np.float32 and labels.dtype == np.float32
                assert len(np.unique(pairs,axis=0)) == len(pairs)
                assert np.all(pairs[:,0] != pairs[:,1])
                assert labels.sum() == len(labels)//2
        """)

    def test_batches_are_paired_across_modes_without_rng_drift(self) -> None:
        self.run_torch("""
            import numpy as np
            import torch
            from benchmarks.learning_precision_task import make_data,build_batch,cartesian_features
            data = make_data(seed=3,train_size=32,validation_size=12,test_size=16,
                             label_count=64,validation_count=32,test_count=48)
            first = build_batch(data,seed=9,step=4,domain_size=8,supervised_batch=8)
            build_batch(data,seed=10,step=5,domain_size=16,supervised_batch=16)
            second = build_batch(data,seed=9,step=4,domain_size=8,supervised_batch=8)
            large = build_batch(data,seed=9,step=4,domain_size=32,supervised_batch=8)
            for key in ("domain_indices","supervised_indices","pivot_index"):
                np.testing.assert_array_equal(first[key],second[key])
            np.testing.assert_array_equal(first["supervised_indices"],large["supervised_indices"])
            assert first["pivot_index"] == large["pivot_index"]
            np.testing.assert_array_equal(large["domain_indices"],np.arange(32))
            assert len(np.unique(first["domain_indices"])) == 8
            torch.testing.assert_close(first["labels"].sum(),torch.tensor(4.))
            torch.testing.assert_close(first["domain"],torch.tensor(data["train"][first["domain_indices"]]))
            torch.testing.assert_close(first["pivot"],torch.tensor(data["train"][[first["pivot_index"]]]))
            full_cache = cartesian_features(data["train"])
            cached = build_batch(data,seed=9,step=4,domain_size=32,supervised_batch=8,
                                 cartesian_features=full_cache)
            assert cached["cartesian_features"] is full_cache
            try:
                build_batch(data,seed=9,step=5,domain_size=8,supervised_batch=8,
                            cartesian_features=cartesian_features(first["domain"]))
            except ValueError:
                pass
            else:
                raise AssertionError("A cache must not silently follow a sampled domain change")
        """)

    def test_initial_parameters_and_pair_predictions_match_between_modes(self) -> None:
        self.run_torch("""
            import numpy as np
            import torch
            from benchmarks.learning_precision_task import Relation,pair_features
            ordinary,accurate = Relation(seed=11),Relation(seed=11,accurate=True,chunk_rows=2)
            for left,right in zip(ordinary.parameters(),accurate.parameters()):
                torch.testing.assert_close(left,right,rtol=0,atol=0)
                assert left.dtype == torch.float32
            assert sum(p.numel() for p in ordinary.parameters()) == 17
            features = np.arange(32,dtype=np.float32).reshape(4,8)/32
            pairs = np.array([[0,1],[2,3],[3,0]])
            values = pair_features(features,pairs)
            np.testing.assert_array_equal(values.numpy(),np.concatenate((features[pairs[:,0]],features[pairs[:,1]]),axis=1))
            torch.testing.assert_close(ordinary(values),accurate(values),rtol=0,atol=0)
            assert ordinary(values).shape == (3,1)
        """)

    def test_pivot_objective_matches_native_ltn_values_and_gradients(self) -> None:
        self.run_torch("""
            import numpy as np
            import torch
            import ltn
            from benchmarks.learning_precision_task import (
                Relation,make_data,build_batch,objective,cartesian_features)
            data = make_data(seed=5,train_size=12,validation_size=8,test_size=8,
                             label_count=24,validation_count=16,test_count=16)
            batch = build_batch(data,seed=4,step=1,domain_size=3,supervised_batch=8)
            model = Relation(seed=4)
            actual = objective(model,batch)
            relation = ltn.Predicate.Lambda(lambda args:model(torch.cat(args,dim=1)))
            conjunction = ltn.Wrapper_Connective(ltn.fuzzy_ops.And_Prod(stable=True))
            implication = ltn.Wrapper_Connective(ltn.fuzzy_ops.Implies_Reichenbach(stable=True))
            aggregate_op = ltn.fuzzy_ops.Aggreg_pMeanError(p=2,stable=True)
            forall = ltn.Wrapper_Quantifier(aggregate_op,semantics="forall")
            aggregator = ltn.Wrapper_Formula_Aggregator(aggregate_op)
            x,y = ltn.Variable("X",batch["domain"]),ltn.Variable("Y",batch["domain"])
            z = ltn.Constant(batch["pivot"][0],False)
            antecedent = conjunction(relation([x,z]),relation([z,y]))
            rule = forall([x,y],implication(antecedent,relation([x,y])))
            u = ltn.Variable("U",batch["supervised_features"][:,:8])
            v = ltn.Variable("V",batch["supervised_features"][:,8:])
            paired = ltn.diag(u,v)
            predicted = relation(paired)
            truths = torch.where(batch["labels"].bool(),predicted.tensor,1-predicted.tensor)
            labels = forall(paired,ltn.core.Formula(truths,predicted.free_vars))
            expected = aggregator([labels,rule])
            assert rule.free_vars == labels.free_vars == expected.free_vars == []
            torch.testing.assert_close(actual["rule_sat"],rule.tensor)
            torch.testing.assert_close(actual["label_sat"],labels.tensor)
            torch.testing.assert_close(actual["sat"],expected.tensor)
            torch.testing.assert_close(actual["loss"],1-expected.tensor)
            params = list(model.parameters())
            gradients = torch.autograd.grad(actual["loss"],params)
            reference = torch.autograd.grad(1-expected.tensor,params)
            for left,right in zip(gradients,reference):
                assert torch.isfinite(left).all() and left.abs().sum()>0
                torch.testing.assert_close(left,right)
            batch["cartesian_features"] = cartesian_features(batch["domain"])
            cached = objective(model,batch)
            torch.testing.assert_close(cached["sat"],actual["sat"])
            # Independent scalar math checks every stable projection, including outer aggregation.
            sigmoid = lambda value:1/(1+np.exp(-value))
            w,b = model.weight.detach().numpy(),model.bias.detach().numpy()
            relation_values = lambda left,right: sigmoid(
                np.concatenate((left,right),axis=-1)@w+b).reshape(-1)
            domain,pivot = batch["domain"].numpy(),batch["pivot"].numpy()
            rxz = relation_values(domain,np.repeat(pivot,3,axis=0))[:,None]
            rzy = relation_values(np.repeat(pivot,3,axis=0),domain)[None,:]
            rxy = sigmoid(batch["cartesian_features"].numpy()@w+b).reshape(3,3)
            pi0 = lambda value:0.9999*value+0.0001
            pi1 = lambda value:0.9999*value
            mean_error = lambda value:1-np.sqrt(np.mean((1-pi1(value))**2))
            antecedent = pi0(rxz)*pi0(rzy)
            rule_truth = 1-pi0(antecedent)+pi0(antecedent)*pi1(rxy)
            supervised = sigmoid(batch["supervised_features"].numpy()@w+b).reshape(-1)
            label_truth = np.where(batch["labels"].numpy(),supervised,1-supervised)
            scalar_sat = mean_error(np.array([mean_error(label_truth),mean_error(rule_truth)]))
            np.testing.assert_allclose(actual["sat"].detach().numpy(),scalar_sat,rtol=1e-5,atol=1e-7)
        """)
