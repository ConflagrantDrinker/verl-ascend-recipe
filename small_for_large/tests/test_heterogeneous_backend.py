"""CPU tests against AST-isolated functions from the actual patched backend.

Set VLLM_ASCEND030_TEST_SOURCE and VLLM_ROUTED_EXPERTS_TEST_SOURCE to audited
source fixtures when testing outside the installed vLLM container. No weights,
GPU/NPU imports, model services, or inference results are used by these tests.
"""

import ast
import copy
import importlib.util
import json
import os
import sys
import tempfile
import types
import typing
import unittest
from collections.abc import Callable
from pathlib import Path


UTIL = Path(__file__).resolve().parents[1] / "util"
sys.path.insert(0, str(UTIL))
import patch_vllm_ascend030 as installer


ROUTED_SOURCE_SHA256 = "68c48e5df0ea4a7cc1f04436b7b9153eb53802ecd9bb55d38db8738508daac6d"


def fixture_path(environment, package, relative):
    explicit = os.environ.get(environment)
    if explicit:
        return Path(explicit)
    try:
        specification = importlib.util.find_spec(package)
    except (ImportError, ValueError):
        specification = None
    if specification is None or not specification.submodule_search_locations:
        raise unittest.SkipTest(f"Set {environment} to the audited source fixture")
    return Path(next(iter(specification.submodule_search_locations))) / relative


def configuration():
    return types.SimpleNamespace(
        n_routed_experts=16, num_experts_per_layer=[256] * 3 + [16] * 40,
        num_hidden_layers=43, num_hash_layers=3, num_experts_per_tok=6,
        hidden_size=8, hidden_act="silu", moe_intermediate_size=4,
        n_shared_experts=1, vocab_size=260, norm_topk_prob=True,
        num_attention_heads=8,
    )


class Tensor:
    def __init__(self, shape, values=None):
        self.shape = tuple(shape)
        self.values = values

    def unsqueeze(self, axis):
        if axis == 0:
            return Tensor((1, self.shape[0]), [list(self.values)])
        return Tensor((self.shape[0], 1), [[item] for item in self.values])

    def __add__(self, other):
        rows = max(self.shape[0], other.shape[0])
        columns = max(self.shape[1], other.shape[1])
        values = [[self.values[row % self.shape[0]][column % self.shape[1]]
                   + other.values[row % other.shape[0]][column % other.shape[1]]
                   for column in range(columns)] for row in range(rows)]
        return Tensor((rows, columns), values)

    def __mod__(self, divisor):
        return Tensor(self.shape, [[item % divisor for item in row] for row in self.values])


class Module:
    def __init__(self):
        pass


def namespace_for(patched, routed_source):
    """Compile real backend functions; replace only device/layer dependencies."""
    device_group = types.SimpleNamespace(rank_in_group=0, size=lambda: 16)
    coordinator = types.SimpleNamespace(device_group=device_group, rank_in_group=0)
    ascend = types.SimpleNamespace(mix_placement=False)
    torch = types.SimpleNamespace(
        arange=lambda size, **kwargs: Tensor((size,), list(range(size))),
        empty=lambda *shape, **kwargs: Tensor(shape), int32="int32", float32="float32",
    )
    namespace = {
        "copy": copy, "typing": typing, "torch": torch, "Callable": Callable,
        "nn": types.SimpleNamespace(Module=Module, Parameter=lambda value, **kwargs: value),
        "get_ep_group": lambda: coordinator,
        "get_ascend_config": lambda: ascend,
        "get_tensor_model_parallel_world_size": lambda: 2,
        "get_tensor_model_parallel_rank": lambda: 0,
        "ReplicatedLinear": lambda hidden, count, **kwargs: types.SimpleNamespace(weight=Tensor((count, hidden))),
        "DeepseekV2MLP": lambda **kwargs: types.SimpleNamespace(**kwargs),
        "FusedMoEFactory": lambda **kwargs: types.SimpleNamespace(**kwargs),
        "rocm_aiter_ops": types.SimpleNamespace(is_fused_moe_enabled=lambda: False,
                                                is_fusion_moe_shared_experts_enabled=lambda: False),
        "get_spec_layer_idx_from_weight_name": lambda config, name: None,
        "is_pp_missing_parameter": lambda name, model: False,
        "EplbState": types.SimpleNamespace(
            build_initial_global_physical_to_logical_map=lambda count, redundant: list(range(count + redundant))),
        "_test_ep": device_group, "_test_ascend": ascend,
    }
    native_tree = ast.parse(routed_source)
    native_class = next(node for node in native_tree.body
                        if isinstance(node, ast.ClassDef) and node.name == "RoutedExperts")
    native_methods = [copy.deepcopy(node) for node in native_class.body
                      if isinstance(node, ast.FunctionDef)
                      and node.name in {"make_expert_params_mapping", "build_expert_params_mapping"}]
    native_class = ast.ClassDef(name="RoutedExperts", bases=[], keywords=[],
                               body=native_methods, decorator_list=[])
    tree = ast.parse(patched)
    nodes = [node for node in tree.body if (
        isinstance(node, ast.FunctionDef) and node.name.startswith("_pruning_")) or (
        isinstance(node, ast.ClassDef) and node.name == "DeepseekV4MoE")]
    causal = next(node for node in tree.body
                  if isinstance(node, ast.ClassDef) and node.name == "AscendDeepseekV4ForCausalLM")
    nodes.extend(copy.deepcopy(node) for node in causal.body
                 if isinstance(node, ast.FunctionDef) and node.name in {"get_expert_mapping", "load_weights"})
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                             native_class, *nodes], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, "<actual-patched-model-and-native-mapping>", "exec"), namespace)
    namespace["fused_moe_make_expert_params_mapping"] = namespace["RoutedExperts"].make_expert_params_mapping
    return namespace


class ModelConfigurationTests(unittest.TestCase):
    def validate(self, config, ep=16, pp=1):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text(json.dumps(vars(config)), encoding="utf-8")
            return installer.validate_model(path, ep, pp)

    def test_supported_layout(self):
        self.assertEqual(self.validate(configuration())["num_experts_per_layer"], [256] * 3 + [16] * 40)

    def test_bad_ep_and_pp(self):
        for ep, pp in ((0, 1), (3, 1), (32, 1), (16, 2)):
            with self.subTest(ep=ep, pp=pp), self.assertRaises(ValueError):
                self.validate(configuration(), ep, pp)

    def test_bad_counts_and_quantization(self):
        for field, value in (("num_experts_per_layer", [16] * 43),
                             ("n_routed_experts", 8),
                             ("quantization_config", {"quant_method": "fp8"})):
            config = configuration()
            setattr(config, field, value)
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.validate(config)

    def test_unknown_source_is_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "model.py"
            data = b"# unrelated model implementation\n"
            source.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "Unknown.*SHA256"):
                installer.install(source)
            self.assertEqual(source.read_bytes(), data)
            self.assertEqual(list(Path(directory).iterdir()), [source])


class PatchedBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source_path = fixture_path("VLLM_ASCEND030_TEST_SOURCE", "vllm_ascend", "models/deepseek_v4/model.py")
        native_path = fixture_path("VLLM_ROUTED_EXPERTS_TEST_SOURCE", "vllm",
                                   "model_executor/layers/fused_moe/routed_experts.py")
        cls.original = installer.original_source(source_path)
        cls.patched = installer.apply_diff(cls.original, installer.PATCH_PATH.read_bytes())
        cls.native = native_path.read_bytes()
        if installer.digest(cls.native) != ROUTED_SOURCE_SHA256:
            raise AssertionError("The native RoutedExperts mapping fixture differs from the audited source")

    def setUp(self):
        self.namespace = namespace_for(self.patched, self.native)

    def make_moe(self, layer, config=None, parallel=None, draft=False):
        parallel = parallel or types.SimpleNamespace(
            use_sequence_parallel_moe=False, enable_eplb=False, pipeline_parallel_size=1,
            eplb_config=types.SimpleNamespace(num_redundant_experts=0))
        return self.namespace["DeepseekV4MoE"](
            config or configuration(), parallel, prefix=f"model.layers.{layer}.mlp", is_draft_layer=draft)

    def model(self):
        counts = configuration().num_experts_per_layer
        return types.SimpleNamespace(
            layers=[types.SimpleNamespace(mlp=self.make_moe(layer)) for layer in range(len(counts))],
            named_parameters=lambda: [])

    def test_pinned_diff_roundtrip(self):
        self.assertEqual(installer.digest(self.original), installer.ORIGINAL_SHA256)
        self.assertEqual(installer.digest(self.patched), installer.PATCHED_SHA256)
        self.assertEqual(installer.apply_diff(self.patched, installer.PATCH_PATH.read_bytes(), reverse=True), self.original)
        compile(self.patched, "model.py", "exec")

    def test_all_layer_counts_gate_bias_hash_and_global_config(self):
        config = configuration()
        before = copy.deepcopy(vars(config))
        for layer, count in enumerate(config.num_experts_per_layer):
            with self.subTest(layer=layer):
                moe = self.make_moe(layer, config)
                self.assertEqual(moe.n_routed_experts, count)
                self.assertEqual(moe.n_logical_experts, count)
                self.assertEqual(moe.n_physical_experts, count)
                self.assertEqual(moe.n_local_physical_experts, count // 16)
                self.assertEqual(moe.gate.weight.shape, (count, config.hidden_size))
                self.assertEqual(moe.experts.num_experts, count)
                if layer < 3:
                    self.assertTrue(moe.hash)
                    self.assertEqual(moe.gate.tid2eid.shape, (config.vocab_size, 6))
                    self.assertEqual(moe.gate.tid2eid.values[255], [255, 0, 1, 2, 3, 4])
                    self.assertIsNone(moe.gate.e_score_correction_bias)
                else:
                    self.assertFalse(moe.hash)
                    self.assertIsNone(moe.gate.tid2eid)
                    self.assertEqual(moe.gate.e_score_correction_bias.shape, (count,))
        self.assertEqual(vars(config), before)

    def test_both_mapping_entrypoints_and_expert100_loading(self):
        model = self.model()
        config = configuration()
        loaded = []

        def loader(parameter, weight, name, *, shard_id, expert_id, return_success):
            loaded.append((name, expert_id, shard_id))
            return True

        parameters = [(f"model.layers.{layer}.mlp.experts.routed_experts.{name}",
                       types.SimpleNamespace(weight_loader=loader))
                      for layer in range(43) for name in ("w13_weight", "w2_weight")]
        target = types.SimpleNamespace(config=config, model=model, num_redundant_experts=0,
                                       named_parameters=lambda: parameters)
        mapping = self.namespace["get_expert_mapping"](target)
        self.assertEqual(len(mapping), (3 * 256 + 40 * 16) * 3)
        for layer, count in enumerate(config.num_experts_per_layer):
            prefix = f"layers.{layer}.mlp."
            entries = [entry for entry in mapping if entry[1].startswith(prefix)]
            self.assertEqual(len(entries), count * 3)
            self.assertEqual({entry[2] for entry in entries}, set(range(count)))
            self.assertTrue(all(entry[0].startswith(prefix + "experts.routed_experts.") for entry in entries))
        weights = [("model.layers.0.ffn.experts.100.w1.weight", object()),
                   ("model.layers.42.ffn.experts.15.w2.weight", object())]
        names = self.namespace["load_weights"](target, weights)
        self.assertEqual(loaded, [
            ("model.layers.0.mlp.experts.routed_experts.w13_weight", 100, "w1"),
            ("model.layers.42.mlp.experts.routed_experts.w2_weight", 15, "w2")])
        self.assertEqual(names, {entry[0] for entry in loaded})

    def test_original_layout_is_unchanged(self):
        config = configuration()
        del config.num_experts_per_layer
        config.n_routed_experts = 256
        moe = self.make_moe(0, config)
        self.assertEqual(moe.n_routed_experts, 256)
        target = types.SimpleNamespace(config=config, model=types.SimpleNamespace(named_parameters=lambda: []))
        observed = self.namespace["get_expert_mapping"](target)
        native = self.namespace["RoutedExperts"].make_expert_params_mapping(
            target.model, "gate_proj", "down_proj", "up_proj", 256, 0)
        self.assertEqual(observed, native)

    def test_unsupported_runtime_modes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "PP1"):
            self.make_moe(0, draft=True)
        for changes in ({"enable_eplb": True}, {"pipeline_parallel_size": 2},
                        {"eplb_config": types.SimpleNamespace(num_redundant_experts=1)}):
            parallel = types.SimpleNamespace(
                use_sequence_parallel_moe=False, enable_eplb=False, pipeline_parallel_size=1,
                eplb_config=types.SimpleNamespace(num_redundant_experts=0))
            for name, value in changes.items():
                setattr(parallel, name, value)
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "PP1"):
                self.make_moe(0, parallel=parallel)
        self.namespace["_test_ascend"].mix_placement = True
        with self.assertRaisesRegex(ValueError, "PP1"):
            self.make_moe(0)

    def test_actual_ep_api_and_invalid_ep(self):
        # The GroupCoordinator intentionally has no size() method: the backend
        # must use the device process group's size(), as the original MoE does.
        self.namespace["_test_ep"].size = lambda: 3
        with self.assertRaisesRegex(ValueError, "EP ranks"):
            self.make_moe(0)

    def test_mapping_rejects_missing_layers_or_wrong_layer_count(self):
        model = self.model()
        target = types.SimpleNamespace(config=configuration(), model=model)
        model.layers.pop()
        with self.assertRaisesRegex(ValueError, "PP1"):
            self.namespace["get_expert_mapping"](target)
        model = self.model()
        model.layers[0].mlp.n_routed_experts = 16
        target.model = model
        with self.assertRaisesRegex(ValueError, "mismatch at layer 0"):
            self.namespace["get_expert_mapping"](target)

    def test_install_backup_idempotence_and_check_only(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "model.py"
            source.write_bytes(self.original)
            self.assertEqual(installer.install(source, check=True)["status"], "ready_to_patch")
            self.assertEqual(source.read_bytes(), self.original)
            self.assertEqual(len(list(Path(directory).iterdir())), 1)
            first = installer.install(source)
            self.assertEqual(first["status"], "patched")
            self.assertEqual(Path(first["backup"]).read_bytes(), self.original)
            self.assertEqual(source.read_bytes(), self.patched)
            second = installer.install(source)
            self.assertEqual(second["status"], "already_patched")
            self.assertEqual(len(list(Path(directory).iterdir())), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
