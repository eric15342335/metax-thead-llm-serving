"""Check local package/native-operator loading without claiming GPU execution."""

import importlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

EXPECTED_VERSIONS = {"mcoplib": "0.4.15", "vllm": "0.32.0"}
NATIVE_MODULES = ("mcoplib._C", "mcoplib._moe_C", "mcoplib.sgl_kernel")
OPERATORS = (
    "fused_deepseek_v41_qnorm_rope_kv_rope_int8_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
)


def check_registration() -> tuple[bool, str]:
    """Check lazy model registration without allocating a model or GPU tensors."""
    try:
        backend = importlib.import_module("vllm_metax")
        backend.register_model()
        registry = importlib.import_module("vllm").ModelRegistry
        found = "DeepseekV41ForCausalLM" in registry.get_supported_archs()
        return found, "" if found else "DeepseekV41ForCausalLM is not registered"
    except (ImportError, OSError, RuntimeError, AttributeError) as error:
        return False, str(error)


def check_config() -> tuple[bool, str]:
    """Parse a retained local nested V4.1 config without loading weights."""
    directory = Path("/root/v41-config-probe")
    directory.mkdir(exist_ok=True)
    contents = {
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": {"model_type": "deepseek_v41_text", "hidden_size": 64},
        "vision_config": {"num_hidden_layers": 0},
    }
    (directory / "config.json").write_text(json.dumps(contents), encoding="utf-8")
    try:
        loader = importlib.import_module("vllm.transformers_utils.config")
        config = loader.get_config(str(directory), trust_remote_code=False)
        valid = config.model_type == "deepseek_v41" and config.hidden_size == 64
        return valid, "" if valid else "Nested V4.1 fields did not parse as expected"
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError) as error:
        return False, str(error)


def check_model_support(report: dict[str, object], failures: list[str]) -> None:
    """Record configuration and lazy registration checks together."""
    checks = (
        ("v41_registered", "V4.1 registration", check_registration),
        ("v41_config_parsed", "V4.1 config", check_config),
    )
    for key, label, check in checks:
        success, error = check()
        report[key] = success
        if not success:
            failures.append(f"{label}: {error}")


def main() -> int:
    """Report import and schema checks; return nonzero on a failed local check."""
    report: dict[str, object] = {"gpu_execution_tested": False}
    failures: list[str] = []
    packages: dict[str, str] = {}
    for name, expected in EXPECTED_VERSIONS.items():
        try:
            actual = version(name)
            packages[name] = actual
            if actual.split("+", 1)[0] != expected:
                failures.append(f"{name}: expected {expected}, found {actual}")
        except PackageNotFoundError:
            failures.append(f"Missing package: {name}")
    report["packages"] = packages
    loaded: list[str] = []
    for name in NATIVE_MODULES:
        try:
            importlib.import_module(name)
            loaded.append(name)
        except (ImportError, OSError, RuntimeError) as error:
            failures.append(f"{name}: {error}")
    report["native_modules_loaded"] = loaded
    schemas: dict[str, str] = {}
    try:
        torch = importlib.import_module("torch")
        native = torch.ops._C  # pylint: disable=protected-access
        for name in OPERATORS:
            try:
                # PyTorch exposes registered schemas through this inspection field.
                schemas[name] = str(
                    getattr(native, name).default._schema  # pylint: disable=protected-access
                )
            except AttributeError as error:
                failures.append(f"Missing operator {name}: {error}")
    except (ImportError, OSError, RuntimeError) as error:
        failures.append(f"torch: {error}")
    report["operator_schemas"] = schemas
    check_model_support(report, failures)
    report["failures"] = failures
    print(json.dumps(report, indent=2))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
