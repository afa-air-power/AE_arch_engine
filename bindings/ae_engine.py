"""AE Arch Engine (AE::mind1_v1.1_Stable) — Python SDK & Zero-Dependency Ctypes Wrapper.

ADR: docs/adr/0011-c-abi-and-python-bindings.md
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
import os
import pathlib
from typing import Any, Dict, List, Optional


class _CAEInferenceRequest(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("query_utf8", ctypes.c_char_p),
        ("rag_target_hint", ctypes.c_int32),
        ("dinitz_budget", ctypes.c_int32),
        ("dinitz_threshold", ctypes.c_int32),
        ("thought_root", ctypes.c_int32),
        ("time_ray_window", ctypes.c_int32),
        ("run_time_ray_async", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 7),
    ]


class _CAEInferenceMetrics(ctypes.Structure):
    _fields_ = [
        ("morpheme_mask", ctypes.c_uint64),
        ("matched_morphemes", ctypes.c_int32),
        ("centroid_id", ctypes.c_int32),
        ("centroid_hops", ctypes.c_int32),
        ("max_flow", ctypes.c_int32),
        ("path_bottleneck", ctypes.c_int32),
        ("path_length", ctypes.c_int32),
        ("path_nodes", ctypes.c_int32 * 32),
        ("latency_us", ctypes.c_double),
        ("forward_cascade_score", ctypes.c_double),
        ("backward_consistency_score", ctypes.c_double),
        ("anomalies_pruned", ctypes.c_int32),
        ("time_ray_elapsed_us", ctypes.c_double),
        ("estimated_tokens", ctypes.c_size_t),
        ("nl_cluster_recall", ctypes.c_double),
        ("nl_cluster_precision", ctypes.c_double),
        ("nl_reparsed_morphemes", ctypes.c_int32),
        ("nl_refinement_passes", ctypes.c_int32),
        ("nl_consistent", ctypes.c_int32),
    ]


@dataclass(frozen=True)
class TimeRayMetrics:
    forward_cascade_score: float
    backward_consistency_score: float
    anomalies_pruned: int
    elapsed_us: float


@dataclass(frozen=True)
class AEInferenceOutput:
    query: str
    morpheme_mask_hex: str
    matched_morphemes: int
    centroid_id: int
    centroid_hops: int
    max_flow: int
    path_bottleneck: int
    optimal_path: List[int]
    latency_us: float
    wave_trace: Dict[str, Any]
    time_ray: TimeRayMetrics
    estimated_tokens: int
    ast_prompt: str
    explainable_trace: str
    nl_text: str
    nl_feedback: str
    nl_cluster_recall: float
    nl_cluster_precision: float
    nl_reparsed_morphemes: int
    nl_refinement_passes: int
    nl_consistent: bool


class AEArchEngine:
    """Python SDK over the pure C ABI (ADR-0011)."""

    MORPHEME_PREFIX = 0
    MORPHEME_ROOT = 1
    MORPHEME_SUFFIX = 2
    MORPHEME_INFLECTION = 3

    def __init__(
        self,
        rag_nodes: int = 50000,
        rag_avg_degree: int = 6,
        lib_path: Optional[str | pathlib.Path] = None,
    ) -> None:
        # ADR-0011: docs/adr/0011-c-abi-and-python-bindings.md
        # libae_mind1.so + ctypes; pybind11 не требуется.
        self._lib_path = self._resolve_lib_path(lib_path)
        self._lib = ctypes.CDLL(str(self._lib_path), mode=getattr(os, "RTLD_LOCAL", 0))
        self._configure_signatures()
        self._handle = self._lib.ae_engine_create(rag_nodes, rag_avg_degree)
        if not self._handle:
            raise RuntimeError("Failed to initialize AEEngineHandle in C++ core.")

    @staticmethod
    def _resolve_lib_path(custom_path: Optional[str | pathlib.Path]) -> pathlib.Path:
        if custom_path:
            p = pathlib.Path(custom_path).expanduser().resolve()
            if p.exists():
                return p
        here = pathlib.Path(__file__).resolve().parent
        candidates = []
        env_path = os.environ.get("AE_ENGINE_LIB")
        if env_path:
            candidates.append(pathlib.Path(env_path).expanduser())
        candidates.extend([
            here.parent / "build" / "libae_mind1.so",
            here / "libae_mind1.so",
            pathlib.Path.cwd() / "build" / "libae_mind1.so",
            pathlib.Path.cwd() / "libae_mind1.so",
        ])
        for cand in candidates:
            if cand.exists():
                return cand
        raise FileNotFoundError("Could not find libae_mind1.so. Build via CMake or Make first.")

    def _configure_signatures(self) -> None:
        self._lib.ae_engine_create.argtypes = [ctypes.c_int32, ctypes.c_int32]
        self._lib.ae_engine_create.restype = ctypes.c_void_p
        self._lib.ae_engine_destroy.argtypes = [ctypes.c_void_p]
        self._lib.ae_engine_destroy.restype = None
        self._lib.ae_engine_add_morpheme.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.c_uint8,
            ctypes.c_uint64,
        ]
        self._lib.ae_engine_add_morpheme.restype = None
        self._lib.ae_engine_reroot.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self._lib.ae_engine_reroot.restype = None
        self._lib.ae_engine_infer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.POINTER(_CAEInferenceMetrics),
        ]
        self._lib.ae_engine_infer.restype = ctypes.c_int32
        self._has_infer_v1 = hasattr(self._lib, "ae_engine_infer_v1")
        if hasattr(self._lib, "ae_inference_metrics_size"):
            self._lib.ae_inference_metrics_size.argtypes = []
            self._lib.ae_inference_metrics_size.restype = ctypes.c_size_t
            if self._lib.ae_inference_metrics_size() != ctypes.sizeof(_CAEInferenceMetrics):
                raise RuntimeError("Incompatible C ABI metrics size")
        if self._has_infer_v1:
            if not all(hasattr(self._lib, name) for name in (
                "ae_c_api_version", "ae_inference_request_size", "ae_inference_metrics_size",
                "ae_inference_request_init",
            )):
                raise RuntimeError("Incomplete versioned C ABI")
            self._lib.ae_c_api_version.argtypes = []
            self._lib.ae_c_api_version.restype = ctypes.c_uint32
            self._lib.ae_inference_request_size.argtypes = []
            self._lib.ae_inference_request_size.restype = ctypes.c_size_t
            if (self._lib.ae_c_api_version() != 1 or
                    self._lib.ae_inference_request_size() != ctypes.sizeof(_CAEInferenceRequest)):
                raise RuntimeError("Incompatible versioned C ABI")
        self._has_copy_output = hasattr(self._lib, "ae_engine_copy_last_output")
        if self._has_infer_v1:
            self._lib.ae_engine_infer_v1.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_CAEInferenceRequest),
                ctypes.POINTER(_CAEInferenceMetrics),
            ]
            self._lib.ae_engine_infer_v1.restype = ctypes.c_int32
            self._lib.ae_inference_request_init.argtypes = [ctypes.POINTER(_CAEInferenceRequest)]
            self._lib.ae_inference_request_init.restype = None
        if self._has_copy_output:
            self._lib.ae_engine_copy_last_output.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            self._lib.ae_engine_copy_last_output.restype = ctypes.c_int32
        self._has_api_version = hasattr(self._lib, "ae_c_api_version")
        if self._has_api_version:
            self._lib.ae_c_api_version.argtypes = []
            self._lib.ae_c_api_version.restype = ctypes.c_uint32
        self._lib.ae_engine_get_last_ast.argtypes = [ctypes.c_void_p]
        self._lib.ae_engine_get_last_ast.restype = ctypes.c_char_p
        self._lib.ae_engine_get_last_trace.argtypes = [ctypes.c_void_p]
        self._lib.ae_engine_get_last_trace.restype = ctypes.c_char_p
        self._lib.ae_engine_get_last_nl.argtypes = [ctypes.c_void_p]
        self._lib.ae_engine_get_last_nl.restype = ctypes.c_char_p
        self._lib.ae_engine_get_last_nl_feedback.argtypes = [ctypes.c_void_p]
        self._lib.ae_engine_get_last_nl_feedback.restype = ctypes.c_char_p
        # Optional: keep the SDK usable with an older libae_mind1.so.
        self._has_wave_trace = hasattr(self._lib, "ae_engine_get_last_wave_trace")
        if self._has_wave_trace:
            self._lib.ae_engine_get_last_wave_trace.argtypes = [ctypes.c_void_p]
            self._lib.ae_engine_get_last_wave_trace.restype = ctypes.c_char_p

    def add_morpheme(
        self,
        word: str,
        morpheme_id: int,
        morpheme_type: int = MORPHEME_ROOT,
        compatibility_mask: int = 0xFFFFFFFFFFFFFFF,
    ) -> None:
        # ADR-0002: docs/adr/0002-morphemic-patricia-trie.md
        self._lib.ae_engine_add_morpheme(
            self._handle,
            word.encode("utf-8"),
            int(morpheme_id),
            int(morpheme_type),
            int(compatibility_mask),
        )

    def reroot(self, new_root: int) -> None:
        # ADR-0005: docs/adr/0005-thought-graph-mst-lca.md
        self._lib.ae_engine_reroot(self._handle, int(new_root))

    def infer(self, query: str, target_hint: int = -1) -> AEInferenceOutput:
        if not self._has_infer_v1:
            return self.infer_legacy(query, target_hint)
        return self.infer_controlled(query, rag_target_hint=target_hint)

    def infer_legacy(self, query: str, target_hint: int = -1) -> AEInferenceOutput:
        """Use the original stable `ae_engine_infer` entry point."""
        metrics = _CAEInferenceMetrics()
        rc = self._lib.ae_engine_infer(
            self._handle, query.encode("utf-8"), int(target_hint), ctypes.byref(metrics)
        )
        if rc != 0:
            raise RuntimeError(f"ae_engine_infer failed with status {rc}")
        return self._decode_result(query, metrics)

    def infer_controlled(
        self,
        query: str,
        *,
        rag_target_hint: int = -1,
        dinitz_budget: int = -1,
        dinitz_threshold: int = -1,
        thought_root: int = -1,
        time_ray_window: int = -1,
        run_time_ray_async: bool = True,
    ) -> AEInferenceOutput:
        """Run E2E inference with versioned, request-local C ABI controls."""
        if not self._has_infer_v1:
            if any((dinitz_budget != -1, dinitz_threshold != -1, thought_root != -1,
                    time_ray_window != -1, not run_time_ray_async)):
                raise RuntimeError("Controlled inference requires a newer libae_mind1.so")
            return self.infer_legacy(query, rag_target_hint)

        request = _CAEInferenceRequest()
        self._lib.ae_inference_request_init(ctypes.byref(request))
        query_bytes = query.encode("utf-8")
        request.query_utf8 = query_bytes
        request.rag_target_hint = int(rag_target_hint)
        request.dinitz_budget = int(dinitz_budget)
        request.dinitz_threshold = int(dinitz_threshold)
        request.thought_root = int(thought_root)
        request.time_ray_window = int(time_ray_window)
        request.run_time_ray_async = int(bool(run_time_ray_async))

        metrics = _CAEInferenceMetrics()
        rc = self._lib.ae_engine_infer_v1(
            self._handle, ctypes.byref(request), ctypes.byref(metrics)
        )
        if rc != 0:
            message = ""
            if self._has_copy_output:
                required = ctypes.c_size_t()
                self._lib.ae_engine_copy_last_output(
                    self._handle, 5, None, 0, ctypes.byref(required)
                )
                error_buffer = ctypes.create_string_buffer(required.value or 1)
                self._lib.ae_engine_copy_last_output(
                    self._handle, 5, error_buffer, len(error_buffer), ctypes.byref(required)
                )
                message = error_buffer.value.decode("utf-8", errors="replace")
            raise RuntimeError(f"ae_engine_infer_v1 failed with status {rc}: {message}")

        return self._decode_result(query, metrics)

    def _decode_result(self, query: str, metrics: _CAEInferenceMetrics) -> AEInferenceOutput:
        ast_bytes = self._lib.ae_engine_get_last_ast(self._handle)
        trace_bytes = self._lib.ae_engine_get_last_trace(self._handle)
        nl_bytes = self._lib.ae_engine_get_last_nl(self._handle)
        nl_feedback_bytes = self._lib.ae_engine_get_last_nl_feedback(self._handle)
        trace_json_bytes = (self._lib.ae_engine_get_last_wave_trace(self._handle)
                            if self._has_wave_trace else None)
        path = [int(metrics.path_nodes[i]) for i in range(metrics.path_length)]
        if trace_json_bytes:
            wave_trace = json.loads(trace_json_bytes.decode("utf-8", errors="replace"))
        else:
            wave_trace = {"enabled": False, "ticks": []}

        return AEInferenceOutput(
            query=query,
            morpheme_mask_hex=f"0x{metrics.morpheme_mask:X}",
            matched_morphemes=int(metrics.matched_morphemes),
            centroid_id=int(metrics.centroid_id),
            centroid_hops=int(metrics.centroid_hops),
            max_flow=int(metrics.max_flow),
            path_bottleneck=int(metrics.path_bottleneck),
            optimal_path=path,
            latency_us=float(metrics.latency_us),
            wave_trace=wave_trace,
            time_ray=TimeRayMetrics(
                forward_cascade_score=float(metrics.forward_cascade_score),
                backward_consistency_score=float(metrics.backward_consistency_score),
                anomalies_pruned=int(metrics.anomalies_pruned),
                elapsed_us=float(metrics.time_ray_elapsed_us),
            ),
            estimated_tokens=int(metrics.estimated_tokens),
            ast_prompt=ast_bytes.decode("utf-8", errors="replace") if ast_bytes else "",
            explainable_trace=trace_bytes.decode("utf-8", errors="replace") if trace_bytes else "",
            nl_text=nl_bytes.decode("utf-8", errors="replace") if nl_bytes else "",
            nl_feedback=(nl_feedback_bytes.decode("utf-8", errors="replace")
                         if nl_feedback_bytes else ""),
            nl_cluster_recall=float(metrics.nl_cluster_recall),
            nl_cluster_precision=float(metrics.nl_cluster_precision),
            nl_reparsed_morphemes=int(metrics.nl_reparsed_morphemes),
            nl_refinement_passes=int(metrics.nl_refinement_passes),
            nl_consistent=bool(metrics.nl_consistent),
        )

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.ae_engine_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "AEArchEngine":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
