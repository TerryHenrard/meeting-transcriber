"""Tests du CLI."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from meeting_transcriber.cli import TranscriberError, _gpu_supported, _resolve_device

ARCH_CU126 = ["sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]


class TestGpuSupported:
    def test_exact_arch(self):
        assert _gpu_supported((8, 6), ARCH_CU126)

    def test_newer_minor_runs_older_binary(self):
        # Une RTX 4070 (sm_89) exécute le code compilé pour sm_86.
        assert _gpu_supported((8, 9), ARCH_CU126)

    def test_newer_major_is_not_supported(self):
        # Une RTX 5070 (sm_120) n'exécute pas le code compilé pour sm_90.
        assert not _gpu_supported((12, 0), ARCH_CU126)

    def test_older_than_every_arch(self):
        assert not _gpu_supported((5, 2), ARCH_CU126)

    def test_three_digit_arch(self):
        assert _gpu_supported((12, 0), ["sm_90", "sm_100", "sm_120"])


class TestResolveDevice:
    @pytest.fixture
    def cuda(self, monkeypatch):
        """Simule le matériel annoncé au CLI, sans lancer de transcription."""
        cuda = SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda: (6, 1),
            get_arch_list=lambda: ARCH_CU126,
            get_device_name=lambda: "GPU de test",
        )
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, __version__="test"))
        return cuda

    @pytest.mark.parametrize("requested", ["auto", "cuda"])
    def test_pascal_uses_int8(self, cuda, requested):
        assert _resolve_device(requested, "auto") == ("cuda", "int8")

    @pytest.mark.parametrize("capability", [(7, 0), (8, 9)])
    def test_modern_cuda_keeps_float16(self, cuda, capability):
        cuda.get_device_capability = lambda: capability
        assert _resolve_device("auto", "auto") == ("cuda", "float16")

    def test_explicit_choices_are_preserved(self, cuda):
        assert _resolve_device("cuda", "float32") == ("cuda", "float32")
        assert _resolve_device("cpu", "auto") == ("cpu", "int8")

    def test_old_gpu_does_not_suggest_reinstall(self, cuda, caplog):
        cuda.get_device_capability = lambda: (5, 2)
        assert _resolve_device("auto", "auto") == ("cpu", "int8")
        assert "CPU" in caplog.text
        assert "reinstall" not in caplog.text
        with pytest.raises(TranscriberError, match="--device cpu"):
            _resolve_device("cuda", "auto")

    def test_new_gpu_still_suggests_update(self, cuda):
        cuda.get_device_capability = lambda: (12, 0)
        with pytest.raises(TranscriberError, match="reinstall"):
            _resolve_device("cuda", "auto")

    def test_other_pre_volta_gpu_keeps_full_precision(self, cuda):
        cuda.get_device_capability = lambda: (6, 0)
        cuda.get_arch_list = lambda: ["sm_60", "sm_70"]
        assert _resolve_device("auto", "auto") == ("cuda", "float32")

    def test_no_cuda(self, cuda):
        cuda.is_available = lambda: False
        assert _resolve_device("auto", "auto") == ("cpu", "int8")
        with pytest.raises(TranscriberError, match="indisponible"):
            _resolve_device("cuda", "auto")
