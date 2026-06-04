import importlib.util
import shutil

import pytest

from ai_transcriber.doctor import (
    CheckResult,
    GpuInfo,
    Status,
    check_ffmpeg,
    check_imports,
    evaluate_python,
    evaluate_vram,
    format_report,
    model_present,
    parse_cuda_version,
    parse_gpu_query,
    summarize,
    worst_status,
)

_TAGS = {"models": [{"name": "qwen2.5:7b-instruct"}, {"name": "llama3.1:8b"}]}


def _result(status: Status) -> CheckResult:
    return CheckResult("check", status, "")


# --- evaluate_python ---------------------------------------------------------


@pytest.mark.parametrize(
    "version,expected",
    [
        ((3, 12), Status.OK),
        ((3, 13), Status.OK),
        ((4, 0), Status.OK),
        ((3, 11), Status.FAIL),
        ((2, 7), Status.FAIL),
    ],
    ids=["exact_min", "newer_minor", "newer_major", "older_minor", "old_major"],
)
def test_evaluate_python_compares_against_minimum(
    version: tuple[int, int], expected: Status
) -> None:
    # Act
    result = evaluate_python(version, (3, 12))

    # Assert
    assert result.status is expected


# --- parse_gpu_query ---------------------------------------------------------


def test_parse_gpu_query_when_line_well_formed_returns_gpu_info() -> None:
    # Arrange
    line = "NVIDIA GeForce RTX 4060 Laptop GPU, 8188, 581.86"

    # Act
    gpu = parse_gpu_query(line)

    # Assert
    assert gpu == GpuInfo(
        name="NVIDIA GeForce RTX 4060 Laptop GPU",
        total_vram_mib=8188.0,
        driver_version="581.86",
    )


def test_parse_gpu_query_when_memory_has_unit_suffix_parses_number() -> None:
    # Act
    gpu = parse_gpu_query("Tesla T4, 15360 MiB, 535.104")

    # Assert
    assert gpu is not None
    assert gpu.total_vram_mib == pytest.approx(15360.0)


@pytest.mark.parametrize(
    "line",
    [
        "",
        "only-one-field",
        "name, , 581.86",
        "name, not-a-number, 581.86",
        ", 8188, 581.86",
    ],
    ids=["empty", "too_few_fields", "blank_memory", "non_numeric_memory", "blank_name"],
)
def test_parse_gpu_query_when_line_malformed_returns_none(line: str) -> None:
    # Act / Assert
    assert parse_gpu_query(line) is None


# --- parse_cuda_version ------------------------------------------------------


def test_parse_cuda_version_when_present_returns_version() -> None:
    # Arrange
    text = "| NVIDIA-SMI 581.86   Driver Version: 581.86   CUDA Version: 13.0 |"

    # Act / Assert
    assert parse_cuda_version(text) == "13.0"


def test_parse_cuda_version_when_absent_returns_none() -> None:
    # Act / Assert
    assert parse_cuda_version("no cuda information in this output") is None


# --- evaluate_vram -----------------------------------------------------------


@pytest.mark.parametrize(
    "total_mib,expected",
    [
        (8188.0, Status.OK),
        (6144.0, Status.OK),
        (4096.0, Status.WARN),
    ],
    ids=["8gb_ok", "exactly_6gb_ok", "4gb_below_warns"],
)
def test_evaluate_vram_when_gpu_present_flags_below_recommended(
    total_mib: float, expected: Status
) -> None:
    # Arrange
    gpu = GpuInfo(name="Test GPU", total_vram_mib=total_mib, driver_version="999.99")

    # Act
    result = evaluate_vram(gpu, recommended_gb=6.0)

    # Assert
    assert result.status is expected


def test_evaluate_vram_when_no_gpu_warns() -> None:
    # Act
    result = evaluate_vram(None, recommended_gb=6.0)

    # Assert
    assert result.status is Status.WARN


# --- model_present -----------------------------------------------------------


@pytest.mark.parametrize(
    "tags,model,expected",
    [
        (_TAGS, "qwen2.5:7b-instruct", True),
        (_TAGS, "qwen2.5:3b", False),
        ({"models": [{"name": "gemma:latest"}]}, "gemma", True),
        ({"models": []}, "qwen2.5:7b-instruct", False),
        ({"models": "not-a-list"}, "anything", False),
        ("not-a-dict", "anything", False),
        ({"models": [{"id": "no-name-key"}]}, "anything", False),
    ],
    ids=[
        "exact_tag_match",
        "same_family_different_tag",
        "bare_name_matches_latest",
        "empty_model_list",
        "models_not_a_list",
        "payload_not_a_dict",
        "entry_without_name",
    ],
)
def test_model_present(tags: object, model: str, expected: bool) -> None:
    # Act / Assert
    assert model_present(tags, model) is expected


# --- worst_status ------------------------------------------------------------


@pytest.mark.parametrize(
    "results,expected",
    [
        ([_result(Status.OK), _result(Status.OK)], Status.OK),
        ([_result(Status.OK), _result(Status.WARN)], Status.WARN),
        ([_result(Status.WARN), _result(Status.FAIL)], Status.FAIL),
        ([], Status.OK),
    ],
    ids=["all_ok", "warn_present", "fail_dominates", "empty_is_ok"],
)
def test_worst_status(results: list[CheckResult], expected: Status) -> None:
    # Act / Assert
    assert worst_status(results) is expected


# --- summarize ---------------------------------------------------------------


def test_summarize_counts_each_status() -> None:
    # Arrange
    results = [
        _result(Status.OK),
        _result(Status.OK),
        _result(Status.WARN),
        _result(Status.FAIL),
    ]

    # Act / Assert
    assert summarize(results) == "2 OK, 1 warning(s), 1 failure(s)"


# --- format_report -----------------------------------------------------------


def test_format_report_without_color_uses_plain_tags() -> None:
    # Arrange
    results = [_result(Status.OK), _result(Status.FAIL)]

    # Act
    report = format_report(results, color=False)

    # Assert
    assert "[OK]" in report
    assert "[FAIL]" in report
    assert "\033[" not in report


def test_format_report_with_color_includes_ansi_codes() -> None:
    # Arrange
    results = [_result(Status.OK)]

    # Act
    report = format_report(results, color=True)

    # Assert
    assert "\033[32m" in report
    assert "\033[0m" in report


# --- check_imports (I/O monkeypatched) ---------------------------------------


def test_check_imports_when_all_present_returns_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())

    # Act
    result = check_imports(["fastapi", "pydantic"])

    # Assert
    assert result.status is Status.OK


def test_check_imports_when_module_missing_returns_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: None if name == "structlog" else object(),
    )

    # Act
    result = check_imports(["fastapi", "structlog"])

    # Assert
    assert result.status is Status.FAIL
    assert "structlog" in result.detail


# --- check_ffmpeg (I/O monkeypatched) ----------------------------------------


def test_check_ffmpeg_when_bundled_binary_present_returns_ok(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())

    # Act
    result = check_ffmpeg()

    # Assert
    assert result.status is Status.OK
    assert "imageio" in result.detail


def test_check_ffmpeg_when_only_system_binary_present_returns_ok(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(shutil, "which", lambda cmd: r"C:\ffmpeg\bin\ffmpeg.exe")

    # Act
    result = check_ffmpeg()

    # Assert
    assert result.status is Status.OK
    assert "system" in result.detail


def test_check_ffmpeg_when_absent_returns_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(shutil, "which", lambda cmd: None)

    # Act
    result = check_ffmpeg()

    # Assert
    assert result.status is Status.FAIL
