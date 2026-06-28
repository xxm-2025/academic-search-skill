"""下载学术搜索评估所需的原始数据集。

本脚本按当前评估方案下载 6 类数据源：
PASA RealScholarQuery、PASA AutoScholarQuery、Sage open-ended、ScholarGym、
AutoResearchBench Wide/Deep、LitSearch。脚本只负责把原始数据落盘到
data/raw/，不在下载阶段做抽样和格式转换；后续用 prepare_eval_dataset.py
转成统一 eval cases JSONL。

注意：PASA 是 gated Hugging Face dataset，需要先在网页接受访问条件并执行
huggingface-cli login。脚本会把下载失败原因写入 manifest，方便继续补齐。
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class DatasetSpec:
    """一个原始数据集的下载配置。

    参数:
        name: 本地目录名。
        role: 在 250 条评估集里的用途。
        target_cases: 计划抽取的样本数。
        source_type: 下载类型，支持 hf_dataset 或 git。
        repo_id: Hugging Face repo ID 或 GitHub URL。
        revision: 可选版本号、branch 或 commit。
        notes: 数据集备注。
        benchmark_allow_patterns: 只下载 benchmark/query 文件时使用的 HF allow_patterns。
    返回值:
        DatasetSpec 实例。
    """

    name: str
    role: str
    target_cases: int
    source_type: str
    repo_id: str
    revision: Optional[str] = None
    notes: str = ""
    benchmark_allow_patterns: list[str] = field(default_factory=list)


@dataclass
class DownloadResult:
    """单个数据集下载结果。

    参数:
        name: 数据集本地目录名。
        repo_id: 远端 repo ID。
        output_dir: 本地输出目录。
        status: downloaded、skipped 或 failed。
        message: 成功或失败说明。
        target_cases: 计划抽样数量。
    返回值:
        DownloadResult 实例。
    """

    name: str
    repo_id: str
    output_dir: str
    status: str
    message: str
    target_cases: int
    files: list[str] = field(default_factory=list)


DATASET_SPECS: list[DatasetSpec] = [
    DatasetSpec(
        name="pasa",
        role="PASA RealScholarQuery: 50 + PASA AutoScholarQuery-hard: 50",
        target_cases=100,
        source_type="hf_dataset",
        repo_id="CarlanLark/pasa-dataset",
        notes="gated，需要先在 Hugging Face 网页接受访问条件。",
        benchmark_allow_patterns=[
            "README.md",
            "LICENSE",
            "RealScholarQuery/**",
            "AutoScholarQuery/**",
        ],
    ),
    DatasetSpec(
        name="sage",
        role="Sage open-ended: 50",
        target_cases=50,
        source_type="git",
        repo_id="https://github.com/HughieHu/Sage.git",
        notes="官方 GitHub；后续从 open-ended question 文件中抽样。",
    ),
    DatasetSpec(
        name="scholargym",
        role="ScholarGym: 50",
        target_cases=50,
        source_type="hf_dataset",
        repo_id="shenhao/ScholarGym",
        notes="Hugging Face dataset，含 2536 expert-annotated queries 和静态 corpus。",
        benchmark_allow_patterns=[
            "README.md",
            "scholargym_bench.jsonl",
        ],
    ),
    DatasetSpec(
        name="autoresearchbench",
        role="AutoResearchBench Wide/Deep: 20",
        target_cases=20,
        source_type="hf_dataset",
        repo_id="Lk123/AutoResearchBench",
        notes="HF 为 obfuscated dataset；官方代码在 CherYou/AutoResearchBench。",
        benchmark_allow_patterns=[
            "README*",
            "*.json",
            "*.jsonl",
            "**/*.json",
            "**/*.jsonl",
            "*.parquet",
            "**/*.parquet",
        ],
    ),
    DatasetSpec(
        name="autoresearchbench-code",
        role="AutoResearchBench helper code",
        target_cases=0,
        source_type="git",
        repo_id="https://github.com/CherYou/AutoResearchBench.git",
        notes="用于解密/评测/理解数据结构，不纳入抽样计数。",
    ),
    DatasetSpec(
        name="litsearch",
        role="LitSearch: 30",
        target_cases=30,
        source_type="hf_dataset",
        repo_id="princeton-nlp/LitSearch",
        notes="2024 legacy sanity set。",
        benchmark_allow_patterns=[
            "README*",
            "*.json",
            "*.jsonl",
            "**/*.json",
            "**/*.jsonl",
            "*.parquet",
            "**/*.parquet",
        ],
    ),
]


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    参数:
        无。
    返回值:
        argparse.Namespace，包含输出目录、是否覆盖、是否只打印计划。
    """

    parser = argparse.ArgumentParser(description="下载学术搜索评估原始数据集")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"), help="原始数据输出目录")
    parser.add_argument("--force", action="store_true", help="已存在目录时删除后重新下载")
    parser.add_argument("--dry-run", action="store_true", help="只打印下载计划，不实际下载")
    parser.add_argument("--benchmark-only", action="store_true", help="HF 数据集只下载 query/gold 等评估文件，跳过大 corpus")
    return parser.parse_args()


def run_command(command: list[str], cwd: Optional[Path] = None) -> subprocess.CompletedProcess[str]:
    """运行外部命令并捕获输出。

    参数:
        command: 命令及参数列表。
        cwd: 可选工作目录。
    返回值:
        subprocess.CompletedProcess，包含 stdout/stderr/returncode。
    """

    try:
        return subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=False)
    except FileNotFoundError as error:
        return subprocess.CompletedProcess(command, 127, "", str(error))


def download_hf_dataset(spec: DatasetSpec, output_dir: Path, force: bool, benchmark_only: bool) -> DownloadResult:
    """下载 Hugging Face dataset snapshot。

    参数:
        spec: 数据集配置。
        output_dir: 本地输出目录。
        force: 是否覆盖已存在目录。
    返回值:
        DownloadResult 下载结果。
    """

    if output_dir.exists() and force:
        shutil.rmtree(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        return build_result(spec, output_dir, "skipped", "目录已存在，未重复下载")

    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=spec.repo_id,
            repo_type="dataset",
            revision=spec.revision,
            local_dir=output_dir,
            local_dir_use_symlinks=False,
            allow_patterns=spec.benchmark_allow_patterns if benchmark_only and spec.benchmark_allow_patterns else None,
        )
    except Exception as error:
        return build_result(spec, output_dir, "failed", str(error))
    return build_result(spec, output_dir, "downloaded", "snapshot_download completed")


def download_git_repo(spec: DatasetSpec, output_dir: Path, force: bool) -> DownloadResult:
    """克隆 Git 仓库。

    参数:
        spec: 数据集配置。
        output_dir: 本地输出目录。
        force: 是否覆盖已存在目录。
    返回值:
        DownloadResult 下载结果。
    """

    if output_dir.exists() and force:
        shutil.rmtree(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        return build_result(spec, output_dir, "skipped", "目录已存在，未重复克隆")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    command = ["git", "clone", "--depth", "1"]
    if spec.revision:
        command.extend(["--branch", spec.revision])
    command.extend([spec.repo_id, str(output_dir)])

    completed = run_command(command)
    if completed.returncode != 0:
        return build_result(spec, output_dir, "failed", completed.stderr.strip() or completed.stdout.strip())
    return build_result(spec, output_dir, "downloaded", completed.stdout.strip() or completed.stderr.strip())


def build_result(spec: DatasetSpec, output_dir: Path, status: str, message: str) -> DownloadResult:
    """构造下载结果并记录本地文件摘要。

    参数:
        spec: 数据集配置。
        output_dir: 本地输出目录。
        status: 下载状态。
        message: 状态说明。
    返回值:
        DownloadResult 实例。
    """

    files = []
    if output_dir.exists():
        files = [str(path.relative_to(output_dir)) for path in sorted(output_dir.rglob("*")) if path.is_file()][:200]
    return DownloadResult(
        name=spec.name,
        repo_id=spec.repo_id,
        output_dir=str(output_dir),
        status=status,
        message=message,
        target_cases=spec.target_cases,
        files=files,
    )


def write_manifest(output_dir: Path, results: list[DownloadResult]) -> None:
    """写出下载 manifest。

    参数:
        output_dir: 原始数据根目录。
        results: 下载结果列表。
    返回值:
        None。
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "target_total_cases": sum(spec.target_cases for spec in DATASET_SPECS),
        "datasets": [asdict(result) for result in results],
    }
    (output_dir / "download_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    """执行数据集下载。

    参数:
        无。
    返回值:
        None。
    """

    args = parse_args()
    results: list[DownloadResult] = []

    for spec in DATASET_SPECS:
        output_dir = args.output_dir / spec.name
        if args.dry_run:
            results.append(build_result(spec, output_dir, "planned", spec.role))
            continue
        if spec.source_type == "hf_dataset":
            results.append(download_hf_dataset(spec, output_dir, force=args.force, benchmark_only=args.benchmark_only))
        elif spec.source_type == "git":
            results.append(download_git_repo(spec, output_dir, force=args.force))
        else:
            results.append(build_result(spec, output_dir, "failed", f"未知 source_type: {spec.source_type}"))

    write_manifest(args.output_dir, results)
    for result in results:
        print(f"{result.status:10s} {result.name:24s} -> {result.output_dir}")
        if result.status == "failed":
            print(f"  reason: {result.message}")


if __name__ == "__main__":
    main()
