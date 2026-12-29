#!/usr/bin/env python3
"""Run every Phase 0 repository check.

1. Required files exist.
2. No empty, placeholder or stub documents.
3. Required document sections (title present; technical docs non-trivial length).
4. Internal relative Markdown links resolve.
5. Mermaid blocks parse (real parser via Node if available, otherwise a structural lint).
6. Configs validate (schema, rules, memory budget).
7. Calculator self-test.
8. Stale values from superseded drafts do not reappear.
9. No credentials or oversized files.
10. No document claims that training or implementation has happened.

Run from the repo root: python scripts/validation/run_all_checks.py
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

REQUIRED = """
README.md PHASE_0_STATUS.md DOCUMENTATION_INDEX.md CHANGELOG.md CONTRIBUTING.md .gitignore requirements.txt
docs/01_project_foundation/DGPT_PROJECT_OVERVIEW.md docs/01_project_foundation/DGPT_REQUIREMENTS.md
docs/01_project_foundation/DGPT_GLOSSARY.md docs/01_project_foundation/DGPT_DECISION_LOG.md
docs/01_project_foundation/DGPT_ROADMAP.md docs/01_project_foundation/PHASE_0_SCOPE.md
docs/02_research/RESEARCH_REFERENCES.md docs/02_research/NANOGPT_TECHNICAL_AUDIT.md
docs/02_research/SMOLLM2_TECHNICAL_AUDIT.md docs/02_research/INKLING2_TECHNICAL_AUDIT.md
docs/02_research/RECURRENT_TRANSFORMER_RESEARCH.md docs/02_research/ATTENTION_RESIDUALS_RESEARCH.md
docs/02_research/SCALING_LAWS_RESEARCH.md docs/02_research/HUGGIN_AND_UNIVERSAL_TRANSFORMERS.md
docs/02_research/PARCAE_RESEARCH.md docs/02_research/RESEARCH_GAPS_AND_UNVERIFIED_CLAIMS.md
docs/02_research/RESEARCH_COMPARISON_MATRIX.md
docs/03_standard_architecture/DGPT_STANDARD_ARCHITECTURE.md docs/03_standard_architecture/DGPT_STANDARD_CONFIG.md
docs/03_standard_architecture/DGPT_STANDARD_PARAMETER_BUDGET.md docs/03_standard_architecture/DGPT_STANDARD_FORWARD_PASS.md
docs/03_standard_architecture/DGPT_STANDARD_ATTENTION_DESIGN.md docs/03_standard_architecture/DGPT_STANDARD_INITIALIZATION.md
docs/03_standard_architecture/DGPT_STANDARD_INFERENCE_DESIGN.md
docs/04_loop_architecture/DGPT_LOOP_ARCHITECTURE.md docs/04_loop_architecture/DGPT_LOOP_CONFIG.md
docs/04_loop_architecture/DGPT_LOOP_PARAMETER_BUDGET.md docs/04_loop_architecture/DGPT_LOOP_FORWARD_PASS.md
docs/04_loop_architecture/DGPT_CROSS_PASS_COMMUNICATION.md docs/04_loop_architecture/DGPT_ATTENTION_RESIDUALS.md
docs/04_loop_architecture/DGPT_LOOP_STABILITY.md docs/04_loop_architecture/DGPT_LOOP_INFERENCE_DESIGN.md
docs/04_loop_architecture/DGPT_LOOP_ABLATIONS.md
docs/05_data_engineering/DATASET_SELECTION.md docs/05_data_engineering/DATA_LICENSE_AUDIT.md
docs/05_data_engineering/DATA_MIXTURE_STRATEGY.md docs/05_data_engineering/TOKENIZER_DESIGN.md
docs/05_data_engineering/DATA_PREPROCESSING.md docs/05_data_engineering/DATA_DEDUPLICATION.md
docs/05_data_engineering/DATA_QUALITY_AND_FILTERING.md docs/05_data_engineering/TRAIN_VALIDATION_SPLIT.md
docs/05_data_engineering/DATA_STORAGE_FORMAT.md docs/05_data_engineering/RUST_TOKENIZER_EVALUATION.md
research/benchmarks/tokenizer_bench/Cargo.toml research/benchmarks/tokenizer_bench/run_benchmarks.sh
docs/06_training/PRETRAINING_METHODOLOGY.md docs/06_training/TRAINING_HYPERPARAMETERS.md
docs/06_training/OPTIMIZER_AND_SCHEDULER.md docs/06_training/TOKEN_BUDGET_AND_TRAINING_STAGES.md
docs/06_training/LOSS_AND_EVALUATION.md docs/06_training/CHECKPOINT_AND_RESUME.md
docs/06_training/TRAINING_FAILURE_RECOVERY.md docs/06_training/REPRODUCIBILITY.md
docs/06_training/MIXED_PRECISION_STRATEGY.md
docs/07_infrastructure/KAGGLE_HARDWARE_AUDIT.md docs/07_infrastructure/T4_COMPATIBILITY.md
docs/07_infrastructure/GPU_MEMORY_ESTIMATES.md docs/07_infrastructure/FLOPS_AND_THROUGHPUT_ESTIMATES.md
docs/07_infrastructure/DISTRIBUTED_TRAINING.md docs/07_infrastructure/COMPUTE_BUDGET.md
docs/07_infrastructure/SESSION_INTERRUPTION_STRATEGY.md docs/07_infrastructure/STORAGE_AND_ARTIFACT_MANAGEMENT.md
docs/07_infrastructure/VS_CODE_KAGGLE_WORKFLOW.md
docs/08_evaluation/EVALUATION_FRAMEWORK.md docs/08_evaluation/BASELINE_MODELS.md docs/08_evaluation/ABLATION_STUDY_PLAN.md
docs/08_evaluation/BENCHMARK_SELECTION.md docs/08_evaluation/PARAMETER_MATCHED_COMPARISON.md
docs/08_evaluation/TRAINING_CURVES_AND_METRICS.md docs/08_evaluation/EXPERIMENT_TRACKING.md
docs/08_evaluation/STATISTICAL_RELIABILITY.md
docs/09_post_training/SFT_STRATEGY.md docs/09_post_training/CHAT_DATASET_SELECTION.md
docs/09_post_training/CHAT_TEMPLATE_SPECIFICATION.md docs/09_post_training/INSTRUCTION_TUNING.md
docs/09_post_training/CHAT_EVALUATION.md docs/09_post_training/DPO_AND_ALIGNMENT_ROADMAP.md
docs/10_implementation_blueprint/SYSTEM_DESIGN.md docs/10_implementation_blueprint/REPOSITORY_STRUCTURE.md
docs/10_implementation_blueprint/MODULE_SPECIFICATIONS.md docs/10_implementation_blueprint/MODEL_SERIALIZATION.md
docs/10_implementation_blueprint/TESTING_STRATEGY.md docs/10_implementation_blueprint/INFERENCE_AND_GENERATION.md
docs/10_implementation_blueprint/IMPLEMENTATION_MILESTONES.md docs/10_implementation_blueprint/ACCEPTANCE_CRITERIA.md
docs/10_implementation_blueprint/IMPLEMENTATION_RISKS.md
research/calculations/dgpt_calc.py research/calculations/README.md
research/calculations/outputs/calc_report.txt research/calculations/outputs/calc_results.json
configs/standard/dgpt_standard_30m.yaml configs/loop/dgpt_loop_30m.yaml configs/experiment_matrix.yaml
schemas/model_config.schema.json schemas/experiment_record.schema.json
templates/experiment_template.md templates/research_note_template.md templates/decision_record_template.md
scripts/validation/run_all_checks.py scripts/validation/validate_configs.py scripts/validation/check_secrets.py
references/bibliography.md
reports/DGPT_PHASE0_FINAL_RESEARCH_REPORT.md reports/ARCHITECTURE_COMPARISON.md
reports/COMPUTE_FEASIBILITY_REPORT.md reports/PHASE_0_APPROVAL_CHECKLIST.md reports/CONSISTENCY_AUDIT_REPORT.md
""".split()

PLACEHOLDER = re.compile(r"\b(TODO|TBD|FIXME|lorem ipsum|coming soon|placeholder text|to be written)\b", re.I)
# Values from superseded drafts that must not reappear outside CHANGELOG / consistency report / decision log history.
STALE = ["30,730,112", "262,144", "262k tokens", "global batch 256", "weight_decay: 0.1", "~11.5 GB"]
STALE_ALLOWED = {"CHANGELOG.md", "reports/CONSISTENCY_AUDIT_REPORT.md"}
CLAIMS = re.compile(r"\b(we trained|was trained on our|our trained model|achieved a validation|training completed)\b", re.I)
LINK = re.compile(r"\[[^\]]*\]\(([^)#\s]+)(?:#[^)]*)?\)")


def md_files() -> list[Path]:
    return [p for p in ROOT.rglob("*.md") if "node_modules" not in p.parts]


def check_required() -> list[str]:
    return [f"missing: {f}" for f in REQUIRED if not (ROOT / f).exists()]


def check_content() -> list[str]:
    errs = []
    for p in md_files():
        rel = p.relative_to(ROOT).as_posix()
        text = p.read_text(encoding="utf-8")
        if not text.lstrip().startswith("# "):
            errs.append(f"{rel}: no level-1 title on the first line")
        if rel.startswith("templates/"):
            continue
        words = len(text.split())
        if rel.startswith("docs/") and words < 150:
            errs.append(f"{rel}: only {words} words (stub?)")
        for m in PLACEHOLDER.finditer(text):
            errs.append(f"{rel}: placeholder marker '{m.group(0)}'")
        if rel not in STALE_ALLOWED:
            for s in STALE:
                if s in text:
                    errs.append(f"{rel}: stale value '{s}'")
        if CLAIMS.search(text):
            errs.append(f"{rel}: wording claims training happened")
    return errs


def check_links() -> list[str]:
    errs = []
    for p in md_files():
        for target in LINK.findall(p.read_text(encoding="utf-8")):
            if re.match(r"^[a-z]+:", target):
                continue
            if not (p.parent / target).resolve().exists():
                errs.append(f"{p.relative_to(ROOT).as_posix()}: broken link -> {target}")
    return errs


def check_mermaid() -> list[str]:
    files = [str(p) for p in md_files() if "```mermaid" in p.read_text(encoding="utf-8")]
    node = shutil.which("node")
    if node and (HERE / "node_modules" / "mermaid").exists():
        r = subprocess.run([node, str(HERE / "parse_mermaid.mjs"), *files], capture_output=True, text=True)
        print("  " + r.stdout.strip().replace("\n", "\n  "))
        return [] if r.returncode == 0 else ["mermaid parse failures (see above)"]
    # Fallback structural lint: known diagram keyword, balanced brackets per line.
    errs = []
    starts = ("flowchart", "graph", "sequenceDiagram", "stateDiagram", "classDiagram", "gantt", "erDiagram", "timeline")
    for f in files:
        for block in re.findall(r"```mermaid\n([\s\S]*?)```", Path(f).read_text(encoding="utf-8")):
            first = block.strip().splitlines()[0].strip()
            if not first.startswith(starts):
                errs.append(f"{f}: unknown mermaid diagram type '{first}'")
            for line in block.splitlines():
                stripped = re.sub(r'"[^"]*"', "", line)
                for a, b in ("[]", "()", "{}"):
                    if stripped.count(a) != stripped.count(b):
                        errs.append(f"{f}: unbalanced {a}{b} in: {line.strip()}")
    print("  (structural Mermaid lint; install Node deps in scripts/validation for full parsing)")
    return errs


def run(cmd: list[str]) -> list[str]:
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
    print("  " + "\n  ".join(tail))
    return [] if r.returncode == 0 else [f"{' '.join(cmd[1:])} failed"]


def main() -> int:
    py = sys.executable
    checks = [
        ("required files", check_required),
        ("document content", check_content),
        ("internal links", check_links),
        ("mermaid", check_mermaid),
        ("configs", lambda: run([py, "scripts/validation/validate_configs.py"])),
        ("calculator self-test", lambda: run([py, "research/calculations/dgpt_calc.py", "--selftest"])),
        ("secrets and sizes", lambda: run([py, "scripts/validation/check_secrets.py"])),
    ]
    total = 0
    for name, fn in checks:
        print(f"[{name}]")
        errs = fn()
        for e in errs:
            print(f"  FAIL {e}")
        print(f"  -> {'OK' if not errs else f'{len(errs)} problem(s)'}")
        total += len(errs)
    print(f"\nALL CHECKS {'PASSED' if total == 0 else f'FAILED ({total} problems)'}")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
