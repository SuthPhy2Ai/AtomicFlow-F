#!/usr/bin/env bash
# End-to-End Reproducible Training Launcher for AtomicFlow-F (Standard V5.3c).
#
# Runs the complete progressive decoupled training cascade:
#   Stage L0  : Closed-form Seq-ASVD-RRR 10L PES calibration (0 SGD steps)
#   Stage L1a : 5-point supercell anharmonic FC2+FC3+FC4 + anti-overbinding PES healing (10,000 steps)
#   Stage L1b : Low-LR anharmonic PES continuation (12,000 steps)
#   Stage L1c : Terminal cosine PES polish & permanent 0-ULP SHA-256 lock (12,000 steps)
#   Stage L2  : Zero-Teacher fixed-geometry energy readout audit
#   Stage L3  : Macro Quotient-Manifold Flow LoRA (K=2, 6,000 steps, 10L PES frozen 0-ULP)
#   Stage L4  : SPD Riemannian Micro Flow LoRA (K=3 unroll, 10,000 steps) + K=2 vs K=3 tournament & Vault export
#
# Usage:
#   # Quick 4-step end-to-end smoke test (verifies all stages & ZeroTeacherFirewall)
#   SMOKE=1 NGPU=2 bash scripts/train_atomicflow_f.sh
#
#   # Full production run (default: 2 GPUs, all stages)
#   NGPU=2 bash scripts/train_atomicflow_f.sh
#
#   # Run a single stage only (e.g. L1c, L3, or L4)
#   STAGES="L3 L4" NGPU=2 bash scripts/train_atomicflow_f.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
TORCHRUN="${TORCHRUN:-torchrun}"
NGPU="${NGPU:-2}"
SMOKE="${SMOKE:-0}"
STAGES="${STAGES:-L0 L1a L1b L1c L2 L3 L4}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/data_store/runs_atomicflow_f}"
VAULT_DIR="${VAULT_DIR:-${ROOT}/checkpoints/atomicflow_f_vault}"
WARMSTART_DIR="${WARMSTART_DIR:-${ROOT}/checkpoints/warmstart}"
WARMSTART_BUNDLE="${WARMSTART_BUNDLE:-${WARMSTART_DIR}/prior_autonomous_bundle.pt}"
PROPHET_CKPT="${PROPHET_CKPT:-${ROOT}/checkpoints/prophet-oame-mbd.pt}"

export PROPHET_FLOW_ROOT="${ROOT}"
export PYTHONPATH="${ROOT}:${ROOT}/scripts:${ROOT}/scripts/_stages:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NVIDIA_TF32_OVERRIDE=0
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0

mkdir -p "${OUT_ROOT}" "${VAULT_DIR}"
cd "${ROOT}"

has_stage() { [[ " ${STAGES} " == *" $1 "* ]]; }

STEP_ARG_L1a=""
STEP_ARG_L1b=""
STEP_ARG_L1c=""
STEP_ARG_L3=""
STEP_ARG_L4=""
L2_EXTRA_ARGS=""
if [[ "${SMOKE}" == "1" ]]; then
  STEP_ARG_L1a="--max-steps 4"
  STEP_ARG_L1b="--max-steps 4"
  STEP_ARG_L1c="--max-steps 4"
  STEP_ARG_L3="--max-steps 4"
  STEP_ARG_L4="--max-steps 4"
  L2_EXTRA_ARGS="--allow-gate-fail"
  OUT_ROOT="${OUT_ROOT}_smoke"
  VAULT_DIR="${VAULT_DIR}_smoke"
  mkdir -p "${OUT_ROOT}" "${VAULT_DIR}"
fi

if has_stage L0; then
  echo "=== [Stage L0] Closed-Form Seq-ASVD-RRR 10L PES Calibration ==="
  "${PYTHON}" scripts/calibrate_asvd_trunk.py \
    --mode l0_calibrate \
    --prophet-checkpoint "${PROPHET_CKPT}" \
    --output-dir "${OUT_ROOT}/L0_seq_asvd_calib"
fi

if has_stage L1a; then
  echo "=== [Stage L1a] 5-Point Supercell Anharmonic PES Healing (10k steps) ==="
  "${TORCHRUN}" --nproc_per_node="${NGPU}" --master_port=29611 \
    scripts/train_cascade.py \
    --stage l1_v53_5pt_anharmonic_pes \
    --config configs/stage_l1a_pes.yaml \
    --l1-warmstart-ckpt "${OUT_ROOT}/L0_seq_asvd_calib/l0_seq_asvd_10l_init.pt" \
    --output-dir "${OUT_ROOT}/L1a_pes_10k" \
    ${STEP_ARG_L1a}
fi

if has_stage L1b; then
  echo "=== [Stage L1b] Low-LR Anharmonic PES Continuation (12k steps) ==="
  "${TORCHRUN}" --nproc_per_node="${NGPU}" --master_port=29612 \
    scripts/train_cascade.py \
    --stage l1_v53_5pt_anharmonic_pes \
    --config configs/stage_l1b_pes.yaml \
    --l1-warmstart-ckpt "${OUT_ROOT}/L1a_pes_10k/l1_healed_10l_pes.pt" \
    --output-dir "${OUT_ROOT}/L1b_pes_12k" \
    ${STEP_ARG_L1b}
fi

if has_stage L1c; then
  echo "=== [Stage L1c] Terminal Cosine PES Polish & 0-ULP Lock (12k steps) ==="
  "${TORCHRUN}" --nproc_per_node="${NGPU}" --master_port=29613 \
    scripts/train_cascade.py \
    --stage l1_v53_5pt_anharmonic_pes \
    --config configs/stage_l1c_pes.yaml \
    --l1-warmstart-ckpt "${OUT_ROOT}/L1b_pes_12k/l1_healed_10l_pes.pt" \
    --output-dir "${OUT_ROOT}/L1c_pes_12k" \
    ${STEP_ARG_L1c}
fi

L1C_CKPT="${L1C_CKPT:-${OUT_ROOT}/L1c_pes_12k/l1_healed_10l_pes.pt}"

if has_stage L2; then
  echo "=== [Stage L2] Zero-Teacher Fixed-Geometry Energy Readout Audit ==="
  "${PYTHON}" scripts/calibrate_asvd_trunk.py \
    --mode l2_fixed_geo_audit \
    --prophet-checkpoint "${PROPHET_CKPT}" \
    --v27-base-checkpoint "${WARMSTART_DIR}/base_trunk.pt" \
    --v36-macro-checkpoint "${WARMSTART_DIR}/macro_lora.pt" \
    --v41-micro-checkpoint "${WARMSTART_DIR}/micro_riemannian.pt" \
    --l1-healed-pes-ckpt "${L1C_CKPT}" \
    --output-dir "${OUT_ROOT}/L2_readout_audit" \
    ${L2_EXTRA_ARGS}
fi

if has_stage L3; then
  echo "=== [Stage L3] Macro Quotient-Manifold Flow LoRA (K=2, 6k steps, 10L PES Frozen 0-ULP) ==="
  "${TORCHRUN}" --nproc_per_node="${NGPU}" --master_port=29614 \
    scripts/train_cascade.py \
    --stage l3_v53_macro_heal \
    --config configs/stage_l3_l4_flow.yaml \
    --l1-healed-pes-ckpt "${L1C_CKPT}" \
    --v52-warmstart-bundle "${WARMSTART_BUNDLE}" \
    --output-dir "${OUT_ROOT}/L3_macro_flow_6k" \
    ${STEP_ARG_L3}
fi

L3_CKPT="${L3_CKPT:-${OUT_ROOT}/L3_macro_flow_6k/l3_healed_macro_cascade.pt}"

if has_stage L4; then
  echo "=== [Stage L4] SPD Riemannian Micro Flow LoRA (K=3, 10k steps) + Tournament & Vault Export ==="
  "${TORCHRUN}" --nproc_per_node="${NGPU}" --master_port=29615 \
    scripts/train_cascade.py \
    --stage l4_v53_micro_k3_riemannian \
    --config configs/stage_l3_l4_flow.yaml \
    --l1-healed-pes-ckpt "${L1C_CKPT}" \
    --l3-macro-ckpt "${L3_CKPT}" \
    --v52-warmstart-bundle "${WARMSTART_BUNDLE}" \
    --vault-dir "${VAULT_DIR}" \
    --output-dir "${OUT_ROOT}/L4_micro_k3_10k" \
    ${STEP_ARG_L4}
fi

echo "=== AtomicFlow-F training stages (${STAGES}) completed cleanly -> ${VAULT_DIR} ==="
