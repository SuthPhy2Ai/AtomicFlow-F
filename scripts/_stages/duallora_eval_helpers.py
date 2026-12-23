#!/usr/bin/env python3
"""Official `Matbench Discovery v1.3.1` Pure-Student (`0` FIRE) WBM Evaluator for `V3.6-DualLoRA-6L` (`~58.1M < 62.44M` Teacher).

Loads:
  1. The SINGLE shared frozen `40.03M` `6L` base trunk (`120` tensors) ONCE from `checkpoints/base_trunk_6l.pt`;
  2. Compact `V3.6 Macro-LoRA` (`~7.6M` floats, `120/120` `w_base` pointers sharing `base_trunk_tensors`);
  3. Compact `V3.6 Micro-LoRA` (`10.44M` floats, `120/120` `w_base` pointers sharing the EXACT SAME `base_trunk_tensors`);
  4. Executes `Macro (K=2)` and `Micro (K=2)` each under `torch.nn.utils.parametrize.cached()` with **`0` Teacher FIRE steps**,
     strictly verifying `physical_dedup_float_params < 62,440,000` (`62.44M` Prophet Teacher)!
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn.utils.parametrize as parametrize

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "scripts" / "_stages") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "_stages"))

from prophet_flow.models.mcsd_flow_backbone import DEFAULT_PROPHET_CKPT, ProphetFlowModel
from prophet_flow.models.v35_blocklora_micro import (
    V35BlockLoRARankConfig,
    verify_compact_blocklora_checkpoint_dict,
)
from prophet_flow.models.v36_duallora_cascade import (
    build_v36_blocklora_macro_model,
    build_v36_blocklora_micro_model,
    count_v36_duallora_unique_parameters,
    extract_v27_base_trunk_tensors,
    rebind_blocklora_base_dict,
)

mod22 = importlib.import_module("cascade_eval_helpers")


class V36DualLoRACascadeRelaxer(mod22.V30CascadePureStudentRelaxer):
    """100% Pure-Student (`0` FIRE) Cascade Relaxer backed by `V3.6-DualLoRA-6L` (`~58.1M < 62.44M` Teacher)."""

    teacher_fire_steps: int = 0

    def __init__(
        self,
        base_trunk_tensors: Mapping[str, torch.Tensor],
        o3_specs: Mapping[str, Sequence[Tuple[int, int, Tuple[int, int]]]],
        macro_model: ProphetFlowModel,
        micro_model: Any,
        macro_steps: int = 2,
        micro_steps: int = 2,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
        param_summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            macro_model=macro_model,
            micro_model=micro_model,
            macro_steps=macro_steps,
            micro_steps=micro_steps,
            device=device,
            dtype=dtype,
        )
        self.base_trunk_tensors: Dict[str, torch.Tensor] = {
            k: t.detach().to(device=self.device) for k, t in base_trunk_tensors.items()
        }
        for t in self.base_trunk_tensors.values():
            t.requires_grad_(False)
        self.o3_specs = dict(o3_specs)

        rebind_blocklora_base_dict(self.macro_model, self.base_trunk_tensors)
        rebind_blocklora_base_dict(self.micro_model, self.base_trunk_tensors)
        self.param_summary = count_v36_duallora_unique_parameters(
            base_trunk_tensors=self.base_trunk_tensors,
            macro_model=self.macro_model,
            micro_model=self.micro_model,
        )
        if param_summary:
            self.param_summary.update({k: v for k, v in param_summary.items() if k not in self.param_summary})

    @classmethod
    def from_checkpoints(
        cls,
        macro_ckpt_path: Optional[Union[str, Path]],
        micro_ckpt_path: Union[str, Path],
        prophet_base_ckpt: Union[str, Path] = DEFAULT_PROPHET_CKPT,
        macro_steps: Optional[int] = None,
        micro_steps: Optional[int] = None,
        device: Optional[Union[str, torch.device]] = None,
        use_ema: bool = True,
        micro_state_key: str = "auto",
        base_trunk_ckpt_path: Optional[Union[str, Path]] = None,
    ) -> "V36DualLoRACascadeRelaxer":
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dev_obj = torch.device(device)
        if dev_obj.type == "cuda" and dev_obj.index is not None and torch.cuda.is_available():
            torch.cuda.set_device(dev_obj)
        use_kernel = dev_obj.type == "cuda" and torch.cuda.is_available()

        mic_payload = torch.load(micro_ckpt_path, map_location="cpu", weights_only=False)
        mic_cfg = mic_payload.get("config", {}) if isinstance(mic_payload, dict) else {}
        eff_macro_ckpt, eff_macro_steps, eff_micro_steps = mod22.resolve_v30_cascade_metadata(
            mic_cfg=mic_cfg,
            cli_macro_ckpt=macro_ckpt_path,
            cli_macro_steps=macro_steps,
            cli_micro_steps=micro_steps,
            warn=True,
        )
        if not eff_macro_ckpt.is_file():
            raise FileNotFoundError(f"V3.6 Macro-LoRA checkpoint not found: {eff_macro_ckpt}")

        mac_payload = torch.load(eff_macro_ckpt, map_location="cpu", weights_only=False)
        mac_cfg = mac_payload.get("config", {}) if isinstance(mac_payload, dict) else {}

        resolved_base_trunk = (
            str(base_trunk_ckpt_path)
            if base_trunk_ckpt_path is not None
            else str(
                mic_cfg.get("base_trunk_checkpoint")
                or mac_cfg.get("base_trunk_checkpoint")
                or "checkpoints/base_trunk_6l.pt"
            )
        )
        if not Path(resolved_base_trunk).is_file():
            raise FileNotFoundError(f"Shared base trunk checkpoint not found: {resolved_base_trunk}")

        micro_rank_cfg = V35BlockLoRARankConfig.from_dict(
            mic_cfg.get("rank_config")
            or (mic_payload.get("full_config", {}).get("model", {}).get("rank_config") if isinstance(mic_payload, dict) else None)
        )
        macro_rank_cfg = V35BlockLoRARankConfig.from_dict(
            mac_cfg.get("rank_config")
            or mic_cfg.get("macro_rank_config")
            or (mac_payload.get("full_config", {}).get("model", {}).get("rank_config") if isinstance(mac_payload, dict) else None)
        )

        base_trunk_tensors, v27_non_trunk_sd, o3_specs = extract_v27_base_trunk_tensors(
            v27_ckpt_path=resolved_base_trunk,
            prophet_ckpt_path=prophet_base_ckpt,
            n_layers=int(mac_cfg.get("n_layers", mic_cfg.get("n_layers", 6))),
            cond_dim=int(mac_cfg.get("cond_dim", mic_cfg.get("cond_dim", 256))),
            min_2d_numel=int(min(macro_rank_cfg.min_2d_numel, micro_rank_cfg.min_2d_numel)),
            use_kernel=use_kernel,
            device=dev_obj,
        )

        mac_sd = (
            (mac_payload.get("ema_state_dict") if use_ema else None)
            or mac_payload.get("model_state_dict")
            or mac_payload
            if isinstance(mac_payload, dict)
            else mac_payload
        )
        verify_compact_blocklora_checkpoint_dict(mac_sd, max_micro_unique_params=12_000_000)

        macro_model, _ = build_v36_blocklora_macro_model(
            base_trunk_tensors=base_trunk_tensors,
            o3_specs=o3_specs,
            prophet_ckpt_path=prophet_base_ckpt,
            macro_rank_cfg=macro_rank_cfg,
            compact_init_sd=mac_sd,
            n_layers=int(mac_cfg.get("n_layers", 6)),
            cond_dim=int(mac_cfg.get("cond_dim", 256)),
            enable_edge_spring=bool(mac_cfg.get("enable_edge_spring", True)),
            edge_spring_cutoff=float(mac_cfg.get("edge_spring_cutoff", 4.5)),
            edge_spring_hidden_dim=int(mac_cfg.get("edge_spring_hidden_dim", 128)),
            enable_wyckoff_seed=bool(mac_cfg.get("enable_wyckoff_seed", False)),
            fp32_sh_and_step=bool(mac_cfg.get("fp32_sh_and_step", False)),
            use_kernel=use_kernel,
            device=dev_obj,
        )
        macro_model.eval()
        macro_model.requires_grad_(False)

        mic_sd, resolved_state_key = mod22._resolve_micro_state_dict(
            mic_payload, use_ema=use_ema, micro_state_key=micro_state_key
        )
        verify_compact_blocklora_checkpoint_dict(mic_sd, max_micro_unique_params=14_000_000)

        micro_model, p_summary = build_v36_blocklora_micro_model(
            base_trunk_tensors=base_trunk_tensors,
            o3_specs=o3_specs,
            macro_model=macro_model,
            prophet_ckpt_path=prophet_base_ckpt,
            micro_rank_cfg=micro_rank_cfg,
            compact_init_sd=mic_sd,
            n_layers=int(mic_cfg.get("n_layers", 6)),
            cond_dim=int(mic_cfg.get("cond_dim", 256)),
            max_disp_A=float(mic_cfg.get("max_disp_A", 0.50)),
            max_strain=float(mic_cfg.get("max_strain", 0.10)),
            enable_edge_spring=bool(mic_cfg.get("enable_edge_spring", True)),
            edge_spring_cutoff=float(mic_cfg.get("edge_spring_cutoff", 4.5)),
            edge_spring_hidden_dim=int(mic_cfg.get("edge_spring_hidden_dim", 128)),
            enable_secant_memory=bool(mic_cfg.get("enable_secant_memory", True)),
            use_kernel=use_kernel,
            device=dev_obj,
            max_total_cascade_params=62_440_000,
        )
        micro_model.eval()
        micro_model.requires_grad_(False)

        inst = cls(
            base_trunk_tensors=base_trunk_tensors,
            o3_specs=o3_specs,
            macro_model=macro_model,
            micro_model=micro_model,
            macro_steps=eff_macro_steps,
            micro_steps=eff_micro_steps,
            device=dev_obj,
            param_summary=p_summary,
        )
        inst.v27_non_trunk_sd = v27_non_trunk_sd
        inst.base_trunk_checkpoint_resolved = resolved_base_trunk
        inst.macro_checkpoint_resolved = str(eff_macro_ckpt)
        inst.micro_state_key_resolved = resolved_state_key
        return inst

    @torch.no_grad()
    def relax_batch(
        self,
        species: torch.Tensor,
        frac_coords: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
    ) -> Dict[str, Any]:
        """Runs pure-student `Macro-LoRA (K=2) -> Micro-LoRA (K=2)` with `parametrize.cached()` on BOTH (`0` FIRE!)."""
        assert self.teacher_fire_steps == 0, f"PURE-STUDENT VIOLATION: teacher_fire_steps={self.teacher_fire_steps}"
        if self.device.type == "cuda" and self.device.index is not None:
            torch.cuda.set_device(self.device.index)

        sp = species.to(device=self.device, dtype=torch.long)
        fc = frac_coords.to(device=self.device, dtype=self.dtype)
        cl = cell.to(device=self.device, dtype=self.dtype)
        bt = batch.to(device=self.device, dtype=torch.long)
        B = int(cl.shape[0])

        if self.macro_steps > 0:
            with parametrize.cached():
                for k_m in range(self.macro_steps):
                    lam_m = 1.0 / float(self.macro_steps - k_m)
                    out_m = self.macro_model(
                        species=sp, frac_coords=fc, cell=cl, batch=bt, lam=lam_m, return_hidden=False
                    )
                    fc = out_m["frac_next"]
                    cl = out_m["cell_next"]

        fc_after_macro = fc.clone()
        cl_after_macro = cl.clone()

        aux_e = torch.zeros((B,), dtype=self.dtype, device=self.device)
        if self.micro_steps > 0:
            sec_u: Optional[Dict[str, torch.Tensor]] = None
            with parametrize.cached():
                for k_u in range(self.micro_steps):
                    lam_u = 1.0 / float(self.micro_steps - k_u)
                    out_u = self.micro_model(
                        species=sp,
                        frac_coords=fc,
                        cell=cl,
                        batch=bt,
                        lam=lam_u,
                        return_hidden=False,
                        secant_state=sec_u,
                    )
                    fc = out_u["frac_next"]
                    cl = out_u["cell_next"]
                    sec_u = out_u.get("secant_state", None)
                    if "aux_energy_per_atom" in out_u:
                        aux_e = out_u["aux_energy_per_atom"]

        assert self.teacher_fire_steps == 0
        return {
            "frac_macro": fc_after_macro,
            "cell_macro": cl_after_macro,
            "frac_relaxed": fc,
            "cell_relaxed": cl,
            "aux_energy_per_atom": aux_e,
            "teacher_fire_steps": 0,
        }


def main(argv: Optional[Sequence[str]] = None) -> None:
    mod22.V30CascadePureStudentRelaxer = V36DualLoRACascadeRelaxer
    args = mod22.parse_args(argv)
    if int(args.teacher_fire_steps) != 0:
        raise ValueError(f"PURE-STUDENT VIOLATION: teacher_fire_steps must be 0, got {args.teacher_fire_steps}!")
    if args.merge_shards:
        mod22.merge_v30_shards_and_score(args)
    else:
        dev_arg = torch.device(args.device)
        if dev_arg.type == "cuda" and dev_arg.index is not None and torch.cuda.is_available():
            torch.cuda.set_device(dev_arg)
        mod22.run_v30_shard(args)
        if not args.no_merge_shards and int(args.num_shards) == 1:
            mod22.merge_v30_shards_and_score(args)

    out_dir = Path(args.output_dir)
    mic_payload = torch.load(args.micro_checkpoint, map_location="cpu", weights_only=False)
    mic_cfg = mic_payload.get("config", {}) if isinstance(mic_payload, dict) else {}
    param_audit = {
        "architecture": mic_cfg.get("architecture", "V36DualLoRAMicroRefiner"),
        "macro_rank_config": mic_cfg.get("macro_rank_config"),
        "micro_rank_config": mic_cfg.get("rank_config"),
        "shared_base_trunk_params": mic_cfg.get("shared_base_trunk_params"),
        "macro_unique_params": mic_cfg.get("macro_unique_params"),
        "micro_unique_params": mic_cfg.get("micro_unique_params"),
        "total_unique_cascade_params": mic_cfg.get("total_unique_cascade_params"),
        "teacher_fire_steps": 0,
    }
    for fname in ("official_matbench_leaderboard_metrics.json", "summary.json"):
        fp = out_dir / fname
        if fp.is_file():
            obj = json.loads(fp.read_text(encoding="utf-8"))
            obj["v36_duallora_param_audit"] = param_audit
            fp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
