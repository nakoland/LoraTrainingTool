"""MOSS DiT 체크포인팅 설정과 적용."""

DIT_BLOCKS = 42


def skip_count(value, blocks=DIT_BLOCKS):
    if isinstance(value, str):
        try:
            value = int(value)
        except ValueError:
            pass
    if type(value) is not int or not 0 <= value <= blocks:
        raise ValueError(f"재계산 안 할 블록 수(checkpointing_skip_blocks)는 0~{blocks} 사이의 정수여야 합니다 (입력 {value!r})")
    return value


def inactive_reason(gradient_checkpointing, unsloth):
    if unsloth:
        return "활성값 CPU 오프로드가 켜져 있어 재계산 안 할 블록 설정을 무시합니다"
    if not gradient_checkpointing:
        return "gradient checkpointing이 꺼져 있어 재계산 안 할 블록 설정을 무시합니다"
    return None


def apply_skip(args, accelerator, unet):
    count = skip_count(getattr(args, "checkpointing_skip_blocks", 0))
    if not count:
        return
    reason = inactive_reason(args.gradient_checkpointing, getattr(args, "unsloth_offload_checkpointing", False))
    if reason:
        print(f"checkpointing: {reason}", flush=True)
        return
    layers = accelerator.unwrap_model(unet).layers
    skip_count(count, len(layers))
    for i in range(count):
        layers[i].disable_gradient_checkpointing()
    print(f"checkpointing: 앞쪽 DiT 블록 {count}/{len(layers)}개는 중간값을 보관(재계산 안 함)", flush=True)


def flash_inactive_reason(cfg):
    if cfg.get("unsloth_offload_checkpointing") or cfg.get("cpu_offload_checkpointing"):
        return "CPU 오프로드가 활성화되어 있습니다"
    if not cfg.get("gradient_checkpointing"):
        return "gradient checkpointing이 꺼져 있습니다"
    if cfg.get("attn_mode", "flash") != "flash" or cfg.get("xformers"):
        return "Flash Attention 2가 꺼져 있습니다"
    if skip_count(cfg.get("checkpointing_skip_blocks", 0)) == DIT_BLOCKS:
        return "재계산할 DiT 블록이 없습니다"
    return None
