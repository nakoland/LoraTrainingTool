# 마스크 밖 원본 유지의 '원본 예측에서 캡션 빼기' (2026-12-04)
# 마스크 밖(칠한 곳)은 LoRA 를 끈 원본 예측을 목표로 하는데, 그 예측에 'mosaic censoring' 같은 캡션이 들어가면 원본 모델도
# 모자이크 쪽으로 그린다. 원본 예측을 구할 때만 캡션에서 정한 태그를 뺀다. 학습 순전파의 캡션은 그대로다.
#
#   --masked_prior_drop               켬 (masked_prior_weight > 0 일 때만)
#   --masked_prior_drop_tags "a, b"   뺄 태그(쉼표로 여럿, 태그 전체가 같아야 함, 대소문자·밑줄 무시)
#
# TE 출력 캐시 + DiT 만 학습이 필요하다(배치의 캡션이 캐시 후보 그대로라야 미리 인코딩한 것을 찾는다). 뺀 캡션의 인코딩은
# TE 캐시 직후에 만들어 .prior_cache/<출력 이름>.pt 에 기억한다.
# 캡션 함수는 UI 서버(moss_ui.analyze)도 쓰므로 이 파일 맨 위에서 torch 를 가져오지 않는다.
import os

import moss_dop

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_ROOT = os.path.join(HERE, ".prior_cache")
DEFAULT_TAGS = "mosaic censoring, censored"


def add_arguments(parser):
    parser.add_argument("--masked_prior_drop", action="store_true",
                        help="마스크 밖 원본 유지의 원본 예측을 구할 때 캡션에서 정한 태그를 뺀다(TE 캐시 필요)")
    parser.add_argument("--masked_prior_drop_tags", type=str, default=DEFAULT_TAGS,
                        help=f"원본 예측에서 뺄 태그(쉼표로 여럿, 기본 '{DEFAULT_TAGS}')")


# ── 캡션 (UI 서버와 공통) ──
def _norm(tag):
    return " ".join(str(tag).replace("_", " ").split()).lower()


def drop_set(tags):
    """"a, b" → 비교용 태그 모음. 키가 없으면(None) 기본값, 빈 글이면 빈 모음."""
    return {_norm(t) for t in str(DEFAULT_TAGS if tags is None else tags).split(",") if t.strip()}


def strip_caption(caption, drop):
    """태그 전체가 drop 에 든 것을 뺀 캡션. 뺄 것이 없으면 None."""
    out, hit = [], False
    for line in str(caption or "").split("\n"):  # 태그 줄 끝의 태그가 아래 문장과 한 덩어리가 되지 않게 줄마다 본다
        parts = line.split(",")
        kept = [p.strip() for p in parts if _norm(p) not in drop]
        if len(kept) < len(parts):
            hit = True
            line = ", ".join(p for p in kept if p)
            if not line:
                continue
        out.append(line)
    return "\n".join(out) if hit else None


# ── 학습 ──
def enabled(args):
    return (bool(getattr(args, "masked_prior_drop", False)) and not getattr(args, "slider", False)
            and float(getattr(args, "masked_prior_weight", 0.0) or 0.0) > 0)


def prepare_args(args):
    if not getattr(args, "masked_prior_drop", False):
        return
    if not enabled(args):
        print("masked prior drop: 마스크 밖 원본 유지가 꺼져 있어 쓰지 않습니다", flush=True)
        args.masked_prior_drop = False
        return
    if not drop_set(args.masked_prior_drop_tags):
        print("masked prior drop: 뺄 태그가 비어 있어 쓰지 않습니다", flush=True)
        args.masked_prior_drop = False
        return
    if not args.cache_text_encoder_outputs and not getattr(args, "cache_text_encoder_outputs_to_disk", False):
        raise SystemExit("masked prior drop: TE 출력 캐시(cache_text_encoder_outputs)가 필요합니다")
    if not args.network_train_unet_only:
        raise SystemExit("masked prior drop: 'DiT 만 학습'(network_train_unet_only)이 필요합니다")


def prepare_cond(args, accelerator, text_encoders, dataset):
    """({캐시 캡션: 태그를 뺀 캡션의 인코딩 [L, C]}, 빈 캡션의 토큰 수). 뺄 캡션이 없으면 ({}, 0)."""
    drop = drop_set(args.masked_prior_drop_tags)
    need, images, hit = {}, 0, 0
    for ds in dataset.datasets:
        d = getattr(ds, "dreambooth_dataset_delegate", ds)
        for info in d.image_data.values():
            images += 1
            got = False
            for c in d.process_caption_candidates_for_cache(d.image_to_subset[info.image_key], info.caption):
                s = strip_caption(c, drop)
                if s is not None:
                    need[c] = s
                    got = True
            hit += got
    if not need:
        print(f"masked prior drop: 그림 {images}장의 캡션에 뺄 태그({args.masked_prior_drop_tags})가 없습니다", flush=True)
        return {}, 0
    path = os.path.join(CACHE_ROOT, f"{args.output_name or 'default'}.pt")
    store = moss_dop.encode_cached(args, accelerator, text_encoders, set(need.values()) | {""}, path, "masked prior drop")
    ex_c, ex_s = next(iter(need.items()))
    print(f"masked prior drop: 원본 예측에서 태그를 빼는 그림 {hit}/{images}장. 예: '{ex_c[:120]}' → '{ex_s[:120]}'", flush=True)
    return {c: store[s] for c, s in need.items()}, int(store[""].shape[0])


def replace_embeds(embeds, mask, captions, cond, empty_len):
    """학습 순전파의 [B, L, C]·[B, L] 에서 뺄 태그가 있는 줄만 바꾼 사본. 바꿀 줄이 없으면 그대로 돌려준다.
    길이 L 은 되도록 유지한다(compile 모양). 캡션 드롭아웃으로 빈 캡션이 된 줄은 그대로 둔다."""
    rows = []
    for i, c in enumerate(captions):
        new = cond.get(c)
        if new is not None and int(mask[i].sum().item()) > empty_len:
            rows.append((i, new))
    if not rows:
        return embeds, mask
    length = max([embeds.shape[1]] + [e.shape[0] for _, e in rows])
    out = embeds.new_zeros((embeds.shape[0], length, embeds.shape[2]))
    out_mask = mask.new_zeros((mask.shape[0], length))
    out[:, :embeds.shape[1]] = embeds.detach()
    out_mask[:, :mask.shape[1]] = mask
    for i, new in rows:
        out[i] = 0
        out_mask[i] = 0
        out[i, :new.shape[0]] = new.to(out.device, dtype=out.dtype)
        out_mask[i, :new.shape[0]] = 1
    return out, out_mask
