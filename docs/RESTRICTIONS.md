# 제한사항

| 제한 | 이유 | 위치(파일:함수·상수) | 출처(사용자/Claude) |
|------|------|------|------|
| 재계산 안 할 블록(`checkpointing_skip_blocks`)은 0~42의 정수이며 실제 블록 수를 넘을 수 없음 | MOSS DiT 블록이 42개 | `moss_checkpoint.py:skip_count`, `moss_extras.py:prepare_args`, `moss_ui.py:_analyze`, `moss_ui.html` 필드 `spin.max` | Claude, Codex |
| 학습제외 영역의 빈틈 메우기: 그림 넓이의 0.2% 이하로 갇힌 구멍과 짧은 변의 0.6% 이하 틈만 메움(더 큰 빈 곳은 배우는 곳으로 둠) | 학습제외 안에 SAM 이 남기는 작은 점·틈이 학습에 새는 것을 막되, 진짜 배울 곳이 메워지지 않게 하려고 | `moss_automask.py:HOLE_MAX`, `moss_automask.py:CLOSE_RATIO` | Claude |
| 캡션 셔플: 여러 줄 캡션에서 첫 줄의 마지막 쉼표 뒤가 문장(글자가 있고 `.` `!` `?` 등으로 끝남)이면 그 캡션은 섞지 않음 | 첫 줄부터 문장인 자연어 캡션이 쉼표마다 조각나 섞이는 것을 막으려고 | `moss_shuffle.py:split_tag_line` | Claude |
