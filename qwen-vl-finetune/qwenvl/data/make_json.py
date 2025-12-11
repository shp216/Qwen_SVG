#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
from pathlib import Path

# 루트 기준 경로 (필요하면 여기만 수정)
ROOT = Path("train_data_MMSVG_Illustration")

IMG_DIR = ROOT / "imgs_preprocessed"
SVG_DIR = ROOT / "svg"
OUT_PATH = ROOT / "MMSVG_Illustration.json"

def main():
    # 파일 목록 읽기 (png 기준으로 돌고, svg 존재 여부 체크)
    png_files = sorted(IMG_DIR.glob("*.png"))
    if not png_files:
        print(f"[ERR] PNG 파일을 찾지 못했습니다: {IMG_DIR}")
        return

    print(f"[INFO] PNG 개수: {len(png_files)}")

    items = []

    # 공통 템플릿 (image, svg_file만 바꿔서 사용)
    human_value = "Generate SVG code that accurately represents this image:\n<image>"
    gpt_value = "<svg>ground truth is stored in demo/svg/1.svg</svg>"  # 학습에 안 쓰이는 placeholder

    for i, png_path in enumerate(png_files, start=1):
        stem = png_path.stem  # 예: "11553735_sop-xsmxb-hover"

        svg_path = SVG_DIR / f"{stem}.svg"
        if not svg_path.exists():
            # 혹시 svg가 없으면 스킵하거나 에러 로그
            print(f"[WARN] 대응되는 SVG 없음, 스킵: {svg_path}")
            continue

        # JSON 안에 들어갈 경로 문자열 (학습 코드 기준 상대경로)
        image_rel = f"train_data_MMSVG_Illustration/imgs_preprocessed/{stem}.png"
        svg_rel   = f"train_data_MMSVG_Illustration/svg/{stem}.svg"

        item = {
            "id": stem,
            "image": image_rel,
            "svg_file": svg_rel,
            "data_path": ".",
            "conversations": [
                {
                    "from": "human",
                    "value": human_value,
                },
                {
                    "from": "gpt",
                    "value": gpt_value,
                },
            ],
        }
        items.append(item)

        if i % 5000 == 0:
            print(f"[INFO] {i}개 처리 중...")

    print(f"[INFO] 최종 샘플 수: {len(items)}")
    print(f"[INFO] JSON 저장: {OUT_PATH}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)

    print("[DONE] single_svgs.json 생성 완료")

if __name__ == "__main__":
    main()
