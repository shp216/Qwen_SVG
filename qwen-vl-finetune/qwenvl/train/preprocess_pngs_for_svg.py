#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from PIL import Image

# inference.py의 config.yaml 기본값과 동일하게 맞춤
TARGET_IMAGE_SIZE = 448            # config.image.target_size
BACKGROUND_THRESHOLD = 240         # config.image.background_threshold
EDGE_SAMPLE_RATIO = 0.1            # config.image.edge_sample_ratio
COLOR_SIMILARITY_THRESHOLD = 30    # config.image.color_similarity_threshold
MIN_EDGE_SAMPLES = 10              # config.image.min_edge_samples


def detect_and_replace_background(image, threshold=None, edge_sample_ratio=None):
    if threshold is None:
        threshold = BACKGROUND_THRESHOLD
    if edge_sample_ratio is None:
        edge_sample_ratio = EDGE_SAMPLE_RATIO
    
    img_array = np.array(image)
    h, w = img_array.shape[:2]
    edge_pixels = []

    sample_count = max(MIN_EDGE_SAMPLES, int(min(h, w) * edge_sample_ratio))
    
    for i in range(0, w, max(1, w // sample_count)):
        edge_pixels.append(img_array[0, i])
        edge_pixels.append(img_array[h - 1, i])
    
    for i in range(0, h, max(1, h // sample_count)):
        edge_pixels.append(img_array[i, 0])
        edge_pixels.append(img_array[i, w - 1])
    
    edge_pixels = np.array(edge_pixels)
    
    if len(edge_pixels) > 0:
        mean_edge = edge_pixels.mean(axis=0)
        if np.all(mean_edge > threshold):
            return image, False
    
    if len(img_array.shape) == 3 and img_array.shape[2] >= 3:
        if img_array.shape[2] == 4:
            gray = np.mean(img_array[:, :, :3], axis=2)
        else:
            gray = np.mean(img_array, axis=2)
        
        edge_colors = []
        for i in range(w):
            edge_colors.append(tuple(img_array[0, i, :3]))
            edge_colors.append(tuple(img_array[h-1, i, :3]))
        for i in range(h):
            edge_colors.append(tuple(img_array[i, 0, :3]))
            edge_colors.append(tuple(img_array[i, w-1, :3]))
        
        color_counts = Counter(edge_colors)
        bg_color = color_counts.most_common(1)[0][0]
        
        color_diff = np.sqrt(
            np.sum(
                (img_array[:, :, :3].astype(float) - np.array(bg_color)) ** 2,
                axis=2
            )
        )
        bg_mask = color_diff < COLOR_SIMILARITY_THRESHOLD
        
        result = img_array.copy()
        if result.shape[2] == 4:
            result[bg_mask] = [255, 255, 255, 255]
        else:
            result[bg_mask] = [255, 255, 255]
        
        return Image.fromarray(result).convert('RGB'), True
    
    return image, False


def preprocess_image_for_svg(image, replace_background=True, target_size=None):
    if target_size is None:
        target_size = TARGET_IMAGE_SIZE
    
    if isinstance(image, str):
        raw_img = Image.open(image)
    else:
        raw_img = image
    
    was_modified = False
    
    if raw_img.mode == 'RGBA':
        bg = Image.new('RGBA', raw_img.size, (255, 255, 255, 255))
        img_with_bg = Image.alpha_composite(bg, raw_img).convert('RGB')
        was_modified = True
    elif raw_img.mode in ('LA', 'PA'):
        raw_img = raw_img.convert('RGBA')
        bg = Image.new('RGBA', raw_img.size, (255, 255, 255, 255))
        img_with_bg = Image.alpha_composite(bg, raw_img).convert('RGB')
        was_modified = True
    elif raw_img.mode != 'RGB':
        img_with_bg = raw_img.convert('RGB')
    else:
        img_with_bg = raw_img
    
    if replace_background:
        img_with_bg, bg_replaced = detect_and_replace_background(img_with_bg)
        was_modified = was_modified or bg_replaced
    
    img_resized = img_with_bg.resize((target_size, target_size), Image.Resampling.LANCZOS)
    
    return img_resized, was_modified


def process_one_image(args_tuple):
    """
    멀티프로세스에서 실행될 워커 함수.
    args_tuple: (img_path_str, output_dir_str, replace_background, target_size)
    """
    img_path_str, output_dir_str, replace_background, target_size = args_tuple
    img_path = Path(img_path_str)
    output_dir = Path(output_dir_str)
    out_path = output_dir / img_path.name

    try:
        img = Image.open(img_path)
        img_proc, was_modified = preprocess_image_for_svg(
            img,
            replace_background=replace_background,
            target_size=target_size,
        )
        # PNG라 quality는 큰 의미 없지만, 그대로 둠
        img_proc.save(out_path, format="PNG", quality=100)
        return img_path.name, True, was_modified, None
    except Exception as e:
        return img_path.name, False, False, str(e)


def process_folder(input_dir, output_dir, replace_background=True,
                   target_size=TARGET_IMAGE_SIZE, num_workers=None, log_every=500):
    """
    input_dir 안에 있는 모든 PNG 파일을
    멀티프로세스로 전처리하고 output_dir에 저장.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    png_files = sorted(
        list(input_dir.glob("*.png")) + list(input_dir.glob("*.PNG"))
    )

    if not png_files:
        print(f"[WARN] {input_dir} 안에서 PNG 파일을 찾지 못했어요.")
        return
    
    total = len(png_files)
    print(f"[INFO] {input_dir} 안에서 PNG {total}개 발견 → {output_dir}로 전처리 저장")

    # 기본적으로 CPU 코어 수만큼 워커 사용
    if num_workers is None or num_workers <= 0:
        try:
            num_workers = os.cpu_count() or 4
        except Exception:
            num_workers = 4

    print(f"[INFO] 멀티프로세스 워커 수: {num_workers}")

    # 워커에 넘길 인자 튜플 리스트 준비
    tasks = [
        (str(p), str(output_dir), replace_background, target_size)
        for p in png_files
    ]

    ok_count = 0
    err_count = 0

    # ProcessPoolExecutor로 병렬 처리
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(process_one_image, t): t[0] for t in tasks}
        for idx, fut in enumerate(as_completed(futures), start=1):
            name, ok, was_modified, err = fut.result()
            if ok:
                ok_count += 1
            else:
                err_count += 1
                # 에러 로그는 너무 많아지지 않게 해당 파일만 출력
                print(f"  [ERR] {name}: {err}")

            if idx % log_every == 0 or idx == total:
                print(f"  [PROGRESS] {idx}/{total} 완료 (성공: {ok_count}, 실패: {err_count})")

    print(f"[DONE] 총 {total}개 중 성공 {ok_count}개, 실패 {err_count}개")


def main():
    parser = argparse.ArgumentParser(description="Preprocess PNGs for OmniSVG-style SVG generation")
    parser.add_argument("--input_dir", type=str, required=True,
                        help="원본 PNG들이 들어있는 폴더")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="전처리된 PNG를 저장할 폴더")
    parser.add_argument("--no_replace_background", action="store_true",
                        help="배경 치환을 하지 않음 (단순 리사이즈만)")
    parser.add_argument("--target_size", type=int, default=TARGET_IMAGE_SIZE,
                        help=f"리사이즈 타겟 크기 (기본 {TARGET_IMAGE_SIZE})")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="병렬 처리에 사용할 프로세스 수 (0 또는 미지정이면 CPU 코어 수)")
    parser.add_argument("--log_every", type=int, default=500,
                        help="몇 개 처리할 때마다 진행상황 로그를 찍을지")
    
    args = parser.parse_args()
    process_folder(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        replace_background=not args.no_replace_background,
        target_size=args.target_size,
        num_workers=args.num_workers,
        log_every=args.log_every,
    )


if __name__ == "__main__":
    main()



# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# """
# 폴더 내의 모든 PNG 이미지를 OmniSVG inference.py와 동일한 방식으로 전처리해서
# 다른 폴더에 저장하는 스크립트.

# 사용 예:
#     python preprocess_pngs_for_svg.py \
#         --input_dir ./demo \
#         --output_dir ./demo_preproc \
#         --replace_background
# """

# import os
# import argparse
# import glob
# from pathlib import Path
# from collections import Counter

# import numpy as np
# from PIL import Image

# # inference.py의 config.yaml 기본값과 동일하게 맞춤
# TARGET_IMAGE_SIZE = 448            # config.image.target_size
# BACKGROUND_THRESHOLD = 240         # config.image.background_threshold
# EDGE_SAMPLE_RATIO = 0.1            # config.image.edge_sample_ratio
# COLOR_SIMILARITY_THRESHOLD = 30    # config.image.color_similarity_threshold
# MIN_EDGE_SAMPLES = 10              # config.image.min_edge_samples


# def detect_and_replace_background(image, threshold=None, edge_sample_ratio=None):
#     """
#     OmniSVG inference.py와 동일한 로직:
#     - 가장자리 픽셀로 배경색 추정
#     - 배경과 비슷한 픽셀을 흰색(255,255,255)으로 치환
#     """
#     if threshold is None:
#         threshold = BACKGROUND_THRESHOLD
#     if edge_sample_ratio is None:
#         edge_sample_ratio = EDGE_SAMPLE_RATIO
    
#     img_array = np.array(image)
    
#     # RGBA는 여기서 이미 처리된다고 가정 (preprocess_image_for_svg에서 RGB로 통일)
#     h, w = img_array.shape[:2]
#     edge_pixels = []
    
#     # 가장자리 픽셀 샘플링 개수
#     sample_count = max(MIN_EDGE_SAMPLES, int(min(h, w) * edge_sample_ratio))
    
#     # 상/하단 가장자리 샘플
#     for i in range(0, w, max(1, w // sample_count)):
#         edge_pixels.append(img_array[0, i])
#         edge_pixels.append(img_array[h - 1, i])
    
#     # 좌/우 가장자리 샘플
#     for i in range(0, h, max(1, h // sample_count)):
#         edge_pixels.append(img_array[i, 0])
#         edge_pixels.append(img_array[i, w - 1])
    
#     edge_pixels = np.array(edge_pixels)
    
#     # 테두리 평균이 이미 충분히 밝으면 (흰색에 가까우면) 수정 안 함
#     if len(edge_pixels) > 0:
#         mean_edge = edge_pixels.mean(axis=0)
#         if np.all(mean_edge > threshold):
#             return image, False
    
#     # RGB 기준으로 배경색 후보 찾기
#     if len(img_array.shape) == 3 and img_array.shape[2] >= 3:
#         if img_array.shape[2] == 4:
#             gray = np.mean(img_array[:, :, :3], axis=2)
#         else:
#             gray = np.mean(img_array, axis=2)
        
#         edge_colors = []
#         for i in range(w):
#             edge_colors.append(tuple(img_array[0, i, :3]))
#             edge_colors.append(tuple(img_array[h-1, i, :3]))
#         for i in range(h):
#             edge_colors.append(tuple(img_array[i, 0, :3]))
#             edge_colors.append(tuple(img_array[i, w-1, :3]))
        
#         color_counts = Counter(edge_colors)
#         bg_color = color_counts.most_common(1)[0][0]  # 가장 많이 등장하는 테두리 색
        
#         # 배경색과의 유클리드 거리
#         color_diff = np.sqrt(
#             np.sum(
#                 (img_array[:, :, :3].astype(float) - np.array(bg_color)) ** 2,
#                 axis=2
#             )
#         )
#         bg_mask = color_diff < COLOR_SIMILARITY_THRESHOLD
        
#         result = img_array.copy()
#         # RGB 또는 RGBA 둘 다 흰색으로 덮기
#         if result.shape[2] == 4:
#             result[bg_mask] = [255, 255, 255, 255]
#         else:
#             result[bg_mask] = [255, 255, 255]
        
#         return Image.fromarray(result).convert('RGB'), True
    
#     return image, False


# def preprocess_image_for_svg(image, replace_background=True, target_size=None):
#     """
#     OmniSVG inference.py의 preprocess_image_for_svg와 동일한 처리:
#     1) 모드 통일 (RGBA/LA/PA → RGB, 기타 → RGB)
#     2) 배경 치환 (선택)
#     3) target_size × target_size (기본 448×448)로 리사이즈
#     """
#     if target_size is None:
#         target_size = TARGET_IMAGE_SIZE
    
#     if isinstance(image, str):
#         raw_img = Image.open(image)
#     else:
#         raw_img = image
    
#     was_modified = False
    
#     # 알파 채널이 있는 경우: 흰 배경 합성 후 RGB로 변환
#     if raw_img.mode == 'RGBA':
#         bg = Image.new('RGBA', raw_img.size, (255, 255, 255, 255))
#         img_with_bg = Image.alpha_composite(bg, raw_img).convert('RGB')
#         was_modified = True
#     elif raw_img.mode == 'LA' or raw_img.mode == 'PA':
#         raw_img = raw_img.convert('RGBA')
#         bg = Image.new('RGBA', raw_img.size, (255, 255, 255, 255))
#         img_with_bg = Image.alpha_composite(bg, raw_img).convert('RGB')
#         was_modified = True
#     elif raw_img.mode != 'RGB':
#         img_with_bg = raw_img.convert('RGB')
#     else:
#         img_with_bg = raw_img
    
#     # 배경 치환
#     if replace_background:
#         img_with_bg, bg_replaced = detect_and_replace_background(img_with_bg)
#         was_modified = was_modified or bg_replaced
    
#     # 리사이즈
#     img_resized = img_with_bg.resize((target_size, target_size), Image.Resampling.LANCZOS)
    
#     return img_resized, was_modified


# def process_folder(input_dir, output_dir, replace_background=True, target_size=TARGET_IMAGE_SIZE):
#     """
#     input_dir 안에 있는 모든 PNG 파일을
#     OmniSVG inference와 동일한 방식으로 전처리하고
#     output_dir에 같은 파일명으로 저장.
#     """
#     input_dir = Path(input_dir)
#     output_dir = Path(output_dir)
#     output_dir.mkdir(parents=True, exist_ok=True)
    
#     # *.png, *.PNG 모두 처리
#     png_files = sorted(
#         list(input_dir.glob("*.png")) + list(input_dir.glob("*.PNG"))
#     )
    
#     if not png_files:
#         print(f"[WARN] {input_dir} 안에서 PNG 파일을 찾지 못했어요.")
#         return
    
#     print(f"[INFO] {input_dir} 안에서 PNG {len(png_files)}개 발견 → {output_dir}로 전처리 저장")
    
#     for img_path in png_files:
#         try:
#             img = Image.open(img_path)
#             img_proc, was_modified = preprocess_image_for_svg(
#                 img,
#                 replace_background=replace_background,
#                 target_size=target_size,
#             )
            
#             out_path = output_dir / img_path.name
#             img_proc.save(out_path, format="PNG", quality=100)
            
#             flag = " (bg replaced)" if was_modified else ""
#             print(f"  [OK] {img_path.name} → {out_path}{flag}")
#         except Exception as e:
#             print(f"  [ERR] {img_path.name}: {e}")


# def main():
#     parser = argparse.ArgumentParser(description="Preprocess PNGs for OmniSVG-style SVG generation")
#     parser.add_argument("--input_dir", type=str, required=True,
#                         help="원본 PNG들이 들어있는 폴더")
#     parser.add_argument("--output_dir", type=str, required=True,
#                         help="전처리된 PNG를 저장할 폴더")
#     parser.add_argument("--no_replace_background", action="store_true",
#                         help="배경 치환을 하지 않음 (단순 리사이즈만)")
#     parser.add_argument("--target_size", type=int, default=TARGET_IMAGE_SIZE,
#                         help=f"리사이즈 타겟 크기 (기본 {TARGET_IMAGE_SIZE})")
    
#     args = parser.parse_args()
#     process_folder(
#         input_dir=args.input_dir,
#         output_dir=args.output_dir,
#         replace_background=not args.no_replace_background,
#         target_size=args.target_size,
#     )


# if __name__ == "__main__":
#     main()
