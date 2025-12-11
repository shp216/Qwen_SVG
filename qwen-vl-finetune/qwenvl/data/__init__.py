import re

# Define placeholders for dataset paths
CAMBRIAN_737K = {
    "annotation_path": "PATH_TO_CAMBRIAN_737K_ANNOTATION",
    "data_path": "",
}

CAMBRIAN_737K_PACK = {
    "annotation_path": f"PATH_TO_CAMBRIAN_737K_ANNOTATION_PACKED",
    "data_path": f"",
}

MP_DOC = {
    "annotation_path": "PATH_TO_MP_DOC_ANNOTATION",
    "data_path": "PATH_TO_MP_DOC_DATA",
}

CLEVR_MC = {
    "annotation_path": "PATH_TO_CLEVR_MC_ANNOTATION",
    "data_path": "PATH_TO_CLEVR_MC_DATA",
}

VIDEOCHATGPT = {
    "annotation_path": "PATH_TO_VIDEOCHATGPT_ANNOTATION",
    "data_path": "PATH_TO_VIDEOCHATGPT_DATA",
}

# 🔹 여기 추가: demo/single_images.json용
DEMO_SINGLE_IMAGES = {
    # 프로젝트 루트 기준 경로 (train 스크립트를 어디서 실행하는지에 따라 다르지만 보통 루트에서 실행)
    "annotation_path": "demo/single_svgs.json",
    # image 경로가 "demo/images/xxx.png" 이니까, base_path를 qwen-vl-finetune으로 잡아서
    # base_path / "demo/images/xxx.png" -> qwen-vl-finetune/demo/images/xxx.png
    "data_path": ".",
}

MMSVG_ILLUSTRATION = {
    # 프로젝트 루트 기준 경로 (train 스크립트를 어디서 실행하는지에 따라 다르지만 보통 루트에서 실행)
    "annotation_path": "train_data_MMSVG_Illustration/MMSVG_Illustration.json",
    "data_path": ".",
}


data_dict = {
    "cambrian_737k": CAMBRIAN_737K,
    "cambrian_737k_pack": CAMBRIAN_737K_PACK,
    "mp_doc": MP_DOC,
    "clevr_mc": CLEVR_MC,
    "videochatgpt": VIDEOCHATGPT,
    # 🔹 여기도 추가
    "demo_single_images": DEMO_SINGLE_IMAGES,
    "mmsvg_illustration": MMSVG_ILLUSTRATION,
}


def parse_sampling_rate(dataset_name):
    match = re.search(r"%(\d+)$", dataset_name)
    if match:
        return int(match.group(1)) / 100.0
    return 1.0


def data_list(dataset_names):
    config_list = []
    for dataset_name in dataset_names:
        sampling_rate = parse_sampling_rate(dataset_name)
        dataset_name = re.sub(r"%(\d+)$", "", dataset_name)
        if dataset_name in data_dict.keys():
            config = data_dict[dataset_name].copy()
            config["sampling_rate"] = sampling_rate
            config_list.append(config)
        else:
            raise ValueError(f"do not find {dataset_name}")
    return config_list


if __name__ == "__main__":
    dataset_names = ["mmsvg_illustration"]
    configs = data_list(dataset_names)
    for config in configs:
        print(config)
