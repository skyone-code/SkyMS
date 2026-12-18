# RVC 推理子集（vendor）

来源：RVC-Project/Retrieval-based-Voice-Conversion-WebUI
版本：tag `2.3.260718`（MIT）

仅保留推理所需最小子集：`infer/`、`configs/`、`tools/cuda_graph.py`、`tools/file_io.py`、
`tools/progress.py`、`tools/torchgate/`、`i18n/`。训练、WebUI、UVR5、VST、实时 GUI
与预训练权重均不进入仓库；底模（hubert_base、rmvpe）由 App 运行时从云端下载到
`~/SkyMS/resources/models/RVC/pretrain`。
