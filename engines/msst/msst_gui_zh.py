import sys
import os
import logging
import traceback
import json
import subprocess
import select
import time
import psutil
import shutil
import pynvml
import platform
import copy
import re
import plistlib
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QPushButton, QLabel, QComboBox, QCheckBox,
                             QFileDialog, QTextEdit, QMessageBox, QInputDialog,
                             QHBoxLayout, QGroupBox, QFormLayout, QLineEdit,
                             QDialog, QTableWidget, QTableWidgetItem, QHeaderView,
                             QTabWidget, QScrollArea, QToolButton, QSizePolicy, QDialogButtonBox, QProgressBar,
                             QFrame, QGridLayout)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSize, QTimer, QMutex, QWaitCondition, pyqtSlot, QMetaObject, Q_ARG, QUrl, QEvent
from PyQt5.QtGui import QFont, QIcon, QColor, QTextCharFormat, QTextCursor, QPainter, QPixmap, QDesktopServices, QFontInfo, QPalette
import resources_rc
from archive import archive_folders
import tempfile

# tqdm 进度帧：'Processing audio chunks: 42%|### | 88200/1940400 [00:03<01:20, 26266.85it/s]'
TQDM_PERCENT_RE = re.compile(r"(\d{1,3})%\|")
TQDM_DETAIL_RE = re.compile(r"(\d+)/(\d+)\s*\[([0-9:]+)<([0-9:?]+),\s*([0-9.]+)\s*([kMG]?)[a-zA-Z]*/s\]")
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"
env = os.environ.copy()
logging.basicConfig(filename='msst_gui.log', level=logging.DEBUG,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

CONFIG_FILE = 'model_config_zh.json'

# 动漫底图会透过控件、把白底黑字衬得发花。默认关闭，想要原版观感改成 True。
USE_BACKGROUND_IMAGE = False

# macOS 上的界面缩放（1.0 = 800x880 原生尺寸）。嫌窗口大就调小，0.9 / 0.85 都清楚，
# 低于 0.8 文字会开始发虚。
UI_SCALE_MACOS = 0.75


def remove_screen_splash():
    # Use this code to signal the splash screen removal.
    logging.debug("Starting splash screen removal...")
    if "NUITKA_ONEFILE_PARENT" in os.environ:
        logging.debug(f"NUITKA_ONEFILE_PARENT: {os.environ['NUITKA_ONEFILE_PARENT']}")
        splash_filename = os.path.join(
            tempfile.gettempdir(),
            f"onefile_{int(os.environ['NUITKA_ONEFILE_PARENT'])}_splash_feedback.tmp"
        )
        logging.debug(f"Splash filename: {splash_filename}")
        if os.path.exists(splash_filename):
            try:
                os.unlink(splash_filename)
                logging.debug("Splash file removed successfully")
            except Exception as e:
                logging.error(f"Error removing splash file: {e}")
        else:
            logging.debug("Splash file does not exist")
    else:
        logging.debug("NUITKA_ONEFILE_PARENT not in environment variables")

    logging.debug("Splash screen removal complete")


def load_or_create_config():
    if not os.path.exists(CONFIG_FILE):
        initial_config = {
            "vocal_models": {
                "None": "禁用人声分离模块",
                "MelBandRoformer_kim.ckpt": "【推荐】SDR基本等于1297和1296但用时减半，人声和伴奏都有不错的效果",
                "BS-Roformer-Resurrection.ckpt": "【推荐】专精人声分离模型，保留更多人声与和声细节，SDR相当高（11.34）",
                "logic_roformer.pt": "【推荐】多轨分离模型，效果惊艳，可分离贝斯，鼓，钢琴，吉他，人声，其他共六轨，该模型目前来看除人声外各器乐SDR指标都是最佳。",
                "mel_band_roformer_vocals_becruily.ckpt": "使用fullness指标的专精人声分离模型，保留更多细节，效果非常好。（fullness更注重声音的饱满细节，但会引入更多噪音）",
                "BS_ResurrectioN.ckpt": "专精伴奏分离模型，对BS Roformer Resurrection Inst的微调，更高的fullness，但会漏一些器乐到人声中去，尤其是一些低沉的pad",
                "inst_v1e.ckpt": "使用fullness指标的专精伴奏分离模型，听感更接近原版伴奏。（fullness更注重声音的饱满细节，但会引入更多噪音）",
                "model_bs_roformer_ep_317_sdr_12.9755.ckpt": "注：1297的SDR稍高，但有反馈指出可能引入极高频上的噪音",
                "model_bs_roformer_ep_368_sdr_12.9628.ckpt": "1296的SDR略低，但没有极高频上的噪音",
                "big_beta5e.ckpt": "使用fullness指标的非常巨大的模型，为目前fullness得分最高的人声分离模型（fullness更注重声音的饱满细节，但会引入更多噪音）",
                "kimmel_unwa_ft2_bleedless.ckpt": "对kim模型微调的模型，为人声bleedless指标目前最高(39.30)，但SDR与fullness(15.77->16.26)都略低于原版"
            },
            "kara_models": {
                "None": "禁用和声分离模块",
                "bs_roformer_karaoke_frazer_becruily.ckpt": "【推荐】即使贴很近的和声垫音也可以处理相当一部分，总体偏保守但在辨别主唱方面相当好，但请注意它并不严格保证单一主唱。",
                "mel_band_roformer_karaoke_becruily.ckpt": "激进，能更好的区分和声和主唱，听起来更饱满，在一些歌里比Aufr33的模型表现更好，不过和其他模型一样依然不是特别能处理极端情况。",
                "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt": "激进，但性能比UVR现有模型都要好非常多，若剥残人声可考虑禁用该模块而依靠混响和声模块去和声",
                "kar_gabox.ckpt": "略微保守的和声模型，总体表现和前者很相似，比前者能接受更高的高音，没有经过太多测试不过分离效果也很不错"
            },
            "reverb_models": {
                "None": "禁用混响和声分离模块",
                "dereverb_mel_band_roformer_mono_anvuew_sdr_20.4029.ckpt": "【推荐】可以去除单声道混响，且目前SDR最高的模型，但基本无法去除和声。",
                "dereverb_room_anvuew_sdr_13.7432.ckpt": "【推荐】专精单声道房混模型，在领域内效果非常好，分离出来的干声更“实”，请注意它只接受单声道输入（不过推理会自动处理）",
                "dereverb_echo_mbr_fused_0.5_v2_0.25_big_0.25_super.ckpt": "【推荐】可以去除delay和echo的模型，在混响特别大的时候优于anvuew的两个模型",
                "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt": "之前SDR得分最高的混响模型，亦有着不错的去和声能力。",
                "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt": "比1917保守，若有剥残情况下选用",
                "deverb_bs_roformer_8_384dim_10depth.ckpt": "使用了更多数据训练的新bs模型，SDR更高，在和声分离上比mel系的要保守",
                "deverb_bs_roformer_8_256dim_8depth.ckpt": "旧的bs模型",
                "deverb_mel_band_roformer_8_256dim_6depth.ckpt": "非常激进的去混响，视曲目不同可能会把人声剥残，但更激进也在一些场合有更好的效果",
                "deverb_mel_band_roformer_8_512dim_12depth.ckpt": "比8_256_6更大的网络带来稍高的SDR的同时消耗3倍以上推理时间",
                "deverb_mel_band_roformer_ep_27_sdr_10.4567.ckpt": "最初版模型，在去混响和去和声上有不错的平衡"
            },
            "other_models": {
                "None": "禁用其他模块",
                "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt": "【降噪】使用SDR 27.9959的通常版模型",
                "denoise_mel_band_roformer_aufr33_aggr_sdr_27.9768.ckpt": "【降噪】使用SDR 27.9768的激进版模型",
                "model_bandit_plus_dnr_sdr_11.47.chpt": "【降噪】可以去除鼠标键盘生活音，一些效果音，以及音量显著低于主人声的声音，但有不小概率意外去除主人声，尤其是声音情绪波动大的情况。",
                "bleed_suppressor_v1.ckpt": "【降噪】一般用于配合fullness模型使用，抑制泄露，如果你认为噪音太多可以试试同时启用这个模型，标Bleed的是噪音。",
                "Apollo_LQ_MP3_restoration.ckpt": "【修复】用于修复mp3音质的模型，修复至44.1 kHz",
                "aspiration_mel_band_roformer_sdr_18.9845.ckpt": "【气声】用于分离各种气口的气声，例如说吸气声",
                "aspiration_mel_band_roformer_less_aggr_sdr_18.1201.ckpt": "【气声】保守一些版本的气声分离",
                "mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt": "【降噪】用于分离背景嘈杂说话声的模型，但对音质影响很大",
                "bs_roformer_male_female_by_aufr33_sdr_7.2889.ckpt": "【分离】能够分离同时讲话的男女声的模型，仅能够分离同时讲话的情况"
            },
            "config_paths": {
                "MelBandRoformer_kim.ckpt": [
                    "configs/config_vocals_mel_band_roformer_kim.yaml",
                    "configs/config_vocals_mel_band_roformer_kim-fast.yaml"
                ],
                "model_bs_roformer_ep_317_sdr_12.9755.ckpt": [
                    "configs/model_bs_roformer_ep_317_sdr_12.9755.yaml",
                    "configs/model_bs_roformer_ep_317_sdr_12.9755-fast.yaml"
                ],
                "model_bs_roformer_ep_368_sdr_12.9628.ckpt": [
                    "configs/model_bs_roformer_ep_368_sdr_12.9628.yaml",
                    "configs/model_bs_roformer_ep_368_sdr_12.9628-fast.yaml"
                ],
                "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt": [
                    "configs/config_mel_band_roformer_karaoke.yaml",
                    "configs/config_mel_band_roformer_karaoke-fast.yaml"
                ],
                "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt": [
                    "configs/dereverb_mel_band_roformer_anvuew.yaml",
                    "configs/dereverb_mel_band_roformer_anvuew-fast.yaml"
                ],
                "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt": [
                    "configs/dereverb_mel_band_roformer_anvuew.yaml",
                    "configs/dereverb_mel_band_roformer_anvuew-fast.yaml"
                ],
                "deverb_bs_roformer_8_384dim_10depth.ckpt": [
                    "configs/deverb_bs_roformer_8_384dim_10depth.yaml",
                    "configs/deverb_bs_roformer_8_384dim_10depth-fast.yaml"
                ],
                "deverb_bs_roformer_8_256dim_8depth.ckpt": [
                    "configs/deverb_bs_roformer_8_256dim_8depth.yaml",
                    "configs/deverb_bs_roformer_8_256dim_8depth-fast.yaml"
                ],
                "deverb_mel_band_roformer_8_256dim_6depth.ckpt": [
                    "configs/8_256_6_deverb_mel_band_roformer_8_256dim_6depth.yaml",
                    "configs/8_256_6_deverb_mel_band_roformer_8_256dim_6depth-fast.yaml"
                ],
                "deverb_mel_band_roformer_8_512dim_12depth.ckpt": [
                    "configs/8_512_12_deverb_mel_band_roformer_8_512dim_12depth.yaml",
                    "configs/8_512_12_deverb_mel_band_roformer_8_512dim_12depth-fast.yaml"
                ],
                "deverb_mel_band_roformer_ep_27_sdr_10.4567.ckpt": [
                    "configs/deverb_mel_band_roformer.yaml",
                    "configs/deverb_mel_band_roformer-fast.yaml"
                ],
                "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt": [
                    "configs/model_mel_band_roformer_denoise.yaml",
                    "configs/model_mel_band_roformer_denoise-fast.yaml"
                ],
                "denoise_mel_band_roformer_aufr33_aggr_sdr_27.9768.ckpt": [
                    "configs/model_mel_band_roformer_denoise.yaml",
                    "configs/model_mel_band_roformer_denoise-fast.yaml"
                ],
                "Apollo_LQ_MP3_restoration.ckpt": [
                    "configs/config_apollo_LQ_MP3_restoration.yaml",
                    "configs/config_apollo_LQ_MP3_restoration-fast.yaml"
                ],
                "aspiration_mel_band_roformer_sdr_18.9845.ckpt": [
                    "configs/config_aspiration_mel_band_roformer.yaml",
                    "configs/config_aspiration_mel_band_roformer-fast.yaml"
                ],
                "aspiration_mel_band_roformer_less_aggr_sdr_18.1201.ckpt": [
                    "configs/config_aspiration_mel_band_roformer.yaml",
                    "configs/config_aspiration_mel_band_roformer-fast.yaml"
                ],
                "mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt": [
                    "configs/model_mel_band_roformer_crowd_aufr33_viperx.yaml",
                    "configs/model_mel_band_roformer_crowd_aufr33_viperx-fast.yaml"
                ],
                "mel_band_roformer_vocals_becruily.ckpt": [
                    "configs/config_vocals_becruily.yaml",
                    "configs/config_vocals_becruily-fast.yaml"
                ],
                "inst_v1e.ckpt": [
                    "configs/config_melbandroformer_inst.yaml",
                    "configs/config_melbandroformer_inst-fast.yaml"
                ],
                "big_beta5e.ckpt": [
                    "configs/big_beta5e.yaml",
                    "configs/big_beta5e-fast.yaml"
                ],
                "bleed_suppressor_v1.ckpt": [
                    "configs/config_bleed_suppressor_v1.yaml",
                    "configs/config_bleed_suppressor_v1-fast.yaml"
                ],
                "dereverb_echo_mbr_fused_0.5_v2_0.25_big_0.25_super.ckpt": [
                    "configs/config_dereverb_echo_mbr_v2.yaml",
                    "configs/config_dereverb_echo_mbr_v2-fast.yaml"
                ],
                "dereverb_mel_band_roformer_mono_anvuew_sdr_20.4029.ckpt": [
                    "configs/dereverb_mel_band_roformer_anvuew.yaml",
                    "configs/dereverb_mel_band_roformer_anvuew-fast.yaml"
                ],
                "bs_roformer_male_female_by_aufr33_sdr_7.2889.ckpt": [
                    "configs/config_chorus_male_female_bs_roformer.yaml",
                    "configs/config_chorus_male_female_bs_roformer-fast.yaml"
                ],
                "kar_gabox.ckpt": [
                    "configs/config_mel_band_roformer_karaoke.yaml",
                    "configs/config_mel_band_roformer_karaoke-fast.yaml"
                ],
                "model_bandit_plus_dnr_sdr_11.47.chpt": [
                    "configs/config_dnr_bandit_bsrnn_multi_mus64.yaml",
                    "configs/config_dnr_bandit_bsrnn_multi_mus64-fast.yaml"
                ],
                "kimmel_unwa_ft2_bleedless.ckpt": [
                    "configs/config_kimmel_unwa_ft.yaml",
                    "configs/config_kimmel_unwa_ft-fast.yaml"
                ],
                "mel_band_roformer_karaoke_becruily.ckpt": [
                    "configs/config_karaoke_becruily.yaml",
                    "configs/config_karaoke_becruily-fast.yaml"
                ],
                "BS_ResurrectioN.ckpt": [
                    "configs/BS-Roformer-Resurrection-Inst-Config.yaml",
                    "configs/BS-Roformer-Resurrection-Inst-Config-fast.yaml"
                ],
                "logic_roformer.pt": [
                    "configs/logic_pro_config_v1.yaml",
                    "configs/logic_pro_config_v1-fast.yaml"
                ],
                "bs_roformer_karaoke_frazer_becruily.ckpt": [
                    "configs/config_karaoke_frazer_becruily.yaml",
                    "configs/config_karaoke_frazer_becruily-fast.yaml"
                ],
                "dereverb_room_anvuew_sdr_13.7432.ckpt": [
                    "configs/dereverb_room_anvuew.yaml",
                    "configs/dereverb_room_anvuew-fast.yaml"
                ],
                "BS-Roformer-Resurrection.ckpt": [
                    "configs/BS-Roformer-Resurrection-Config.yaml",
                    "configs/BS-Roformer-Resurrection-Config-fast.yaml"
                ]
            },
            "model_types": {
                "MelBandRoformer_kim.ckpt": "mel_band_roformer",
                "model_bs_roformer_ep_317_sdr_12.9755.ckpt": "bs_roformer",
                "model_bs_roformer_ep_368_sdr_12.9628.ckpt": "bs_roformer",
                "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt": "mel_band_roformer",
                "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt": "mel_band_roformer",
                "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt": "mel_band_roformer",
                "deverb_bs_roformer_8_384dim_10depth.ckpt": "bs_roformer",
                "deverb_bs_roformer_8_256dim_8depth.ckpt": "bs_roformer",
                "deverb_mel_band_roformer_8_256dim_6depth.ckpt": "mel_band_roformer",
                "deverb_mel_band_roformer_8_512dim_12depth.ckpt": "mel_band_roformer",
                "deverb_mel_band_roformer_ep_27_sdr_10.4567.ckpt": "mel_band_roformer",
                "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt": "mel_band_roformer",
                "denoise_mel_band_roformer_aufr33_aggr_sdr_27.9768.ckpt": "mel_band_roformer",
                "Apollo_LQ_MP3_restoration.ckpt": "apollo",
                "aspiration_mel_band_roformer_sdr_18.9845.ckpt": "mel_band_roformer",
                "aspiration_mel_band_roformer_less_aggr_sdr_18.1201.ckpt": "mel_band_roformer",
                "mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt": "mel_band_roformer",
                "mel_band_roformer_vocals_becruily.ckpt": "mel_band_roformer",
                "inst_v1e.ckpt": "mel_band_roformer",
                "big_beta5e.ckpt": "mel_band_roformer",
                "bleed_suppressor_v1.ckpt": "mel_band_roformer",
                "dereverb_echo_mbr_fused_0.5_v2_0.25_big_0.25_super.ckpt": "mel_band_roformer",
                "dereverb_mel_band_roformer_mono_anvuew_sdr_20.4029.ckpt": "mel_band_roformer",
                "bs_roformer_male_female_by_aufr33_sdr_7.2889.ckpt": "bs_roformer",
                "kar_gabox.ckpt": "mel_band_roformer",
                "model_bandit_plus_dnr_sdr_11.47.chpt": "bandit",
                "kimmel_unwa_ft2_bleedless.ckpt": "mel_band_roformer",
                "mel_band_roformer_karaoke_becruily.ckpt": "mel_band_roformer",
                "BS_ResurrectioN.ckpt": "bs_roformer",
                "logic_roformer.pt": "bs_roformer",
                "bs_roformer_karaoke_frazer_becruily.ckpt": "bs_roformer",
                "dereverb_room_anvuew_sdr_13.7432.ckpt": "bs_roformer",
                "BS-Roformer-Resurrection.ckpt": "bs_roformer"
            },
            "main_tracks": {
                "BS_ResurrectioN.ckpt": "instrumental",
                "logic_roformer.pt": "vocals",
                "bs_roformer_karaoke_frazer_becruily.ckpt": "Vocals",
                "dereverb_room_anvuew_sdr_13.7432.ckpt": "noreverb",
                "MelBandRoformer_kim.ckpt": "vocals",
                "mel_band_roformer_vocals_becruily.ckpt": "vocals",
                "inst_v1e.ckpt": "instrumental",
                "model_bs_roformer_ep_317_sdr_12.9755.ckpt": "Vocals",
                "model_bs_roformer_ep_368_sdr_12.9628.ckpt": "Vocals",
                "big_beta5e.ckpt": "vocals",
                "kimmel_unwa_ft2_bleedless.ckpt": "vocals",
                "mel_band_roformer_karaoke_becruily.ckpt": "Vocals",
                "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt": "karaoke",
                "kar_gabox.ckpt": "karaoke",
                "dereverb_mel_band_roformer_mono_anvuew_sdr_20.4029.ckpt": "noreverb",
                "dereverb_echo_mbr_fused_0.5_v2_0.25_big_0.25_super.ckpt": "dry",
                "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt": "noreverb",
                "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt": "noreverb",
                "deverb_bs_roformer_8_384dim_10depth.ckpt": "noreverb",
                "deverb_bs_roformer_8_256dim_8depth.ckpt": "noreverb",
                "deverb_mel_band_roformer_8_256dim_6depth.ckpt": "noreverb",
                "deverb_mel_band_roformer_8_512dim_12depth.ckpt": "noreverb",
                "deverb_mel_band_roformer_ep_27_sdr_10.4567.ckpt": "noreverb",
                "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt": "dry",
                "denoise_mel_band_roformer_aufr33_aggr_sdr_27.9768.ckpt": "dry",
                "model_bandit_plus_dnr_sdr_11.47.chpt": "speech",
                "bleed_suppressor_v1.ckpt": "instrumental",
                "Apollo_LQ_MP3_restoration.ckpt": "restored",
                "aspiration_mel_band_roformer_sdr_18.9845.ckpt": "other",
                "aspiration_mel_band_roformer_less_aggr_sdr_18.1201.ckpt": "other",
                "mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt": "instrumental",
                "bs_roformer_male_female_by_aufr33_sdr_7.2889.ckpt": "female",
                "BS-Roformer-Resurrection.ckpt": "vocals"
            },
            "inference_env": ".\\env\\python.exe"
        }
        with open(CONFIG_FILE, 'w') as f:
            json.dump(initial_config, f, ensure_ascii=False, indent=4)

    with open(CONFIG_FILE, 'r') as f:
        return json.load(f)


def organize_instrumental_files(store_dir, main_track):
    if not os.path.exists(store_dir):
        return 0, 0.0

    moved_files = 0
    start_time = time.time()

    instrumental_dir = os.path.join(store_dir, "instrumental")
    if not os.path.exists(instrumental_dir):
        os.makedirs(instrumental_dir)

    for item in os.listdir(store_dir):
        item_path = os.path.join(store_dir, item)

        if os.path.isdir(item_path) and item != "instrumental":
            audio_name = item

            for track_file in os.listdir(item_path):
                if track_file.endswith(('.wav', '.mp3', '.flac')):
                    track_name = os.path.splitext(track_file)[0]
                    src_path = os.path.join(item_path, track_file)
                    new_filename = f"{audio_name}_{track_file}"

                    if track_name == main_track:
                        dst_path = os.path.join(store_dir, new_filename)
                    else:
                        audio_instrumental_dir = os.path.join(instrumental_dir, audio_name)
                        if not os.path.exists(audio_instrumental_dir):
                            os.makedirs(audio_instrumental_dir)
                        dst_path = os.path.join(audio_instrumental_dir, new_filename)

                    try:
                        shutil.move(src_path, dst_path)
                        moved_files += 1
                    except (PermissionError, OSError) as e:
                        logger.warning(f"Unable to move the file {src_path}: {str(e)}")
            try:
                if not os.listdir(item_path):
                    os.rmdir(item_path)
            except OSError:
                pass  # The directory may not be empty or cannot be deleted, temporarily retained.

    end_time = time.time()
    logger.info(f"Sorting completed: organized {moved_files} instrumental files in {end_time - start_time:.2f} s")
    return moved_files, end_time - start_time


THEME_QSS = r'''
        /* ================= macOS 风格主题 ================= */
        QWidget {
            color: #1d1d1f;
            font-family: "PingFang SC", "Helvetica Neue", sans-serif;
            font-size: 12px;
        }
        QMainWindow, QWidget#rootWidget { background-color: #ececec; }

        QFrame#card {
            background-color: #ffffff;
            border: 1px solid #d6d6d6;
            border-radius: 8px;
        }
        QLabel#cardTitle {
            color: #6e6e73;
            font-size: 11px;
            font-weight: 600;
        }
        QLabel#fieldLabel { color: #6e6e73; font-size: 11px; }
        QLabel#progressTitle { color: #1d1d1f; font-size: 12px; font-weight: 600; }
        QLabel#progressPct { color: #1d1d1f; font-size: 13px; font-weight: 600; }
        QLabel#progressDetail { color: #6e6e73; font-size: 11px; }
        QLabel#hint { color: #6e6e73; font-size: 11px; background: transparent; border: none; }

        QComboBox, QLineEdit {
            background-color: #ffffff;
            border: 1px solid #cfcfcf;
            border-radius: 6px;
            padding: 3px 8px;
            min-height: 20px;
            selection-background-color: #007aff;
            selection-color: #ffffff;
        }
        QComboBox:hover, QLineEdit:hover { border-color: #b8b8b8; }
        QComboBox:focus, QLineEdit:focus { border-color: #007aff; }
        QComboBox:disabled, QLineEdit:disabled { color: #a1a1a6; background: #f5f5f7; }
        QComboBox::drop-down { border: none; width: 20px; }
        QComboBox QAbstractItemView {
            background-color: #ffffff;
            border: 1px solid #cfcfcf;
            border-radius: 6px;
            padding: 4px;
            outline: none;
            selection-background-color: #007aff;
            selection-color: #ffffff;
        }

        QPushButton {
            background-color: #ffffff;
            border: 1px solid #cfcfcf;
            border-radius: 6px;
            padding: 5px 14px;
            color: #1d1d1f;
        }
        QPushButton:hover { background-color: #f5f5f7; }
        QPushButton:pressed { background-color: #e9e9ec; }
        QPushButton#primary {
            background-color: #007aff;
            border: none;
            color: #ffffff;
            font-weight: 600;
        }
        QPushButton#primary:hover { background-color: #0a6fdb; }
        QPushButton#primary:pressed { background-color: #005fc0; }
        QPushButton#danger {
            background-color: #ff3b30;
            border: none;
            color: #ffffff;
            font-weight: 600;
        }
        QPushButton#danger:hover { background-color: #e0332a; }

        QCheckBox { spacing: 6px; color: #1d1d1f; }
        QCheckBox::indicator {
            width: 14px; height: 14px;
            border: 1px solid #c3c3c8;
            border-radius: 4px;
            background-color: #ffffff;
        }
        QCheckBox::indicator:checked {
            background-color: #007aff;
            border-color: #007aff;
        }

        QToolButton {
            background-color: transparent;
            border: 1px solid transparent;
            border-radius: 6px;
            padding: 2px;
        }
        QToolButton:hover { background-color: #f0f0f2; border-color: #e0e0e3; }
        QToolButton:pressed { background-color: #e5e5e8; }

        QProgressBar {
            background-color: #e3e3e6;
            border: none;
            border-radius: 3px;
        }
        QProgressBar::chunk {
            background-color: #34c759;
            border-radius: 3px;
        }
        QProgressBar#dangerbar::chunk {
            background-color: #ff3b30;
            border-radius: 3px;
        }

        QTextEdit#log {
            background-color: #1e1e1e;
            color: #e8e8ed;
            border: none;
            border-radius: 6px;
            padding: 8px;
            font-family: "Menlo", "PingFang SC", monospace;
            font-size: 11px;
        }

        QScrollArea { border: none; background: transparent; }
        QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
        QScrollBar::handle:vertical { background: #c8c8cd; border-radius: 5px; min-height: 24px; }
        QScrollBar::handle:vertical:hover { background: #b0b0b6; }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
        QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }
        QScrollBar::handle:horizontal { background: #c8c8cd; border-radius: 5px; min-width: 24px; }
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
'''


class ScalingUtils:
    @staticmethod
    def get_scaling_factor():
        # macOS 的 logicalDotsPerInch 以 72 为基准（Windows 才是 96），按 96 折算会得到
        # 0.75 —— 全窗口 800x810 压成 600x607、字体 13pt 压成 10pt，整屏糊成一团。
        # macOS 的 HiDPI 由 Qt 的 devicePixelRatio 处理，逻辑尺寸不需要再缩放。
        if platform.system() == "Darwin":
            return UI_SCALE_MACOS
        try:
            screen = QApplication.primaryScreen()
            if screen:
                dpi = screen.logicalDotsPerInch()
                # Calculate the scaling_factor based on 96 DPI (100%)
                scaling_factor = dpi / 96.0
                return max(0.5, min(3.0, scaling_factor))
        except:
            pass
        return 1.0

    @staticmethod
    def scale_size(size, scaling_factor):
        return int(round(size * scaling_factor))

    @staticmethod
    def scale_font(font, scaling_factor):
        scaled_font = QFont(font)
        if scaling_factor != 1.0:
            new_size = max(8, int(round(font.pointSizeF() * scaling_factor)))
            scaled_font.setPointSize(new_size)
        return scaled_font

    @staticmethod
    def scale_stylesheet(stylesheet, scaling_factor=None):
        if scaling_factor is None:
            scaling_factor = ScalingUtils.get_scaling_factor()

        if scaling_factor == 1.0:
            return stylesheet

        pattern = r'(?<!padding)(?<!padding-top)(?<!padding-right)(?<!padding-bottom)(?<!padding-left)(?<!-)\s*:\s*(\d+)(px|pt|em|ex|%|in|cm|mm|pc)'

        def scale_match(match):
            full_match = match.group(0)
            original_size = int(match.group(1))
            unit = match.group(2)

            if unit == 'px':
                scaled_size = ScalingUtils.scale_size(original_size, scaling_factor)
                return re.sub(r'\d+' + unit, f"{scaled_size}{unit}", full_match)
            else:
                return full_match

        scaled_stylesheet = re.sub(pattern, scale_match, stylesheet)
        compound_pattern = r'(?<!padding)(?<!padding-top)(?<!padding-right)(?<!padding-bottom)(?<!padding-left)(?<!-)\s*:\s*(\d+)px\s+(\d+)px'

        def scale_compound_match(match):
            full_match = match.group(0)
            size1 = ScalingUtils.scale_size(int(match.group(1)), scaling_factor)
            size2 = ScalingUtils.scale_size(int(match.group(2)), scaling_factor)
            return re.sub(r'\d+px\s+\d+px', f"{size1}px {size2}px", full_match)

        scaled_stylesheet = re.sub(compound_pattern, scale_compound_match, scaled_stylesheet)
        return scaled_stylesheet

    @staticmethod
    def set_scaled_stylesheet(widget, stylesheet, scaling_factor=None):
        scaled_stylesheet = ScalingUtils.scale_stylesheet(stylesheet, scaling_factor)
        widget.setStyleSheet(scaled_stylesheet)


class SystemInfoThread(QThread):
    info_signal = pyqtSignal(str, str, bool, bool, bool)

    def __init__(self):
        super().__init__()
        self.mutex = QMutex()
        self.condition = QWaitCondition()
        self.text_queue = []
        self.is_running = True

    def run(self):
        self.get_system_info()
        while self.is_running:
            self.mutex.lock()
            if not self.text_queue:
                self.condition.wait(self.mutex)
            if self.text_queue:
                text, color, bold, italic, auto_newline, delay = self.text_queue.pop(0)
                self.mutex.unlock()
                for char in text:
                    if not self.is_running:
                        return
                    self.info_signal.emit(char, color, bold, italic, False)
                    self.msleep(delay)
                if auto_newline:
                    self.info_signal.emit('\n', color, False, False, False)
            else:
                self.mutex.unlock()

    @staticmethod
    def get_cpu_info():
        system = platform.system()
        if system == "Windows":
            try:
                output = subprocess.check_output("wmic cpu get name", shell=True).decode('utf-8').strip()
                lines = output.split('\n')
                if len(lines) > 1:
                    return lines[1]  # The first line is the header, the second line is the CPU name
            except subprocess.CalledProcessError as e:
                logger.error(f"Error executing WMIC command: {str(e)}")
            except Exception as e:
                logger.error(f"Error getting CPU info: {str(e)}")
        elif system == "Darwin":
            # platform.processor() 在 macOS 上永远是 "i386"，拿不到型号
            try:
                out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                              stderr=subprocess.DEVNULL).decode('utf-8', 'ignore').strip()
                if out:
                    return out
            except Exception as e:
                logger.error(f"Error getting CPU info: {str(e)}")
        return platform.processor() or platform.machine()

    # ------------------------------------------------------------------
    # 显卡探测
    #   Windows : pynvml（NVML）
    #   macOS   : 苹果从来没有 libnvidia-ml，pynvml 必定 "NVML Shared Library Not Found"
    #             → 直接读 IORegistry：
    #               IOPCIDevice.model                    → 显卡型号
    #               NVAccel.PerformanceStatistics        → 显存/温度/功耗（本驱动实时上报）
    # ------------------------------------------------------------------
    @staticmethod
    def _detect_gpu_macos():
        name = None
        try:
            raw = subprocess.check_output(["ioreg", "-a", "-rc", "IOPCIDevice", "-r", "-d", "1"],
                                          stderr=subprocess.DEVNULL, timeout=15)
            for entry in plistlib.loads(raw):
                model = entry.get("model")
                if isinstance(model, bytes):
                    model = model.decode('utf-8', 'ignore').strip('\x00').strip()
                if model and "NVIDIA" in str(model).upper():
                    name = str(model)
                    break
        except Exception as e:
            logger.error(f"ioreg PCI probe failed: {str(e)}")

        stats = {}
        try:
            raw = subprocess.check_output(["ioreg", "-a", "-rc", "NVAccel", "-r", "-d", "3"],
                                          stderr=subprocess.DEVNULL, timeout=15)
            for entry in plistlib.loads(raw):
                ps = entry.get("PerformanceStatistics")
                if isinstance(ps, dict) and ps.get("GPU VRAM Total(Bytes)"):
                    stats = ps
                    break
        except Exception as e:
            logger.error(f"ioreg NVAccel probe failed: {str(e)}")

        if not name and not stats:
            return None, None

        lines = [f"显卡: {name or 'NVIDIA GPU (NVK)'}"]
        warning = ""
        total = stats.get("GPU VRAM Total(Bytes)")
        if total:
            total_mb = total / (1024 ** 2)
            used_mb = stats.get("GPU VRAM Used(Bytes)", 0) / (1024 ** 2)
            free_mb = max(0.0, total_mb - used_mb)
            lines.append(f"显存: {total_mb:.0f} MB (已用: {used_mb:.0f} MB, 空闲: {free_mb:.0f} MB)")

            temp = stats.get("Temperature(C)")
            if temp is not None:
                extra = f"温度: {temp}℃"
                power = stats.get("GPU Power Instant(W)")
                if power is not None:
                    extra += f"    功耗: {power} W"
                lines.append(extra)

            if free_mb < 2000:
                warning = "警告：可用显存低于2GB，不满足推理需求，请开启CPU推理"
            elif free_mb < 4000:
                warning = "警告：可用显存低于4GB，这可能导致OOM，推荐开启快速推理"
            else:
                warning = "可用显存满足推理需求"
        else:
            warning = "驱动已识别到 NVIDIA 显卡，但未读到显存统计（NVAccel 未加载？）"

        lines.append(f"驱动: {SystemInfoThread._read_driver_version()}")
        return "\n".join(lines), warning

    @staticmethod
    def _read_driver_version():
        for path in ("/Library/NullMoth/driver-version",
                     "/Library/SkyOneCode/hackintosh-cuda-sm75/VERSION"):
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    ver = f.read().strip().splitlines()[0].strip()
                if ver:
                    name = "NullMoth NVK" if "driver-version" in path else "Hackintosh-CUDA"
                    return f"{name} {ver}"
            except Exception:
                continue
        lib = "/Library/SkyOneCode/hackintosh-cuda-sm75/lib/libcuda_nvk.dylib"
        return "NullMoth NVK (CUDA 用户态已就位)" if os.path.exists(lib) else "未安装 CUDA 用户态"

    def detect_gpu(self):
        gpu_info = "显卡: 未检测到或不受支持"
        gpu_warning = ""

        if platform.system() == "Darwin":
            info, warning = self._detect_gpu_macos()
            if info:
                return info, warning
            return gpu_info, "没有检测到可用的 NVIDIA 显卡，请开启CPU推理"

        try:
            pynvml.nvmlInit()
            deviceCount = pynvml.nvmlDeviceGetCount()
            if deviceCount > 0:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)

                gpu_name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(gpu_name, bytes):
                    gpu_name = gpu_name.decode('utf-8')

                memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                total_memory = memory_info.total / (1024 * 1024)
                used_memory = memory_info.used / (1024 * 1024)
                free_memory = memory_info.free / (1024 * 1024)

                driver_version = pynvml.nvmlSystemGetDriverVersion()
                if isinstance(driver_version, bytes):
                    driver_version = driver_version.decode('utf-8')

                gpu_info = (
                    f"显卡: {gpu_name}\n"
                    f"显存: {total_memory:.0f} MB (已用: {used_memory:.0f} MB)\n"
                    f"驱动版本: {driver_version}"
                )

                if free_memory < 2000:
                    gpu_warning = "警告：可用显存低于2GB，不满足推理需求，请开启CPU推理"
                elif free_memory < 4000:
                    gpu_warning = "警告：可用显存低于4GB，这可能导致OOM，推荐开启快速推理"
                else:
                    gpu_warning = "可用显存满足推理需求"
            else:
                gpu_warning = "没有检测到可用的NVIDIA显卡，请开启CPU推理"

            pynvml.nvmlShutdown()
        except Exception as e:
            gpu_warning = f"检测显卡时出错: {str(e)}. \n请开启CPU推理"

        return gpu_info, gpu_warning

    def get_system_info(self):
        self.print_with_delay("系统信息:", color='gray', bold=True)
        self.print_with_delay("=" * 50, color='gray')

        cpu_info = self.get_cpu_info()
        cpu_info_str = f"CPU: {cpu_info}"
        self.print_with_delay(cpu_info_str, color='#ffc0cb')

        ram = psutil.virtual_memory()
        ram_total_gb = ram.total / (1024 ** 3)
        ram_info = f"内存: {ram.total / (1024 ** 3):.2f} GB (已用: {ram.percent}%)"
        self.print_with_delay(ram_info, color='#ffc0cb')

        if ram_total_gb < 16:
            ram_warning = "警告：可用内存小于16GB，请考虑开启虚拟内存以避免资源不足【如已经开启请无视】"
        else:
            ram_warning = "可用内存满足推理需求"

        gpu_info, gpu_warning = self.detect_gpu()

        self.print_with_delay(gpu_info, color='#87d7ff')
        self.print_with_delay("=" * 50, color='gray')
        self.print_with_delay(gpu_warning, color='#ffa500')
        self.print_with_delay(ram_warning, color='#ffa500')
        self.print_with_delay("=" * 50, color='gray')
        self.print_with_delay("Github: https://github.com/AliceNavigator/Music-Source-Separation-Training-GUI", color='green', auto_newline=False)

    @pyqtSlot(str, str, bool, bool, bool, int)
    def print_with_delay(self, text, color='white', bold=False, italic=False, auto_newline=True, delay=10):
        self.mutex.lock()
        self.text_queue.append((text, color, bold, italic, auto_newline, delay))
        self.condition.wakeOne()
        self.mutex.unlock()

    def stop(self):
        self.is_running = False
        self.condition.wakeOne()


class CustomComboBox(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setPen(QColor("#4CAF50"))
        painter.drawText(self.rect().adjusted(0, 0, -5, 0), Qt.AlignRight | Qt.AlignVCenter, "▼")


class InferenceThread(QThread):
    update_signal = pyqtSignal(str, bool)  # bool use for tqdm
    progress_signal = pyqtSignal(int, int, str)  # 模块序号, 本模块百分比, 明细
    finished_signal = pyqtSignal(dict)
    file_organization_signal = pyqtSignal(int, float)

    def __init__(self, commands, input_folder):
        super().__init__()
        self.commands = commands
        self.input_folder = input_folder
        self.is_running = True
        self.process = None
        self.error_count = 0
        self._rate_anchor = {}  # 模块序号 -> (墙钟锚点, 当时进度)

    @staticmethod
    def extract_env_path(command):
        python_exe_index = command.find("python.exe ")
        if python_exe_index != -1:
            env_path = command[:python_exe_index]
            if not env_path.endswith('\\') and not env_path.endswith('/'):
                env_path += '\\'
            return env_path
        else:
            return None

    def run(self):
        start_time = time.time()
        summary = {
            "total_files": 0,
            "modules": [],
            "errors": 0
        }

        module_names = {
            "separation_results": "人声分离",
            "karaoke_results": "和声分离",
            "deverb_results": "混响和声分离",
            "other_results": "其他"
        }

        total_files = sum(len(files) for _, _, files in os.walk(self.input_folder))
        summary["total_files"] = total_files
        logger.info(f"Total files in input folder: {total_files}")

        total_modules = max(1, len(self.commands))
        for module_index, (command, store_dir) in enumerate(self.commands):
            if not self.is_running:
                break
            logger.info(f"Starting inference with command: {command}")
            self.update_signal.emit(f"使用模块: {module_names[store_dir]}  ({module_index + 1}/{total_modules})", False)
            env_path = self.extract_env_path(command)
            if env_path:
                new_paths = f'{env_path}Scripts;{env_path}bin;{env_path};'
                if new_paths not in env['PATH']:
                    env['PATH'] = new_paths + env['PATH']
            self.process = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, bufsize=0, env=env)
            self._pump_output(module_index, total_modules)
            summary["errors"] = self.error_count

            # 子进程的退出码必须看：被外部杀掉（比如 SIGTERM）时输出流也会正常结束，
            # 老代码只判断 is_running，结果把"被杀"当成"跑完了"，界面还报"推理完成"。
            returncode = self.process.poll()
            if returncode is None:
                self.process.wait()
                returncode = self.process.returncode
            if self.is_running and returncode not in (0, None):
                summary["failed"] = True
                summary["failed_reason"] = "推理进程异常退出（返回码 %s）" % returncode
                logger.error(f"Inference process exited with code {returncode}")
                self.update_signal.emit(summary["failed_reason"], False)
                self.terminate_process()
                break

            if self.is_running:
                summary["modules"].append((module_names[store_dir], store_dir))
                logger.info(f"Module {module_names[store_dir]} completed. ")

                model_name = self.get_current_model_name(command)
                main_track = self.get_main_track_for_model(model_name)
                moved_files, time_taken = organize_instrumental_files(store_dir, main_track)
                self.file_organization_signal.emit(moved_files, time_taken)
            else:
                self.terminate_process()
            logger.info(f"Inference process completed or terminated for {module_names[store_dir]}")

        if self.is_running and not summary.get("failed"):
            summary["total_time"] = time.time() - start_time
            logger.info(
                f"Inference completed. Total files: {summary['total_files']}, Time: {summary['total_time']:.2f} seconds")
            self.finished_signal.emit(summary)
        elif summary.get("failed"):
            summary["total_time"] = time.time() - start_time
            self.finished_signal.emit(summary)
        else:
            self.update_signal.emit("推理已强制终止", False)

    def _pump_output(self, module_index, total_modules):
        """非阻塞读子进程输出。

        原来用 text=True，Python 的换行统一会把 tqdm 的 '\r' 原地刷新变成一行行 '\n'，
        进度条于是在日志区刷屏。这里直接读字节，自己按 '\r' / '\n' 切分：
        '\r' 段当进度帧送进度条，其余按行送日志。
        """
        if not self.process or not self.process.stdout:
            return
        fd = self.process.stdout.fileno()
        try:
            os.set_blocking(fd, False)
        except (OSError, ValueError):
            pass

        pending = ""
        while self.is_running:
            try:
                ready, _, _ = select.select([fd], [], [], 0.2)
            except (OSError, ValueError):
                break
            if ready:
                try:
                    data = os.read(fd, 65536)
                except BlockingIOError:
                    continue
                except OSError:
                    break
                if not data:
                    break
                pending = self._dispatch_lines(pending + data.decode("utf-8", "replace"),
                                               module_index, total_modules)
            elif self.process.poll() is not None:
                # 进程已退出：把管道残留读完再收工
                try:
                    data = os.read(fd, 65536)
                except (BlockingIOError, OSError):
                    data = b""
                if not data:
                    break
                pending = self._dispatch_lines(pending + data.decode("utf-8", "replace"),
                                               module_index, total_modules)

        if pending.strip():
            self._dispatch_lines(pending + "\n", module_index, total_modules)

    def _dispatch_lines(self, buf, module_index, total_modules):
        while True:
            m = re.search(r"[\r\n]", buf)
            if not m:
                return buf
            line, buf = buf[:m.start()], buf[m.end():]
            self._handle_line(line, module_index, total_modules)

    def _handle_line(self, line, module_index, total_modules):
        clean = ANSI_ESCAPE_RE.sub("", line).replace("\x1b", "").strip()
        if not clean:
            return
        if "error" in clean.lower():
            self.error_count += 1
        percent_match = TQDM_PERCENT_RE.search(clean)
        if percent_match:
            percent = max(0, min(100, int(percent_match.group(1))))
            self.progress_signal.emit(module_index, percent, self._progress_detail(clean, module_index))
            return
        if "it/s" in clean and "|" in clean:
            return  # 不带百分比的进度残帧，同样不写日志
        logger.debug(clean)
        self.update_signal.emit(clean, False)

    def _progress_detail(self, line, module_index):
        m = TQDM_DETAIL_RE.search(line)
        if not m:
            return ""
        cur, total, elapsed, remain, rate, unit = m.groups()
        try:
            cur_i, total_i = int(cur), int(total)
        except ValueError:
            return ""
        rate_txt, remain_txt = f"{rate}{unit}it/s", remain
        # tqdm 的 it/s 是指数滑动平均，单帧抖动就会上下漂（3s/4s 交替能漂 10%）。
        # 这里换成「本模块累计进度 / 累计墙钟」的均值：只有真变慢才会掉。
        now = time.time()
        anchor = self._rate_anchor.get(module_index)
        if anchor is None or cur_i < anchor[1]:
            anchor = (now, cur_i)
            self._rate_anchor[module_index] = anchor
        span = now - anchor[0]
        done = cur_i - anchor[1]
        if span >= 2.0 and done > 0:
            steady = done / span
            rate_txt = (f"{steady / 1000:.2f}k/s" if steady >= 1000
                        else f"{steady:.2f}/s")
            if total_i > cur_i:
                left = int((total_i - cur_i) / steady)
                remain_txt = f"{left // 60:02d}:{left % 60:02d}"
        return f"{cur_i:,} / {total_i:,} · {elapsed} < {remain_txt} · {rate_txt}"

    @staticmethod
    def get_current_model_name(command):
        # Match paths with quotes (can handle spaces)
        quoted_match = re.search(r'--start_check_point\s+[\'"]([^\'"]+)[\'"]', command)
        if quoted_match:
            return os.path.basename(quoted_match.group(1))

        # Match paths without quotes (cannot handle spaces)
        unquoted_match = re.search(r'--start_check_point\s+([^\s\'"]+)', command)
        if unquoted_match:
            return os.path.basename(unquoted_match.group(1))
        return None

    @staticmethod
    def get_main_track_for_model(model_name):
        if not model_name or model_name == "None":
            return "vocals"  # Default

        config = load_or_create_config()
        main_tracks = config.get("main_tracks", {})
        if model_name in main_tracks:
            return main_tracks[model_name]

        return "vocals"

    def stop(self):
        self.is_running = False
        if self.process:
            self.terminate_process()

    def terminate_process(self):
        logger.info("Terminating inference process")
        if self.process:
            try:
                parent = psutil.Process(self.process.pid)
                children = parent.children(recursive=True)
                for child in children:
                    child.terminate()
                parent.terminate()
                gone, still_alive = psutil.wait_procs(children + [parent], timeout=5)
                for p in still_alive:
                    p.kill()
            except psutil.NoSuchProcess:
                pass
        self.process = None


class ModelEditDialog(QDialog):
    def __init__(self, model_name, model_info, config, parent=None):
        super().__init__(parent)
        self.main_track_edit = None
        self.cancel_button = None
        self.save_button = None
        self.model_type_edit = None
        self.fast_config_path_edit = None
        self.config_path_edit = None
        self.description_edit = None
        self.model_name = model_name
        self.model_info = model_info
        self.config = config
        self.setWindowTitle(f"编辑模型: {model_name}")
        self.scaling_factor = ScalingUtils.get_scaling_factor()
        base_width = 800
        base_height = 500
        scaled_width = ScalingUtils.scale_size(base_width, self.scaling_factor)
        scaled_height = ScalingUtils.scale_size(base_height, self.scaling_factor)
        self.setGeometry(100, 100, scaled_width, scaled_height)
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(20)
        layout.setContentsMargins(30, 30, 30, 30)

        form_layout = QFormLayout()
        form_layout.setSpacing(15)

        self.description_edit = QTextEdit(self.model_info)
        self.description_edit.setFixedHeight(100)
        form_layout.addRow(QLabel("简述:"), self.description_edit)

        self.config_path_edit = QLineEdit(self.config.get("config_paths", {}).get(self.model_name, ["", ""])[0])
        form_layout.addRow(QLabel("配置文件路径:"), self.config_path_edit)

        self.fast_config_path_edit = QLineEdit(self.config.get("config_paths", {}).get(self.model_name, ["", ""])[1])
        form_layout.addRow(QLabel("快速配置文件路径:"), self.fast_config_path_edit)

        self.model_type_edit = QLineEdit(self.config.get("model_types", {}).get(self.model_name, ""))
        form_layout.addRow(QLabel("模型类型:"), self.model_type_edit)

        self.main_track_edit = QLineEdit(self.config.get("main_tracks", {}).get(self.model_name, ""))
        form_layout.addRow(QLabel("主要轨道名:"), self.main_track_edit)

        layout.addLayout(form_layout)

        explanation_text = """
        <b>【简述】</b> 设置一个简短的描述，介绍模型的特点和效果。<br>
        <b>【配置文件路径】</b> 推理时使用的配置文件路径。<br>
        <b>【快速配置文件路径】</b> 开启快速推理模式时使用的配置文件路径，通常设置较低的推理参数。<br>
        <b>【模型类型】</b> 使用的模型的类型 (例： mel_band_roformer, bs_roformer)。<br>
        <b>【主要轨道名】</b> 该模型输出的主要轨道名称，用于确定级联推理时输入下一级的音轨，如果留空将使用vocals。
        """
        explanation_label = QLabel(explanation_text)
        explanation_label.setWordWrap(True)
        explanation_label.setStyleSheet("background-color: #f0f4f8; padding: 15px; border-radius: 10px; color: #333;")
        layout.addWidget(explanation_label)

        # save cancel button
        button_widget = QWidget()
        button_layout = QHBoxLayout(button_widget)
        button_layout.setContentsMargins(0, 0, 0, 0)
        button_layout.setSpacing(10)

        self.save_button = QPushButton("保存")
        self.cancel_button = QPushButton("取消")
        self.save_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)

        button_layout.addWidget(self.save_button)
        button_layout.addWidget(self.cancel_button)

        layout.addWidget(button_widget, 0, Qt.AlignRight | Qt.AlignBottom)

        model_edit_dialog_stylesheet = """
            ModelEditDialog {
                background-color: #ffffff;
                border-radius: 10px;
            }
            ModelEditDialog QLabel {
                font-size: 14px;
                color: #333;
            }
            ModelEditDialog QLineEdit, ModelEditDialog QTextEdit {
                border: 1px solid #ddd;
                border-radius: 5px;
                padding: 4px;
                background-color: #f9f9f9;
                font-size: 14px;
                color: #333;
            }
            ModelEditDialog QPushButton {
                background-color: #4a90e2;
                color: white;
                border: none;
                padding: 8px 16px;
                text-align: center;
                text-decoration: none;
                font-size: 14px;
                border-radius: 4px;
                min-width: 80px;
            }
            ModelEditDialog QPushButton:hover {
            background-color: #357abd;
            }
            ModelEditDialog QPushButton:pressed {
            background-color: #2a5d8b;
            }
        """
        ScalingUtils.set_scaled_stylesheet(self, model_edit_dialog_stylesheet, self.scaling_factor)
        MainWindow.center_on_screen(self)

    def get_updated_info(self):
        return {
            "description": self.description_edit.toPlainText(),
            "config_path": self.config_path_edit.text(),
            "fast_config_path": self.fast_config_path_edit.text(),
            "model_type": self.model_type_edit.text(),
            "main_track": self.main_track_edit.text()
        }


class ConfigEditorDialog(QDialog):
    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.cancel_button = None
        self.save_button = None
        self.tabs = None
        self.background_label = None
        self.original_config = config
        self.working_config = copy.deepcopy(self.original_config)
        self.working_config = self.validate_config(self.working_config)
        self.setWindowTitle("模型配置文件编辑器")
        self.scaling_factor = ScalingUtils.get_scaling_factor()
        base_width = 1000
        base_height = 600
        scaled_width = ScalingUtils.scale_size(base_width, self.scaling_factor)
        scaled_height = ScalingUtils.scale_size(base_height, self.scaling_factor)
        self.setGeometry(100, 100, scaled_width, scaled_height)
        self.setup_ui()

    @staticmethod
    def validate_config( config):
        model_types = ["vocal_models", "kara_models", "reverb_models", "other_models"]
        for model_type in model_types:
            if model_type not in config:
                config[model_type] = {}
        if "config_paths" not in config:
            config["config_paths"] = {}
        if "model_types" not in config:
            config["model_types"] = {}
        return config

    def setup_ui(self):
        try:
            layout = QVBoxLayout()
            self.tabs = QTabWidget()

            self.setLayout(layout)
            if USE_BACKGROUND_IMAGE:
                self.set_background_image()
            self.apply_styles()

            for model_type in ["vocal_models", "kara_models", "reverb_models", "other_models"]:
                tab = QWidget()
                tab_layout = QVBoxLayout(tab)
                table = QTableWidget()
                table.setObjectName(model_type)
                self.setup_table(table, model_type)

                add_button = QPushButton("添加新模型")
                add_button.setFixedHeight(40)
                add_button.clicked.connect(lambda checked, t=table, mt=model_type: self.add_new_model(t, mt))

                tab_layout.addWidget(table)
                tab_layout.addWidget(add_button)
                if model_type == "vocal_models":
                    self.tabs.addTab(tab, "人声分离模型")
                if model_type == "kara_models":
                    self.tabs.addTab(tab, "和声分离模型")
                if model_type == "reverb_models":
                    self.tabs.addTab(tab, "混响和声分离模型")
                if model_type == "other_models":
                    self.tabs.addTab(tab, "其他模型")

            layout.addWidget(self.tabs)

            # save cancel button
            button_widget = QWidget()
            button_layout = QHBoxLayout(button_widget)
            button_layout.setContentsMargins(0, 0, 0, 0)
            button_layout.setSpacing(10)

            self.save_button = self.create_styled_button("保存改动")
            self.cancel_button = self.create_styled_button("取消改动")
            self.save_button.clicked.connect(self.save_config)
            self.cancel_button.clicked.connect(self.reject)

            button_layout.addWidget(self.save_button)
            button_layout.addWidget(self.cancel_button)

            layout.addWidget(button_widget, 0, Qt.AlignRight | Qt.AlignBottom)
            MainWindow.center_on_screen(self)

        except Exception as e:
            logger.error(f"Error in setup_ui: {str(e)}")
            logger.error(traceback.format_exc())
            QMessageBox.critical(self, "错误", f"初始化UI时发生错误: {str(e)}")

    def setup_table(self, table, model_type):
        try:
            table.setColumnCount(5)
            table.setHorizontalHeaderLabels(["模型名称", "简述", "移动", "编辑", "删除"])
            table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
            table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
            table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Fixed)
            table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Fixed)
            table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Fixed)
            table.setColumnWidth(2, 80)
            table.setColumnWidth(3, 70)
            table.setColumnWidth(4, 70)
            table.verticalHeader().setDefaultSectionSize(40)

            for model, desc in self.working_config[model_type].items():
                self.add_row_to_table(table, model, desc, model_type)
        except Exception as e:
            logger.error(f"Error in setup_table for {model_type}: {str(e)}")
            logger.error(traceback.format_exc())
            QMessageBox.critical(self, "错误", f"初始化选项页时发生错误: {str(e)}")

    def add_row_to_table(self, table, model, desc, model_type):
        try:
            row = table.rowCount()
            table.insertRow(row)
            table.setItem(row, 0, QTableWidgetItem(model))
            desc_item = QTableWidgetItem(desc)
            desc_item.setToolTip(desc)
            table.setItem(row, 1, desc_item)

            if model != "None":
                move_widget = QWidget()
                move_layout = QHBoxLayout(move_widget)
                move_layout.setContentsMargins(0, 0, 0, 0)
                move_layout.setSpacing(2)

                up_button = self.create_tool_button("▲", "上移")
                down_button = self.create_tool_button("▼", "下移")
                up_button.clicked.connect(lambda checked, t=table, r=row, mt=model_type: self.move_row(t, r, mt, -1))
                down_button.clicked.connect(lambda checked, t=table, r=row, mt=model_type: self.move_row(t, r, mt, 1))
                move_layout.addWidget(up_button)
                move_layout.addWidget(down_button)
                table.setCellWidget(row, 2, move_widget)

                edit_button = self.create_tool_button("编辑", "编辑详细的模型配置")
                edit_button.clicked.connect(lambda checked, t=table, r=row, mt=model_type: self.edit_model(t, r, mt))
                table.setCellWidget(row, 3, edit_button)

                delete_button = self.create_tool_button("删除", "删除该模型配置（不会删除文件）")
                delete_button.clicked.connect(
                    lambda checked, t=table, r=row, mt=model_type: self.delete_model(t, r, mt))
                table.setCellWidget(row, 4, delete_button)
        except Exception as e:
            logger.error(f"Error in add_row_to_table: {str(e)}")
            logger.error(traceback.format_exc())
            QMessageBox.critical(self, "错误", f"添加模型时发生错误: {str(e)}")

    @staticmethod
    def create_tool_button(text, tooltip):
        button = QToolButton()
        button.setText(text)
        button.setToolTip(tooltip)
        button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        return button

    def create_styled_button(self, text):
        button = QPushButton(text)
        button_stylesheet = """
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                padding: 8px 16px;
                text-align: center;
                text-decoration: none;
                font-size: 14px;
                border-radius: 4px;
                min-width: 120px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:pressed {
                background-color: #3d8b3d;
            }
        """
        ScalingUtils.set_scaled_stylesheet(self, button_stylesheet, self.scaling_factor)
        return button

    def move_row(self, table, row, model_type, direction):
        try:
            new_row = row + direction
            if direction == -1 and new_row <= 0:
                logger.info(f"Cannot move row {row} above the first row in {model_type}")
                return
            if 0 < new_row < table.rowCount():
                # Store the data of the rows
                data_row1 = [table.item(row, col).text() if table.item(row, col) else "" for col in range(2)]
                data_row2 = [table.item(new_row, col).text() if table.item(new_row, col) else "" for col in range(2)]

                # Swap the data
                for col in range(2):
                    table.setItem(row, col, QTableWidgetItem(data_row2[col]))
                    table.setItem(new_row, col, QTableWidgetItem(data_row1[col]))

                # Update the config
                self.update_config_from_table(table, model_type)

                # Log the move operation
                logger.info(f"Moved row {row} to {new_row} in {model_type}")
        except Exception as e:
            logger.error(f"Error in move_row: {str(e)}")
            logger.error(traceback.format_exc())
            QMessageBox.critical(self, "错误", f"移动模型时发生错误: {str(e)}")

    def update_config_from_table(self, table, model_type):
        try:
            new_order = {}
            for row in range(table.rowCount()):
                model_name = table.item(row, 0).text()
                description = table.item(row, 1).text()
                new_order[model_name] = description
            self.working_config[model_type] = new_order
            logger.info(f"Updated working config for {model_type}")
        except Exception as e:
            logger.error(f"Error in update_config_from_table: {str(e)}")
            logger.error(traceback.format_exc())
            QMessageBox.critical(self, "错误", f"更新配置文件时发生错误: {str(e)}")

    def edit_model(self, table, row, model_type):
        try:
            model_name = table.item(row, 0).text()
            model_info = table.item(row, 1).text()
            dialog = ModelEditDialog(model_name, model_info, self.working_config, self)
            if dialog.exec_():
                updated_info = dialog.get_updated_info()
                self.working_config[model_type][model_name] = updated_info["description"]
                if "config_paths" not in self.working_config:
                    self.working_config["config_paths"] = {}
                self.working_config["config_paths"][model_name] = [updated_info["config_path"],
                                                           updated_info["fast_config_path"]]
                if "model_types" not in self.working_config:
                    self.working_config["model_types"] = {}
                self.working_config["model_types"][model_name] = updated_info["model_type"]
                if "main_tracks" not in self.working_config:
                    self.working_config["main_tracks"] = {}
                self.working_config["main_tracks"][model_name] = updated_info["main_track"]
                table.setItem(row, 1, QTableWidgetItem(updated_info["description"]))
                logger.info(f"Edited model {model_name} in {model_type}")
        except Exception as e:
            logger.error(f"Error in edit_model: {str(e)}")
            logger.error(traceback.format_exc())
            QMessageBox.critical(self, "错误", f"编辑模型时发生错误: {str(e)}")

    def delete_model(self, table, row, model_type):
        try:
            model_name = table.item(row, 0).text()
            reply = QMessageBox.question(self, '删除模型',
                                         f"你确定要删除 '{model_name}'吗?\n（注：这不会删除你的模型和配置文件）",
                                         QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply == QMessageBox.Yes:
                del self.working_config[model_type][model_name]
                if "config_paths" in self.working_config and model_name in self.working_config["config_paths"]:
                    del self.working_config["config_paths"][model_name]
                if "model_types" in self.working_config and model_name in self.working_config["model_types"]:
                    del self.working_config["model_types"][model_name]
                table.removeRow(row)
                self.update_config_from_table(table, model_type)
                logger.info(f"Deleted model {model_name} from {model_type}")
        except Exception as e:
            logger.error(f"Error in delete_model: {str(e)}")
            logger.error(traceback.format_exc())
            QMessageBox.critical(self, "错误", f"删除模型时发生错误: {str(e)}")

    def add_new_model(self, table, model_type):
        try:
            model_name, ok = QInputDialog.getText(self, "添加新模型", "请输入模型名称（放入pretrain）:")
            if ok and model_name and model_name != "None":
                dialog = ModelEditDialog(model_name, "", self.working_config, self)
                if dialog.exec_():
                    updated_info = dialog.get_updated_info()
                    self.working_config[model_type][model_name] = updated_info["description"]
                    if "config_paths" not in self.working_config:
                        self.working_config["config_paths"] = {}
                    self.working_config["config_paths"][model_name] = [updated_info["config_path"], updated_info["fast_config_path"]]
                    if "model_types" not in self.working_config:
                        self.working_config["model_types"] = {}
                    self.working_config["model_types"][model_name] = updated_info["model_type"]
                    if "main_tracks" not in self.working_config:
                        self.working_config["main_tracks"] = {}
                    self.working_config["main_tracks"][model_name] = updated_info["main_track"]
                    self.add_row_to_table(table, model_name, updated_info["description"], model_type)
                    self.update_config_from_table(table, model_type)
                    logger.info(f"Added new model {model_name} to {model_type}")
            elif model_name == "None":
                QMessageBox.warning(self, "无效的模型名称", "你不能添加名为'None'的模型.")
        except Exception as e:
            logger.error(f"Error in add_new_model: {str(e)}")
            logger.error(traceback.format_exc())
            QMessageBox.critical(self, "错误", f"添加新模型时发生错误: {str(e)}")

    def save_config(self):
        try:
            self.original_config.clear()
            self.original_config.update(copy.deepcopy(self.working_config))
            with open(CONFIG_FILE, 'w') as f:
                json.dump(self.original_config, f, ensure_ascii=False, indent=4)
            logger.info("Configuration saved successfully")
            self.accept()
        except Exception as e:
            logger.error(f"Error in save_config: {str(e)}")
            logger.error(traceback.format_exc())
            QMessageBox.critical(self, "错误", f"保存配置文件时发生错误: {str(e)}")

    def set_background_image(self):
        background = QPixmap(":/images/background2.png")
        if background.isNull():
            print("Failed to load background image")
            return

        # 原遮罩只有 alpha=128，动漫底图直接透到控件上，白底黑字全糊。
        # 改成"白底 + 极低不透明度重绘"，只留 4% 的纹理，任何主题下都是浅底深字。
        canvas = QPixmap(background.size())
        canvas.fill(QColor("#ffffff"))
        painter = QPainter(canvas)
        painter.setOpacity(0.10)
        painter.drawPixmap(0, 0, background)
        painter.end()
        background = canvas

        self.background_label = QLabel(self)
        self.background_label.setPixmap(background)
        self.background_label.setScaledContents(True)
        self.background_label.resize(self.size())
        self.background_label.lower()
        self.setAttribute(Qt.WA_StyledBackground, True)

    def resizeEvent(self, event):
        # 背景 label 是独立子控件，不跟着窗口长大会露出底下的深色
        super().resizeEvent(event)
        if self.background_label is not None:
            self.background_label.resize(self.size())

    def apply_styles(self):
        config_editor_dialog_stylesheet = """
            QDialog { background-color: #ffffff; }
            QTabWidget::tab-bar { left: 5px; }
            QTabWidget::pane {
            border: 1px solid #cccccc;
            background-color: rgba(255, 255, 255, 200);
            }
            QTabBar::tab {
                background-color: #f0f0f0;
                border: 1px solid #cccccc;
                padding: 5px 10px;
                margin-right: 2px;
                border-top-left-radius: 5px;
                border-top-right-radius: 5px;
            }
            QTabBar::tab:selected {
                background-color: #ffffff;
                border-bottom-color: #ffffff;
            }
            QTableWidget {
                background-color: rgba(255, 255, 255, 100);
                border: 1px solid #cccccc;
                gridline-color: #ececec;
            }
            QTableWidget::item { padding: 5px; }
            QHeaderView::section {
                background-color: #d0f0c0;
                padding: 5px;
                border: 1px solid #cccccc;
                font-weight: bold;
            }
            QPushButton, QToolButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                padding: 5px 10px;
                text-align: center;
                text-decoration: none;
                font-size: 12px;
                border-radius: 3px;
            }
            QPushButton:hover, QToolButton:hover { background-color: #45a049; }
        """
        ScalingUtils.set_scaled_stylesheet(self, config_editor_dialog_stylesheet, self.scaling_factor)


class ElidedLabel(QLabel):
    """单行标签：文字超出宽度时以 … 截断，完整内容放 tooltip。"""

    def __init__(self, text="", parent=None):
        super().__init__(parent)
        self._full = text or ""
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        super().setText(self._full)
        super().setToolTip(self._full)
        self.setMinimumWidth(0)

    def setText(self, text):
        self._full = text or ""
        super().setText(self._full)
        super().setToolTip(self._full)
        self.update()

    def text(self):
        return self._full

    def paintEvent(self, event):
        painter = QPainter(self)
        metrics = self.fontMetrics()
        elided = metrics.elidedText(self._full, Qt.ElideRight, max(0, self.width() - 2))
        if self.isEnabled():
            painter.setPen(self.palette().color(self.foregroundRole()))
        else:
            painter.setPen(self.palette().color(self.palette().Disabled, self.foregroundRole()))
        painter.drawText(self.rect(), int(self.alignment()), elided)

    def sizeHint(self):
        return QSize(20, self.fontMetrics().height() + 2)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.background_label = None
        self.inference_thread = None
        self.setWindowTitle("MSST GUI v1.4     by 领航员未鸟")
        self.scaling_factor = ScalingUtils.get_scaling_factor()
        logger.info(f"Detected scaling factor: {self.scaling_factor}")
        base_width = 880
        base_height = 1000
        scaled_width = ScalingUtils.scale_size(base_width, self.scaling_factor)
        scaled_height = ScalingUtils.scale_size(base_height, self.scaling_factor)
        self.setGeometry(100, 100, scaled_width, scaled_height)
        self.base_font = QApplication.font()
        scaled_font = ScalingUtils.scale_font(self.base_font, self.scaling_factor)
        QApplication.setFont(scaled_font)
        logger.info(f"Applied font scaling: {self.base_font.pointSize()}pt -> {scaled_font.pointSize()}pt")
        self.setWindowIcon(QIcon(":/images/msst-icon.ico"))

        if sys.platform == 'win32':
            import ctypes
            myappid = 'AliceNavigator.MSST-GUI.v1.4'
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(myappid)

        self.config = load_or_create_config()

        # Create SystemInfoThread and connect its signals
        self.system_info_thread = SystemInfoThread()
        self.system_info_thread.info_signal.connect(self.update_output)
        QTimer.singleShot(100, self.print_system_info)

        # Set default input folder
        self.input_folder = os.path.join(os.getcwd(), 'input')
        if not os.path.exists(self.input_folder):
            os.makedirs(self.input_folder)

        if not os.path.exists('pretrain'):
            os.makedirs('pretrain')

        central_widget = QWidget()
        central_widget.setObjectName("rootWidget")
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(8)
        main_layout.setContentsMargins(12, 12, 12, 10)

        # ---------------- 顶栏：预设 ----------------
        preset_row = QHBoxLayout()
        preset_row.setSpacing(8)
        preset_tag = QLabel("预设")
        preset_tag.setObjectName("fieldLabel")
        preset_row.addWidget(preset_tag)
        self.preset_combo = CustomComboBox()
        self.load_presets()
        preset_row.addWidget(self.preset_combo, 1)
        self.preset_combo.currentIndexChanged.connect(self.load_preset_from_combo)
        self.save_preset_button = QPushButton("保存预设")
        self.save_preset_button.clicked.connect(self.save_preset)
        preset_row.addWidget(self.save_preset_button)
        main_layout.addLayout(preset_row)

        # ---------------- 卡片：模块（2×2） ----------------
        model_card, model_box = self._new_card("模块")
        model_grid = QGridLayout()
        model_grid.setHorizontalSpacing(12)
        model_grid.setVerticalSpacing(6)
        model_grid.setContentsMargins(0, 0, 0, 0)

        self.vocal_model_combo = self.create_model_combo(self.config["vocal_models"])
        self.vocal_model_tooltip = self.create_tooltip_label()
        model_grid.addWidget(self.create_model_section("人声", self.vocal_model_combo,
                                                       self.vocal_model_tooltip), 0, 0)

        self.kara_model_combo = self.create_model_combo(self.config["kara_models"])
        self.kara_model_tooltip = self.create_tooltip_label()
        model_grid.addWidget(self.create_model_section("和声", self.kara_model_combo,
                                                       self.kara_model_tooltip), 0, 1)

        self.reverb_model_combo = self.create_model_combo(self.config["reverb_models"])
        self.reverb_model_tooltip = self.create_tooltip_label()
        model_grid.addWidget(self.create_model_section("混响/去和声", self.reverb_model_combo,
                                                       self.reverb_model_tooltip), 1, 0)

        self.other_model_combo = self.create_model_combo(self.config["other_models"])
        self.other_model_tooltip = self.create_tooltip_label()
        model_grid.addWidget(self.create_model_section("其他", self.other_model_combo,
                                                       self.other_model_tooltip), 1, 1)
        model_grid.setColumnStretch(0, 1)
        model_grid.setColumnStretch(1, 1)
        model_box.addLayout(model_grid)
        self.update_model_combos()
        main_layout.addWidget(model_card)

        # ---------------- 卡片：参数 ----------------
        param_card, param_box = self._new_card("参数")
        param_box.setSpacing(8)

        switch_row = QHBoxLayout()
        switch_row.setSpacing(18)
        self.fast_inference_checkbox = QCheckBox("快速推理")
        self.fast_inference_checkbox.setToolTip(
            "以更低的推理参数换取 3-4 倍速度，SDR 略降，适合大批量处理")
        switch_row.addWidget(self.fast_inference_checkbox)

        self.force_cpu_checkbox = QCheckBox("CPU 推理")
        self.force_cpu_checkbox.setToolTip("即使 CUDA 可用也强制使用 CPU 推理")
        switch_row.addWidget(self.force_cpu_checkbox)

        self.use_tta_checkbox = QCheckBox("TTA")
        self.use_tta_checkbox.setToolTip("测试时增强（TTA）：耗时约三倍，质量略升")
        switch_row.addWidget(self.use_tta_checkbox)
        switch_row.addStretch(1)
        param_box.addLayout(switch_row)

        env_row = QHBoxLayout()
        env_row.setSpacing(8)
        env_tag = QLabel("推理环境")
        env_tag.setObjectName("fieldLabel")
        env_row.addWidget(env_tag)
        self.inference_env_input = QLineEdit()
        self.inference_env_input.setPlaceholderText("推理所用 Python 路径")
        self.inference_env_input.setObjectName("inference_env_input")
        env_row.addWidget(self.inference_env_input, 1)
        self.browse_button = QToolButton()
        self.browse_button.setIcon(QIcon(":/images/hammer-and-anvil.png"))
        self.browse_button.setIconSize(QSize(18, 18))
        self.browse_button.setToolTip("选择推理环境")
        self.browse_button.setObjectName("browse_button")
        self.browse_button.clicked.connect(self.browse_inference_env)
        env_row.addWidget(self.browse_button)
        param_box.addLayout(env_row)
        main_layout.addWidget(param_card)

        # 推理环境的初值与自动保存（重排布局后必须保留，否则输入框是空的）
        self.inference_env_input.setText(self.config.get("inference_env", r'.\env\python.exe'))
        self.inference_env_input.setCursorPosition(0)
        self.inference_env_input.setToolTip(self.inference_env_input.text())
        self.inference_env_input.textChanged.connect(self.save_inference_env)

        # ---------------- 卡片：输入 ----------------
        input_card, input_box = self._new_card("输入")
        folder_row = QHBoxLayout()
        folder_row.setSpacing(6)
        self.input_folder_button = QPushButton("选择文件夹")
        self.input_folder_button.clicked.connect(self.select_input_folder)
        folder_row.addWidget(self.input_folder_button)

        self.input_folder_display = QLineEdit(self.input_folder)
        self.input_folder_display.setReadOnly(True)
        self.input_folder_display.setToolTip(self.input_folder)
        folder_row.addWidget(self.input_folder_display, 1)

        self.open_folder_button = QToolButton()
        self.open_folder_button.setIcon(QIcon(":/images/folder-open.png"))
        self.open_folder_button.setIconSize(QSize(18, 18))
        self.open_folder_button.setToolTip("打开输入文件夹")
        self.open_folder_button.clicked.connect(self.open_input_folder)
        folder_row.addWidget(self.open_folder_button)

        self.open_archive_button = QToolButton()
        self.open_archive_button.setIcon(QIcon(":/images/document-folder.png"))
        self.open_archive_button.setIconSize(QSize(18, 18))
        self.open_archive_button.setToolTip("打开归档文件夹")
        self.open_archive_button.clicked.connect(self.open_archive_folder)
        folder_row.addWidget(self.open_archive_button)
        input_box.addLayout(folder_row)
        main_layout.addWidget(input_card)

        # ---------------- 操作按钮 ----------------
        action_layout = QHBoxLayout()
        action_layout.setSpacing(8)
        self.run_button = QPushButton("开始推理")
        self.run_button.setObjectName("primary")
        self.run_button.setMinimumHeight(ScalingUtils.scale_size(32, self.scaling_factor))
        self.run_button.clicked.connect(self.run_inference)
        action_layout.addWidget(self.run_button, 3)

        self.archive_button = QPushButton("归档结果")
        self.archive_button.clicked.connect(self.run_archive)
        action_layout.addWidget(self.archive_button, 2)

        self.config_editor_button = QPushButton("配置编辑器")
        self.config_editor_button.clicked.connect(self.open_config_editor)
        action_layout.addWidget(self.config_editor_button, 2)
        main_layout.addLayout(action_layout)

        # ---------------- 卡片：运行 ----------------
        run_card, run_box = self._new_card("运行")
        run_box.setSpacing(6)

        progress_head = QHBoxLayout()
        progress_head.setSpacing(8)
        self.progress_label = QLabel("就绪")
        self.progress_label.setObjectName("progressTitle")
        progress_head.addWidget(self.progress_label, 1)
        self.progress_pct = QLabel("")
        self.progress_pct.setObjectName("progressPct")
        progress_head.addWidget(self.progress_pct, 0)
        run_box.addLayout(progress_head)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(6)
        run_box.addWidget(self.progress_bar)

        self.progress_detail = QLabel("")
        self.progress_detail.setObjectName("progressDetail")
        run_box.addWidget(self.progress_detail)

        self.output_console = QTextEdit()
        self.output_console.setObjectName("log")
        self.output_console.setReadOnly(True)
        self.output_console.setMinimumHeight(ScalingUtils.scale_size(250, self.scaling_factor))
        run_box.addWidget(self.output_console, 1)
        main_layout.addWidget(run_card, 1)

        if USE_BACKGROUND_IMAGE:
            self.set_background_image()

        # 兼容旧代码里对 progress_panel 的显隐控制
        self.progress_panel = self.progress_label

        # Connect signals
        self.vocal_model_combo.currentIndexChanged.connect(
            lambda: self.update_tooltip(self.vocal_model_combo, self.vocal_model_tooltip))
        self.kara_model_combo.currentIndexChanged.connect(
            lambda: self.update_tooltip(self.kara_model_combo, self.kara_model_tooltip))
        self.reverb_model_combo.currentIndexChanged.connect(
            lambda: self.update_tooltip(self.reverb_model_combo, self.reverb_model_tooltip))
        self.other_model_combo.currentIndexChanged.connect(
            lambda: self.update_tooltip(self.other_model_combo, self.other_model_tooltip))

        # Initial tooltip update
        self.update_tooltip(self.vocal_model_combo, self.vocal_model_tooltip)
        self.update_tooltip(self.kara_model_combo, self.kara_model_tooltip)
        self.update_tooltip(self.reverb_model_combo, self.reverb_model_tooltip)
        self.update_tooltip(self.other_model_combo, self.other_model_tooltip)

        # 统一主题（按最终尺寸设计，不再随缩放系数二次缩放）
        self.setStyleSheet(THEME_QSS)
        self.center_on_screen()
        logger.info("MainWindow initialization completed")

    def _new_card(self, title):
        card = QFrame()
        card.setObjectName("card")
        box = QVBoxLayout(card)
        box.setContentsMargins(12, 10, 12, 12)
        box.setSpacing(6)
        if title:
            tag = QLabel(title)
            tag.setObjectName("cardTitle")
            box.addWidget(tag)
        return card, box

    def repolish(self, widget):
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        widget.update()

    def check_inference_env(self):
        inference_env = self.inference_env_input.text().strip()
        if inference_env.lower() == 'python':
            # If set to use system Python, check if it's available
            try:
                subprocess.run(['python', '--version'], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                logger.info("Using system Python for inference")
            except subprocess.CalledProcessError:
                logger.error("System Python not found")
                QMessageBox.warning(self, "错误", "系统环境未找到可用的Python，请安装或设置正确的路径")
                return False
        elif not os.path.exists(inference_env):
            logger.error(f"Inference environment not found: {inference_env}")
            QMessageBox.warning(self, "错误", f"推理环境不存在: {inference_env}\n请确认你设置的路径是否正确，或是否完整下载了整合包")
            return False
        return True

    def save_inference_env(self):
        inference_env = self.inference_env_input.text().strip()
        self.config["inference_env"] = inference_env
        self.save_env_config()
        logger.info(f"Saved inference env: {inference_env}")

    def save_env_config(self):
        with open(CONFIG_FILE, 'w') as f:
            json.dump(self.config, f, ensure_ascii=False, indent=4)
        logger.info("Inference env configuration saved")

    @staticmethod
    def create_model_combo(options):
        combo = CustomComboBox()
        combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(10)
        combo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        combo.addItems(options.keys())
        for i, (option, tooltip) in enumerate(options.items()):
            combo.setItemData(i, tooltip, Qt.ToolTipRole)
        return combo

    def create_tooltip_label(self):
        # 模型一句话说明：单行，超长省略；完整描述在悬停提示里
        return ElidedLabel()

    def create_model_section(self, label_text, combo, tooltip_label):
        # 2×2 网格里的一格：小标题 + 下拉 + 一行说明（说明本身可滚动，过长不撑高）
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        label = QLabel(label_text)
        label.setObjectName("fieldLabel")
        layout.addWidget(label)
        layout.addWidget(combo)
        layout.addWidget(tooltip_label)
        return box

    def browse_inference_env(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Python Executable", "", "Python Executable (*.exe);;All Files (*)")
        if file_path:
            self.inference_env_input.setText(file_path)
            self.save_inference_env()

    @staticmethod
    def update_tooltip(combo, tooltip_widget):
        tooltip = combo.itemData(combo.currentIndex(), Qt.ToolTipRole) or ""
        tooltip_widget.setText(tooltip)
        tooltip_widget.setVisible(bool(tooltip))

    def set_background_image(self):
        background = QPixmap(":/images/background3.png")
        if background.isNull():
            print("Failed to load background image")
            return

        overlay = QPixmap(background.size())
        overlay.fill(QColor(255, 255, 255, 128))

        painter = QPainter(background)
        painter.setCompositionMode(QPainter.CompositionMode_SourceOver)
        painter.drawPixmap(0, 0, overlay)
        painter.end()

        self.background_label = QLabel(self)
        self.background_label.setPixmap(background)
        self.background_label.setScaledContents(True)
        self.background_label.resize(self.size())
        self.background_label.lower()
        self.setAttribute(Qt.WA_StyledBackground, True)

    def select_input_folder(self):
        logger.info("Selecting input folder")
        folder = QFileDialog.getExistingDirectory(self, "Select Input Folder", self.input_folder)
        if folder:
            self.input_folder = folder
            self.update_input_folder_display()
            logger.info(f"Selected input folder: {folder}")

    def update_input_folder_display(self):
        self.input_folder_display.setText(self.input_folder)
        self.input_folder_display.setToolTip(self.input_folder)
        self.input_folder_display.setCursorPosition(0)

    def open_input_folder(self):
        if os.path.exists(self.input_folder):
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.input_folder))
        else:
            QMessageBox.warning(self, "错误", "输入文件夹不存在")

    def open_archive_folder(self):
        archive_folder = os.path.join(os.getcwd(), 'archive')
        if os.path.exists(archive_folder):
            QDesktopServices.openUrl(QUrl.fromLocalFile(archive_folder))
        else:
            QMessageBox.warning(self, "错误", "归档文件夹不存在")

    def load_presets(self):
        logger.info("Loading presets")
        if not os.path.exists('presets'):
            os.makedirs('presets')
            logger.info("Created presets directory")
        preset_files = [f for f in os.listdir('presets') if f.endswith('.json')]
        current_preset = self.preset_combo.currentText()
        self.preset_combo.clear()
        self.preset_combo.addItem("Select a preset")  # Default option
        preset_names = [os.path.splitext(f)[0] for f in preset_files]
        self.preset_combo.addItems(preset_names)
        index = self.preset_combo.findText(current_preset)
        if index >= 0:
            self.preset_combo.setCurrentIndex(index)
        logger.debug(f"Loaded presets: {preset_names}")

    def load_preset_from_combo(self, index):
        preset_name = self.preset_combo.itemText(index)
        if preset_name and preset_name != "Select a preset":
            self.load_preset(preset_name)

    @staticmethod
    def convert_none_to_false(value):
        return False if value == "None" else value

    @staticmethod
    def convert_false_to_none(value):
        return "None" if value is False else value

    def load_preset(self, preset_name):
        if not preset_name:
            logger.warning("Attempted to load preset with empty name")
            return

        logger.info(f"Loading preset: {preset_name}")
        try:
            with open(f"presets/{preset_name}.json", "r") as f:
                preset = json.load(f)
            self.vocal_model_combo.setCurrentText(self.convert_false_to_none(preset["vocal_model_name"]))
            self.kara_model_combo.setCurrentText(self.convert_false_to_none(preset["kara_model_name"]))
            self.reverb_model_combo.setCurrentText(self.convert_false_to_none(preset["reverb_model_name"]))
            self.other_model_combo.setCurrentText(self.convert_false_to_none(preset["other_model_name"]))
            self.fast_inference_checkbox.setChecked(preset.get("if_fast", True))
            self.force_cpu_checkbox.setChecked(preset.get("force_cpu", False))
            self.use_tta_checkbox.setChecked(preset.get("use_tta", False))
            logger.info(f"Preset loaded successfully: {preset_name}")
        except FileNotFoundError:
            logger.error(f"Preset file not found: {preset_name}")
            QMessageBox.warning(self, "错误", f"预设文件 '{preset_name}' 不存在")
        except Exception as e:
            logger.error(f"Failed to load preset: {str(e)}", exc_info=True)
            QMessageBox.warning(self, "错误", f"读取配置文件失败: {str(e)}")

    def save_preset(self):
        logger.info("Saving preset")
        name, ok = QInputDialog.getText(self, "保存预设", "请输入预设名:")
        if ok:
            if name.strip():
                preset = {
                    "vocal_model_name": self.convert_none_to_false(self.vocal_model_combo.currentText()),
                    "kara_model_name": self.convert_none_to_false(self.kara_model_combo.currentText()),
                    "reverb_model_name": self.convert_none_to_false(self.reverb_model_combo.currentText()),
                    "other_model_name": self.convert_none_to_false(self.other_model_combo.currentText()),
                    "if_fast": self.fast_inference_checkbox.isChecked(),
                    "force_cpu": self.force_cpu_checkbox.isChecked(),
                    "use_tta": self.use_tta_checkbox.isChecked(),
                    "preset_name": name
                }
                if not os.path.exists('presets'):
                    os.makedirs('presets')
                    logger.info("Created presets directory")
                with open(f"presets/{name}.json", "w") as f:
                    json.dump(preset, f, ensure_ascii=False, indent=4)
                self.load_presets()
                index = self.preset_combo.findText(name)
                if index >= 0:
                    self.preset_combo.setCurrentIndex(index)
                QMessageBox.information(self, "预设已保存", f"已将现有配置保存为预设：'{name}'")
                logger.info(f"Preset saved: {name}")
            else:
                logger.warning("Empty preset name provided")
                QMessageBox.warning(self, "保存失败", "预设名不能为空！")
        else:
            logger.info("Preset save cancelled")

    def get_config_path(self, model, is_fast):
        config_paths = self.config["config_paths"].get(model, [None, None])
        return config_paths[1] if is_fast else config_paths[0]

    def get_model_type(self, model):
        return self.config["model_types"].get(model, "unknown")

    @staticmethod
    def safe_path(path):
        path = os.path.normpath(path)
        path = path.replace('"', '\\"')
        return f'"{path}"'

    def run_inference(self):
        logger.info("Starting inference process")
        inference_env = self.inference_env_input.text().strip()

        # Check inference environment before proceeding
        if not self.check_inference_env():
            return

        if not os.path.exists(self.input_folder):
            logger.warning("Input folder does not exist")
            QMessageBox.warning(self, "错误", "输入文件夹不存在，请确认路径是否正确")
            return

        if not os.listdir(self.input_folder):
            QMessageBox.warning(self, "错误",
                                "输入文件夹是空的，请先添加需处理的音频文件！")
            return

        is_valid, missing_items = self.validate_selected_models()
        if not is_valid:
            logger.error(f"Model validation failed with {len(missing_items)} missing items")
            QApplication.beep()
            organized_missing = self.organize_missing_items(missing_items)
            dialog = QDialog(self)
            dialog.setWindowTitle("模型验证失败")
            dialog.setModal(True)
            dialog.setMinimumSize(600, 400)
            layout = QVBoxLayout(dialog)
            label = QLabel("以下模型或配置文件缺失，请下载并放置到位后重试：")
            label.setWordWrap(True)
            layout.addWidget(label)
            text_edit = QTextEdit()
            text_edit.setReadOnly(True)
            text_edit.setPlainText(organized_missing)
            text_edit.setStyleSheet("""
                    QTextEdit {
                        background-color: #f0f4f8;
                        border: 1px solid #dee2e6;
                        border-radius: 4px;
                        padding: 8px;
                    }
                """)
            layout.addWidget(text_edit)
            button_box = QDialogButtonBox(QDialogButtonBox.Ok)
            button_box.accepted.connect(dialog.accept)
            layout.addWidget(button_box)
            dialog.exec_()
            return

        # Inference
        inference_base = inference_env + ' inference.py'
        fast_inference = self.fast_inference_checkbox.isChecked()
        force_cpu = self.force_cpu_checkbox.isChecked()
        use_tta = self.use_tta_checkbox.isChecked()
        commands = []
        current_input_folder = self.safe_path(self.input_folder)

        def add_command(model, store_dir):
            nonlocal current_input_folder
            if model != "None":
                config_path = self.safe_path(self.get_config_path(model, fast_inference))
                model_type = self.get_model_type(model)
                model_path = self.safe_path(f"pretrain/{model}")
                if config_path and model_type != "unknown":
                    cmd = f"{inference_base} --model_type {model_type} --start_check_point {model_path} --input_folder {current_input_folder} --store_dir {store_dir} --extract_instrumental --config_path {config_path}"
                    if force_cpu:
                        cmd += " --force_cpu"
                    if use_tta:
                        cmd += " --use_tta"
                    commands.append((cmd, store_dir))
                    current_input_folder = store_dir
                    logger.info(f"Added command for {model}: {cmd}")
                else:
                    logger.warning(f"No config file or unknown model type for model: {model}")

        add_command(self.vocal_model_combo.currentText(), "separation_results")
        add_command(self.kara_model_combo.currentText(), "karaoke_results")
        add_command(self.reverb_model_combo.currentText(), "deverb_results")
        add_command(self.other_model_combo.currentText(), "other_results")

        logger.info(f"Inference commands: {commands}")

        self.output_console.clear()
        self.update_output("启动推理.........", color='cyan')
        # self.print_separator()
        labels = {"separation_results": "人声分离", "karaoke_results": "和声分离", "deverb_results": "混响和声分离", "other_results": "其他"}
        self._progress_labels = [labels.get(store_dir, store_dir) for _cmd, store_dir in commands] or ["推理"]
        self._progress_total = max(1, len(commands))
        self.progress_bar.setValue(0)
        self.progress_bar.setObjectName("")
        self.repolish(self.progress_bar)
        self.progress_pct.setText("")
        self.progress_label.setText(f"1/{self._progress_total}  {self._progress_labels[0]}")
        self.progress_detail.setText("准备中…")
        self.progress_panel.setVisible(True)

        self.inference_thread = InferenceThread(commands, self.input_folder)
        self.inference_thread.update_signal.connect(self.process_inference_output)
        self.inference_thread.progress_signal.connect(self.on_inference_progress)
        self.inference_thread.finished_signal.connect(self.inference_finished)
        self.inference_thread.file_organization_signal.connect(self.file_organization_completed)
        self.inference_thread.start()

        self.run_button.setText("终止推理")
        self.run_button.setObjectName("danger")
        self.repolish(self.run_button)
        self.run_button.clicked.disconnect()
        self.run_button.clicked.connect(self.stop_inference)

    def file_organization_completed(self, moved_files, time_taken):
        self.update_output(f"Organized {moved_files} instrumental files in {time_taken:.2f} seconds", color='green')

    def stop_inference(self):
        if hasattr(self, 'inference_thread') and self.inference_thread.isRunning():
            logger.info("Stopping inference process")
            self.inference_thread.stop()
            self.progress_label.setText("已终止")
            self.progress_pct.setText("")
            self.progress_detail.setText("")
            self.update_output("\n正在强制终止推理线程，请稍后...", color='yellow')
            self.inference_thread.wait()
            self.update_output("推理线程已由用户强制终止", color='yellow')
            self.reset_run_button()

    def reset_run_button(self):
        self.run_button.setText("开始推理")
        self.run_button.setObjectName("primary")
        self.repolish(self.run_button)
        self.run_button.clicked.disconnect()
        self.run_button.clicked.connect(self.run_inference)

    def process_inference_output(self, text, is_progress_update):
        cursor = self.output_console.textCursor()
        cursor.movePosition(QTextCursor.End)

        if is_progress_update:
            cursor.movePosition(QTextCursor.StartOfLine, QTextCursor.KeepAnchor)
            cursor.removeSelectedText()
            self.update_output(text, color='#ffa500', auto_newline=False)
        else:
            if text.startswith("使用模块:"):
                self.print_separator(char='=')
                self.update_output(text, color='#6e71ff')
            elif text.startswith("命令:"):
                self.update_output(text, color='yellow', italic=True)
                self.print_separator(char='-')
            elif "error" in text.lower():
                self.update_output(text, color='red')
            elif "warning" in text.lower():
                self.update_output(text, color='orange')
            else:
                self.update_output(text)

        self.output_console.setTextCursor(cursor)
        self.output_console.ensureCursorVisible()

    def on_inference_progress(self, module_index, percent, detail):
        total = getattr(self, "_progress_total", 1) or 1
        overall = (min(module_index, total - 1) + percent / 100.0) / total * 100.0
        self.progress_bar.setValue(int(round(overall)))
        labels = getattr(self, "_progress_labels", [])
        name = labels[module_index] if module_index < len(labels) else ""
        self.progress_label.setText(f"{module_index + 1}/{total}  {name}")
        self.progress_pct.setText(f"{percent}%")
        self.progress_detail.setText(detail or "")

    def inference_finished(self, summary):
        self.reset_run_button()
        if summary.get("failed"):
            reason = summary.get("failed_reason", "推理中断")
            self.progress_label.setText("中断 · " + reason)
            self.progress_pct.setText("")
            self.progress_bar.setObjectName("dangerbar")
            self.repolish(self.progress_bar)
            self.print_separator(char='=')
            self.update_output("推理中断：%s" % reason, color='red', bold=True)
            self.update_output("已完成的模块：%s" % (summary.get("modules") or "无"), color='#ffa500')
            self.print_separator(char='=')
            return
        self.progress_bar.setValue(100)
        self.progress_pct.setText("100%")
        self.progress_label.setText(f"完成 · 用时 {summary.get('total_time', 0):.1f} 秒")
        self.progress_detail.setText(f"共 {summary['total_files']} 个文件")
        self.print_separator(char='=')
        self.update_output("推理完成!", color='green', bold=True)
        self.print_separator(char='=')
        # self.update_output("总结:", color='#6e71ff', bold=True)
        self.update_output(f"总计处理文件: {summary['total_files']} 个", color='#6e71ff')
        self.update_output(f"总计消耗时间: {summary['total_time']:.2f} 秒", color='#6e71ff')
        self.update_output("使用的模块及其保存目录:", color='#6e71ff')
        for module_name, store_dir in summary['modules']:
            self.update_output(f"- {module_name}: {store_dir} ", color='#6e71ff')
        if summary['errors'] > 0:
            self.update_output(f"发生错误计数: {summary['errors']}", color='red')
        # self.print_separator(char='=')
        logger.info(f"Inference summary displayed. Total files: {summary['total_files']}")

    def update_output(self, text, color='white', bold=False, italic=False, auto_newline=True):
        cursor = self.output_console.textCursor()
        format = QTextCharFormat()
        # 裸 gray(#808080) 压在 #17191e 上偏暗，换成对比度更高的灰
        if str(color).lower() == 'gray':
            color = '#8b949e'
        format.setForeground(QColor(color))
        if bold:
            format.setFontWeight(QFont.Bold)
        if italic:
            format.setFontItalic(True)
        cursor.movePosition(QTextCursor.End)
        cursor.insertText(text + ('\n' if auto_newline else ''), format)
        self.output_console.setTextCursor(cursor)
        self.output_console.ensureCursorVisible()

    def print_separator(self, char='-'):
        self.update_output(char * 80, color='gray')

    def validate_selected_models(self):
        missing_items = []
        selected_models = []
        model_categories = [
            ("人声分离模块", self.vocal_model_combo.currentText()),
            ("和声分离模块", self.kara_model_combo.currentText()),
            ("混响和声分离模块", self.reverb_model_combo.currentText()),
            ("其他模块", self.other_model_combo.currentText())
        ]

        for category_name, model_name in model_categories:
            if model_name != "None":
                selected_models.append((category_name, model_name))
        if not selected_models:
            return True, []

        fast_inference = self.fast_inference_checkbox.isChecked()
        for module_name, model in selected_models:
            model_path = os.path.join("pretrain", model)
            if not os.path.exists(model_path):
                missing_items.append(f"{module_name} - 缺失模型文件: {model}")
            config_paths = self.config["config_paths"].get(model, [None, None])
            config_path = config_paths[1] if fast_inference else config_paths[0]
            if not config_path:
                config_type = "快速" if fast_inference else "标准"
                missing_items.append(f"{module_name} - 缺失{config_type}配置文件路径")
            elif not os.path.exists(config_path):
                config_type = "快速" if fast_inference else "标准"
                missing_items.append(f"{module_name} - 缺失{config_type}配置文件: {os.path.basename(config_path)}")
        return len(missing_items) == 0, missing_items

    @staticmethod
    def organize_missing_items(missing_items):
        organized = {}
        for item in missing_items:
            if " - " in item:
                module_part, detail_part = item.split(" - ", 1)
                if module_part not in organized:
                    organized[module_part] = []
                organized[module_part].append(detail_part)
            else:
                if "其他" not in organized:
                    organized["其他"] = []
                organized["其他"].append(item)
        output = []
        for module, items in organized.items():
            output.append(f"【{module}】")
            for item in items:
                output.append(f"  • {item}")
            output.append("")
        output.append("【步骤】")
        output.append("1.请下载上述缺失的模型及其配置文件。")
        output.append("2.将模型放入pretrain文件夹，配置文件放入configs文件夹。")
        output.append("3.重新执行推理。")
        output.append("4.是的，没有也不会做自动下载or更新，我希望它保持完全离线。")
        output.append("\n◆ 只要保证文件正确任何途径下载的模型都是可用的，我应该也会在B站视频简介提供一份网盘分流，可搜索我的ID【领航员未鸟】寻找。")
        return "\n".join(output)

    def run_archive(self):
        logger.info("Starting archive process")

        self.output_console.clear()
        self.update_output("开始进行归档处理...", color='green')
        self.print_separator()

        def archive_output_callback(text):
            self.update_output(text, color='#6e71ff')

        try:
            archive_folders(output_callback=archive_output_callback)

            logger.info("Archive process completed")
            self.print_separator()
            self.update_output("归档完成！", color='green')
            self.print_separator()
        except Exception as e:
            error_msg = f"归档过程中发生错误: {str(e)}"
            logger.error(f"Archive process failed: {error_msg}")
            self.update_output("归档过程发生错误！", color='red')
            self.update_output(error_msg, color='red')
            self.print_separator()
            QMessageBox.critical(
                self,
                "归档错误",
                f"归档过程中发生错误：\n\n{str(e)}\n\n请检查文件是否被其他程序占用，然后重试。"
            )

    def open_config_editor(self):
        dialog = ConfigEditorDialog(self.config, self)
        if dialog.exec_():
            self.config = load_or_create_config()  # Reload the config from file
            self.update_model_combos()

    def filter_available_models(self, options):
        """模型目录(model_config_zh.json)是静态清单，不反映 pretrain/ 的实际文件。
        这里按权重文件是否真实存在过滤下拉项（"None" 恒保留），被隐藏的条目记日志，
        仍可在模型管理对话框中查看/编辑。"""
        available = {}
        missing = []
        for name, desc in options.items():
            if name == "None" or os.path.exists(os.path.join("pretrain", name)):
                available[name] = desc
            else:
                missing.append(name)
        if missing:
            logger.info(f"模型列表隐藏了 {len(missing)} 个 pretrain 中无权重文件的条目: {', '.join(missing)}")
        return available

    def changeEvent(self, event):
        """窗口重新激活（比如从 Finder 删完权重切回来）时对齐模型列表与现实。"""
        if event.type() == QEvent.WindowActivate and hasattr(self, 'vocal_model_combo'):
            self.update_model_combos()
        super().changeEvent(event)

    def update_model_combos(self):
        self.update_single_combo(self.vocal_model_combo, self.vocal_model_tooltip, self.config["vocal_models"])
        self.update_single_combo(self.kara_model_combo, self.kara_model_tooltip, self.config["kara_models"])
        self.update_single_combo(self.reverb_model_combo, self.reverb_model_tooltip, self.config["reverb_models"])
        self.update_single_combo(self.other_model_combo, self.other_model_tooltip, self.config["other_models"])

    def update_single_combo(self, combo, tooltip_label, options):
        current_text = combo.currentText()
        options = self.filter_available_models(options)
        combo.clear()
        combo.addItems(options.keys())
        for i, (option, tooltip) in enumerate(options.items()):
            combo.setItemData(i, tooltip, Qt.ToolTipRole)
        index = combo.findText(current_text)
        if index >= 0:
            combo.setCurrentIndex(index)
        self.update_tooltip(combo, tooltip_label)

    def print_system_info(self):
        self.output_console.clear()
        self.system_info_thread.start()

    def print_with_delay(self, text, color='white', bold=False, italic=False, auto_newline=True, delay=10):
        QMetaObject.invokeMethod(self.system_info_thread, 'print_with_delay',
                                 Qt.QueuedConnection,
                                 Q_ARG(str, text),
                                 Q_ARG(str, color),
                                 Q_ARG(bool, bold),
                                 Q_ARG(bool, italic),
                                 Q_ARG(bool, auto_newline),
                                 Q_ARG(int, delay))

    def center_on_screen(self):
        screen_geometry = QApplication.primaryScreen().geometry()
        x = (screen_geometry.width() - self.width()) // 2
        y = (screen_geometry.height() - self.height()) // 2
        self.move(x, y)


if __name__ == "__main__":
    logger.info("Starting application")
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    app.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)

    # 系统处于深色模式时，Qt 的 WindowText/Text 是白色，而界面样式表里写死了白底 →
    # 白字白底（下拉框内容、模块标签全部消失）。统一钉成浅色调色板，行为不再随系统主题变。
    app.setStyle("Fusion")
    light_palette = QPalette()
    light_palette.setColor(QPalette.Window, QColor("#f2f3f5"))
    light_palette.setColor(QPalette.WindowText, QColor("#1a1a1a"))
    light_palette.setColor(QPalette.Base, QColor("#ffffff"))
    light_palette.setColor(QPalette.AlternateBase, QColor("#f7f8fa"))
    light_palette.setColor(QPalette.Text, QColor("#1a1a1a"))
    light_palette.setColor(QPalette.Button, QColor("#f2f3f5"))
    light_palette.setColor(QPalette.ButtonText, QColor("#1a1a1a"))
    light_palette.setColor(QPalette.ToolTipBase, QColor("#fffbe6"))
    light_palette.setColor(QPalette.ToolTipText, QColor("#1a1a1a"))
    light_palette.setColor(QPalette.Highlight, QColor("#4CAF50"))
    light_palette.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    light_palette.setColor(QPalette.Disabled, QPalette.Text, QColor("#9aa0a6"))
    light_palette.setColor(QPalette.Disabled, QPalette.WindowText, QColor("#9aa0a6"))
    app.setPalette(light_palette)
    remove_screen_splash()
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
