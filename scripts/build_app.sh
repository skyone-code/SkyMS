#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$ROOT/dist/Sky MS.app"
W="${SKYMS_WORKSPACE:-$HOME/SkyMS}"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$ROOT/packaging/Info.plist" "$APP/Contents/Info.plist"

mkdir -p "$APP/Contents/Resources/app-src" "$APP/Contents/Resources/engines"
rsync -rt --exclude='__pycache__' --exclude='.DS_Store' --exclude='*.pyc' "$ROOT/app-src/" "$APP/Contents/Resources/app-src/"
rsync -rt --no-links --exclude='__pycache__' --exclude='.DS_Store' --exclude='*.pyc' "$ROOT/engines/msst/" "$APP/Contents/Resources/engines/msst/"
rsync -rt --no-links --exclude='__pycache__' --exclude='.DS_Store' --exclude='*.pyc' "$ROOT/engines/svc/" "$APP/Contents/Resources/engines/svc/"
rsync -rt --no-links --exclude='examples/' --exclude='ckpts/' --exclude='assets/' --exclude='.git/' --exclude='__pycache__' --exclude='.DS_Store' --exclude='*.pyc' --exclude='g2p_chinese_model/' --exclude='chinese_lexicon.txt' "$ROOT/engines/lyric_edit/" "$APP/Contents/Resources/engines/lyric_edit/"
rsync -rt --no-links --exclude='assets/' --exclude='logs' --exclude='.venv' --exclude='__pycache__' --exclude='.DS_Store' --exclude='*.pyc' "$ROOT/engines/rvc/" "$APP/Contents/Resources/engines/rvc/"

cp "$ROOT/packaging/_skyms_runtime.sh" "$ROOT/packaging/svc-macos" "$ROOT/packaging/rvc-macos" "$ROOT/packaging/tela-macos" "$ROOT/packaging/SkyMS-Python" "$ROOT/packaging/lyric-edit" "$ROOT/packaging/启动 Sky MS.command" "$APP/Contents/Resources/"
chmod +x "$APP/Contents/Resources/svc-macos" "$APP/Contents/Resources/rvc-macos" "$APP/Contents/Resources/tela-macos" "$APP/Contents/Resources/SkyMS-Python" "$APP/Contents/Resources/lyric-edit" "$APP/Contents/Resources/启动 Sky MS.command"
cp "$ROOT/packaging/assets/AppIcon.icns" "$ROOT"/packaging/assets/SkyMS-Logo*.png "$ROOT"/packaging/assets/SkyMS-MenuBar*.png "$APP/Contents/Resources/"
cp "$ROOT/scripts/install_runtime.sh" "$APP/Contents/Resources/install-runtime.sh"
chmod +x "$APP/Contents/Resources/install-runtime.sh"
rm -rf "$APP/Contents/Resources/requirements"
cp -R "$ROOT/requirements" "$APP/Contents/Resources/requirements"

# 工作区目录与引擎软链接（首次构建运行时自动准备）
mkdir -p "$W"/{archive,input/separation,input/conversion,output/separation,output/conversion,resources/models,resources/runtime}
mkdir -p "$W"/resources/models/{MSST,SVC,PyMSS,RVC} "$W"/resources/models/SVC/{models,pretrain,pre_trained_model} "$W"/resources/models/MSST/pretrain
mkdir -p "$W"/resources/models/RVC/{weights,indices} "$W"/resources/models/RVC/pretrain/{hubert_base,rmvpe,pretrained_v2,pretrained}
mkdir -p "$W"/input/conversion/dataset_raw_rvc "$W"/output/conversion/training/rvc
# Tela / MiniMax-H3：App 只带轻量桥接；运行时、ffmpeg 与全部模型都放用户目录按需云端下载
mkdir -p "$W"/resources/runtime/tela/{bin,presets,cache,spill}
mkdir -p "$W"/resources/models/Tela/{diffusion_models,text_encoders,vae,vae_approx,controlnet,loras,dwd_adapters,dials,latent_upscale_models,upscale_models,depth_anything_v2,refmods}
mkdir -p "$W"/output/tela
mkdir -p "$W"/input/conversion/{raw,dataset_raw,pipeline,sources} "$W"/output/conversion/{_infer_stage,pipeline,lyric_edit,rvc,training/dataset,training/filelists,logs,release_packs}
mkdir -p "$APP/Contents/Resources/engines/msst" "$APP/Contents/Resources/engines/svc" "$APP/Contents/Resources/engines/rvc/assets"
ln -sfn "$W/resources/models/MSST/pretrain" "$APP/Contents/Resources/engines/msst/pretrain"
mkdir -p "$W"/resources/models/LyricEdit/g2p "$W"/resources/models/LyricEdit/model
LYRIC_G2P_SRC="$APP/Contents/Resources/engines/lyric_edit/src/YingMusicSinger/utils/f5_tts/g2p/sources"
ln -sfn "$W/resources/models/LyricEdit/g2p/g2p_chinese_model" "$LYRIC_G2P_SRC/g2p_chinese_model"
ln -sfn "$W/resources/models/LyricEdit/g2p/chinese_lexicon.txt" "$LYRIC_G2P_SRC/chinese_lexicon.txt"
for n in models pretrain pre_trained_model; do ln -sfn "$W/resources/models/SVC/$n" "$APP/Contents/Resources/engines/svc/$n"; done
ln -sfn "$W/input/conversion/raw" "$APP/Contents/Resources/engines/svc/raw"
ln -sfn "$W/input/conversion/dataset_raw" "$APP/Contents/Resources/engines/svc/dataset_raw"
ln -sfn "$W/output/conversion/_infer_stage" "$APP/Contents/Resources/engines/svc/results"
ln -sfn "$W/output/conversion/training/dataset" "$APP/Contents/Resources/engines/svc/dataset"
ln -sfn "$W/output/conversion/training/filelists" "$APP/Contents/Resources/engines/svc/filelists"
ln -sfn "$W/output/conversion/logs" "$APP/Contents/Resources/engines/svc/logs"
ln -sfn "$W/output/conversion/release_packs" "$APP/Contents/Resources/engines/svc/release_packs"
ln -sfn "$W/resources/runtime/svc-venv" "$APP/Contents/Resources/engines/svc/.venv"
ln -sfn "$W/resources/models/RVC/pretrain/hubert_base" "$APP/Contents/Resources/engines/rvc/assets/hubert_base"
ln -sfn "$W/resources/models/RVC/pretrain/rmvpe" "$APP/Contents/Resources/engines/rvc/assets/rmvpe"
ln -sfn "$W/resources/models/RVC/pretrain/rmvpe.pt" "$APP/Contents/Resources/engines/rvc/assets/rmvpe/rmvpe.pt"
ln -sfn "$W/resources/models/RVC/weights" "$APP/Contents/Resources/engines/rvc/assets/weights"
ln -sfn "$W/resources/models/RVC/indices" "$APP/Contents/Resources/engines/rvc/assets/indices"
ln -sfn "$W/resources/models/RVC/pretrain/pretrained_v2" "$APP/Contents/Resources/engines/rvc/assets/pretrained_v2"
ln -sfn "$W/resources/models/RVC/pretrain/pretrained" "$APP/Contents/Resources/engines/rvc/assets/pretrained"
ln -sfn "$W/output/conversion/training/rvc" "$APP/Contents/Resources/engines/rvc/logs"
ln -sfn "$W/resources/runtime/rvc-venv" "$APP/Contents/Resources/engines/rvc/.venv"
mkdir -p "$APP/Contents/Resources/.runtime"
ln -sfn "$W/resources/runtime/msst-venv" "$APP/Contents/Resources/.runtime/venv"

cd "$APP/Contents/Resources/app-src"
xcrun swiftc -O -parse-as-library -framework SwiftUI -framework AppKit -framework UniformTypeIdentifiers -framework AVFoundation \
  -target x86_64-apple-macos26.0 *.swift -o "$APP/Contents/MacOS/SkyMS"
codesign --force --deep --sign - "$APP"
echo "Built: $APP"
