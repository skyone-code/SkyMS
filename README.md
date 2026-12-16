# Sky MS

Sky MS 是面向 macOS 26 的本地音频处理应用：人声分离（MSST / PyMSS）、歌声转换（so-vits-svc）以及分离 → 转换 → 混音的一键翻唱。

## 目录结构

```text
app-src/        SwiftUI 界面与 Python 后端桥接源码
engines/        集成的 MSST 与 SVC 引擎源码
packaging/      Info.plist、启动包装器、图标与菜单栏资源
scripts/        编译与打包脚本
```

## 用户数据目录

```text
~/SkyMS/
├── archive/                 归档
├── input/
│   ├── separation/          人声分离输入
│   └── conversion/          转换输入
├── output/
│   ├── separation/          人声分离输出
│   └── conversion/          转换输出
└── resources/
    ├── models/              模型与底模
    └── runtime/             Python 运行环境
```

## 构建

要求：macOS 26、Xcode Command Line Tools、系统 Python 3.13 与 PyTorch 2.8.0a0 sm75 环境。

```bash
./scripts/build_app.sh
./scripts/package_dmg.sh
```

产物位于 `dist/Sky MS.app` 与 `dist/Sky MS-1.0.dmg`。
