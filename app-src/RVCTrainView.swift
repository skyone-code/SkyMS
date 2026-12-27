import SwiftUI
import AppKit
import UniformTypeIdentifiers

struct RVCTrainView: View {
    @Environment(Backend.self) private var backend
    @AppStorage("train.tab") var trainTab = "rvc"
    @AppStorage("rvc.train.exp") var expName = "my_rvc_model"
    @AppStorage("rvc.train.dataset") var datasetDir = RVC_TRAIN_DATASET_DIR
    @AppStorage("rvc.train.version") var version = "v2"
    @AppStorage("rvc.train.sr") var sr = "40k"
    @AppStorage("rvc.train.f0") var useF0 = true
    @AppStorage("rvc.train.f0method") var f0Method = "rmvpe"
    @AppStorage("rvc.train.workers") var workers = "1"
    @AppStorage("rvc.train.batch") var batchSize = "4"
    @AppStorage("rvc.train.epochs") var totalEpoch = "100"
    @AppStorage("rvc.train.saveEvery") var saveEvery = "10"
    @AppStorage("rvc.train.latestOnly") var latestOnly = false
    @AppStorage("rvc.train.cacheGpu") var cacheGpu = false
    @AppStorage("rvc.train.saveEveryWeights") var saveEveryWeights = false
    @State var info: [String: Any] = [:]
    @State var infoError = ""
    @State var infoLoading = false

    private var experiments: [[String: Any]] {
        (info["experiments"] as? [[String: Any]]) ?? []
    }
    private var datasetCount: Int {
        (info["datasetCount"] as? NSNumber)?.intValue ?? 0
    }
    private var muteInstalled: Bool {
        (info["muteInstalled"] as? Bool) ?? false
    }

    private func payload() -> [String: Any] {
        [
            "exp": expName.trimmingCharacters(in: .whitespacesAndNewlines),
            "datasetDir": datasetDir,
            "version": version,
            "sr": sr,
            "f0": useF0,
            "f0Method": f0Method,
            "workers": Int(workers) ?? 1,
            "batchSize": Int(batchSize) ?? 4,
            "totalEpoch": Int(totalEpoch) ?? 100,
            "saveEvery": Int(saveEvery) ?? 10,
            "latestOnly": latestOnly,
            "cacheGpu": cacheGpu,
            "saveEveryWeights": saveEveryWeights
        ]
    }

    private func runTrain(_ cmd: String) {
        backend.run("./rvc-macos", [ROOT + "/app-src/rvc_bridge.py", cmd, bridgeJSON(payload())]) { code in
            if code == 0 { refreshInfo() }
        }
    }

    private func refreshInfo() {
        if infoLoading { return }
        infoLoading = true
        ModelTool.run("rvc_train_info", [:]) { obj, err in
            infoLoading = false
            if let o = obj, err.isEmpty {
                info = o
                infoError = ""
            } else {
                infoError = err
            }
        }
    }

    private func openDir(_ path: String) {
        try? FileManager.default.createDirectory(atPath: path, withIntermediateDirectories: true)
        NSWorkspace.shared.open(URL(fileURLWithPath: path))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            TrainTabBar(tab: $trainTab)
                .padding(.horizontal, 20).padding(.top, 8)
            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("数据集目录：~/SkyMS/input/conversion/dataset_raw_rvc（直接把音频文件放在该目录，不要嵌套子文件夹）")
                        Text("训练实验：~/SkyMS/output/conversion/training/rvc  ·  模型输出：~/SkyMS/resources/models/RVC/weights/\(expName.isEmpty ? "<实验名>" : expName).pth")
                    }
                    .font(.caption).foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)

                    SectionBox("① 数据集与预处理") {
                        CompactRow("实验名称", help: "最终生成的 RVC 模型名，用于保存到模型管理 → RVC 模型") {
                            TextField("例如 my_voice", text: $expName).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 160, maxWidth: 320)
                        }
                        CompactRow("数据集目录", help: "目录下直接放待训练的音频文件，支持 wav / flac / mp3 / m4a / aac / ogg") {
                            TextField("", text: $datasetDir).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 220, maxWidth: 420)
                            SkyMSSecondaryButton(title: "选择…") {
                                if let d = pickFolder(startDir: datasetDir) { datasetDir = d; refreshInfo() }
                            }.disabled(backend.running)
                            SkyMSSecondaryButton(title: "打开") { openDir(datasetDir) }
                        }
                        HStack(spacing: 10) {
                            Text(infoLoading ? "正在检测数据集…" : "当前数据集音频数：\(datasetCount)")
                                .font(.caption).foregroundStyle(datasetCount > 0 ? Color.secondary : Color.orange)
                            if !muteInstalled {
                                Text("· 尚未安装 mute 静音样本（请到「环境依赖 → RVC 依赖」下载）")
                                    .font(.caption).foregroundStyle(.orange)
                            }
                            if !infoError.isEmpty {
                                Text("· \(infoError)").font(.caption).foregroundStyle(.orange).lineLimit(1)
                            }
                            Spacer()
                        }
                        TwoCol {
                            CompactRow("RVC 版本", help: "推荐 v2（特征 768 维）；v1 仅支持 40k / 48k") {
                                FixedPicker(options: [("v2", "v2（推荐）"), ("v1", "v1（旧版）")], selection: $version, width: 260)
                            }
                            CompactRow("采样率", help: "40k 适合绝大多数人声/歌声；48k 高频更清晰但训练更慢、更吃显存") {
                                FixedPicker(options: [("40k", "40k"), ("48k", "48k"), ("32k", "32k（仅 v2）")], selection: $sr, width: 260)
                            }
                            CompactRow("音高提取算法", help: "rmvpe 抗噪且准确（推荐）；pm 更快但音高精度较低") {
                                FixedPicker(options: [("rmvpe", "rmvpe（推荐）"), ("pm", "pm（快速）")], selection: $f0Method, width: 260)
                                    .disabled(!useF0)
                            }
                            CompactRow("预处理并行数", help: "音频较多时可调大，默认 1 最稳") {
                                TextField("", text: $workers).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260)
                            }
                        }
                        Toggle("使用 F0 音高引导（推荐，歌声/人声必须有；关闭后训练无音高版本）", isOn: $useF0)
                            .toggleStyle(SkyMSLookSwitchStyle()).font(.callout)
                        Text("顺序：数据预处理（切分并重采样）→ 提取音高 F0 与 HuBERT 特征 → 训练模型 → 训练特征检索索引。")
                            .font(.caption).foregroundStyle(.secondary)
                        HStack(spacing: 10) {
                            SkyMSSecondaryButton(title: "打开数据集目录") { openDir(datasetDir) }
                            SkyMSSecondaryButton(title: "打开训练目录") { openDir(RVC_TRAIN_OUTPUT_DIR) }
                            Spacer()
                            SkyMSSecondaryButton(title: "数据预处理") { runTrain("train_preprocess") }.disabled(backend.running)
                            SkyMSSecondaryButton(title: "提取音高与特征") { runTrain("train_extract") }.disabled(backend.running)
                        }
                    }

                    SectionBox("② 训练设置与超参数（RVC）") {
                        TwoCol {
                            CompactRow("批量大小 batch", help: "每步取多少条数据；8G 显存建议 4~8，过大会爆显存") {
                                TextField("", text: $batchSize).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260)
                            }
                            CompactRow("总训练轮数", help: "常见 100~500 轮；达到该轮数后自动保存最终模型并结束") {
                                TextField("", text: $totalEpoch).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260)
                            }
                            CompactRow("保存间隔（轮）", help: "每隔多少轮保存一次 G/D 检查点，用于断点继续训练") {
                                TextField("", text: $saveEvery).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260)
                            }
                        }
                        VStack(alignment: .leading, spacing: 6) {
                            Toggle("只保留最新检查点（节省磁盘空间）", isOn: $latestOnly).toggleStyle(SkyMSLookSwitchStyle())
                            Toggle("缓存数据集到显存（显存充足时加快训练；8G 显存谨慎开启）", isOn: $cacheGpu).toggleStyle(SkyMSLookSwitchStyle())
                            Toggle("每隔保存间隔导出一个可直接推理的小模型（会生成多个 .pth，占空间）", isOn: $saveEveryWeights).toggleStyle(SkyMSLookSwitchStyle())
                        }.font(.callout)
                        HStack(spacing: 10) {
                            Button("开始 / 继续训练") { runTrain("train_model") }
                                .buttonStyle(SkyMSPrimaryButtonStyle())
                                .disabled(backend.running)
                            Text("实验目录已有检查点时会自动从最近一轮继续训练")
                                .font(.caption).foregroundStyle(.secondary)
                            Spacer()
                        }
                    }

                    SectionBox("③ 索引与一键训练") {
                        Text("模型训练完成后自动保存为 \(expName.isEmpty ? "<实验名>" : expName).pth 到模型管理 → RVC 模型；可继续训练特征检索索引提升相似度。")
                            .font(.caption).foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                        HStack(spacing: 10) {
                            SkyMSSecondaryButton(title: "训练特征检索索引") { runTrain("train_index") }.disabled(backend.running)
                            Spacer()
                            Button("一键训练（全流程）") { runTrain("train_all") }
                                .buttonStyle(SkyMSPrimaryButtonStyle())
                                .disabled(backend.running)
                        }
                    }

                    SectionBox("已有训练实验（\(experiments.count)）") {
                        if experiments.isEmpty {
                            Text(infoLoading ? "正在读取训练实验…" : "还没有训练实验；完成数据预处理后会出现在这里。")
                                .font(.caption).foregroundStyle(.secondary)
                        } else {
                            LazyVStack(alignment: .leading, spacing: 0) {
                                ForEach(Array(experiments.enumerated()), id: \.offset) { idx, item in
                                    let name = item["name"] as? String ?? ""
                                    let gt = (item["gt"] as? NSNumber)?.intValue ?? 0
                                    let f768 = (item["feature768"] as? NSNumber)?.intValue ?? 0
                                    let f256 = (item["feature256"] as? NSNumber)?.intValue ?? 0
                                    let f0n = (item["f0"] as? NSNumber)?.intValue ?? 0
                                    let hasWeight = item["weight"] as? Bool ?? false
                                    HStack(spacing: 10) {
                                        VStack(alignment: .leading, spacing: 2) {
                                            Text(name).font(.callout.weight(.medium)).lineLimit(1)
                                            Text("切分 \(gt) · 768特征 \(f768) · 256特征 \(f256) · F0 \(f0n)")
                                                .font(.caption).foregroundStyle(.secondary)
                                        }
                                        Spacer()
                                        Text(hasWeight ? "模型已生成" : (gt > 0 ? "已预处理" : "空实验"))
                                            .font(.caption.weight(.medium))
                                            .foregroundStyle(hasWeight ? Color.green : Color.orange)
                                            .padding(.horizontal, 7).padding(.vertical, 2)
                                            .background(Capsule().fill((hasWeight ? Color.green : Color.orange).opacity(0.14)))
                                        SkyMSSecondaryButton(title: "填入") {
                                            expName = name
                                        }.controlSize(.small)
                                    }
                                    .padding(.vertical, 6).padding(.horizontal, 4)
                                    if idx < experiments.count - 1 { Divider() }
                                }
                            }
                        }
                    }
                }
                .padding(16)
            }
            RunProgress().padding(.horizontal, 16)
            CompactLog().padding(.horizontal, 16).padding(.bottom, 12)
        }
        .skyMSPageHeader(title: "模型训练", sub: "So-VITS-SVC 与 RVC 的预处理、训练与检索索引", icon: "brain.head.profile") {
            TaskStopButton()
            SkyMSRefreshButton(help: "刷新 RVC 训练状态") { refreshInfo() }
                .disabled(backend.running || infoLoading)
        }
        .onAppear { refreshInfo() }
    }
}