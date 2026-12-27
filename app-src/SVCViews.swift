import SwiftUI
import AppKit

final class SVCStore: ObservableObject {
    @Published var models: [String] = []
    @Published var configs: [String] = []
    @Published var diffs: [String] = []
    @Published var diffConfigs: [String] = []
    @Published var clusters: [String] = []
    @Published var vocoders: [String] = []
    @Published var workModels: [String] = []
    @Published var devices: [[String: String]] = [["value": "Auto", "label": "自动选择"], ["value": "cpu", "label": "CPU"]]
    @Published var loaded = false
    @Published var loading = false
    var infoCache: [String: (encoder: String, speakers: [String], infoMsg: String)] = [:]

    func refresh(_ backend: Backend, includeDevices: Bool = false, force: Bool = false, done: (() -> Void)? = nil) {
        if loading { return }
        if loaded && !force { done?(); return }
        loading = true
        let payload = bridgeJSON(["name": "list_files", "mode": "both", "devices": includeDevices])
        let started = backend.run("./svc-macos", [ROOT + "/app-src/svc_bridge.py", "tool", payload]) { _ in
            self.loading = false
            if let d = backend.lastObj as? [String: Any] {
                self.models = d["models"] as? [String] ?? []
                self.configs = d["configs"] as? [String] ?? []
                self.diffs = d["diffs"] as? [String] ?? []
                self.diffConfigs = d["diff_configs"] as? [String] ?? []
                self.clusters = d["clusters"] as? [String] ?? []
                self.vocoders = d["vocoders"] as? [String] ?? []
                self.workModels = d["work_models"] as? [String] ?? []
                if let dv = d["devices"] as? [[String: String]] { self.devices = dv }
                self.loaded = true
            }
            done?()
        }
        if !started { loading = false }
    }

    func matchConfig(for model: String) -> String {
        guard model.hasSuffix(".pth") else { return "" }
        let base = String(model.dropLast(4))
        let baseName = (base as NSString).lastPathComponent
        if model.hasPrefix("logs/") {
            let dir = (model as NSString).deletingLastPathComponent
            let generic = (dir as NSString).appendingPathComponent("config.json")
            if configs.contains(generic) { return generic }
            if configs.contains("logs/44k/config.json") { return "logs/44k/config.json" }
            if configs.contains("configs/config.json") { return "configs/config.json" }
            if let c = configs.first(where: { ($0 as NSString).lastPathComponent == "config.json" }) { return c }
            return ""
        }
        if let c = configs.first(where: { $0 == base + ".json" }) { return c }
        if let c = configs.first(where: { ($0 as NSString).lastPathComponent == baseName + ".json" }) { return c }
        return ""
    }

    func matchDiffConfig(for model: String) -> String {
        guard model.hasSuffix(".pt") else { return "" }
        if model.hasPrefix("logs/") {
            if diffConfigs.contains("configs/diffusion.yaml") { return "configs/diffusion.yaml" }
            if let c = diffConfigs.first(where: { ($0 as NSString).lastPathComponent == "diffusion.yaml" }) { return c }
            return ""
        }
        let base = String(model.dropLast(3))
        let baseName = (base as NSString).lastPathComponent
        if let c = diffConfigs.first(where: { $0 == base + ".yaml" }) { return c }
        if let c = diffConfigs.first(where: { ($0 as NSString).lastPathComponent == baseName + ".yaml" }) { return c }
        if let c = diffConfigs.first(where: { $0.hasPrefix(base) && $0.hasSuffix(".yaml") }) { return c }
        return ""
    }
}

func bridgeJSON(_ dict: [String: Any]) -> String {
    let clean = dict.filter { !($0.value is NSNull) }
    guard let d = try? JSONSerialization.data(withJSONObject: clean), let s = String(data: d, encoding: .utf8) else { return "{}" }
    return s
}

struct SVCInferView: View {
    @Environment(Backend.self) private var backend
    @EnvironmentObject var store: SVCStore
    @AppStorage("svc.model") var model = ""
    @AppStorage("svc.config") var config = ""
    @State var modelEncoder = "—"
    @State var configEncoder = "—"
    @AppStorage("svc.spk") var spk = "xixi"
    @AppStorage("svc.diff_model") var diffModel = ""
    @AppStorage("svc.diff_config") var diffConfig = ""
    @AppStorage("svc.cluster") var cluster = ""
    @AppStorage("svc.vocoder") var vocoder = "nsf_hifigan_finetuned"
    @State var infoMsg = "请选择模型"
    @AppStorage("svc.f0p") var f0p = "rmvpe"
    @AppStorage("svc.auto_f0") var autoF0 = false
    @AppStorage("svc.trans") var trans = "0"
    @AppStorage("svc.cr_threshold") var crThreshold = "0.05"
    @AppStorage("svc.cluster_ratio") var clusterRatio = "0"
    @AppStorage("svc.k_step") var kStep = "100"
    @AppStorage("svc.fmt") var fmt = "wav"
    @AppStorage("svc.enhance") var enhance = false
    @AppStorage("svc.only_diff") var onlyDiff = false
    @AppStorage("svc.feature_retrieval") var featureRetrieval = false
    @AppStorage("svc.second_encode") var secondEncode = false
    @AppStorage("svc.spk_mix") var spkMix = false
    @AppStorage("svc.noise_scale") var noiseScale = "0.4"
    @AppStorage("svc.pad") var pad = "0.5"
    @AppStorage("svc.lg") var lg = "1"
    @AppStorage("svc.lgr") var lgr = "0.75"
    @AppStorage("svc.slice_db") var sliceDb = "-50"
    @AppStorage("svc.cl_num") var clNum = "0"
    @AppStorage("svc.eak") var eak = "0"
    @AppStorage("svc.lea") var lea = "0"
    @AppStorage("svc.diffusion_method") var diffusionMethod = "dpm-solver++"
    @AppStorage("svc.diffusion_speedup") var diffusionSpeedup = "10"
    @AppStorage("svc.device") var device = "Auto"
    @AppStorage("svc.output_dir") var outputDir = SVC_OUTPUT_DIR
    @AppStorage("convert.tab") var convertTab = "svc"
    @State var inputs: [String] = []
    @State var outputs: [String] = []
    @State var sourceLabel = "单个音频或文件夹"
    @State var showAdvanced = false
    let f0Options: [(String, String)] = [("rmvpe","rmvpe（推荐）"),("crepe","crepe"),("pm","pm"),("dio","dio"),("harvest","harvest"),("fcpe","fcpe")]
    let audioExts: Set<String> = ["wav","flac","mp3","m4a","aac","ogg","opus","wma"]

    var modelOpts: [(String, String)] { [("", "请选择模型")] + store.models.map { ($0, $0) } }
    var configOpts: [(String, String)] { [("", "不使用配置文件")] + store.configs.map { ($0, $0) } }
    var diffOpts: [(String, String)] { [("", "不使用扩散模型")] + store.diffs.map { ($0, $0) } }
    var diffConfigOpts: [(String, String)] { [("", "不使用扩散配置")] + store.diffConfigs.map { ($0, $0) } }
    var clusterOpts: [(String, String)] { [("", "不使用聚类/特征检索模型")] + store.clusters.map { ($0, $0) } }
    var vocoderOpts: [(String, String)] {
        let v = store.vocoders.isEmpty ? ["nsf_hifigan_finetuned"] : store.vocoders
        return v.map { ($0, $0) }
    }
    var deviceOpts: [(String, String)] {
        store.devices.map { ($0["value"] ?? "Auto", $0["label"] ?? "自动选择") }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ConvertTabBar(tab: $convertTab)
                .padding(.horizontal, 20).padding(.top, 8)
            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    SectionBox("模型与配置") {
                        TwoCol {
                            CompactRow("模型选择") {
                                FixedPicker(options: modelOpts, selection: $model, width: 260) { _ in modelChanged() }
                            }
                            CompactRow("配置文件") {
                                FixedPicker(options: configOpts, selection: $config, width: 260) { _ in loadInfo() }
                            }
                            CompactRow("模型编码器") { Text(modelEncoder).foregroundColor(.secondary) }
                            CompactRow("配置编码器") { Text(configEncoder).foregroundColor(.secondary) }
                            CompactRow("扩散模型", help: "可选；加载扩散模型后启用浅扩散推理") {
                                FixedPicker(options: diffOpts, selection: $diffModel, width: 260) { _ in diffChanged() }
                            }
                            CompactRow("扩散配置") {
                                FixedPicker(options: diffConfigOpts, selection: $diffConfig, width: 260)
                            }
                            CompactRow("聚类/检索模型", help: "可选；特征检索模型为 .pkl 后缀") {
                                FixedPicker(options: clusterOpts, selection: $cluster, width: 260) { v in featureRetrieval = v.lowercased().hasSuffix(".pkl") }
                            }
                            CompactRow("声码器") {
                                FixedPicker(options: vocoderOpts, selection: $vocoder, width: 260)
                            }
                            CompactRow("目标说话人") {
                                TextField("xixi", text: $spk).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 60, maxWidth: 110)
                                SkyMSSecondaryButton(title: "读取模型信息") { loadInfo() }.disabled(backend.running || model.isEmpty)
                            }
                            CompactRow("模型信息") { Text(infoMsg).foregroundColor(.secondary).lineLimit(1) }
                        }
                    }
                    SectionBox("输入音频") {
                        CompactRow("输入源") {
                            SkyMSSecondaryButton(title: "单个音频…") {
                                if let p = pickFile(types: ["wav","flac","mp3","m4a","aac","ogg"], startDir: SVC_INPUT_DIR) {
                                    inputs = [p]; sourceLabel = "单个音频：" + (p as NSString).lastPathComponent; outputs = []
                                }
                            }
                            SkyMSSecondaryButton(title: "选择文件夹…") {
                                if let d = pickFolder(startDir: SVC_INPUT_DIR) {
                                    let list = scanAudio(d)
                                    inputs = list; sourceLabel = "文件夹：" + (d as NSString).lastPathComponent + "（\(list.count) 个音频）"; outputs = []
                                }
                            }
                            SkyMSSecondaryButton(title: "清空") { inputs = []; sourceLabel = "单个音频或文件夹" }
                            Text(sourceLabel).font(.caption).foregroundColor(.secondary).lineLimit(1)
                        }
                        if !inputs.isEmpty {
                            ScrollView {
                                VStack(alignment: .leading, spacing: 2) {
                                    ForEach(inputs, id: \.self) { p in Text((p as NSString).lastPathComponent).font(.caption).foregroundColor(.secondary).lineLimit(1) }
                                }.frame(maxWidth: .infinity, alignment: .leading)
                            }.frame(maxHeight: 44).padding(.leading, 114)
                        }
                    }
                    SectionBox("输出") {
                        CompactRow("输出目录") {
                            TextField("", text: $outputDir).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 140, maxWidth: 360)
                            SkyMSSecondaryButton(title: "选择文件夹…") { if let p = pickFolder(startDir: outputDir) { outputDir = p } }.fixedSize()
                            SkyMSSecondaryButton(title: "在访达打开") { NSWorkspace.shared.open(URL(fileURLWithPath: outputDir)) }.fixedSize()
                            SkyMSSecondaryButton(title: "恢复默认") { outputDir = SVC_OUTPUT_DIR }.fixedSize()
                                .disabled(outputDir == SVC_OUTPUT_DIR)
                        }
                        if !outputs.isEmpty {
                            HStack(spacing: 10) {
                                Spacer()
                                ForEach(outputs, id: \.self) { o in HStack(spacing: 4) { Text((o as NSString).lastPathComponent).font(.caption).lineLimit(1); OpenPathButton(path: o, title: "打开结果") } }
                            }
                        }
                    }
                    SectionBox("常用参数") {
                        TwoCol {
                            CompactRow("f0 预测器", help: "遇到哑音可更换预测器；crepe 为原 F0 使用均值滤波器") {
                                FixedPicker(options: f0Options, selection: $f0p, width: 260)
                            }
                            CompactRow("变调", help: "半音数量，可为正负；升高八度填 12") { TextField("", text: $trans).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                            CompactRow("输出格式") { FixedPicker(options: [("wav","wav"),("flac","flac"),("mp3","mp3")], selection: $fmt, width: 260) }
                            CompactRow("推理设备", help: "默认自动选择，可选检测到的 CUDA 显卡或 CPU") {
                                FixedPicker(options: deviceOpts, selection: $device, width: 260)
                            }
                        }
                        Divider()
                        HStack(spacing: 8) {
                            Text("恢复默认会重置模型选择、常用参数、高级参数与输出目录")
                                .font(.caption).foregroundColor(.secondary)
                            Spacer(minLength: 8)
                            SkyMSSecondaryButton(title: "恢复默认参数") { resetDefaults() }
                                .help("恢复 So-VITS-SVC 推理默认参数并清除记忆")
                        }
                    }
                    VStack(alignment: .leading, spacing: 0) {
                        Button {
                            showAdvanced.toggle()
                        } label: {
                            HStack(spacing: 8) {
                                Image(systemName: "chevron.right")
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(.secondary)
                                    .rotationEffect(.degrees(showAdvanced ? 90 : 0))
                                Image(systemName: "slider.horizontal.3")
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(SkyMSTheme.accent)
                                Text("高级设置").font(.callout.weight(.semibold)).foregroundStyle(.primary)
                                Text("一般不动")
                                    .font(.caption2.weight(.medium))
                                    .foregroundStyle(.secondary)
                                    .padding(.horizontal, 7).padding(.vertical, 2)
                                    .background(Capsule().fill(Color.primary.opacity(0.07)))
                                Spacer()
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        if showAdvanced {
                            Divider().padding(.vertical, 10)
                            VStack(alignment: .leading, spacing: 10) {
                                TwoCol {
                                    CompactRow("F0 过滤阈值", help: "仅 crepe 有效，范围 0-1；降低可减少跑调但增加哑音") { TextField("", text: $crThreshold).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                                    CompactRow("浅扩散步数", help: "仅使用扩散模型时有效，1-1000，越大越接近扩散模型结果") { TextField("", text: $kStep).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                                    CompactRow("混合比例", help: "聚类/特征检索混合比例 0-1，0 不启用；提升相似度但可能咬字下降") { TextField("", text: $clusterRatio).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                                    CompactRow("切片阈值") { TextField("", text: $sliceDb).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                                    CompactRow("自动切片（秒）", help: "0 为默认方式；爆显存时可设此处强制切片") { TextField("", text: $clNum).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                                    CompactRow("noise_scale", help: "建议不要改动，会影响音质") { TextField("", text: $noiseScale).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                                    CompactRow("pad 秒数", help: "首尾补静音避免异响") { TextField("", text: $pad).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                                    CompactRow("交叉淡入 lg", help: "自动切片后人声不连贯可调整；影响推理速度，建议默认 1 秒") { TextField("", text: $lg).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                                    CompactRow("交叉保留 lgr", help: "舍弃每段头尾的交叉保留比例 0-1") { TextField("", text: $lgr).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                                    CompactRow("响度融合 lea", help: "输入源响度包络替换输出响度包络融合比例，越靠近 1 越使用输出包络") { TextField("", text: $lea).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                                    CompactRow("增强器音域", help: "NSF-HIFIGAN 增强器自适应更高音域，单位半音，默认 0") { TextField("", text: $eak).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                                    CompactRow("扩散采样器") { FixedPicker(options: ["dpm-solver++","dpm-solver","pndm","ddim","unipc"].map { ($0, $0) }, selection: $diffusionMethod, width: 260) }
                                    CompactRow("扩散加速倍数", help: "默认 10 倍") { TextField("", text: $diffusionSpeedup).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                                }
                                Divider()
                                VStack(alignment: .leading, spacing: 8) {
                                    Toggle("自动 f0 预测", isOn: $autoF0).toggleStyle(SkyMSLookSwitchStyle()).help("配合聚类模型效果更好；仅限语音转换，歌声不要勾选（会跑调），且会使变调失效")
                                    Toggle("NSF_HIFIGAN 增强", isOn: $enhance).toggleStyle(SkyMSLookSwitchStyle()).help("对训练集少的模型有音质增强，对训练好的模型可能有反效果，默认关闭")
                                    Toggle("全扩散推理", isOn: $onlyDiff).toggleStyle(SkyMSLookSwitchStyle()).help("不使用 So-VITS-SVC 模型，仅用扩散模型完整推理，不建议使用")
                                    Toggle("二次编码", isOn: $secondEncode).toggleStyle(SkyMSLookSwitchStyle())
                                    Toggle("特征检索", isOn: $featureRetrieval).toggleStyle(SkyMSLookSwitchStyle())
                                    Toggle("动态声线融合（暂未开放）", isOn: $spkMix).toggleStyle(SkyMSLookSwitchStyle()).disabled(true)
                                }
                            }
                            .padding(.top, 2)
                        }
                    }
                    .padding(.horizontal, 16).padding(.vertical, 14)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .skyMSCard()
                }
                .padding(16)
            }
            RunProgress().padding(.horizontal, 16)
            CompactLog().padding(.horizontal, 16).padding(.bottom, 12)
        }
        .skyMSPageHeader(title: "声音转换", sub: "So-VITS-SVC 歌声转换 · 自动读取 models 与 logs/44k、configs 中的模型和配置", icon: "music.note") {
            if backend.running {
                TaskStopButton()
            } else {
                Button("开始转换") { infer() }.buttonStyle(SkyMSPrimaryButtonStyle()).disabled(inputs.isEmpty || model.isEmpty)
            }
            SkyMSRefreshButton(help: "刷新模型与选项") { refreshAndDefaults(force: true) }
                .disabled(backend.running)
        }
        .onAppear {
            refreshAndDefaults(force: false)
            DispatchQueue.main.async { NSApp.keyWindow?.makeFirstResponder(nil) }
        }
    }

    func scanAudio(_ dir: String) -> [String] {
        var result: [String] = []
        let fm = FileManager.default
        if let en = fm.enumerator(at: URL(fileURLWithPath: dir), includingPropertiesForKeys: nil) {
            for case let url as URL in en {
                if audioExts.contains(url.pathExtension.lowercased()) { result.append(url.path) }
            }
        }
        return result.sorted()
    }
    func refreshAndDefaults(force: Bool) {
        if force { store.infoCache.removeAll() }
        store.refresh(backend, includeDevices: true, force: force) {
            if force || model.isEmpty || !store.models.contains(model) {
                pickDefaultModel()
            } else if !config.isEmpty && !store.configs.contains(config) {
                config = ""
            }
            if !diffModel.isEmpty && !store.diffs.contains(diffModel) { diffModel = ""; diffConfig = "" }
            if !diffConfig.isEmpty && !store.diffConfigs.contains(diffConfig) { diffConfig = "" }
            if !cluster.isEmpty && !store.clusters.contains(cluster) { cluster = "" }
            if !store.vocoders.isEmpty && !store.vocoders.contains(vocoder) { vocoder = store.vocoders[0] }
            if !deviceOpts.contains(where: { $0.0 == device }) { device = "Auto" }
            if !diffModel.isEmpty && (diffConfig.isEmpty || !store.diffConfigs.contains(diffConfig)) { diffChanged() }
            if !model.isEmpty && (config.isEmpty || !store.configs.contains(config)) { modelChanged() }
            else { loadInfo() }
        }
    }
    func resetDefaults() {
        model = ""; config = ""; diffModel = ""; diffConfig = ""; cluster = ""
        vocoder = "nsf_hifigan_finetuned"; spk = "xixi"
        f0p = "rmvpe"; autoF0 = false; trans = "0"; crThreshold = "0.05"; clusterRatio = "0"
        kStep = "100"; fmt = "wav"; enhance = false; onlyDiff = false; featureRetrieval = false
        secondEncode = false; spkMix = false; noiseScale = "0.4"; pad = "0.5"; lg = "1"
        lgr = "0.75"; sliceDb = "-50"; clNum = "0"; eak = "0"; lea = "0"
        diffusionMethod = "dpm-solver++"; diffusionSpeedup = "10"; device = "Auto"
        outputDir = SVC_OUTPUT_DIR
        refreshAndDefaults(force: true)
    }
    func pickDefaultModel() {
        if store.models.contains("models/xixi_11600.pth") {
            model = "models/xixi_11600.pth"
        } else if let firstModel = store.models.first(where: { $0.hasPrefix("models/") }) {
            model = firstModel
        } else {
            model = store.models.first ?? ""
        }
        modelChanged()
    }
    func modelChanged() {
        config = store.matchConfig(for: model)
        loadInfo()
    }
    func diffChanged() {
        diffConfig = store.matchDiffConfig(for: diffModel)
    }
    func loadInfo(force: Bool = false) {
        if model.isEmpty { infoMsg = "请先选择模型"; modelEncoder = "—"; return }
        let key = model + "|" + config
        if !force, let cached = store.infoCache[key] {
            let enc = cached.encoder
            modelEncoder = enc.isEmpty ? "—" : enc
            configEncoder = modelEncoder
            if let first = cached.speakers.first, !cached.speakers.contains(spk) { spk = first }
            infoMsg = cached.infoMsg
            return
        }
        let payload = bridgeJSON(["name": "pack_info", "model": model, "config": config])
        backend.run("./svc-macos", [ROOT + "/app-src/svc_bridge.py", "tool", payload]) { code in
            if code == 0 {
                let enc = backend.lastJSON["encoder"] as? String ?? ""
                let sp = backend.lastJSON["speakers"] as? String ?? ""
                configEncoder = enc.isEmpty ? "—" : enc; modelEncoder = enc.isEmpty ? "—" : enc
                let list = sp.components(separatedBy: ",").filter { !$0.isEmpty }
                if !list.isEmpty, !list.contains(spk) { spk = list[0] }
                let msg = list.isEmpty ? "已读取配置" : "可用说话人：" + list.joined(separator: "、")
                infoMsg = msg
                store.infoCache[key] = (enc, list, msg)
            } else { infoMsg = "读取失败，请检查模型/配置路径" }
        }
    }
    func infer() {
        var o: [String: Any] = ["inputs": inputs, "model": model, "config": config, "spk": spk,
                                "trans": Int(trans) ?? 0, "auto_f0": autoF0, "f0p": f0p, "cluster": cluster,
                                "cr": clusterRatio, "k_step": kStep, "format": fmt, "output_dir": outputDir,
                                "enhance": enhance, "only_diff": onlyDiff, "shallow": !diffModel.isEmpty,
                                "feature_retrieval": featureRetrieval, "second_encode": secondEncode,
                                "noise": noiseScale, "pad": pad, "lg": lg, "lgr": lgr, "slice_db": sliceDb,
                                "cl_num": clNum, "eak": eak, "cr_threshold": crThreshold, "lea": lea,
                                "device": device, "method": diffusionMethod, "speedup": diffusionSpeedup]
        if !diffModel.isEmpty { o["diff_model"] = diffModel; o["diff_config"] = diffConfig }
        backend.run("./svc-macos", [ROOT + "/app-src/svc_bridge.py", "infer", bridgeJSON(o)]) { _ in
            outputs = backend.lastJSON["outputs"] as? [String] ?? []
        }
    }
}

struct SVCTrainView: View {
    @Environment(Backend.self) private var backend
    @EnvironmentObject var store: SVCStore
    @AppStorage("train.tab") var trainTab = "svc"
    @State var encoder = "vec768l12"
    @State var f0p = "rmvpe"
    @State var useDiff = true
    @State var volAug = false
    @State var skipLoudnorm = false
    @State var tinyEnable = false
    @State var numProcesses = "1"
    @State var logInterval = "10"
    @State var evalInterval = "200"
    @State var keepCkpts = "10"
    @State var batchSize = "4"
    @State var lr = "0.0001"
    @State var amp = "bf16"
    @State var allInMem = false
    @State var diffWorkers = "4"
    @State var diffCacheAll = false
    @State var diffBatch = "2"
    @State var diffLr = "0.0001"
    @State var diffLog = "10"
    @State var diffVal = "500"
    @State var diffCacheDev = "cpu"
    @State var diffAmp = "bf16"
    @State var diffForceSave = "0"
    @State var diffKMax = false
    @State var training = false
    @State var diffEncoder = "vec768l12"
    @State var rawDirs = ""
    let encoders = [("vec256l9","vec256l9（ContentVec 256，旧版 v1，不推荐）"),("vec768l12","vec768l12（ContentVec 768，推荐）"),("vec768l12_tiny","vec768l12_tiny"),("hubertsoft","hubertsoft"),("whisper-ppg","whisper-ppg"),("cnhubertlarge","cnhubertlarge"),("dphubert","dphubert"),("wavlmbase+","wavlmbase+"),("whisper-ppg-large","whisper-ppg-large")]
    let amps = [("fp32","fp32"),("fp16","fp16"),("bf16","bf16")]

    func commonTrainDict() -> [String: Any] {
        ["log_interval": logInterval, "eval_interval": evalInterval, "keep_ckpts": keepCkpts, "batch_size": batchSize,
         "lr": lr, "amp_dtype": amp, "all_in_mem": allInMem, "num_processes": numProcesses,
         "diff_num_workers": diffWorkers, "diff_cache_all_data": diffCacheAll, "diff_batch_size": diffBatch,
         "diff_lr": diffLr, "diff_interval_log": diffLog, "diff_interval_val": diffVal, "diff_cache_device": diffCacheDev,
         "diff_amp_dtype": diffAmp, "diff_force_save": diffForceSave, "diff_k_step_max": diffKMax]
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            TrainTabBar(tab: $trainTab)
                .padding(.horizontal, 20).padding(.top, 8)
            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    Text("数据集目录：~/SkyMS/input/conversion/dataset_raw")
                        .font(.caption).foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    SectionBox("① 数据集预处理") {
                        CompactRow("数据集目录") {
                            SkyMSSecondaryButton(title: "识别数据集") {
                                ensureWorkspace()
                                let fm = FileManager.default
                                let base = SVC_DATASET_DIR
                                let dirs = ((try? fm.contentsOfDirectory(atPath: base)) ?? []).filter { (try? fm.attributesOfItem(atPath: base + "/" + $0)[.type]) as? FileAttributeType == .typeDirectory }
                                rawDirs = dirs.isEmpty ? "未找到数据集，请检查 input/conversion/dataset_raw 文件夹" : dirs.joined(separator: "、")
                            }.disabled(backend.running)
                            SkyMSSecondaryButton(title: "打开输入目录") {
                                ensureWorkspace()
                                NSWorkspace.shared.open(URL(fileURLWithPath: SVC_DATASET_DIR))
                            }
                            Text(rawDirs.isEmpty ? "数据集目录：~/SkyMS/input/conversion/dataset_raw" : rawDirs).font(.caption).foregroundColor(.secondary).lineLimit(1)
                        }
                        TwoCol {
                            CompactRow("训练编码器", help: "训练扩散模型请选 vec768l12 / hubertsoft / whisper-ppg，并确保 So-VITS-SVC 与扩散模型编码器一致") {
                                FixedPicker(options: encoders, selection: $encoder, width: 260)
                            }
                            CompactRow("f0 预测器", help: "crepe 抗噪最强但预处理慢；rmvpe 推荐") {
                                FixedPicker(options: [("crepe","crepe"),("pm","pm"),("dio","dio"),("harvest","harvest"),("rmvpe","rmvpe"),("fcpe","fcpe")], selection: $f0p, width: 260)
                            }
                            CompactRow("预处理线程数", help: "可大幅加快预处理速度；过大容易爆显存，12G 显存建议设为 2") {
                                TextField("", text: $numProcesses).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260)
                            }
                        }
                        VStack(alignment: .leading, spacing: 6) {
                            Toggle("是否使用浅扩散模型（预处理时生成浅扩散特征，不训练可关闭省空间）", isOn: $useDiff).toggleStyle(SkyMSLookSwitchStyle())
                            Toggle("启用响度嵌入和音量增强（仅支持 vec768l12，对数据集质量要求更高）", isOn: $volAug).toggleStyle(SkyMSLookSwitchStyle())
                            Toggle("启用 TINY 训练（实时专用模型，显存更低速度更快但质量削减；仅支持 vec768 且必须打开响度嵌入）", isOn: $tinyEnable).toggleStyle(SkyMSLookSwitchStyle())
                            Toggle("跳过响度匹配（已用音频软件处理过响度可勾选）", isOn: $skipLoudnorm).toggleStyle(SkyMSLookSwitchStyle())
                        }.font(.callout)
                        HStack(spacing: 10) {
                            SkyMSSecondaryButton(title: "重新生成配置文件") { backend.run("./svc-macos", [ROOT + "/app-src/svc_bridge.py", "regen_config", "{}"]) }.disabled(backend.running)
                            Spacer()
                            Button("数据预处理") {
                                backend.run("./svc-macos", [ROOT + "/app-src/svc_bridge.py", "preprocess", bridgeJSON(["encoder":encoder,"f0":f0p,"use_diff":useDiff,"vol_aug":volAug,"skip_loudnorm":skipLoudnorm,"num_processes":numProcesses,"tiny_enable":tinyEnable])])
                            }.buttonStyle(SkyMSPrimaryButtonStyle()).disabled(backend.running)
                        }
                    }
                    SectionBox("② 训练设置与超参数（So-VITS-SVC）") {
                        TwoCol {
                            CompactRow("评估日志间隔") { TextField("", text: $logInterval).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                            CompactRow("验证保存间隔") { TextField("", text: $evalInterval).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                            CompactRow("保留最新模型数", help: "超出数量的旧模型会被删除；设置为 0 则永不删除") { TextField("", text: $keepCkpts).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                            CompactRow("批量大小 batch", help: "每步取多少条数据；大 batch 有助于训练但显著增加显存占用，6G 显存建议 4") { TextField("", text: $batchSize).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                            CompactRow("学习率", help: "一般不用动；batch 较大可适当增大，强烈不建议超过 0.0002（有炸炉风险）") { TextField("", text: $lr).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                            CompactRow("训练数据类型", help: "fp16 可能更快、显存更低，但容易炸炉") {
                                FixedPicker(options: amps, selection: $amp, width: 260)
                            }
                        }
                        Toggle("加载所有数据集到内存中（硬盘 IO 低且内存远大于数据集体积时启用，可显著加快训练）", isOn: $allInMem).toggleStyle(SkyMSLookSwitchStyle()).font(.callout)
                        HStack {
                            Spacer()
                            Button("写入配置文件") { backend.run("./svc-macos", [ROOT + "/app-src/svc_bridge.py", "write_config", bridgeJSON(commonTrainDict())]) }.buttonStyle(SkyMSPrimaryButtonStyle()).disabled(backend.running)
                        }
                    }
                    SectionBox("② 扩散模型训练设置") {
                        TwoCol {
                            CompactRow("num_workers", help: "电脑配置较高时可将这里设置为 0 加快训练速度") { TextField("", text: $diffWorkers).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                            CompactRow("缓存数据设备", help: "显卡显存充足时选 cuda 以加快训练速度") {
                                FixedPicker(options: [("cuda","显存 cuda"),("cpu","内存 cpu")], selection: $diffCacheDev, width: 260)
                            }
                            CompactRow("扩散数据类型") {
                                FixedPicker(options: [("fp32","fp32"),("fp16","fp16")], selection: $diffAmp, width: 260)
                            }
                            CompactRow("扩散批量大小", help: "根据显存设置；6G 显存可设 48，但不要超过数据集总数量的 1/4") { TextField("", text: $diffBatch).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                            CompactRow("扩散学习率") { TextField("", text: $diffLr).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                            CompactRow("扩散日志间隔") { TextField("", text: $diffLog).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                            CompactRow("扩散验证保存间隔", help: "批量较大时可适当减少，但不建议设置为 1000 以下") { TextField("", text: $diffVal).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                            CompactRow("强制保留间隔", help: "只有该步数倍数的模型会被保留，其余删除；设为与验证步数相同则每个模型都保留") { TextField("", text: $diffForceSave).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                        }
                        VStack(alignment: .leading, spacing: 6) {
                            Toggle("只训练 100 步深度的浅扩散模型（加快训练并提高质量，代价是无法执行超过 100 步的浅扩散推理）", isOn: $diffKMax).toggleStyle(SkyMSLookSwitchStyle())
                            Toggle("是否缓存数据（加快训练速度；关闭可省显存/内存但变慢）", isOn: $diffCacheAll).toggleStyle(SkyMSLookSwitchStyle())
                        }.font(.callout)
                    }
                    SectionBox("③ 开始训练") {
                        TwoCol {
                            CompactRow("扩散模型编码器") {
                                FixedPicker(options: [("vec768l12","vec768l12"),("hubertsoft","hubertsoft"),("whisper-ppg","whisper-ppg")], selection: $diffEncoder, width: 260)
                            }
                            CompactRow("继续训练") {
                                Toggle("继续上一次的训练进度", isOn: $training).toggleStyle(SkyMSLookSwitchStyle())
                            }
                        }
                        HStack(spacing: 10) {
                            Button("从头开始训练") {
                                backend.run("./svc-macos", [ROOT + "/app-src/svc_bridge.py", "train_sovits", bridgeJSON(["encoder":encoder,"tiny":tinyEnable,"continue":false])])
                            }.buttonStyle(SkyMSPrimaryButtonStyle()).disabled(backend.running)
                            SkyMSSecondaryButton(title: "继续 So-VITS-SVC 训练") {
                                backend.run("./svc-macos", [ROOT + "/app-src/svc_bridge.py", "train_sovits", bridgeJSON(["encoder":encoder,"tiny":tinyEnable,"continue":true])])
                            }.disabled(backend.running)
                            SkyMSSecondaryButton(title: "训练聚类模型") {
                                backend.run("./svc-macos", [ROOT + "/app-src/svc_bridge.py", "kmeans", "{\"gpu\":true}"])
                            }.disabled(backend.running)
                            SkyMSSecondaryButton(title: "训练特征检索模型") {
                                backend.run("./svc-macos", [ROOT + "/app-src/svc_bridge.py", "train_index", "{}"])
                            }.disabled(backend.running)
                            Spacer()
                        }
                        Divider()
                        HStack(spacing: 10) {
                            Button("从头训练扩散模型") {
                                backend.run("./svc-macos", [ROOT + "/app-src/svc_bridge.py", "train_diff", bridgeJSON(["encoder":diffEncoder,"k_step_max":diffKMax ? "100" : "0","continue":false])])
                            }.buttonStyle(SkyMSPrimaryButtonStyle()).disabled(backend.running)
                            SkyMSSecondaryButton(title: "继续训练扩散模型") {
                                backend.run("./svc-macos", [ROOT + "/app-src/svc_bridge.py", "train_diff", bridgeJSON(["encoder":diffEncoder,"k_step_max":diffKMax ? "100" : "0","continue":true])])
                            }.disabled(backend.running)
                            Spacer()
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
            SkyMSRefreshButton(help: "刷新模型列表") {
                store.refresh(backend, force: true)
            }
            .disabled(backend.running)
        }
        .onAppear {
            if !store.loaded { store.refresh(backend) }
            DispatchQueue.main.async { NSApp.keyWindow?.makeFirstResponder(nil) }
        }
    }
}


// MARK: - 模型训练分页（So-VITS-SVC / RVC）

struct TrainTabBar: View {
    @Binding var tab: String
    var body: some View {
        SkySegmentedTabs(selection: $tab, items: [
            SkySegmentedTabItem("svc", "So-VITS-SVC", icon: "music.mic"),
            SkySegmentedTabItem("rvc", "RVC", icon: "waveform.badge.mic")
        ], compact: true)
    }
}

struct TrainView: View {
    @AppStorage("train.tab") var tab = "svc"
    var body: some View {
        Group {
            if tab == "rvc" { RVCTrainView() } else { SVCTrainView() }
        }
        .onAppear {
            if let t = ProcessInfo.processInfo.environment["SKYMS_TRAIN_TAB"], ["svc", "rvc"].contains(t) {
                tab = t
            }
        }
    }
}
