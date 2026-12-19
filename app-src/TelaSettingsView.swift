import SwiftUI
import AppKit

// MARK: - Tela 全局设置 Store

struct TelaCacheItem: Identifiable {
    let id = UUID()
    let name: String
    let size: Int64
    let path: String
}

final class TelaSettingsStore: ObservableObject {
    @Published var loaded = false
    @Published var modelsDir = ""
    @Published var crf = 12
    @Published var notify = true
    @Published var vramBudget = "auto"
    @Published var ramBudget = "auto"
    @Published var gpuLimit = "off"
    @Published var preloadCodecs = "auto"
    @Published var spark = "on"
    @Published var sparkReuse = "auto"
    @Published var spectral = "off"
    @Published var stepCache = "off"
    @Published var videoCodec = "libx264"
    @Published var videoPreset = ""
    @Published var previewMode = "linear"
    @Published var extraArgs = ""
    @Published var textQuant = "auto"
    @Published var textEncoder = ""
    @Published var vaeFile = ""
    @Published var vaeEnc = "auto"
    @Published var vaeDec = "auto"
    @Published var depthModel = ""
    @Published var cacheDir = ""

    @Published var defaultModelsDir = ""
    @Published var defaultCacheDir = ""
    @Published var outputDir = ""
    @Published var depthDir = ""
    @Published var engineVersion = ""
    @Published var textEncoders: [String] = []
    @Published var vaes: [String] = []

    @Published var cacheTotal: Int64 = 0
    @Published var cacheFree: Int64 = 0
    @Published var cacheBusy = false
    @Published var cacheItems: [TelaCacheItem] = []

    @Published var saving = false
    @Published var message = ""
    @Published var errorText = ""

    private func str(_ d: [String: Any], _ k: String, _ def: String = "") -> String {
        if let s = d[k] as? String { return s }
        if let n = d[k] as? NSNumber { return n.stringValue }
        return def
    }
    private func int(_ d: [String: Any], _ k: String, _ def: Int) -> Int {
        if let n = d[k] as? NSNumber { return n.intValue }
        if let s = d[k] as? String, let v = Int(s) { return v }
        return def
    }
    private func bool(_ d: [String: Any], _ k: String, _ def: Bool) -> Bool {
        if let b = d[k] as? Bool { return b }
        if let n = d[k] as? NSNumber { return n.boolValue }
        return def
    }

    private func apply(_ obj: [String: Any]) {
        if let s = obj["settings"] as? [String: Any] {
            modelsDir = str(s, "models_dir")
            crf = int(s, "crf", 12)
            notify = bool(s, "notify", true)
            vramBudget = str(s, "vram_budget", "auto")
            ramBudget = str(s, "ram_budget", "auto")
            gpuLimit = str(s, "gpu_limit", "off")
            preloadCodecs = str(s, "preload_codecs", "auto")
            spark = str(s, "spark", "on")
            sparkReuse = str(s, "spark_reuse", "auto")
            spectral = str(s, "spectral", "off")
            stepCache = str(s, "step_cache", "off")
            videoCodec = str(s, "video_codec", "libx264")
            videoPreset = str(s, "video_preset")
            previewMode = str(s, "preview_mode", "linear")
            extraArgs = str(s, "extra_args")
            textQuant = str(s, "text_quant", "auto")
            textEncoder = str(s, "text_encoder")
            vaeFile = str(s, "vae_file")
            vaeEnc = str(s, "vae_enc", "auto")
            vaeDec = str(s, "vae_dec", "auto")
            depthModel = str(s, "depth_model")
            cacheDir = str(s, "cache_dir")
        }
        if let p = obj["paths"] as? [String: Any] {
            defaultModelsDir = str(p, "default_models_dir")
            defaultCacheDir = str(p, "default_cache_dir")
            outputDir = str(p, "output_dir")
            depthDir = str(p, "depth_dir")
        }
        if let e = obj["engine"] as? [String: Any] { engineVersion = str(e, "version") }
        if let a = obj["text_encoders"] as? [String] { textEncoders = a }
        if let a = obj["vaes"] as? [String] { vaes = a }
        loaded = true
    }

    func load(completion: (() -> Void)? = nil) {
        TelaBridge.run("settings_get", [:]) { obj, err in
            if let o = obj, (o["ok"] as? Bool) == true {
                self.apply(o)
                self.errorText = ""
            } else {
                self.errorText = err.isEmpty ? "读取 Tela 设置失败" : err
            }
            completion?()
        }
    }

    func save(completion: (() -> Void)? = nil) {
        if saving { return }
        saving = true
        message = "保存中…"
        errorText = ""
        let body: [String: Any] = [
            "models_dir": modelsDir.trimmingCharacters(in: .whitespacesAndNewlines),
            "crf": crf, "notify": notify,
            "vram_budget": vramBudget, "ram_budget": ramBudget,
            "gpu_limit": gpuLimit, "preload_codecs": preloadCodecs,
            "spark": spark, "spark_reuse": sparkReuse,
            "spectral": spectral, "step_cache": stepCache,
            "video_codec": videoCodec,
            "video_preset": videoPreset,
            "preview_mode": previewMode,
            "extra_args": extraArgs.trimmingCharacters(in: .whitespacesAndNewlines),
            "text_quant": textQuant, "text_encoder": textEncoder,
            "vae_file": vaeFile, "vae_enc": vaeEnc, "vae_dec": vaeDec,
            "depth_model": depthModel.trimmingCharacters(in: .whitespacesAndNewlines),
            "cache_dir": cacheDir.trimmingCharacters(in: .whitespacesAndNewlines),
        ]
        TelaBridge.run("settings_set", ["settings": body]) { obj, err in
            self.saving = false
            if let o = obj, (o["ok"] as? Bool) == true {
                self.apply(o)
                self.message = "已保存，下一次任务生效"
                self.errorText = ""
                self.loadCache()
                completion?()
            } else {
                let msg = err.isEmpty ? "保存失败" : err
                self.message = ""
                self.errorText = msg
            }
        }
    }

    func loadCache() {
        TelaBridge.run("cache_info", [:]) { obj, _ in
            guard let o = obj, (o["ok"] as? Bool) == true else { return }
            self.cacheTotal = Int64((o["total"] as? NSNumber)?.int64Value ?? 0)
            self.cacheFree = Int64((o["free"] as? NSNumber)?.int64Value ?? 0)
            self.cacheBusy = o["busy"] as? Bool ?? false
            if let items = o["items"] as? [[String: Any]] {
                self.cacheItems = items.map { it in
                    TelaCacheItem(name: it["name"] as? String ?? "",
                                  size: Int64((it["size"] as? NSNumber)?.int64Value ?? 0),
                                  path: it["path"] as? String ?? "")
                }
            }
            if let d = o["dir"] as? String, self.cacheDir.isEmpty { _ = d }
        }
    }

    func clearCache(completion: (() -> Void)? = nil) {
        message = "正在清理缓存…"
        errorText = ""
        TelaBridge.run("cache_clear", [:]) { obj, err in
            if let o = obj, (o["ok"] as? Bool) == true {
                let freed = Int64((o["freed"] as? NSNumber)?.int64Value ?? 0)
                self.message = "缓存已清理，释放 \(ByteCountFormatter.string(fromByteCount: freed, countStyle: .file))"
                self.loadCache()
                completion?()
            } else {
                self.errorText = err.isEmpty ? "清理缓存失败" : err
                self.message = ""
            }
        }
    }
}

// MARK: - 小控件

struct TelaSeg: View {
    let options: [(String, String)]
    @Binding var selection: String
    var body: some View {
        HStack(spacing: 2) {
            ForEach(options.indices, id: \.self) { i in
                let opt = options[i]
                Button {
                    if selection != opt.0 { selection = opt.0 }
                } label: {
                    Text(opt.1)
                        .font(.callout)
                        .lineLimit(1)
                        .padding(.horizontal, 10).padding(.vertical, 4)
                        .background(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .fill(selection == opt.0 ? SkyMSTheme.accent.opacity(0.26) : Color.clear)
                        )
                        .foregroundColor(selection == opt.0 ? .primary : .secondary)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(2)
        .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(Color.primary.opacity(0.06)))
    }
}

struct TelaSettingRow<Content: View>: View {
    let title: String
    var help: String? = nil
    let content: () -> Content
    init(_ title: String, help: String? = nil, @ViewBuilder content: @escaping () -> Content) {
        self.title = title; self.help = help; self.content = content
    }
    var body: some View {
        HStack(alignment: .top, spacing: 16) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.callout.weight(.medium))
                if let help, !help.isEmpty {
                    Text(help).font(.caption).foregroundColor(.secondary).fixedSize(horizontal: false, vertical: true)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            content().frame(maxWidth: 360, alignment: .trailing)
        }
        .padding(.vertical, 6)
    }
}

// MARK: - Tela 设置弹窗（对齐小肥猴 6 个页签）

struct TelaSettingsSheet: View {
    @ObservedObject var store: TelaSettingsStore
    var doctorSummary: [String: Any] = [:]
    var onSaved: (() -> Void)? = nil
    @Environment(\.dismiss) private var dismiss

    @State private var tab = "gpu"
    @State private var showClearConfirm = false
    @State private var skills: [TelaSkill] = []
    @State private var skillRows: [[String: Any]] = []
    @State private var skillBusy = ""
    @State private var skillNote = ""
    @State private var skillError = ""
    @State private var skillLoadedOnce = false
    @State private var mcpCopied = ""

    private let tabs: [(String, String)] = [
        ("gen", "常规"), ("gpu", "显卡与速度"), ("model", "模型精度"),
        ("cache", "缓存"), ("ai", "AI 控制"), ("skills", "配套 Skills"),
    ]

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 10) {
                Image(systemName: "gearshape.fill").foregroundStyle(SkyMSTheme.accent)
                VStack(alignment: .leading, spacing: 1) {
                    Text("Tela 设置").font(.headline)
                    Text("MiniMax-H3 / Tela \(store.engineVersion.isEmpty ? "" : store.engineVersion) · 全局配置写入 ~/SkyMS/config/tela_settings.json")
                        .font(.caption).foregroundColor(.secondary)
                }
                Spacer()
                Button("关闭") { dismiss() }
            }
            .padding(.horizontal, 18).padding(.top, 14).padding(.bottom, 10)

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 4) {
                    ForEach(tabs, id: \.0) { t in
                        Button {
                            tab = t.0
                        } label: {
                            Text(t.1)
                                .font(.callout.weight(tab == t.0 ? .semibold : .regular))
                                .padding(.horizontal, 12).padding(.vertical, 6)
                                .background(
                                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                                        .fill(tab == t.0 ? SkyMSTheme.accent.opacity(0.22) : Color.clear)
                                )
                                .overlay(
                                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                                        .strokeBorder(tab == t.0 ? SkyMSTheme.accent.opacity(0.45) : Color.clear, lineWidth: 1)
                                )
                                .foregroundColor(tab == t.0 ? .primary : .secondary)
                        }.buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 18).padding(.vertical, 8)
            }
            .background(Color.primary.opacity(0.03))
            Divider()

            ScrollView {
                VStack(alignment: .leading, spacing: 6) {
                    switch tab {
                    case "gen": generalPane
                    case "gpu": gpuPane
                    case "model": modelPane
                    case "cache": cachePane
                    case "ai": aiPane
                    default: skillsPane
                    }
                }
                .padding(18)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(minHeight: 520)

            Divider()
            HStack(spacing: 10) {
                if store.saving { ProgressView().controlSize(.small) }
                if !store.errorText.isEmpty {
                    Text(store.errorText).font(.caption).foregroundColor(.red).lineLimit(2).textSelection(.enabled)
                } else if !store.message.isEmpty {
                    Text(store.message).font(.caption).foregroundColor(.secondary)
                } else {
                    Text("修改后点击「保存并应用」，下一条任务开始生效").font(.caption).foregroundColor(.secondary)
                }
                Spacer()
                Button("重新读取") { store.load(); store.loadCache() }
                Button("打开输出文件夹") {
                    let d = store.outputDir.isEmpty ? (WORKSPACE + "/output/tela") : store.outputDir
                    try? FileManager.default.createDirectory(atPath: d, withIntermediateDirectories: true)
                    NSWorkspace.shared.open(URL(fileURLWithPath: d))
                }
                Button("保存并应用") {
                    store.save { onSaved?() }
                }
                .buttonStyle(SkyMSPrimaryButtonStyle())
                .disabled(store.saving)
            }
            .padding(.horizontal, 18).padding(.vertical, 10)
        }
        .frame(minWidth: 820, idealWidth: 880, minHeight: 650, idealHeight: 700)
        .onAppear {
            if !store.loaded { store.load() }
            store.loadCache()
            loadSkills()
            loadSkillCatalog()
        }
        .alert("清理 Tela 缓存？", isPresented: $showClearConfirm) {
            Button("取消", role: .cancel) {}
            Button("清空", role: .destructive) { store.clearCache() }
        } message: {
            Text("会删除 \(store.cacheDir) 里的全部缓存和临时分片，不会删除模型和成片；下次使用 tela 时会重新生成。")
        }
    }

    // MARK: 常规
    private var generalPane: some View {
        VStack(alignment: .leading, spacing: 4) {
            TelaSettingRow("模型目录", help: "留空使用 SkyMS 默认的 ~/SkyMS/resources/models/Tela；也可以指向 ComfyUI 的 models 目录。更改后请重新检查模型。") {
                HStack(spacing: 6) {
                    TextField(store.defaultModelsDir.isEmpty ? "默认目录" : store.defaultModelsDir, text: $store.modelsDir)
                        .textFieldStyle(.roundedBorder).frame(width: 240)
                    Button("选择…") { if let p = pickFolder(startDir: store.defaultModelsDir) { store.modelsDir = p } }
                    Button("默认") { store.modelsDir = "" }
                }
            }
            TelaSettingRow("成片码率", help: "H.264 的 CRF，数字越小画质越好、文件越大。0 是无损，文件很大，有些播放器可能打不开。") {
                TelaSeg(options: [("0", "无损"), ("8", "8"), ("12", "12"), ("16", "16"), ("20", "20")],
                        selection: Binding(get: { String(store.crf) }, set: { store.crf = Int($0) ?? 12 }))
            }
            TelaSettingRow("编码预设", help: "对应 tela --video-preset，影响编码速度和压缩率；默认留空由 Tela / 显卡编码器决定。显卡编码常用 p1–p7（p1 最快、p7 最小），CPU 编码常用 fast / medium / slow。") {
                FixedPicker(options: [("", "默认"), ("p1", "p1（最快）"), ("p2", "p2"), ("p3", "p3"), ("p4", "p4（均衡）"), ("p5", "p5"), ("p6", "p6"), ("p7", "p7（最小）"), ("fast", "fast"), ("medium", "medium"), ("slow", "slow")],
                            selection: $store.videoPreset, width: 170)
            }
            TelaSettingRow("出片提醒", help: "生成完成时播放提示音（系统通知将在后续版本接入）。") {
                Toggle("", isOn: $store.notify).labelsHidden()
            }
            Divider().padding(.vertical, 6)
            HStack(spacing: 8) {
                Text("Tela 运行时").font(.callout.weight(.medium))
                Spacer()
                Text(store.engineVersion.isEmpty ? "未检测到 Tela 运行时" : store.engineVersion)
                    .font(.caption).foregroundColor(.secondary).textSelection(.enabled)
            }
            Text("输出目录：\(store.outputDir.isEmpty ? (WORKSPACE + "/output/tela") : store.outputDir)")
                .font(.caption).foregroundColor(.secondary).textSelection(.enabled)
        }
    }

    // MARK: 显卡与速度
    private var gpuLimitBinding: Binding<Double> {
        Binding(get: { Double(store.gpuLimit) ?? 100 }, set: { v in
            let p = Int(v.rounded())
            store.gpuLimit = p >= 100 ? "off" : String(p)
        })
    }
    private var gpuLimitText: String { store.gpuLimit == "off" ? "不限" : "\(store.gpuLimit)%" }

    private var gpuPane: some View {
        VStack(alignment: .leading, spacing: 4) {
            VStack(alignment: .leading, spacing: 3) {
                Text(store.engineVersion.isEmpty ? "Tela 内核未检测到" : "Tela 内核 \(store.engineVersion)")
                    .font(.callout.weight(.semibold))
                let gpu = doctorSummary["gpu"] as? String ?? ""
                let total = (doctorSummary["vram_total_mb"] as? NSNumber)?.doubleValue ?? 0
                if !gpu.isEmpty {
                    Text(String(format: "%@ · 显存 %.0f GB", gpu, total / 1024.0))
                        .font(.caption).foregroundColor(.secondary)
                } else {
                    Text("在 Tela 页面点一次「检查环境」可显示显卡和显存；单卡机器无需选择显卡。")
                        .font(.caption).foregroundColor(.secondary)
                }
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 10).fill(Color.primary.opacity(0.04)))

            TelaSettingRow("显存上限", help: "限制 Tela 最多用多少显存。默认「自动」按显卡大小留 1–2GB 给桌面和别的程序；不限制可能挤爆显存变慢甚至像卡死。") {
                FixedPicker(options: [("auto", "自动"), ("4gb", "4 GB"), ("6gb", "6 GB"), ("8gb", "8 GB"), ("12gb", "12 GB"), ("16gb", "16 GB"), ("24gb", "24 GB"), ("unlimited", "不限制")],
                            selection: $store.vramBudget, width: 170)
            }
            TelaSettingRow("内存预算", help: "限制 Tela 使用的系统内存，默认「自动」按可用内存调度；内存紧张时选较小档位，避免和系统 / 浏览器抢内存。") {
                FixedPicker(options: [("auto", "自动"), ("8gb", "8 GB"), ("12gb", "12 GB"), ("16gb", "16 GB"), ("24gb", "24 GB")],
                            selection: $store.ramBudget, width: 170)
            }
            TelaSettingRow("GPU 占用上限", help: "让 Tela 生成时别把显卡吃满，留一点给别的程序。往左越省、越慢；默认「不限」最快。") {
                HStack(spacing: 8) {
                    Slider(value: gpuLimitBinding, in: 10...100, step: 5)
                        .frame(width: 170).disabled(false)
                    Text(gpuLimitText).font(.callout.monospacedDigit()).frame(width: 48, alignment: .trailing)
                }
            }
            TelaSettingRow("编码器常驻内存", help: "开了编码更快，但要 40GB 以上空闲内存（本机 16GB 内存建议保持自动或关）。") {
                TelaSeg(options: [("auto", "自动"), ("on", "开"), ("off", "关")], selection: $store.preloadCodecs)
            }
            TelaSettingRow("Spark 加速", help: "Tela 的稀疏注意力：除开头 2 步外只算最相关的 20% 注意力。开着快，关掉画质更接近 ComfyUI，但明显变慢，长视频更慢。") {
                TelaSeg(options: [("on", "开（快）"), ("off", "关（画质优先）")], selection: $store.spark)
            }
            TelaSettingRow("Spark 分块复用", help: "Spark 开着时，相邻几步沿用上一步的分块结果，少算一点、更快。默认由 Tela 决定；画面有异常再关掉试试。") {
                TelaSeg(options: [("auto", "默认"), ("on", "开"), ("off", "关")], selection: $store.sparkReuse)
            }
            TelaSettingRow("Spectral 提速", help: "前几步先用小画面算，后面恢复原尺寸，Tela 实测快约 26%–29%，不多占显存。「极速」连参考图、参考视频一起缩，再快 7%–10%；分窗口、续写、重绘、二采、Remake 等不兼容任务会自动不开。") {
                TelaSeg(options: [("off", "关"), ("on", "开"), ("speed", "极速")], selection: $store.spectral)
            }
            TelaSettingRow("LiteCa 步数缓存", help: "多步生成时复用前几步的结果，Tela 实测快 1.7–1.8 倍。只对 10 步以上的确定性 ODE 采样器有用；不足 10 步、Turbo 8 步、分窗口、ControlNet 会自动不开。") {
                TelaSeg(options: [("off", "关"), ("liteca", "开")], selection: $store.stepCache)
            }
            TelaSettingRow("成片编码", help: "显卡编码（NVENC）出片更快，画质和 CPU 编码几乎一样；显卡编码用不了时自动退回 CPU。") {
                TelaSeg(options: [("libx264", "CPU"), ("nvenc", "显卡")], selection: $store.videoCodec)
            }
            TelaSettingRow("采样实时预览", help: "生成中在右侧预览窗显示去噪画面。linear 零显存、不联网；auto / TAEH3 需要本机模型目录已有 TAEH3 预览权重（可在「模型管理 → H3 视频」下载约 9.9 MB 的 TAEH3 实时预览解码器），没有时自动退回 linear，不会偷偷联网下载。关 = 不启动实时预览。") {
                FixedPicker(options: [("linear", "linear（默认）"), ("auto", "自动（本地 TAEH3）"), ("taeh3_12", "TAEH3 12 fps"), ("taeh3_24", "TAEH3 24 fps"), ("off", "关")],
                            selection: $store.previewMode, width: 190)
            }
            TelaSettingRow("额外启动参数", help: "原样追加在 tela render 参数后面，例如 --cuda-graph auto；不懂请留空。") {
                TextField("可留空", text: $store.extraArgs).textFieldStyle(.roundedBorder).frame(width: 260)
            }
        }
    }

    // MARK: 模型精度
    private var modelPane: some View {
        VStack(alignment: .leading, spacing: 4) {
            TelaSettingRow("文本编码器精度", help: "自动：Tela 在 text_encoders 里自己挑（有 4 位优先用 4 位，省显存、编码更快）。指定后模型目录里要有对应文件。") {
                TelaSeg(options: [("auto", "自动"), ("int8", "int8"), ("w4a8", "4位 w4a8"), ("nvfp4a8", "NVFP4 · 50系")], selection: $store.textQuant)
            }
            TelaSettingRow("文本编码器", help: "仅列出模型目录 text_encoders 下的文件；Tela 需要 Qwen3-VL 32B 的对应版本，选错会在生成时报错。") {
                FixedPicker(options: fileOptions(store.textEncoders, current: store.textEncoder, defaultLabel: "默认（自动）"),
                            selection: $store.textEncoder, width: 280)
            }
            TelaSettingRow("视频 VAE 文件", help: "默认自动扫描模型目录 vae 文件夹。文件改过名、扫不出来时手动选；SkyMS 会用软链接视图映射成 Tela 认识的标准文件名。fp16 文件只用来读参考素材，出片仍要 int8 版。") {
                FixedPicker(options: fileOptions(store.vaes, current: store.vaeFile, defaultLabel: "自动扫描（默认）"),
                            selection: $store.vaeFile, width: 280)
            }
            TelaSettingRow("视频 VAE 编码", help: "读参考视频、参考图用的精度。fp16 更准，但要有 minimax_h3_video_vae_fp16 文件，也更占显存。") {
                TelaSeg(options: [("auto", "默认"), ("int8", "int8"), ("fp16", "fp16")], selection: $store.vaeEnc)
            }
            TelaSettingRow("视频 VAE 解码", help: "出片用的精度。int4 更省显存、画质略降；RTX 50 系不支持，选了会启动失败。") {
                TelaSeg(options: [("auto", "默认"), ("int8", "int8"), ("int4", "int4")], selection: $store.vaeDec)
            }
            TelaSettingRow("人脸白模深度模型", help: "Depth-Anything-V2 模型文件夹（含 config.json / model.safetensors）。留空 = 自动使用 \(store.depthDir.isEmpty ? "默认 depth_anything_v2" : store.depthDir)。") {
                HStack(spacing: 6) {
                    TextField("留空自动", text: $store.depthModel).textFieldStyle(.roundedBorder).frame(width: 230)
                    Button("选择…") { if let p = pickFolder(startDir: store.depthDir) { store.depthModel = p } }
                    Button("默认") { store.depthModel = "" }
                }
            }
            Text("当前模型目录：\(store.defaultModelsDir)")
                .font(.caption).foregroundColor(.secondary).textSelection(.enabled).padding(.top, 4)
        }
    }

    private func fileOptions(_ files: [String], current: String, defaultLabel: String) -> [(String, String)] {
        var out: [(String, String)] = [("", defaultLabel)]
        for f in files { out.append((f, f)) }
        if !current.isEmpty && !files.contains(current) {
            out.append((current, current + "（文件不存在）"))
        }
        return out
    }

    // MARK: 缓存
    private var cachePane: some View {
        VStack(alignment: .leading, spacing: 4) {
            TelaSettingRow("Tela 缓存位置", help: "Tela 把文本编码器转换结果、提示词编码和显存不足时转存到硬盘的临时分片放这里，可能有几十 GB。留空 = 默认 \(store.defaultCacheDir)。改了以后旧位置不会自动搬，可用下面清理缓存删掉。") {
                HStack(spacing: 6) {
                    TextField(store.defaultCacheDir.isEmpty ? "默认缓存目录" : store.defaultCacheDir, text: $store.cacheDir)
                        .textFieldStyle(.roundedBorder).frame(width: 250)
                    Button("选择…") { if let p = pickFolder(startDir: store.defaultCacheDir) { store.cacheDir = p } }
                    Button("默认") { store.cacheDir = "" }
                }
            }
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 3) {
                    Text("缓存占用").font(.callout.weight(.medium))
                    Text(cacheSummary).font(.caption).foregroundColor(.secondary).fixedSize(horizontal: false, vertical: true)
                }
                Spacer()
                Button("刷新") { store.loadCache() }
                Button("清理缓存…") { showClearConfirm = true }.disabled(store.cacheBusy)
            }
            .padding(10)
            .background(RoundedRectangle(cornerRadius: 10).fill(Color.primary.opacity(0.04)))
            if store.cacheBusy {
                Text("检测到 Tela 正在运行，暂时不能清理缓存；请等任务结束或停止任务后再清理。")
                    .font(.caption).foregroundColor(.orange)
            }
            if !store.cacheItems.isEmpty {
                Text("缓存内容（前 12 项）").font(.caption).foregroundColor(.secondary).padding(.top, 4)
                ForEach(Array(store.cacheItems.prefix(12))) { it in
                    HStack(spacing: 8) {
                        Image(systemName: "folder").foregroundColor(.secondary)
                        Text(it.name).font(.caption).lineLimit(1).truncationMode(.middle)
                        Spacer()
                        Text(ByteCountFormatter.string(fromByteCount: it.size, countStyle: .file))
                            .font(.caption.monospacedDigit()).foregroundColor(.secondary)
                    }
                    .padding(.vertical, 2)
                }
            }
        }
    }
    private var cacheSummary: String {
        let total = ByteCountFormatter.string(fromByteCount: store.cacheTotal, countStyle: .file)
        if store.cacheFree > 0 {
            let free = ByteCountFormatter.string(fromByteCount: store.cacheFree, countStyle: .file)
            return "共 \(total)，所在磁盘剩余 \(free)"
        }
        return "共 \(total)"
    }

    // MARK: AI 控制
    private var mcpPythonPath: String {
        FileManager.default.isExecutableFile(atPath: "/usr/bin/python3") ? "/usr/bin/python3" : "/usr/bin/env"
    }
    private var mcpArgumentsPrefix: [String] {
        mcpPythonPath == "/usr/bin/env" ? ["python3"] : []
    }
    private var mcpScriptPath: String { ROOT + "/app-src/sky_tela_mcp.py" }
    private var mcpConfigJSON: String {
        let args = mcpArgumentsPrefix + [mcpScriptPath]
        let obj: [String: Any] = ["mcpServers": ["sky-ms-tela": ["command": mcpPythonPath, "args": args]]]
        if let d = try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys]),
           let s = String(data: d, encoding: .utf8) { return s }
        return "{}"
    }
    private var mcpShellCommand: String {
        let args = (mcpArgumentsPrefix + [mcpScriptPath]).map { "\"\($0)\"" }.joined(separator: " ")
        return "\(mcpPythonPath) \(args)"
    }
    private var mcpCodexCommand: String { "codex mcp add sky-ms-tela -- \(mcpShellCommand)" }
    private var mcpClaudeCommand: String { "claude mcp add sky-ms-tela -- \(mcpShellCommand)" }
    private var mcpReady: Bool { FileManager.default.fileExists(atPath: mcpScriptPath) }

    private var aiPane: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                Text("AI 控制（MCP Server）").font(.headline)
                Spacer()
                HStack(spacing: 5) {
                    Image(systemName: mcpReady ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                        .foregroundColor(mcpReady ? .green : .orange)
                    Text(mcpReady ? "MCP 脚本就绪" : "缺少 MCP 脚本").font(.caption).foregroundColor(.secondary)
                }
            }
            Text("Sky MS 内置轻量 stdio MCP 服务器，Claude Code、Codex、Cursor 等支持 MCP 的 AI 客户端可以直接查状态、改 Tela 全局设置、读历史/收藏、解析分镜 md、提交生成、等待/取消任务、单独超分；生成结果会和 App 的历史记录同步。无需打开 HTTP 服务，但提交生成任务前仍需要在「环境依赖」页安装好 Tela 运行时及模型。")
                .font(.callout).foregroundColor(.secondary).fixedSize(horizontal: false, vertical: true)

            VStack(alignment: .leading, spacing: 6) {
                Text("MCP 配置（JSON，适用于 Cursor / Claude Desktop 等）").font(.caption.weight(.semibold))
                Text(mcpConfigJSON)
                    .font(.system(.caption, design: .monospaced)).textSelection(.enabled)
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(RoundedRectangle(cornerRadius: 8).fill(Color.primary.opacity(0.05)))
                    .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(Color.primary.opacity(0.08), lineWidth: 1))
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("命令行一键添加").font(.caption.weight(.semibold))
                VStack(alignment: .leading, spacing: 4) {
                    Text("Codex：\(mcpCodexCommand)")
                    Text("Claude Code：\(mcpClaudeCommand)")
                }
                .font(.system(.caption, design: .monospaced)).textSelection(.enabled)
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: 8).fill(Color.primary.opacity(0.05)))
                .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(Color.primary.opacity(0.08), lineWidth: 1))
            }

            HStack(spacing: 8) {
                Button("复制 MCP JSON 配置") {
                    copyText(mcpConfigJSON, key: "json")
                }
                Button("复制 Codex 命令") { copyText(mcpCodexCommand, key: "codex") }
                Button("复制 Claude Code 命令") { copyText(mcpClaudeCommand, key: "claude") }
                if !mcpCopied.isEmpty {
                    Text("已复制：\(mcpCopied)").font(.caption).foregroundColor(.green)
                }
                Spacer()
                Button("在访达中显示脚本") {
                    NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: mcpScriptPath)])
                }.disabled(!mcpReady)
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("可用 MCP 工具（18 个）").font(.caption.weight(.semibold))
                Text("app_status · describe_app · get_settings · update_settings · list_assets · list_history · star_history · delete_history · parse_storyboard · build_refmod · generate · wait_for_jobs · cancel_job · cancel_all · upscale_history_item · cache_report · cache_clean · get_log")
                    .font(.caption).foregroundColor(.secondary).fixedSize(horizontal: false, vertical: true)
                Text("示例流程：先 describe_app 看 payload 字段和模型 → generate（wait=true 或拿 job_id 后 wait_for_jobs）→ 成片出现在 App 历史记录；AI 写好的分镜 md 可通过 generate 的 storyboard_path 直接跑。")
                    .font(.caption).foregroundColor(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 8).fill(Color.primary.opacity(0.035)))

            Text("配置写入后请重开对应的 AI 客户端；Claude Desktop / Cursor 配置的是对应应用的 MCP 配置文件，Codex / Claude Code 可直接运行上面命令。")
                .font(.caption2).foregroundColor(.secondary)
        }
    }

    private func copyText(_ text: String, key: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
        mcpCopied = key == "json" ? "MCP JSON" : (key == "codex" ? "Codex 命令" : "Claude Code 命令")
    }

    // MARK: 配套 Skills
    private var skillsPane: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                Text("配套 Skills（小肥猴官方 6 个）").font(.headline)
                Spacer()
                Button("刷新状态") { loadSkillCatalog() }.controlSize(.small)
                Button("打开备份目录") {
                    let d = WORKSPACE + "/config/tela-skill-backups"
                    try? FileManager.default.createDirectory(atPath: d, withIntermediateDirectories: true)
                    NSWorkspace.shared.open(URL(fileURLWithPath: d))
                }.controlSize(.small)
            }
            Text("已内置小肥猴官方 H3 创作 Skills（v2.3 发布包），可一键装进 Codex / Claude / WorkBuddy / 豆包；覆盖或卸载前旧版本会自动备份到 ~/SkyMS/config/tela-skill-backups。装好后重开对应客户端生效。")
                .font(.callout).foregroundColor(.secondary).fixedSize(horizontal: false, vertical: true)
                .onAppear { if !skillLoadedOnce { loadSkillCatalog() } }
            Text("已检测到客户端：\(detectedClientText)")
                .font(.caption).foregroundColor(.secondary)
            if !skillNote.isEmpty {
                Text(skillNote).font(.caption).foregroundColor(.green).fixedSize(horizontal: false, vertical: true)
            }
            if !skillError.isEmpty {
                Text(skillError).font(.caption).foregroundColor(.red).fixedSize(horizontal: false, vertical: true)
            }
            if skillRows.isEmpty {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text(skillError.isEmpty ? "正在读取内置 Skills…" : "没有读取到内置 Skills").font(.caption).foregroundColor(.secondary)
                }.padding(.vertical, 8)
            } else {
                ForEach(Array(skillRows.enumerated()), id: \.offset) { _, row in
                    skillCard(row)
                }
            }
            Divider().padding(.top, 4)
            Text("快捷提示词模板（\(skills.count) 个，可复制或在生成页「套用技能模板」）").font(.subheadline.weight(.semibold))
            if skills.isEmpty {
                Text("没有找到内置模板文件（app-src/tela_skills.json）。").font(.caption).foregroundColor(.secondary)
            } else {
                ForEach(skills) { sk in
                    HStack(alignment: .top, spacing: 10) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(sk.name).font(.callout.weight(.semibold))
                            Text(sk.desc).font(.caption).foregroundColor(.secondary)
                        }
                        Spacer()
                        Button("复制提示词") {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(sk.prompt, forType: .string)
                            skillNote = "已复制模板：\(sk.name)"
                        }.controlSize(.small)
                    }
                    .padding(9)
                    .background(RoundedRectangle(cornerRadius: 8).fill(Color.primary.opacity(0.04)))
                }
            }
        }
    }

    private var detectedClientText: String {
        var names: [String] = []
        if let first = skillRows.first, let clients = first["clients"] as? [[String: Any]] {
            for c in clients where (c["state"] as? String ?? "") != "no_client" {
                if let l = c["label"] as? String, !names.contains(l) { names.append(l) }
            }
        }
        return names.isEmpty ? "未检测到（可点「导出 zip」手动导入）" : names.joined(separator: "、")
    }

    private func skillCard(_ row: [String: Any]) -> some View {
        let sid = row["id"] as? String ?? ""
        let title = row["title"] as? String ?? sid
        let tag = row["tag"] as? String ?? ""
        let desc = row["desc"] as? String ?? ""
        let ver = row["version"] as? String ?? ""
        let clients = row["clients"] as? [[String: Any]] ?? []
        return VStack(alignment: .leading, spacing: 7) {
            HStack(spacing: 8) {
                Text(title).font(.callout.weight(.semibold))
                if !tag.isEmpty {
                    Text(tag).font(.caption2).padding(.horizontal, 6).padding(.vertical, 1)
                        .background(Color.accentColor.opacity(0.14), in: Capsule()).foregroundStyle(.secondary)
                }
                if !ver.isEmpty { Text("v\(ver)").font(.caption2).foregroundColor(.secondary) }
                Spacer()
                Menu {
                    ForEach(Array(clients.enumerated()), id: \.offset) { _, c in
                        let state = c["state"] as? String ?? ""
                        let cid = c["id"] as? String ?? ""
                        let label = c["label"] as? String ?? cid
                        if state != "no_client" && state != "missing" {
                            Button("从 \(label) 卸载") { uninstallSkill(sid, client: cid) }
                        }
                    }
                    Divider()
                    Button("导出 zip 压缩包") { exportSkill(sid) }
                } label: {
                    Image(systemName: "ellipsis.circle")
                }
                .menuStyle(.borderlessButton).frame(width: 26)
            }
            Text(desc).font(.caption).foregroundColor(.secondary).fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 7) {
                ForEach(Array(clients.enumerated()), id: \.offset) { _, c in
                    let cid = c["id"] as? String ?? ""
                    let label = c["label"] as? String ?? cid
                    let state = c["state"] as? String ?? "missing"
                    let busy = skillBusy == "\(sid)@\(cid)"
                    Button {
                        installSkill(sid, client: cid)
                    } label: {
                        HStack(spacing: 4) {
                            if busy { ProgressView().controlSize(.mini) }
                            else { Image(systemName: skillClientIcon(state)).font(.caption2) }
                            Text(label).font(.caption)
                            Text(skillStateText(state)).font(.caption2).opacity(0.8)
                        }
                        .padding(.horizontal, 8).padding(.vertical, 4)
                        .background(RoundedRectangle(cornerRadius: 7, style: .continuous).fill(skillStateColor(state).opacity(state == "no_client" ? 0.05 : 0.14)))
                        .foregroundColor(state == "no_client" ? .secondary : (state == "current" ? .green : (state == "outdated" ? .orange : .primary)))
                    }
                    .buttonStyle(.plain)
                    .disabled(state == "no_client" || state == "current" || !skillBusy.isEmpty)
                    .help(skillClientHelp(c, state))
                }
                Spacer()
            }
        }
        .padding(11)
        .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(Color.primary.opacity(0.04)))
        .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(Color.primary.opacity(0.06), lineWidth: 1))
    }

    private func skillStateText(_ s: String) -> String {
        switch s {
        case "no_client": return "未检测"
        case "current": return "已安装"
        case "outdated": return "可更新"
        case "newer": return "客户端更新"
        default: return "未安装"
        }
    }
    private func skillStateColor(_ s: String) -> Color {
        switch s {
        case "current": return .green
        case "outdated": return .orange
        case "no_client": return .gray
        case "newer": return .blue
        default: return .accentColor
        }
    }
    private func skillClientIcon(_ s: String) -> String {
        switch s {
        case "no_client": return "minus.circle"
        case "current": return "checkmark.circle.fill"
        case "outdated": return "arrow.down.circle.fill"
        case "newer": return "arrow.up.circle"
        default: return "arrow.down.to.line"
        }
    }
    private func skillClientHelp(_ c: [String: Any], _ state: String) -> String {
        let full = c["full"] as? String ?? (c["label"] as? String ?? "")
        if state == "no_client" { return "这台电脑上没检测到 \(full)" }
        let dir = c["dir"] as? String ?? (c["new_dir"] as? String ?? "")
        return "\(full) → \(dir)"
    }

    private func loadSkillCatalog() {
        TelaAuxRunner.run(script: "tela_skills_install.py", cmd: "list") { obj, err in
            if let o = obj, (o["ok"] as? Bool) == true {
                self.skillRows = o["skills"] as? [[String: Any]] ?? []
                self.skillLoadedOnce = true
                if self.skillError.isEmpty { self.skillError = "" }
            } else {
                self.skillError = err.isEmpty ? "读取 Skills 列表失败" : err
            }
        }
    }

    private func installSkill(_ sid: String, client: String) {
        if !skillBusy.isEmpty { return }
        skillBusy = "\(sid)@\(client)"
        skillError = ""; skillNote = ""
        TelaAuxRunner.run(script: "tela_skills_install.py", cmd: "install", payload: ["skill": sid, "client": client]) { obj, err in
            self.skillBusy = ""
            if let o = obj, (o["ok"] as? Bool) == true {
                let label = o["client"] as? String ?? client
                let dir = o["dir"] as? String ?? ""
                self.skillNote = "已安装到 \(label)：\(dir)；请重开对应客户端生效。"
                self.loadSkillCatalog()
            } else {
                self.skillError = err.isEmpty ? "安装失败" : err
            }
        }
    }

    private func uninstallSkill(_ sid: String, client: String) {
        if !skillBusy.isEmpty { return }
        skillBusy = "\(sid)@\(client)"
        skillError = ""; skillNote = ""
        TelaAuxRunner.run(script: "tela_skills_install.py", cmd: "uninstall", payload: ["skill": sid, "client": client]) { obj, err in
            self.skillBusy = ""
            if let o = obj, (o["ok"] as? Bool) == true {
                let label = o["client"] as? String ?? client
                self.skillNote = "已从 \(label) 卸载（旧文件夹已移到备份目录）。"
                self.loadSkillCatalog()
            } else {
                self.skillError = err.isEmpty ? "卸载失败" : err
            }
        }
    }

    private func exportSkill(_ sid: String) {
        skillError = ""; skillNote = ""
        TelaAuxRunner.run(script: "tela_skills_install.py", cmd: "export_zip", payload: ["skill": sid]) { obj, err in
            if let o = obj, (o["ok"] as? Bool) == true {
                let path = o["path"] as? String ?? ""
                self.skillNote = "已导出 zip：\(path)"
                if !path.isEmpty { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)]) }
            } else {
                self.skillError = err.isEmpty ? "导出失败" : err
            }
        }
    }

    private func loadSkills() {
        let path = ROOT + "/app-src/tela_skills.json"
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)),
              let arr = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]] else { return }
        skills = arr.compactMap { o in
            guard let id = o["id"] as? String, let name = o["name"] as? String,
                  let prompt = o["prompt"] as? String else { return nil }
            return TelaSkill(id: id, name: name, desc: o["desc"] as? String ?? "", prompt: prompt)
        }
    }
}


// MARK: - 轻量 Python 辅助脚本执行（Skills 安装器等，只用标准库）
enum TelaAuxRunner {
    private static let lock = NSLock()
    private static var current: Process?

    static let pythonPath: String = {
        FileManager.default.isExecutableFile(atPath: "/usr/bin/python3") ? "/usr/bin/python3" : "/usr/bin/python3"
    }()

    static func run(script: String, cmd: String, payload: [String: Any] = [:],
                    completion: @escaping ([String: Any]?, String) -> Void) {
        let scriptPath = ROOT + "/app-src/" + script
        let body: String
        if let d = try? JSONSerialization.data(withJSONObject: payload),
           let s = String(data: d, encoding: .utf8) { body = s } else { body = "{}" }
        DispatchQueue.global().async {
            let p = Process()
            if FileManager.default.isExecutableFile(atPath: pythonPath) {
                p.executableURL = URL(fileURLWithPath: pythonPath)
                p.arguments = [scriptPath, cmd, body]
            } else {
                p.executableURL = URL(fileURLWithPath: "/usr/bin/env")
                p.arguments = ["python3", scriptPath, cmd, body]
            }
            p.currentDirectoryURL = URL(fileURLWithPath: ROOT)
            let pipe = Pipe()
            p.standardOutput = pipe
            p.standardError = pipe
            var env = ProcessInfo.processInfo.environment
            env["PYTHONUNBUFFERED"] = "1"
            p.environment = env
            do { try p.run() } catch {
                DispatchQueue.main.async { completion(nil, "启动失败：\(error.localizedDescription)") }
                return
            }
            lock.lock(); current = p; lock.unlock()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            p.waitUntilExit()
            lock.lock(); if current === p { current = nil }; lock.unlock()
            let text = String(data: data, encoding: .utf8) ?? ""
            var obj: [String: Any]?
            for line in text.split(separator: "\n") {
                if line.hasPrefix("@@JSON@@") {
                    let body = String(line.dropFirst(8))
                    if let d = body.data(using: .utf8),
                       let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] { obj = o }
                }
            }
            let err = (obj?["error"] as? String) ?? ""
            let fallback = err.isEmpty && p.terminationStatus != 0
                ? (text.split(separator: "\n").last.map(String.init) ?? "进程异常退出（\(p.terminationStatus)）") : err
            DispatchQueue.main.async { completion(obj, fallback) }
        }
    }
}
