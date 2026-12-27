import SwiftUI
import AppKit
import Combine
import UniformTypeIdentifiers

// MARK: - Tela 进程桥（命令统一走 tela-macos 轻量包装器）

enum TelaBridge {
    private static let procLock = NSLock()
    private static var currentProcess: Process?

    static func cancelCurrent() {
        procLock.lock()
        let p = currentProcess
        procLock.unlock()
        guard let p, p.isRunning else { return }
        p.terminate()
        let pid = p.processIdentifier
        DispatchQueue.global().asyncAfter(deadline: .now() + 2.5) {
            if p.isRunning { kill(pid, SIGKILL) }
        }
    }

    static func run(_ cmd: String, _ payload: [String: Any] = [:],
                    onProgress: ((Double, String) -> Void)? = nil,
                    onHUD: ((NSImage) -> Void)? = nil,
                    onLog: ((String) -> Void)? = nil,
                    completion: @escaping ([String: Any]?, String) -> Void) {
        let json = bridgeJSON(payload)
        DispatchQueue.global().async {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: ROOT + "/tela-macos")
            p.arguments = [ROOT + "/app-src/tela_bridge.py", cmd, json]
            p.currentDirectoryURL = URL(fileURLWithPath: ROOT)
            let pipe = Pipe()
            p.standardOutput = pipe
            p.standardError = pipe
            var env = ProcessInfo.processInfo.environment
            env["PYTHONUNBUFFERED"] = "1"
            env["TOKENIZERS_PARALLELISM"] = "false"
            p.environment = env
            do { try p.run() } catch {
                DispatchQueue.main.async { completion(nil, "启动失败：\(error.localizedDescription)") }
                return
            }
            procLock.lock(); currentProcess = p; procLock.unlock()
            let fh = pipe.fileHandleForReading
            var obj: [String: Any]? = nil
            var tailText = ""
            var buf = Data()
            func handleLine(_ lineData: Data) {
                guard let s = String(data: lineData, encoding: .utf8) else { return }
                let trimmed = s.trimmingCharacters(in: .whitespaces)
                if s.hasPrefix("@@JSON@@") {
                    let body = String(s.dropFirst(8))
                    if let d = body.data(using: .utf8), let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
                        obj = o
                    }
                } else if s.hasPrefix("@@PROGRESS@@") {
                    let body = String(s.dropFirst(12))
                    let parts = body.split(separator: "|", maxSplits: 1).map(String.init)
                    if let first = parts.first, let pct = Double(first.trimmingCharacters(in: .whitespaces)) {
                        let label = parts.count > 1 ? parts[1] : ""
                        DispatchQueue.main.async { onProgress?(pct, label) }
                    }
                } else if s.hasPrefix("@@HUD@@") {
                    let body = String(s.dropFirst(7))
                    if let d = body.data(using: .utf8),
                       let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
                       let rows = o["rows"] as? [String], !rows.isEmpty {
                        DispatchQueue.global(qos: .userInitiated).async {
                            if let img = TelaHUDRenderer.image(from: rows) {
                                DispatchQueue.main.async { onHUD?(img) }
                            }
                        }
                    }
                } else if !trimmed.isEmpty {
                    tailText = String((tailText + "\n" + s).suffix(1200))
                    DispatchQueue.main.async { onLog?(s) }
                }
            }
            while true {
                let d = fh.availableData
                if d.isEmpty { break }
                buf.append(d)
                while let idx = buf.firstIndex(where: { $0 == 10 || $0 == 13 }) {
                    let lineData = buf.subdata(in: buf.startIndex..<idx)
                    buf.removeSubrange(buf.startIndex...idx)
                    if !lineData.isEmpty { handleLine(lineData) }
                }
            }
            if !buf.isEmpty { handleLine(buf) }
            p.waitUntilExit()
            procLock.lock(); if currentProcess === p { currentProcess = nil }; procLock.unlock()
            let err = obj?["error"] as? String
            var msg = err ?? ""
            if msg.isEmpty && p.terminationStatus != 0 {
                let lines = tailText.split(separator: "\n").map(String.init).filter { !$0.isEmpty && !$0.hasPrefix("nv") }
                msg = lines.last ?? "进程异常退出（\(p.terminationStatus)）"
            }
            DispatchQueue.main.async { completion(obj, msg) }
        }
    }
}

// MARK: - Store

final class TelaStore: ObservableObject {
    @Published var status: [String: Any] = [:]
    @Published var history: [[String: Any]] = []
    @Published var loaded = false
    @Published var loading = false
    @Published var doctorSummary: [String: Any] = [:]
    @Published var doctorRaw: [String: Any] = [:]
    @Published var doctorError = ""
    @Published var doctorLoading = false

    var runtimeInstalled: Bool { status["runtime_installed"] as? Bool ?? false }
    var ffmpegInstalled: Bool { status["ffmpeg_installed"] as? Bool ?? false }
    var ffprobeInstalled: Bool { status["ffprobe_installed"] as? Bool ?? false }
    var ready: Bool { runtimeInstalled && ffmpegInstalled && ffprobeInstalled }
    var coreReady: Bool { status["core_ready"] as? Bool ?? false }
    var models: [String: Any] { status["models"] as? [String: Any] ?? [:] }
    var runtimeVersion: String { status["runtime_version"] as? String ?? "" }
    var outputDir: String { status["output_dir"] as? String ?? (WORKSPACE + "/output/tela") }
    var modelsDir: String { status["models_dir"] as? String ?? (WORKSPACE + "/resources/models/Tela") }

    func refresh(force: Bool = false) {
        if (loaded && !force) || loading { return }
        loading = true
        TelaBridge.run("status", [:]) { obj, _ in
            self.loading = false
            if let o = obj {
                self.status = o
                self.loaded = true
            }
            self.loadHistory()
        }
    }

    func loadHistory() {
        TelaBridge.run("history", [:]) { obj, _ in
            if let o = obj, let items = o["items"] as? [[String: Any]] {
                self.history = items
            }
        }
    }

    func runDoctor() {
        if doctorLoading { return }
        doctorLoading = true
        doctorError = ""
        TelaBridge.run("doctor", [:]) { obj, err in
            self.doctorLoading = false
            if let o = obj, (o["ok"] as? Bool) != nil {
                self.doctorSummary = (o["summary"] as? [String: Any]) ?? [:]
                self.doctorRaw = (o["raw"] as? [String: Any]) ?? [:]
                self.doctorError = ""
            } else {
                self.doctorError = err.isEmpty ? "tela doctor 检查失败" : err
            }
        }
    }

    func deleteHistory(_ id: String, deleteFile: Bool) {
        TelaBridge.run("delete_history", ["id": id, "delete_file": deleteFile]) { obj, err in
            if let o = obj, (o["ok"] as? Bool) == true {
                self.loadHistory()
                self.refresh(force: true)
            } else {
                self.doctorError = err
            }
        }
    }

    func setFavorite(_ id: String, favorite: Bool) {
        TelaBridge.run("history_favorite", ["id": id, "favorite": favorite]) { obj, err in
            if let o = obj, (o["ok"] as? Bool) == true {
                self.loadHistory()
            } else {
                self.doctorError = err
            }
        }
    }
}

struct TelaSkill: Identifiable {
    let id: String
    let name: String
    let desc: String
    let prompt: String
}

func telaDouble(_ v: Any?) -> Double? {
    if let n = v as? NSNumber { return n.doubleValue }
    if let s = v as? String { return Double(s) }
    return nil
}
func telaInt(_ v: Any?) -> Int? {
    if let n = v as? NSNumber { return n.intValue }
    if let s = v as? String { return Int(s) }
    return nil
}
func telaBytes(_ n: Int64) -> String {
    if n <= 0 { return "—" }
    return ByteCountFormatter.string(fromByteCount: n, countStyle: .file)
}

// MARK: - H3 视频页

struct TelaView: View {
    @Environment(AppState.self) private var appState
    @StateObject var store = TelaStore()
    @StateObject var settingsStore = TelaSettingsStore()
    @State var showSettings = false

    @AppStorage("tela.previewCollapsed") var previewCollapsed = false
    @AppStorage("tela.mode") var mode = "t2v"
    @AppStorage("tela.sizePreset") var sizePreset = "736x1024"
    @AppStorage("tela.imgAspect") var imgAspect = "9:16"
    @AppStorage("tela.imgMp") var imgMp = "4mp"
    @AppStorage("tela.width") var width = 736
    @AppStorage("tela.height") var height = 1024
    @AppStorage("tela.duration") var duration = 5.0
    @AppStorage("tela.steps") var steps = 10
    @AppStorage("tela.sampler") var sampler = "lcm"
    @AppStorage("tela.cfg") var cfg = 1.0
    @AppStorage("tela.seed") var seedText = "42"
    @AppStorage("tela.shift") var shift = ""
    @AppStorage("tela.checkpoint") var checkpoint = "auto"
    @AppStorage("tela.spectral") var spectral = "off"
    @AppStorage("tela.liteca") var liteca = false
    @AppStorage("tela.guidance") var guidance = "off"
    @AppStorage("tela.slgEnabled") var slgEnabled = false
    @AppStorage("tela.slgText") var slgText = "4:1.0:0..3:0.5"
    @AppStorage("tela.windowEnabled") var windowEnabled = false
    @AppStorage("tela.windowSeconds") var windowSeconds = 10.0
    @AppStorage("tela.windowOverlap") var windowOverlap = 2.0
    @AppStorage("tela.windowBlend") var windowBlend = "auto"
    @AppStorage("tela.windowRope") var windowRope = "local"
    @AppStorage("tela.audio") var audio = "auto"
    @AppStorage("tela.codec") var codec = "auto"
    @AppStorage("tela.crf") var crf = 18
    @AppStorage("tela.vram") var vram = "8gb"
    @AppStorage("tela.ram") var ram = "auto"
    @AppStorage("tela.useTurbo") var useTurbo = false
    @AppStorage("tela.useDwd") var useDwd = false
    @AppStorage("tela.useControl") var useControl = false
    @AppStorage("tela.controlStrength") var controlStrength = 1.0
    @AppStorage("tela.controlStart") var controlStart = 0.0
    @AppStorage("tela.controlEnd") var controlEnd = 0.75

    @State var prompt = ""
    @State var negativePrompt = ""
    @State var firstFrame = ""
    @State var lastFrame = ""
    @State var imgRefs: [String] = []
    @State var refPics: [String] = []
    @State var refVideo: [String] = []
    @State var refVids: [String] = []
    @State var refAudio: [String] = []
    @State var swapEngine = ""
    @State var pinsText = ""
    @State var keyframeUntil = 0.9
    @State var extendPath = ""
    @State var dubPath = ""
    @State var controlPath = ""
    @State var outName = ""

    // 第二期：局部重绘 / RefMod / Dial / 超分
    @State var canvasPath = ""
    @State var maskPath = ""
    @State var maskInvert = false
    @State var maskGrow = 0
    @State var maskFeather = 12
    @State var denoise = 1.0
    @State var facefix = false
    @State var assets: [String: Any] = [:]
    @State var selectedRefMods: [String] = []
    @State var refmodStrength: [String: Double] = [:]
    @State var refmodCopies: [String: Int] = [:]
    @State var selectedDials: [String] = []
    @State var dialStrength: [String: Double] = [:]
    @State var dialHold: [String: Bool] = [:]
    @State var selectedLoras: [String] = []
    @State var loraStrength: [String: Double] = [:]
    @State var showPromptExpand = false
    @State var showRefmodBuild = false
    @State var upscalerName = ""
    @State var latentMode = "off"
    @State var latentModel = ""
    @State var latentScale = 1.5
    @State var latentS1 = 6
    @State var latentS2 = 2
    @State var latentDenoise = 0.55
    @State var showUpscale = false
    @State var upscalePath = ""
    @State var upscaleUpscalers: [[String: Any]] = []
    @State var storyboardPath = ""
    @State var storyboardInfo = ""
    @State var storyboardError = ""
    @State var storyboardBlocks: [[String: Any]] = []
    @State var historyFilter = "all"

    @State var running = false
    @State var cancelled = false
    @State var progress = 0.0
    @State var progressLabel = ""
    @State var logs: [String] = []
    @State var errorText = ""
    @State var lastOutput = ""
    @State var previewPath = ""
    @State var liveHUDImage: NSImage?
    @State var generatingDepth = false
    @State var skills: [TelaSkill] = []
    // 后台任务队列（切换标签页 / 页面不会中断）
    @State var queueItems: [[String: Any]] = []
    @State var queueWorkerAlive = false
    @State var queuePolling = false
    @State var queuePollActive = false
    @State var queueHUDImage: NSImage?
    @State var queueSeenRunning: Set<String> = []
    private let queueTimer = Timer.publish(every: 0.9, on: .main, in: .common).autoconnect()

    let modeOptions: [(String, String)] = [
        ("t2v", "文生视频"), ("i2v", "图生视频"), ("fl2v", "首尾帧"),
        ("ref", "参考生视频"), ("img", "生图"), ("extend", "续写"), ("dub", "配音")
    ]
    let sizeOptions: [(String, String)] = [
        ("736x1024", "竖屏 736×1024"), ("1024x736", "横屏 1024×736"),
        ("736x1312", "竖屏长 736×1312"), ("1280x704", "横屏宽 1280×704"),
        ("736x736", "方形 736×736"), ("custom", "自定义")
    ]
    let samplerOptions = ["lcm", "euler", "piflow", "res_2s", "euler_ancestral", "res_multistep", "dpmpp_2m", "dpmpp_2m_sde", "er_sde", "dpmpp_3m_sde"]
    let spectralOptions: [(String, String)] = [("off", "关闭"), ("on", "开启（省显存加速）"), ("speed", "极速（Spectral Speed）")]
    let guidanceOptions: [(String, String)] = [("off", "关闭"), ("linear", "Linear"), ("zero-star", "Zero-Star"), ("apg", "APG"), ("tcfg", "TCFG")]
    let blendOptions: [(String, String)] = [("auto", "自动"), ("pin", "Pin（首尾钉住）"), ("average", "Average（平均融合）"), ("warmup", "Warmup（顺序预热+融合）")]
    let ropeOptions: [(String, String)] = [("local", "Local（默认）"), ("global", "Global")]
    let checkpointOptions: [(String, String)] = [
        ("auto", "自动（按模式选择）"), ("fl2va", "FL2VA（文生 / 首尾帧 / 续写）"),
        ("ref2va", "Ref2VA（参考 / 配音）"), ("img", "H3-Image（生图）"),
        ("remake", "Viggle Remake 主模型")
    ]
    let vramOptions: [(String, String)] = [("auto", "自动"), ("4gb", "4 GB"), ("6gb", "6 GB"), ("8gb", "8 GB"), ("12gb", "12 GB"), ("16gb", "16 GB")]
    let ramOptions: [(String, String)] = [("auto", "自动"), ("8gb", "8 GB"), ("12gb", "12 GB"), ("16gb", "16 GB"), ("24gb", "24 GB")]
    let codecOptions: [(String, String)] = [("auto", "自动（NVIDIA 优先）"), ("h264_nvenc", "H.264 NVENC"), ("libx264", "H.264 libx264（CPU）")]
    let audioOptions: [(String, String)] = [("auto", "自动生成"), ("generate", "生成音频"), ("forced", "强制使用参考视频原声（forced）"), ("none", "无音频")]

    var framedCount: Int { max(1, min(14400, Int(round(duration * 24.0)))) }
    var windowActive: Bool { windowEnabled && mode != "extend" && mode != "dub" }
    var windowFrames: Int { Int(round(windowSeconds * 24.0)) }
    /// Viggle Remake 类引擎（Swap / Edit）——采样 6 步 Euler、Knots 与模型由后端接管。
    var remake: Bool { mode == "ref" && (swapEngine == "viggle_swap" || swapEngine == "viggle_edit") }
    var swapActive: Bool { mode == "ref" && !swapEngine.isEmpty }
    var queueRunningItem: [String: Any]? { queueItems.first { ($0["status"] as? String) == "running" } }
    var queueRunning: Bool { queueRunningItem != nil }
    var anyRunning: Bool { running || queueRunning }
    var activeProgress: Double { running ? progress : (telaDouble(queueRunningItem?["progress"]) ?? 0) }
    var activeProgressLabel: String { running ? progressLabel : (queueRunningItem?["label"] as? String ?? "") }
    var activeLiveImage: NSImage? { running ? liveHUDImage : queueHUDImage }
    var queuedCount: Int { queueItems.filter { ($0["status"] as? String) == "queued" }.count }
    var promptRefTags: [String] {
        var tags: [String] = []
        if mode == "img" {
            for i in 1...max(1, imgRefs.count) where !imgRefs.isEmpty { tags.append("<Picture \(i)>") }
        } else if mode == "ref" {
            for i in 1...max(1, refPics.count) where !refPics.isEmpty { tags.append("<Picture \(i)>") }
            let vc = refVideo.count + refVids.count
            for i in 1...max(1, vc) where vc > 0 { tags.append("<Video \(i)>") }
            for i in 1...max(1, refAudio.count) where !refAudio.isEmpty { tags.append("<Audio \(i)>") }
        } else if mode == "i2v" || mode == "fl2v" {
            tags.append("<Picture 1>")
        } else if mode == "extend" || mode == "dub" {
            tags.append("<Video 1>")
            if !controlPath.isEmpty { tags.append("<Picture 1>") }
        }
        return tags
    }

    private var currentPreviewItem: [String: Any]? {
        guard !previewPath.isEmpty else { return nil }
        return store.history.first { ($0["output"] as? String) == previewPath }
    }

    private var previewPanel: some View {
        TelaPreviewPanel(
            previewPath: previewPath,
            meta: currentPreviewItem,
            running: anyRunning,
            liveImage: activeLiveImage,
            progress: activeProgress,
            progressLabel: activeProgressLabel,
            onClear: { previewPath = "" },
            onReuse: {
                if let item = currentPreviewItem {
                    applySettings(item)
                    appendLog("已复用参数：\(item["output_name"] as? String ?? "")")
                }
            },
            onUpscale: {
                guard !previewPath.isEmpty, FileManager.default.fileExists(atPath: previewPath) else { return }
                upscalePath = previewPath
                upscaleUpscalers = assetUpscalers
                showUpscale = true
            },
            onLastFrame: { extractLastFrame() },
            onOpen: {
                if !previewPath.isEmpty, FileManager.default.fileExists(atPath: previewPath) {
                    NSWorkspace.shared.open(URL(fileURLWithPath: previewPath))
                }
            },
            onReveal: {
                if !previewPath.isEmpty { revealInFinder(previewPath) }
            }
        )
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .top, spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    if store.loaded && !store.ready {
                        SectionBox("Tela 运行时未就绪", icon: "exclamationmark.triangle") {
                            HStack(spacing: 10) {
                                Text("H3 视频需要用户目录中的 Tela 运行时（约 66 MB）与 ffmpeg / ffprobe；App 内不含这些文件。请先在环境依赖页从云端下载或导入运行时包。")
                                    .font(.callout).foregroundColor(.orange)
                                Spacer(minLength: 8)
                                SkyMSSecondaryButton(title: "前往环境依赖") { appState.tab = 7 }
                                SkyMSSecondaryButton(title: "重新检查") { store.refresh(force: true) }
                            }
                        }
                    } else if store.loaded && store.ready && !store.coreReady {
                        SectionBox("H3 必装模型未下载", icon: "icloud.and.arrow.down") {
                            HStack(spacing: 10) {
                                Text("文生视频至少需要 FL2VA 主模型、Qwen3-VL 文本编码器、视频 VAE 与音频 VAE（INT4 必装合计约 30 GB）；参考生视频/配音还需 Ref2VA 主模型（按需）。不打进 App，请在环境依赖页从云端下载必装模型。")
                                    .font(.callout).foregroundColor(.orange)
                                Spacer(minLength: 8)
                                SkyMSSecondaryButton(title: "前往模型管理（H3 视频）") {
                                    UserDefaults.standard.set("tela", forKey: "skyMSRequestModelTab")
                                    appState.tab = 6
                                }
                                SkyMSSecondaryButton(title: "重新检查") { store.refresh(force: true) }
                            }
                        }
                    }

                    generationSection
                    advancedSection
                    workspaceExtrasSection
                    controlSection
                    queueSection
                    historySection
                    doctorSection
                }
                .padding(16)
            }
            if !previewCollapsed {
                Divider().opacity(0.45)
                ScrollView(.vertical, showsIndicators: false) {
                    previewPanel
                        .padding(10)
                }
                .frame(width: 320)
            }
            }
            .frame(maxHeight: .infinity)
            .skyMSPageHeader(title: "H3 视频", sub: "MiniMax-H3 · Tela 0.5.25 · 小肥猴工作流配置 · 云端下载运行时与模型", icon: "film") {
                if running {
                    Button("停止") {
                        cancelled = true
                        progressLabel = "正在停止…"
                        appendLog("正在停止当前生成任务…")
                        TelaBridge.cancelCurrent()
                    }.buttonStyle(SkyMSPrimaryButtonStyle())
                } else if queueRunning {
                    Button("停止队列") { cancelCurrentQueue() }
                        .buttonStyle(SkyMSPrimaryButtonStyle())
                        .help("取消当前队列任务并继续下一个排队任务")
                } else {
                    Button(generatingDepth ? "生成深度图中…" : "开始生成") { startGeneration() }.buttonStyle(SkyMSPrimaryButtonStyle()).disabled(generatingDepth)
                        .buttonStyle(SkyMSPrimaryButtonStyle())
                        .disabled(!store.ready || !store.coreReady || anyRunning || generatingDepth)
                }
                Button {
                    addCurrentToQueue()
                } label: {
                    Label("加入队列", systemImage: "plus.rectangle.on.rectangle")
                }
                .disabled(!store.ready || !store.coreReady || running || generatingDepth)
                .help("把当前参数加入后台任务队列（独立进程顺序渲染，切换标签页 / 页面也不会中断）")
                Button {
                    withAnimation(.easeInOut(duration: 0.18)) { previewCollapsed.toggle() }
                } label: {
                    Label(previewCollapsed ? "展开预览" : "收起预览", systemImage: "sidebar.right")
                }
                .help(previewCollapsed ? "展开右侧预览窗（实时预览 / 成片 / 历史缩略图）" : "收起右侧预览窗，让左侧参数区占满宽度")
                Button {
                    showSettings = true
                } label: {
                    Label("设置", systemImage: "gearshape")
                }
                .help("Tela 全局设置：显卡与速度、模型精度、缓存等")
                SkyMSRefreshButton(help: "刷新 Tela 运行时、模型、素材与历史记录") {
                    store.refresh(force: true)
                    loadAssets()
                }
            }
            if anyRunning || activeProgress > 0 {
                HStack(spacing: 10) {
                    if queueRunning && !running {
                        Image(systemName: "list.bullet.rectangle").font(.caption).foregroundStyle(.secondary)
                    }
                    ProgressView(value: min(100, max(0, activeProgress)), total: 100).progressViewStyle(.linear).frame(maxWidth: 400)
                    Text(String(format: "%.0f%%", min(100, max(0, activeProgress)))).font(.caption.monospacedDigit()).frame(width: 42, alignment: .trailing)
                    Text(activeProgressLabel).font(.caption).foregroundColor(.secondary).lineLimit(1)
                    Spacer(minLength: 0)
                }
                .padding(.horizontal, 16)
            }
            RVCCompactLog(lines: logs, busy: running || generatingDepth, onClear: { logs.removeAll() })
                .padding(.horizontal, 16).padding(.bottom, 12)
        }
        .onAppear {
            store.refresh(force: false)
            loadAssets()
            settingsStore.load()
            loadSkills()
            refreshQueue(initial: true)
            if mode == "img" { applyImageGridSize() }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) { ensurePreviewSelection() }
            DispatchQueue.main.async { NSApp.keyWindow?.makeFirstResponder(nil) }
        }
        .onReceive(queueTimer) { _ in
            if queuePollActive { refreshQueue() }
        }
        .onChange(of: store.loaded) { _, loaded in
            if loaded { loadAssets(); ensurePreviewSelection() }
        }
        .onChange(of: store.history.count) { _, _ in
            ensurePreviewSelection()
        }
        .onChange(of: mode) { _, _ in
            enforceModeConflicts()
        }
        .sheet(isPresented: $showSettings) {
            TelaSettingsSheet(store: settingsStore, doctorSummary: store.doctorSummary) {
                store.refresh(force: true)
                loadAssets()
            }
        }
        .sheet(isPresented: $showPromptExpand) {
            TelaPromptExpandSheet(text: $prompt, tags: promptRefTags, onClose: {})
        }
        .sheet(isPresented: $showRefmodBuild) {
            TelaRefModBuildSheet { name in
                loadAssets()
                if !selectedRefMods.contains(name) { selectedRefMods.append(name) }
            }
        }
        .sheet(isPresented: $showUpscale) {
            TelaUpscaleSheet(src: upscalePath, upscalers: upscaleUpscalers) { out in
                if !out.isEmpty { previewPath = out }
                store.refresh(force: true)
            }
        }
    }

    // MARK: - 生成设置

    private var generationSection: some View {
        SectionBox("生成设置", icon: "wand.and.stars") {
            TwoCol {
                CompactRow("生成模式") {
                    FixedPicker(options: modeOptions, selection: $mode, width: 260) { v in
                        reconcileMode(v)
                    }
                }
                CompactRow("主模型") {
                    FixedPicker(options: checkpointOptions, selection: $checkpoint, width: 280)
                }
                if mode == "img" {
                    CompactRow("生图画幅", help: "官方生图比例网格；选「跟随参考图」时按首张参考图宽高比计算") {
                        FixedPicker(options: TelaImageGrid.aspectOptions, selection: $imgAspect, width: 250) { _ in
                            applyImageGridSize()
                        }
                    }
                    CompactRow("像素档位", help: "1MP–16MP 官方分辨率档位；选「跟随参考图」时按首张参考图像素面积落档") {
                        FixedPicker(options: TelaImageGrid.mpOptions, selection: $imgMp, width: 250) { _ in
                            applyImageGridSize()
                        }
                    }
                } else {
                    CompactRow("画幅尺寸") {
                        FixedPicker(options: sizeOptions, selection: $sizePreset, width: 260) { v in
                            if v != "custom" {
                                let p = v.split(separator: "x").map { Int($0) ?? 0 }
                                if p.count == 2 { width = p[0]; height = p[1] }
                            }
                        }
                    }
                }
                CompactRow("宽 × 高") {
                    HStack(spacing: 6) {
                        TextField("宽", value: $width, format: .number).textFieldStyle(SkyMSFieldStyle()).frame(width: 64)
                        Text("×").foregroundColor(.secondary)
                        TextField("高", value: $height, format: .number).textFieldStyle(SkyMSFieldStyle()).frame(width: 64)
                        Text("px").font(.caption).foregroundColor(.secondary)
                    }
                }
                if mode != "img" {
                    CompactRow("时长", help: "按 24fps 换算帧数；最长 600 秒（10 分钟）。长视频自动/手动启用窗口采样。") {
                        HStack(spacing: 8) {
                            TextField("秒", value: $duration, format: .number).textFieldStyle(SkyMSFieldStyle()).frame(width: 64)
                            Text("秒 · \(framedCount) 帧 · 24 fps").font(.caption).foregroundColor(.secondary)
                        }
                    }
                } else {
                    CompactRow("输出规格", help: "生图固定 1 帧，输出 PNG；宽高即生成尺寸。") {
                        HStack(spacing: 8) {
                            Text("\(width)×\(height) · \(String(format: "%.1f", Double(width * height) / 1_000_000.0)) MP · PNG 单帧")
                                .font(.caption).foregroundColor(.secondary)
                            if imgAspect == "source" || imgMp == "source" {
                                Text("· 实际尺寸运行时按参考图自动解析")
                                    .font(.caption2).foregroundColor(.secondary)
                            }
                        }
                    }
                }
                CompactRow("种子", help: "-1 为随机种子；固定种子可复现") {
                    TextField("-1 / 42", text: $seedText).textFieldStyle(SkyMSFieldStyle()).frame(width: 100)
                }
            }

            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Text("提示词").font(.callout).foregroundColor(.secondary)
                    Spacer(minLength: 8)
                    Menu {
                        if promptRefTags.isEmpty {
                            SkyMSSecondaryButton(title: "先在下方添加参考素材槽位") {}.disabled(true)
                        } else {
                            ForEach(promptRefTags, id: \.self) { tag in
                                SkyMSSecondaryButton(title: tag) { appendPromptTag(tag) }
                            }
                        }
                    } label: { Label("插入引用", systemImage: "at") }
                    .help("把 <Picture n> / <Video n> / <Audio n> 素材标签追加到提示词末尾")
                    Button {
                        showPromptExpand = true
                    } label: { Label("展开编辑…", systemImage: "arrow.up.left.and.arrow.down.right") }
                    .help("在独立大窗口编辑提示词（支持快捷插入素材标签、粘贴剪贴板）")
                    Menu {
                        ForEach(skills) { sk in
                            SkyMSSecondaryButton(title: "\(sk.name) — \(sk.desc)") {
                                prompt = sk.prompt
                                appendLog("已套用技能模板：\(sk.name)")
                            }
                        }
                    } label: { Label("套用技能模板（6）", systemImage: "sparkles") }
                    .disabled(skills.isEmpty)
                }
                TextEditor(text: $prompt)
                    .font(.system(size: 12))
                    .scrollContentBackground(.hidden)
                    .padding(6)
                    .frame(minHeight: 92, maxHeight: 140)
                    .skyMSInnerPanel(radius: 10)
                Text("支持小肥猴风格 6 个提示词技能模板；参考图使用 <Picture 1>、视频使用 <Video 1>、音频使用 <Audio 1>，对白可写 <d>[Chinese] 台词</d>。")
                    .font(.caption).foregroundColor(.secondary)
            }

            modeInputs

            TwoCol {
                CompactRow("输出文件名", help: "留空自动按模式 + 时间命名；保存到 ~/SkyMS/output/tela") {
                    TextField("留空自动命名", text: $outName).textFieldStyle(SkyMSFieldStyle()).frame(maxWidth: 220)
                }
                if mode != "img" {
                    CompactRow("音频") {
                        FixedPicker(options: audioOptions, selection: $audio, width: 220)
                    }
                }
            }

            if !errorText.isEmpty {
                Text(errorText)
                    .font(.caption).foregroundColor(.red).textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if !lastOutput.isEmpty {
                HStack(spacing: 8) {
                    Image(systemName: "checkmark.circle.fill").foregroundColor(.green)
                    Text("上次输出：\((lastOutput as NSString).lastPathComponent)").font(.caption).lineLimit(1).truncationMode(.middle)
                    Spacer(minLength: 8)
                    SkyMSSecondaryButton(title: lastOutput.lowercased().hasSuffix(".png") ? "打开图片" : "打开视频") { NSWorkspace.shared.open(URL(fileURLWithPath: lastOutput)) }
                    SkyMSSecondaryButton(title: "在访达中显示") { revealInFinder(lastOutput) }
                }
            }
        }
    }

    @ViewBuilder
    private var storyboardRow: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                Text("分镜 md（可选）").font(.callout).foregroundColor(.secondary).frame(width: 190, alignment: .leading)
                TextField("选择 FEIHOU_SHOT 分镜 md / txt", text: $storyboardPath)
                    .textFieldStyle(SkyMSFieldStyle()).frame(maxWidth: 300)
                SkyMSSecondaryButton(title: "选择 md…") {
                    if let p = pickFile(types: ["md", "markdown", "txt"], startDir: WORKSPACE + "/input") {
                        storyboardPath = p
                        parseStoryboard()
                    }
                }
                SkyMSSecondaryButton(title: "清空") {
                    storyboardPath = ""; storyboardInfo = ""; storyboardError = ""; storyboardBlocks = []
                }.disabled(storyboardPath.isEmpty && storyboardInfo.isEmpty && storyboardError.isEmpty)
                SkyMSSecondaryButton(title: "重新读取") { parseStoryboard() }.disabled(storyboardPath.isEmpty)
                Spacer(minLength: 0)
            }
            if !storyboardInfo.isEmpty {
                Text("分镜 md：\(storyboardInfo)（提示词框可留空；各块 @pictures 对应上方人物图序号）")
                    .font(.caption).foregroundColor(.secondary)
            }
            if !storyboardError.isEmpty {
                Text(storyboardError).font(.caption).foregroundColor(.red).fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    @ViewBuilder
    private func refSlot(_ title: String, files: Binding<[String]>, types: [String], hint: String = "") -> some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 8) {
                Text(title).font(.callout).foregroundColor(.secondary).frame(width: 190, alignment: .leading).lineLimit(1)
                SkyMSSecondaryButton(title: "添加…") {
                    let p = pickFiles(types: types, startDir: WORKSPACE + "/input")
                    if !p.isEmpty { files.wrappedValue.append(contentsOf: p) }
                }
                SkyMSSecondaryButton(title: "清空") { files.wrappedValue.removeAll() }.disabled(files.wrappedValue.isEmpty)
                Text(hint).font(.caption).foregroundColor(.secondary).lineLimit(1)
                Spacer(minLength: 0)
            }
            if !files.wrappedValue.isEmpty {
                ForEach(Array(files.wrappedValue.enumerated()), id: \.offset) { idx, r in
                    HStack(spacing: 8) {
                        Image(systemName: "link").foregroundColor(.secondary)
                        Text(r).font(.caption).lineLimit(1).truncationMode(.middle)
                        Spacer(minLength: 8)
                        SkyMSSecondaryButton(title: "移除") { if idx < files.wrappedValue.count { files.wrappedValue.remove(at: idx) } }.controlSize(.small)
                    }
                    .padding(.horizontal, 8).padding(.vertical, 3)
                    .background(RoundedRectangle(cornerRadius: 6).fill(Color.primary.opacity(0.04)))
                }
            }
        }
    }

    @ViewBuilder
    private var modeInputs: some View {
        if mode == "i2v" || mode == "fl2v" {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Text(mode == "i2v" ? "首帧图片" : "首帧 / 尾帧图片").font(.callout).foregroundColor(.secondary).frame(width: 128, alignment: .leading)
                    TextField("选择图片（PNG / JPG / WebP）", text: $firstFrame).textFieldStyle(SkyMSFieldStyle())
                    SkyMSSecondaryButton(title: "选择首帧") { if let p = pickFile(types: ["png", "jpg", "jpeg", "webp"], startDir: WORKSPACE + "/input") { firstFrame = p } }
                }
                if mode == "fl2v" {
                    HStack(spacing: 8) {
                        Text("尾帧图片").font(.callout).foregroundColor(.secondary).frame(width: 128, alignment: .leading)
                        TextField("可选；与首帧相同可做无缝循环", text: $lastFrame).textFieldStyle(SkyMSFieldStyle())
                        SkyMSSecondaryButton(title: "选择尾帧") { if let p = pickFile(types: ["png", "jpg", "jpeg", "webp"], startDir: WORKSPACE + "/input") { lastFrame = p } }
                        SkyMSSecondaryButton(title: "清空") { lastFrame = "" }
                    }
                }
            }
        } else if mode == "ref" {
            VStack(alignment: .leading, spacing: 8) {
                CompactRow("角色替换 / 换人引擎", help: "关闭 = 普通参考生视频。Ref2VA 换人 = 角色图在前 + 动作引导视频（经典 Ref2VA，不锁关键帧）。Viggle Swap = 6 步 Remake 换人（可 --pins 锁帧）。Viggle Edit = 6 步视频编辑（可 --pins 锁定编辑关键帧）。") {
                    FixedPicker(options: [
                        ("", "关闭（普通参考生视频）"),
                        ("ref2va", "Ref2VA 经典换人（角色图 + 动作视频）"),
                        ("viggle_swap", "Viggle Swap · Remake 6 步换人"),
                        ("viggle_edit", "Viggle Edit · 视频编辑 6 步")
                    ], selection: $swapEngine, width: 310) { v in
                        onSelectSwapEngine(v)
                    }
                }
                HStack(spacing: 10) {
                    Text(swapEngine == "ref2va" ? "Ref2VA 换人：人物 / 角色图放前，动作引导视频作为 <Video 1>；默认强制原声（可改）；采样保持当前设置"
                         : remake ? "Viggle Remake：视频在第一位作为动作 / 编辑底片；默认 6 步 Euler（Knots / 模型由后端自动配置）"
                         : "分槽素材按 图片 → 视频 → 音频 顺序映射为 <Picture n> / <Video n> / <Audio n>")
                        .font(.caption).foregroundColor(.secondary).lineLimit(2)
                    Spacer(minLength: 0)
                }
                refSlot(remake ? "人物 / 角色参考图" : "人物 / 参考图（<Picture>）", files: $refPics,
                        types: ["png", "jpg", "jpeg", "webp"],
                        hint: remake ? "角色 / 关键帧参考（对应 pins）" : swapEngine == "ref2va" ? "主角色 + 可选道具 / 背景" : "可多张")
                refSlot(remake ? "动作 / 编辑源视频（仅 1 段）" : "主参考视频（<Video 1>）", files: $refVideo,
                        types: ["mp4", "mov", "mkv", "webm", "m4v"],
                        hint: remake ? "仅 1 段源视频" : swapEngine == "ref2va" ? "动作引导视频（必选 1 段）" : "动作 / 画面 / 原声")
                if !remake {
                    refSlot("附加参考视频（<Video 2..>）", files: $refVids,
                            types: ["mp4", "mov", "mkv", "webm", "m4v"], hint: swapEngine == "ref2va" ? "可选；多段也作为动作参考" : "可多段")
                }
                if remake {
                    CompactRow("关键帧锁定（--pins）", help: "可选。逗号分隔帧号，每张原始参考图对应 1 项；留空 = 不锁帧。支持 none 跳过单张（需 Tela 0.5.5+），例如 12,190 或 none,0。") {
                        HStack(spacing: 8) {
                            TextField("留空不锁；例 12,190", text: $pinsText)
                                .textFieldStyle(SkyMSFieldStyle()).frame(maxWidth: 210)
                            Text("释放阈值").font(.caption).foregroundColor(.secondary)
                            TextField("0.9", value: $keyframeUntil, format: .number)
                                .textFieldStyle(SkyMSFieldStyle()).frame(width: 56)
                                .disabled(pinsText.trimmingCharacters(in: .whitespaces).isEmpty)
                                .help("keyframe-until：填了 pins 才生效；0 = 不提前释放")
                            SkyMSSecondaryButton(title: "清空") { pinsText = "" }.disabled(pinsText.isEmpty)
                        }
                    }
                }
                refSlot("音频参考（<Audio>）", files: $refAudio,
                        types: ["wav", "mp3", "flac", "ogg", "m4a"], hint: "可选；多段音频自动改用生成音频")
                if !swapActive {
                    storyboardRow
                } else {
                    Text("Viggle Swap / Edit 使用 6 步 Euler（CFG 1.0）；分镜 md、窗口采样、Spectral / LiteCa / ControlNet / FaceFix 会自动关闭。需要先下载对应 Viggle Remake 主模型。")
                        .font(.caption2).foregroundColor(.secondary)
                }
            }
        } else if mode == "img" {
            VStack(alignment: .leading, spacing: 8) {
                refSlot("参考图（<Picture 1..>，可选）", files: $imgRefs,
                        types: ["png", "jpg", "jpeg", "webp"], hint: "零样本人脸 / 风格参考")
                Text("生图固定 1 帧并输出 PNG；不装 H3-Image 主模型时会自动回退 Ref2VA 生单帧图。可在下方「局部重绘 · FaceFix」里选择底图与遮罩。")
                    .font(.caption).foregroundColor(.secondary)
            }
        } else if mode == "extend" {
            HStack(spacing: 8) {
                Text("续写源视频").font(.callout).foregroundColor(.secondary).frame(width: 128, alignment: .leading)
                TextField("选择前一段 MP4", text: $extendPath).textFieldStyle(SkyMSFieldStyle())
                SkyMSSecondaryButton(title: "选择视频") { if let p = pickFile(types: ["mp4", "mov", "m4v"], startDir: WORKSPACE + "/output/tela") { extendPath = p } }
            }
            Text("续写会锁定源视频首帧的视频与音频衔接；也可以在下方历史记录中右键“续写”自动填入。")
                .font(.caption).foregroundColor(.secondary)
        } else if mode == "dub" {
            HStack(spacing: 8) {
                Text("配音源视频").font(.callout).foregroundColor(.secondary).frame(width: 128, alignment: .leading)
                TextField("选择需要配音的 MP4", text: $dubPath).textFieldStyle(SkyMSFieldStyle())
                SkyMSSecondaryButton(title: "选择视频") { if let p = pickFile(types: ["mp4", "mov", "m4v"], startDir: WORKSPACE + "/output/tela") { dubPath = p } }
            }
            Text("配音只重新生成并替换音轨，视频流无损复制（-c:v copy）；可在历史记录右键“配音”自动填入。")
                .font(.caption).foregroundColor(.secondary)
        }
    }

    // MARK: - 高级设置

    private var advancedSection: some View {
        SectionBox("高级设置 · 小肥猴配置", icon: "slider.horizontal.3") {
            TwoCol {
                CompactRow("引导方式", help: "off / linear / zero-star / apg / tcfg；阶段引导与 Spectral、窗口采样互斥") {
                    FixedPicker(options: guidanceOptions, selection: $guidance, width: 220) { v in
                        if v != "off" && v != "linear" {
                            spectral = "off"
                            windowEnabled = false
                        }
                    }
                }
                CompactRow("SLG（跳层引导）", help: "格式：<blocks>[:scale=<f>][:range=<a..b>][:rescale=<0..1>]；与 Spectral、窗口采样互斥") {
                    HStack(spacing: 8) {
                        Toggle("启用", isOn: $slgEnabled).labelsHidden().onChange(of: slgEnabled) { _, on in
                            if on { spectral = "off"; windowEnabled = false; guidance = "off" }
                        }.disabled(windowActive)
                        TextField("4:1.0:0..3:0.5", text: $slgText).textFieldStyle(SkyMSFieldStyle()).frame(maxWidth: 170).disabled(!slgEnabled)
                    }
                }
                CompactRow("采样器") {
                    FixedPicker(options: samplerOptions.map { ($0, $0) }, selection: $sampler, width: 200)
                }
                CompactRow("步数") {
                    TextField("步数", value: $steps, format: .number).textFieldStyle(SkyMSFieldStyle()).frame(width: 70)
                }
                CompactRow("CFG") {
                    TextField("CFG", value: $cfg, format: .number).textFieldStyle(SkyMSFieldStyle()).frame(width: 70)
                }
                CompactRow("Shift", help: "默认留空；Turbo 8 步一般用 6/3") {
                    TextField("默认", text: $shift).textFieldStyle(SkyMSFieldStyle()).frame(width: 90)
                }
                CompactRow("负向提示词") {
                    TextField("可选", text: $negativePrompt).textFieldStyle(SkyMSFieldStyle()).frame(maxWidth: 240)
                }
                CompactRow("Turbo 8 步 LoRA", help: "H3 FL2VA Turbo 8 步：自动使用 euler / CFG 1.0 / shift 6/3 与 8 步调度；仅 FL2VA 模式可用") {
                    HStack(spacing: 8) {
                        Toggle("启用", isOn: $useTurbo).labelsHidden().onChange(of: useTurbo) { _, on in
                            if on {
                                useDwd = false
                                steps = 8; sampler = "euler"; cfg = 1.0; shift = "6/3"
                            }
                        }.disabled(mode == "ref" || mode == "extend" || mode == "dub")
                        Text(useTurbo ? "开（8 步加速）" : "关").font(.caption).foregroundColor(.secondary)
                    }
                }
                CompactRow("pi-H3 4 步 DWD（免解码）", help: "配合 FL2VA INT8 底座 + piflow 采样：自动 4 步 / CFG 1.0，绕过 Video VAE 解码器；需先在模型管理下载 pi-H3 DWD 适配器，且与窗口采样、Remake 互斥") {
                    HStack(spacing: 8) {
                        Toggle("启用", isOn: $useDwd).labelsHidden().onChange(of: useDwd) { _, on in
                            if on {
                                useTurbo = false
                                windowEnabled = false
                                steps = 4; sampler = "piflow"; cfg = 1.0; shift = ""
                            }
                        }.disabled(!hasDwdAdapter || !dwdModeAllowed)
                        Text(!hasDwdAdapter ? "未安装适配器" : (useDwd ? "开（4 步 piflow）" : "关")).font(.caption).foregroundColor(hasDwdAdapter ? .secondary : .orange)
                    }
                }
            }

            Divider()
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    Toggle("窗口采样", isOn: $windowEnabled).onChange(of: windowEnabled) { _, on in
                        if on {
                            spectral = "off"
                            liteca = false
                            slgEnabled = false
                            useControl = false
                            if guidance != "off" && guidance != "linear" { guidance = "off" }
                        }
                    }.disabled(mode == "extend" || mode == "dub")
                    Text("滑杆 3–30 秒（当前 \(Int(windowFrames)) 帧 / 重叠 \(Int(round(windowOverlap * 24))) 帧）")
                        .font(.caption).foregroundColor(.secondary)
                    Spacer(minLength: 8)
                    FixedPicker(options: blendOptions, selection: $windowBlend, width: 220).disabled(!windowActive)
                    FixedPicker(options: ropeOptions, selection: $windowRope, width: 140).disabled(!windowActive)
                }
                HStack(spacing: 10) {
                    Text("窗口").font(.callout).foregroundColor(.secondary).frame(width: 60, alignment: .leading)
                    Slider(value: $windowSeconds, in: 3...30, step: 1).frame(maxWidth: 260).disabled(!windowActive)
                    Text("\(Int(windowSeconds)) 秒").font(.caption.monospacedDigit()).foregroundColor(.secondary).frame(width: 48, alignment: .leading)
                    Text("重叠").font(.callout).foregroundColor(.secondary).frame(width: 44, alignment: .leading)
                    Slider(value: $windowOverlap, in: 0...5, step: 0.5).frame(maxWidth: 180).disabled(!windowActive)
                    Text(String(format: "%.1f 秒", windowOverlap)).font(.caption.monospacedDigit()).foregroundColor(.secondary)
                }
                Text("长视频最多 10 分钟（600 秒 / 14400 帧）。窗口采样把长视频拆成 3–30 秒上下文窗口以稳定显存；窗口模式会自动关闭 Spectral / LiteCa / SLG / ControlNet / 阶段引导。")
                    .font(.caption).foregroundColor(.secondary)
            }
        }
    }

    // MARK: - 局部重绘 / RefMod / Dial / 超分

    private var assetRefMods: [[String: Any]] { assets["refmods"] as? [[String: Any]] ?? [] }
    private var assetDials: [[String: Any]] { assets["dials"] as? [[String: Any]] ?? [] }
    private var assetLoras: [[String: Any]] { assets["loras"] as? [[String: Any]] ?? [] }
    private var assetDwdAdapters: [[String: Any]] { assets["dwd_adapters"] as? [[String: Any]] ?? [] }
    private var hasDwdAdapter: Bool { !assetDwdAdapters.isEmpty }
    private var dwdModeAllowed: Bool { (mode == "t2v" || mode == "i2v" || mode == "fl2v") && !swapActive }
    private var assetLatentUpscalers: [[String: Any]] { assets["latent_upscalers"] as? [[String: Any]] ?? [] }
    private var assetUpscalers: [[String: Any]] { assets["upscalers"] as? [[String: Any]] ?? [] }
    private var availableUpscalerOptions: [(String, String)] {
        var out: [(String, String)] = [("", "不启用")]
        for row in assetUpscalers where (row["available"] as? Bool ?? false) {
            if let id = row["id"] as? String, let name = row["name"] as? String { out.append((id, name)) }
        }
        return out
    }
    private var latentModelOptions: [(String, String)] {
        var out: [(String, String)] = [("", "未选择")]
        for row in assetLatentUpscalers {
            if let rel = row["rel"] as? String, let name = row["name"] as? String { out.append((rel, name)) }
        }
        return out
    }
    private var latentModeOptions: [(String, String)] {
        [("off", "关闭"), ("split", "分段二采（S1+S2 步）"), ("refine", "精修二采（denoise）")]
    }

    @ViewBuilder
    private func pathPickRow(_ label: String, text: Binding<String>, types: [String], startDir: String, hint: String) -> some View {
        CompactRow(label, help: hint) {
            HStack(spacing: 6) {
                TextField(hint, text: text).textFieldStyle(SkyMSFieldStyle()).frame(maxWidth: 230)
                SkyMSSecondaryButton(title: "选择…") { if let p = pickFile(types: types, startDir: startDir) { text.wrappedValue = p } }
                SkyMSSecondaryButton(title: "清空") { text.wrappedValue = "" }.disabled(text.wrappedValue.isEmpty)
            }
        }
    }

    private var workspaceExtrasSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            if mode != "extend" && mode != "dub" {
                SectionBox("局部重绘 · 遮罩 · FaceFix", icon: "bandage") {
                    TwoCol {
                        pathPickRow("底图 / 底片", text: $canvasPath,
                                    types: ["png", "jpg", "jpeg", "webp", "mp4", "mov", "m4v"],
                                    startDir: WORKSPACE + "/input",
                                    hint: "PNG/JPG 底图，或 MP4 底片（--canvas）")
                        pathPickRow("遮罩", text: $maskPath,
                                    types: ["png", "jpg", "jpeg", "mp4", "mov", "m4v"],
                                    startDir: WORKSPACE + "/input",
                                    hint: "白色=重绘，黑色=保留（--mask）")
                        CompactRow("遮罩处理") {
                            HStack(spacing: 8) {
                                Toggle("反选", isOn: $maskInvert).labelsHidden()
                                Text("反选").font(.caption).foregroundColor(.secondary).fixedSize()
                                Text("扩张").font(.caption).foregroundColor(.secondary)
                                TextField("0", value: $maskGrow, format: .number).textFieldStyle(SkyMSFieldStyle()).frame(width: 46)
                                Text("羽化").font(.caption).foregroundColor(.secondary)
                                TextField("12", value: $maskFeather, format: .number).textFieldStyle(SkyMSFieldStyle()).frame(width: 46)
                                Text("px").font(.caption).foregroundColor(.secondary)
                            }
                        }
                        CompactRow("重绘强度 / FaceFix") {
                            HStack(spacing: 8) {
                                Slider(value: $denoise, in: 0.05...1.0, step: 0.05).frame(maxWidth: 120)
                                Text(String(format: "%.2f", denoise)).font(.caption.monospacedDigit()).frame(width: 34)
                                Toggle("FaceFix", isOn: $facefix)
                                    .onChange(of: facefix) { _, on in
                                        if on && mode == "ref" && remake { swapEngine = "" }
                                        if on { windowEnabled = false; useControl = false }
                                    }
                            }
                        }
                    }
                    Text("白模修复 / 局部重绘：遮罩白色区域重绘、黑色保留；FaceFix 会按遮罩框自动裁剪脸部高细节重绘再贴回。重绘与 FaceFix 会自动关闭 Spectral / LiteCa，且不能与 ControlNet 或 Remake 同用；视频底片建议把「音频」设为自动以保留原声。")
                        .font(.caption).foregroundColor(.secondary).fixedSize(horizontal: false, vertical: true)
                }
            }

            SectionBox("RefMod · Dial · 超分（小肥猴增强）", icon: "square.stack.3d.up") {
                HStack(spacing: 8) {
                    Text("RefMod 预编码模块").font(.callout.weight(.medium))
                    Spacer(minLength: 8)
                    SkyMSSecondaryButton(title: "构建新 RefMod…") { showRefmodBuild = true }.disabled(running)
                    SkyMSSecondaryButton(title: "刷新") { loadAssets() }.controlSize(.small)
                }
                if assetRefMods.isEmpty {
                    Text("还没有 RefMod。把常用角色 / 风格图打包成 RefMod 后可跨任务复用（保存到模型目录 refmods/）。")
                        .font(.caption).foregroundColor(.secondary)
                } else {
                    ForEach(Array(assetRefMods.enumerated()), id: \.offset) { _, row in
                        let nm = row["name"] as? String ?? ""
                        let sz = (row["size"] as? NSNumber)?.int64Value ?? 0
                        HStack(spacing: 8) {
                            Toggle("", isOn: Binding(get: { selectedRefMods.contains(nm) }, set: { on in
                                if on { if !selectedRefMods.contains(nm) { selectedRefMods.append(nm) } }
                                else { selectedRefMods.removeAll { $0 == nm } }
                            })).labelsHidden()
                            Text(nm).font(.callout).lineLimit(1).truncationMode(.middle)
                            Text(telaBytes(sz)).font(.caption2).foregroundColor(.secondary)
                            Spacer(minLength: 8)
                            Text("强度").font(.caption).foregroundColor(.secondary)
                            TextField("1.0", value: Binding(get: { refmodStrength[nm] ?? 1.0 }, set: { refmodStrength[nm] = $0 }), format: .number)
                                .textFieldStyle(SkyMSFieldStyle()).frame(width: 52).disabled(!selectedRefMods.contains(nm))
                            Text("份数").font(.caption).foregroundColor(.secondary)
                            TextField("1", value: Binding(get: { refmodCopies[nm] ?? 1 }, set: { refmodCopies[nm] = $0 }), format: .number)
                                .textFieldStyle(SkyMSFieldStyle()).frame(width: 42).disabled(!selectedRefMods.contains(nm))
                        }
                        .padding(.horizontal, 8).padding(.vertical, 3)
                        .background(RoundedRectangle(cornerRadius: 6).fill(Color.primary.opacity(0.04)))
                    }
                }

                Divider().padding(.vertical, 2)

                HStack(spacing: 8) {
                    Text("Dial 风格 / 引导向量").font(.callout.weight(.medium))
                    Spacer(minLength: 8)
                    Text("自建 Dial 放到 \(assets["models_root"] as? String ?? "模型目录")/dials 或 loras/dials")
                        .font(.caption2).foregroundColor(.secondary).lineLimit(1).truncationMode(.middle)
                }
                if assetDials.isEmpty {
                    Text("未发现 Dial 文件；未安装时可忽略。").font(.caption).foregroundColor(.secondary)
                } else {
                    ForEach(Array(assetDials.enumerated()), id: \.offset) { _, row in
                        let rel = row["rel"] as? String ?? ""
                        let nm = row["name"] as? String ?? rel
                        HStack(spacing: 8) {
                            Toggle("", isOn: Binding(get: { selectedDials.contains(rel) }, set: { on in
                                if on { if !selectedDials.contains(rel) { selectedDials.append(rel) } }
                                else { selectedDials.removeAll { $0 == rel } }
                            })).labelsHidden()
                            Text(nm).font(.callout).lineLimit(1).truncationMode(.middle)
                            Text(rel).font(.caption2).foregroundColor(.secondary).lineLimit(1).truncationMode(.middle)
                            Spacer(minLength: 8)
                            Text("强度").font(.caption).foregroundColor(.secondary)
                            TextField("1.0", value: Binding(get: { dialStrength[rel] ?? 1.0 }, set: { dialStrength[rel] = $0 }), format: .number)
                                .textFieldStyle(SkyMSFieldStyle()).frame(width: 52).disabled(!selectedDials.contains(rel))
                            Toggle("Hold", isOn: Binding(get: { dialHold[rel] ?? false }, set: { dialHold[rel] = $0 }))
                                .disabled(!selectedDials.contains(rel))
                        }
                        .padding(.horizontal, 8).padding(.vertical, 3)
                        .background(RoundedRectangle(cornerRadius: 6).fill(Color.primary.opacity(0.04)))
                    }
                }

                Divider().padding(.vertical, 2)

                HStack(spacing: 8) {
                    Text("附加 LoRA（可多选叠加）").font(.callout.weight(.medium))
                    Spacer(minLength: 8)
                    Text("放到 models_root/loras；量化底座自动选兼容模式")
                        .font(.caption2).foregroundColor(.secondary).lineLimit(1).truncationMode(.middle)
                }
                if assetLoras.isEmpty {
                    Text("未发现 LoRA 文件（models_root/loras 下为空）；Turbo 8 步 LoRA 仍可用上方开关管理。")
                        .font(.caption).foregroundColor(.secondary)
                } else {
                    ForEach(Array(assetLoras.enumerated()), id: \.offset) { _, row in
                        let rel = row["rel"] as? String ?? ""
                        let nm = row["name"] as? String ?? rel
                        HStack(spacing: 8) {
                            Toggle("", isOn: Binding(get: { selectedLoras.contains(rel) }, set: { on in
                                if on {
                                    if !selectedLoras.contains(rel) { selectedLoras.append(rel) }
                                    applyLoraPreset(rel)
                                } else { selectedLoras.removeAll { $0 == rel } }
                            })).labelsHidden()
                            Text(nm).font(.callout).lineLimit(1).truncationMode(.middle)
                            Text(rel).font(.caption2).foregroundColor(.secondary).lineLimit(1).truncationMode(.middle)
                            if loraPresetLabel(rel) != nil {
                                Text(loraPresetLabel(rel)!).font(.caption2).foregroundColor(.accentColor)
                                    .padding(.horizontal, 5).padding(.vertical, 1)
                                    .background(Capsule().fill(Color.accentColor.opacity(0.12)))
                                    .help("勾选后自动套用推荐参数，可手动修改")
                            }
                            Spacer(minLength: 8)
                            Text("强度").font(.caption).foregroundColor(.secondary)
                            TextField("1.0", value: Binding(get: { loraStrength[rel] ?? 1.0 }, set: { loraStrength[rel] = $0 }), format: .number)
                                .textFieldStyle(SkyMSFieldStyle()).frame(width: 52).disabled(!selectedLoras.contains(rel))
                                .help("0–2，默认 1.0；与 Turbo 8 步同一文件时自动去重")
                        }
                        .padding(.horizontal, 8).padding(.vertical, 3)
                        .background(RoundedRectangle(cornerRadius: 6).fill(Color.primary.opacity(0.04)))
                    }
                    if selectedLoras.contains(where: { loraBaseName($0).contains("codecopsd") }) && (mode != "ref" || remake) {
                        Text("CodecOPSD 仅「参考生视频」（非 Remake）模式生效；当前模式生成时会报错提示。").font(.caption).foregroundColor(.orange)
                    }
                }

                Divider().padding(.vertical, 2)

                TwoCol {
                    CompactRow("成片像素超分", help: "像素级超分 / 放大（SeedVR2）") {
                        FixedPicker(options: availableUpscalerOptions, selection: $upscalerName, width: 220)
                    }
                    CompactRow("二采 / latent 放大", help: "在采样阶段把 latent 放大后继续去噪（H3 latent upscaler）") {
                        FixedPicker(options: latentModeOptions, selection: $latentMode, width: 220) { v in
                            if v != "off" && latentModel.isEmpty, let first = assetLatentUpscalers.first, let rel = first["rel"] as? String {
                                latentModel = rel
                            }
                        }
                    }
                }
                if assetUpscalers.allSatisfy({ !($0["available"] as? Bool ?? false) }) {
                    Text("模型目录里还没有可用的像素超分模型（RelayVSR / SeedVR2 主模型 + VAE）。").font(.caption).foregroundColor(.secondary)
                }
                if latentMode != "off" {
                    TwoCol {
                        CompactRow("latent 放大模型") {
                            FixedPicker(options: latentModelOptions, selection: $latentModel, width: 260)
                        }
                        CompactRow("放大倍率") {
                            HStack(spacing: 6) {
                                TextField("1.5", value: $latentScale, format: .number).textFieldStyle(SkyMSFieldStyle()).frame(width: 58)
                                Text("×").foregroundColor(.secondary)
                            }
                        }
                        if latentMode == "split" {
                            CompactRow("分段步数（S1 + S2）") {
                                HStack(spacing: 6) {
                                    TextField("6", value: $latentS1, format: .number).textFieldStyle(SkyMSFieldStyle()).frame(width: 50)
                                    Text("+").foregroundColor(.secondary)
                                    TextField("2", value: $latentS2, format: .number).textFieldStyle(SkyMSFieldStyle()).frame(width: 50)
                                    Text("总步数自动覆盖").font(.caption).foregroundColor(.secondary)
                                }
                            }
                        } else {
                            CompactRow("精修 denoise") {
                                HStack(spacing: 8) {
                                    Slider(value: $latentDenoise, in: 0.05...1.0, step: 0.05).frame(maxWidth: 120)
                                    Text(String(format: "%.2f", latentDenoise)).font(.caption.monospacedDigit()).frame(width: 34)
                                }
                            }
                        }
                    }
                    if assetLatentUpscalers.isEmpty {
                        Text("未发现 H3 latent 放大模型；可在模型管理 → H3 视频下载 3D-Conv / LMS / TaoMate 潜空间二采放大器，或手动放到 latent_upscale_models/。").font(.caption).foregroundColor(.orange)
                    }
                }
                Text("二采分段模式不能和 Remake、局部重绘、ControlNet、长视频分窗口同用；历史记录右键「超分…」可对已有视频 / 图片单独做像素超分。")
                    .font(.caption).foregroundColor(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    // MARK: - 结构控制 / 深度白模

    private var controlSection: some View {
        SectionBox("结构控制 · Depth-Anything-V2 人脸 / 深度白模", icon: "cube.transparent") {
            HStack(spacing: 10) {
                Toggle("启用 ControlNet-Union 2.0", isOn: $useControl).onChange(of: useControl) { _, on in
                    if on {
                        windowEnabled = false
                        spectral = "off"
                        liteca = false
                        guidance = "off"
                    }
                }
                Spacer(minLength: 8)
                SkyMSSecondaryButton(title: generatingDepth ? "正在生成深度图…" : "用 Depth-Anything-V2 生成白模") {
                    generateDepth()
                }
                .disabled(generatingDepth || running || !(store.models["depth"] as? Bool ?? false))
                .help((store.models["depth"] as? Bool ?? false) ? "选择一张图片生成深度白模，并自动填入控制图路径" : "请先在模型管理下载 Depth-Anything-V2 Small")
            }
            TwoCol {
                CompactRow("控制图 / 深度图") {
                    HStack(spacing: 6) {
                        TextField("PNG / JPG / MP4", text: $controlPath).textFieldStyle(SkyMSFieldStyle()).frame(maxWidth: 230)
                        SkyMSSecondaryButton(title: "选择…") {
                            if let p = pickFile(types: ["png", "jpg", "jpeg", "webp", "mp4", "mov"], startDir: WORKSPACE + "/input") { controlPath = p }
                        }
                    }
                }
                CompactRow("控制强度") {
                    TextField("1.0", value: $controlStrength, format: .number).textFieldStyle(SkyMSFieldStyle()).frame(width: 70)
                }
                CompactRow("开始步（0–1）") {
                    TextField("0.0", value: $controlStart, format: .number).textFieldStyle(SkyMSFieldStyle()).frame(width: 70)
                }
                CompactRow("结束步（0–1）") {
                    TextField("0.75", value: $controlEnd, format: .number).textFieldStyle(SkyMSFieldStyle()).frame(width: 70)
                }
            }
            Text("需要模型管理下载 H3 Fun ControlNet-Union 2.0（INT8）与 Depth-Anything-V2 Small；ControlNet 仅支持单窗口渲染，不能与窗口采样 / LiteCa / Spectral / SLG / 阶段引导同时启用。")
                .font(.caption).foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    // MARK: - 历史记录

    private let historyFilterOptions: [(String, String)] = [
        ("all", "全部"), ("fav", "收藏"), ("video", "视频"), ("image", "生图"), ("upscale", "超分")
    ]

    private var filteredHistory: [[String: Any]] {
        store.history.filter { item in
            switch historyFilter {
            case "fav": return item["favorite"] as? Bool ?? false
            case "image": return (item["mode"] as? String) == "img"
            case "upscale": return (item["mode"] as? String) == "upscale"
            case "video":
                let m = item["mode"] as? String ?? ""
                return m != "img" && m != "upscale"
            default: return true
            }
        }
    }

    private var historySection: some View {
        SectionBox("历史记录（\(filteredHistory.count)）", icon: "clock.arrow.circlepath") {
            HStack(spacing: 8) {
                Text("点条目在右侧预览；右键或 ⋯ 可续写、配音、超分、复用参数。")
                    .font(.caption).foregroundColor(.secondary)
                Spacer(minLength: 8)
                FixedPicker(options: historyFilterOptions, selection: $historyFilter, width: 110)
                SkyMSSecondaryButton(title: "打开输出目录") {
                    let d = store.outputDir
                    try? FileManager.default.createDirectory(atPath: d, withIntermediateDirectories: true)
                    NSWorkspace.shared.open(URL(fileURLWithPath: d))
                }
                SkyMSRefreshButton(help: "刷新历史记录") { store.loadHistory(); store.refresh(force: true) }
            }
            if filteredHistory.isEmpty {
                Text(store.history.isEmpty ? "还没有生成记录。完成一次生成后，这里会出现视频条目。" : "当前筛选条件下没有记录。")
                    .font(.caption).foregroundColor(.secondary).padding(.vertical, 6)
            }
            let hist = filteredHistory
            LazyVStack(alignment: .leading, spacing: 0) {
                ForEach(Array(hist.enumerated()), id: \.offset) { idx, item in
                    let out = item["output"] as? String ?? ""
                    let tname = item["output_name"] as? String ?? (out as NSString).lastPathComponent
                    let modeLabel = item["mode_label"] as? String ?? (item["mode"] as? String ?? "")
                    let timeText = item["time_text"] as? String ?? ""
                    let promptText = item["prompt"] as? String ?? ""
                    let size = (item["size"] as? NSNumber)?.int64Value ?? 0
                    let w = telaInt(item["width"]) ?? 0
                    let h = telaInt(item["height"]) ?? 0
                    let frames = telaInt(item["frames"]) ?? 0
                    let hid = item["id"] as? String ?? ""
                    let fav = item["favorite"] as? Bool ?? false
                    HStack(spacing: 8) {
                        TelaThumbnailView(path: out)
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 6) {
                                if fav { Image(systemName: "star.fill").font(.caption2).foregroundColor(.yellow) }
                                Text(tname).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle)
                                Text(modeLabel).font(.caption.weight(.medium))
                                    .padding(.horizontal, 5).padding(.vertical, 1)
                                    .background(Color.accentColor.opacity(0.14), in: Capsule())
                                    .foregroundStyle(.secondary)
                            }
                            Text(promptText).font(.caption).foregroundColor(.secondary).lineLimit(1).truncationMode(.tail)
                            if w > 0 || frames > 0 {
                                Text("\(timeText) · \(w)×\(h) · \(frames) 帧 · \(telaBytes(size))")
                                    .font(.caption2).foregroundColor(.secondary).monospacedDigit()
                                    .lineLimit(1).truncationMode(.tail)
                            } else {
                                Text("\(timeText) · \(telaBytes(size))")
                                    .font(.caption2).foregroundColor(.secondary).monospacedDigit()
                                    .lineLimit(1).truncationMode(.tail)
                            }
                        }.frame(maxWidth: .infinity, alignment: .leading)
                        Button {
                            if !hid.isEmpty { store.setFavorite(hid, favorite: !fav) }
                        } label: {
                            Image(systemName: fav ? "star.fill" : "star")
                        }
                        .buttonStyle(.borderless).foregroundColor(fav ? .yellow : .secondary)
                        .help(fav ? "取消收藏" : "收藏")
                        .controlSize(.small)
                        Button {
                            if FileManager.default.fileExists(atPath: out) { NSWorkspace.shared.open(URL(fileURLWithPath: out)) }
                        } label: {
                            Image(systemName: "arrow.up.forward.square")
                        }
                        .buttonStyle(.borderless)
                        .controlSize(.small)
                        .help("用系统播放器打开")
                        Button { revealInFinder(out) } label: {
                            Image(systemName: "folder")
                        }
                        .buttonStyle(.borderless)
                        .controlSize(.small)
                        .help("在访达中显示")
                        Menu {
                            historyMenu(item)
                        } label: { Image(systemName: "ellipsis.circle") }
                            .menuStyle(.borderlessButton).frame(width: 28)
                    }
                    .padding(.vertical, 6).padding(.horizontal, 4)
                    .background(RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .fill(previewPath == out && !out.isEmpty ? SkyMSTheme.accent.opacity(0.13) : Color.clear))
                    .contentShape(Rectangle())
                    .onTapGesture { if !out.isEmpty { previewPath = out } }
                    .contextMenu { historyMenu(item) }
                    if idx < hist.count - 1 { Divider() }
                }
            }
        }
    }

    @ViewBuilder
    private func historyMenu(_ item: [String: Any]) -> some View {
        if (item["mode"] as? String) != "img" && (item["mode"] as? String) != "upscale" {
            SkyMSSecondaryButton(title: "续写（Extend）") { prepareExtend(item) }
            SkyMSSecondaryButton(title: "配音（Dub）") { prepareDub(item) }
        }
        SkyMSSecondaryButton(title: "超分（Upscale）…") {
            let out = item["output"] as? String ?? ""
            guard !out.isEmpty, FileManager.default.fileExists(atPath: out) else { return }
            upscalePath = out
            upscaleUpscalers = assetUpscalers
            showUpscale = true
        }
        let fav = item["favorite"] as? Bool ?? false
        SkyMSSecondaryButton(title: fav ? "取消收藏" : "收藏") {
            if let hid = item["id"] as? String { store.setFavorite(hid, favorite: !fav) }
        }
        SkyMSSecondaryButton(title: "复用参数") { applySettings(item) }
        Divider()
        let out = item["output"] as? String ?? ""
        SkyMSSecondaryButton(title: out.lowercased().hasSuffix(".png") ? "打开图片" : "打开视频") { if !out.isEmpty, FileManager.default.fileExists(atPath: out) { NSWorkspace.shared.open(URL(fileURLWithPath: out)) } }
        SkyMSSecondaryButton(title: "在访达中显示") { revealInFinder(out) }
        Divider()
        Button("删除记录与视频文件", role: .destructive) {
            if let hid = item["id"] as? String { store.deleteHistory(hid, deleteFile: true) }
        }
    }

    // MARK: - Doctor

    private var doctorSection: some View {
        SectionBox("运行环境检查（tela doctor）", icon: "stethoscope") {
            HStack(spacing: 8) {
                Text("检查 CUDA sm_75 GPU、显存、内存、ffmpeg 与模型目录；Tela 运行时：\(store.runtimeVersion.isEmpty ? "未检测" : store.runtimeVersion)")
                    .font(.caption).foregroundColor(.secondary)
                Spacer(minLength: 8)
                if store.doctorLoading { ProgressView().controlSize(.small) }
                SkyMSSecondaryButton(title: "检查环境") { store.runDoctor() }.disabled(store.doctorLoading || !store.runtimeInstalled)
            }
            if !store.doctorError.isEmpty {
                Text(store.doctorError).font(.caption).foregroundColor(.red).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
            }
            if !store.doctorSummary.isEmpty {
                TwoCol {
                    CompactRow("GPU") {
                        Text("\(store.doctorSummary["gpu"] as? String ?? "—")（\(store.doctorSummary["support"] as? String ?? "—")）")
                            .font(.callout).lineLimit(2).fixedSize(horizontal: false, vertical: true)
                    }
                    CompactRow("显存") {
                        let total = telaDouble(store.doctorSummary["vram_total_mb"]) ?? 0
                        let free = telaDouble(store.doctorSummary["vram_free_mb"]) ?? 0
                        Text(String(format: "空闲 %.0f MB / 总计 %.0f MB", free, total)).font(.callout.monospacedDigit())
                    }
                    CompactRow("系统内存") {
                        let total = telaDouble(store.doctorSummary["ram_total_mb"]) ?? 0
                        let avail = telaDouble(store.doctorSummary["ram_avail_mb"]) ?? 0
                        Text(String(format: "可用 %.0f MB / 总计 %.0f MB", avail, total)).font(.callout.monospacedDigit())
                    }
                    CompactRow("媒体工具") {
                        let ff = store.doctorSummary["ffmpeg"] as? Bool ?? false
                        let fp = store.doctorSummary["ffprobe"] as? Bool ?? false
                        Text("ffmpeg \(ff ? "✓" : "✗") · ffprobe \(fp ? "✓" : "✗") · OS \(store.doctorSummary["os"] as? String ?? "—")")
                            .font(.callout).foregroundColor(ff && fp ? .secondary : .orange)
                    }
                }
            }
        }
    }

    // MARK: - 行为

    private func reconcileMode(_ v: String) {
        enforceModeConflicts()
        if v == "i2v" || v == "fl2v" { if firstFrame.isEmpty { lastFrame = "" } }
    }

    private func enforceModeConflicts() {
        if mode == "extend" || mode == "dub" {
            windowEnabled = false
            spectral = "off"
            liteca = false
            useControl = false
            slgEnabled = false
            facefix = false
            swapEngine = ""
            latentMode = "off"
            if guidance != "off" && guidance != "linear" { guidance = "off" }
        }
        if mode == "img" {
            windowEnabled = false
            spectral = "off"
            liteca = false
            useControl = false
            slgEnabled = false
            useTurbo = false
            swapEngine = ""
            facefix = false
            if guidance != "off" && guidance != "linear" { guidance = "off" }
            if latentMode == "split" && (latentScale <= 1.0) { latentMode = "off" }
            applyImageGridSize()
        }
        if mode == "ref" || mode == "extend" || mode == "dub" || mode == "img" { useTurbo = false }
        if !dwdModeAllowed { useDwd = false }
        if mode != "ref" { swapEngine = "" }
        if mode == "ref" && remake {
            windowEnabled = false
            useControl = false
            facefix = false
            slgEnabled = false
            if guidance != "off" && guidance != "linear" { guidance = "off" }
            if latentMode == "split" { latentMode = "refine" }
        }
        if facefix && (mode == "i2v" || mode == "fl2v" || remake || useControl) {
            facefix = false
        }
        if canvasPath.isEmpty && !maskPath.isEmpty { maskPath = "" }
    }

    private func loadAssets() {
        TelaBridge.run("assets_info", [:]) { obj, _ in
            guard let o = obj, (o["ok"] as? Bool) == true else { return }
            self.assets = o
            let dds = o["dwd_adapters"] as? [[String: Any]] ?? []
            if dds.isEmpty { self.useDwd = false }
            let validUps = Set((o["upscalers"] as? [[String: Any]] ?? []).compactMap { row -> String? in
                guard (row["available"] as? Bool ?? false) else { return nil }
                return row["id"] as? String
            })
            if !self.upscalerName.isEmpty && !validUps.contains(self.upscalerName) { self.upscalerName = "" }
            let latents = o["latent_upscalers"] as? [[String: Any]] ?? []
            let validLatents = Set(latents.compactMap { $0["rel"] as? String })
            if !self.latentModel.isEmpty && !validLatents.contains(self.latentModel) { self.latentModel = "" }
            let refmodNames = Set((o["refmods"] as? [[String: Any]] ?? []).compactMap { $0["name"] as? String })
            self.selectedRefMods.removeAll { !refmodNames.contains($0) }
            let dialRels = Set((o["dials"] as? [[String: Any]] ?? []).compactMap { $0["rel"] as? String })
            self.selectedDials.removeAll { !dialRels.contains($0) }
            let loraRels = Set((o["loras"] as? [[String: Any]] ?? []).compactMap { $0["rel"] as? String })
            self.selectedLoras.removeAll { !loraRels.contains($0) }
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

    private func appendLog(_ line: String) {
        logs.append(line)
        if logs.count > 600 { logs.removeFirst(logs.count - 600) }
    }

    private func revealInFinder(_ path: String) {
        let p = path.trimmingCharacters(in: .whitespaces)
        guard !p.isEmpty else { return }
        if FileManager.default.fileExists(atPath: p) {
            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: p)])
        } else {
            let dir = (p as NSString).deletingLastPathComponent
            if FileManager.default.fileExists(atPath: dir) { NSWorkspace.shared.open(URL(fileURLWithPath: dir)) }
        }
    }

    private func generateDepth() {
        if generatingDepth { return }
        var src = controlPath
        let low = src.lowercased()
        let isImage = low.hasSuffix(".png") || low.hasSuffix(".jpg") || low.hasSuffix(".jpeg") || low.hasSuffix(".webp")
        if src.isEmpty || !isImage {
            guard let p = pickFile(types: ["png", "jpg", "jpeg", "webp"], startDir: WORKSPACE + "/input") else { return }
            src = p
        }
        generatingDepth = true
        errorText = ""
        appendLog("正在用 Depth-Anything-V2 生成深度白模：\((src as NSString).lastPathComponent)")
        TelaBridge.run("depth", ["input": src], onProgress: nil, onLog: { line in
            self.appendLog(line)
        }) { obj, err in
            self.generatingDepth = false
            if let o = obj, (o["ok"] as? Bool) == true, let out = o["output"] as? String {
                self.controlPath = out
                self.useControl = true
                self.windowEnabled = false
                self.spectral = "off"
                self.liteca = false
                self.guidance = "off"
                self.appendLog("深度白模已生成：\(out)")
            } else {
                let msg = err.isEmpty ? "深度白模生成失败" : err
                self.errorText = msg
                self.appendLog("[错误] " + msg)
            }
        }
    }

    private func loraBaseName(_ rel: String) -> String {
        return (rel as NSString).lastPathComponent.lowercased()
    }

    private func loraPresetLabel(_ rel: String) -> String? {
        let low = loraBaseName(rel)
        if low.contains("pika_h3_flex") { return "Pika 6步" }
        if low.contains("anyflow2") { return "AnyFlow 4步" }
        if low.contains("codecopsd") { return "参考裁剪" }
        if low.contains("minimax_h3_fl2v_turbo_8step") { return "Turbo 8步" }
        if low.contains("taomate_refvsr_adapter") { return "2K适配" }
        return nil
    }

    private func applyLoraPreset(_ rel: String) {
        let low = loraBaseName(rel)
        if low.contains("pika_h3_flex") {
            useTurbo = false; useDwd = false
            steps = 6; sampler = "lcm"; cfg = 1.0; shift = ""
            appendLog("已套用 Pika 6 步预设：lcm / 6步 / CFG 1.0（桥接自动注入 PIKA 6步 knots）")
        } else if low.contains("anyflow2") {
            useTurbo = false; useDwd = false
            steps = 4; sampler = "euler"; cfg = 1.0; shift = "12/3"
            appendLog("已套用 AnyFlow 2.0 预设：euler / 4步 / CFG 1.0 / shift 12/3")
        } else if low.contains("minimax_h3_fl2v_turbo_8step") {
            useDwd = false
            useTurbo = true
        } else if low.contains("codecopsd") {
            if mode != "ref" || remake {
                appendLog("提示：CodecOPSD 仅适用于参考生视频模式（当前模式不生效）")
            } else {
                appendLog("已启用 CodecOPSD：桥接自动以 :1.0:ref + --ref-tokens codec 加载")
            }
        }
    }

    private func buildPayload() -> [String: Any] {
        var refsOut: [String] = []
        if mode == "ref" {
            refsOut = refPics + refVideo + refVids + refAudio
        } else if mode == "img" {
            refsOut = imgRefs
        }
        var p: [String: Any] = [
            "mode": mode,
            "prompt": prompt,
            "negative_prompt": negativePrompt,
            "width": width, "height": height,
            "duration": duration,
            "frames": mode == "img" ? 1 : framedCount,
            "steps": steps, "sampler": sampler, "cfg": cfg,
            "seed": Int(seedText.trimmingCharacters(in: .whitespaces)) ?? -1,
            "shift": useTurbo ? (shift.isEmpty ? "6/3" : shift) : shift,
            "checkpoint": checkpoint,
            "guidance": guidance,
            "slg": slgEnabled ? slgText : "off",
            "window_enabled": windowActive && mode != "img" && !remake,
            "window_seconds": windowSeconds,
            "window_overlap_seconds": windowOverlap,
            "window_blend": windowBlend, "window_rope": windowRope,
            "use_control": useControl, "control_path": controlPath,
            "control_strength": controlStrength, "control_start": controlStart, "control_end": controlEnd,
            "use_turbo_lora": useTurbo,
            "use_dwd": useDwd && dwdModeAllowed,
            "audio": audio,
            "first_frame": firstFrame, "last_frame": lastFrame,
            "refs": refsOut, "extend_path": extendPath, "dub_path": dubPath,
            "swap_engine": mode == "ref" ? swapEngine : "",
            "remake": mode == "ref" && remake,
            "pins": mode == "ref" ? pinsText : "",
            "keyframe_until": keyframeUntil,
            "image_aspect": mode == "img" ? imgAspect : "",
            "image_megapixels": mode == "img" ? imgMp : "",
            "storyboard_path": (mode == "ref" && !swapActive) ? storyboardPath : "",
            "name": outName,
        ]
        if mode == "ref" && remake {
            var lorasOut: [[String: Any]] = []
            for rel in selectedLoras {
                lorasOut.append(["file": rel, "strength": loraStrength[rel] ?? 1.0])
            }
            p["loras"] = lorasOut
        } else if !selectedLoras.isEmpty {
            var lorasOut: [[String: Any]] = []
            for rel in selectedLoras {
                lorasOut.append(["file": rel, "strength": loraStrength[rel] ?? 1.0])
            }
            p["loras"] = lorasOut
        }
        if mode != "extend" && mode != "dub" {
            if !canvasPath.isEmpty {
                p["canvas_path"] = canvasPath
                p["mask_path"] = maskPath
                p["mask_invert"] = maskInvert
                p["mask_grow"] = maskGrow
                p["mask_feather"] = maskFeather
                p["denoise"] = denoise
                p["facefix"] = facefix
            }
        }
        var rms: [[String: Any]] = []
        for nm in selectedRefMods {
            rms.append(["name": nm, "strength": refmodStrength[nm] ?? 1.0, "copies": refmodCopies[nm] ?? 1])
        }
        if !rms.isEmpty { p["refmods"] = rms }
        var dls: [[String: Any]] = []
        for rel in selectedDials {
            dls.append(["file": rel, "strength": dialStrength[rel] ?? 1.0, "hold": dialHold[rel] ?? false])
        }
        if !dls.isEmpty { p["dials"] = dls }
        if !upscalerName.isEmpty { p["upscaler_name"] = upscalerName }
        if latentMode != "off" && !latentModel.isEmpty {
            var u: [String: Any] = ["mode": latentMode, "model": latentModel, "scale": latentScale]
            if latentMode == "split" {
                u["s1"] = latentS1; u["s2"] = latentS2
            } else {
                u["denoise"] = latentDenoise
            }
            p["latent_upscaler"] = u
        }
        p["job_id"] = UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(12).lowercased()
        return p
    }

    private func startGeneration() {
        if running || queueRunning { return }
        errorText = ""
        lastOutput = ""
        cancelled = false
        progress = 1.0
        progressLabel = "准备中…"
        logs.removeAll()
        liveHUDImage = nil
        running = true
        let payload = buildPayload()
        TelaBridge.run("run", payload, onProgress: { pct, label in
            self.progress = pct
            if !label.isEmpty { self.progressLabel = label }
        }, onHUD: { img in
            self.liveHUDImage = img
        }, onLog: { line in
            self.appendLog(line)
        }) { obj, err in
            self.running = false
            self.liveHUDImage = nil
            if self.cancelled {
                self.progressLabel = "已停止"
                self.appendLog("已停止生成")
                self.errorText = ""
                self.store.refresh(force: true)
                return
            }
            if let o = obj, (o["ok"] as? Bool) == true {
                self.progress = 100
                self.progressLabel = "生成完成"
                let out = o["output"] as? String ?? ""
                self.lastOutput = out
                if !out.isEmpty { self.previewPath = out }
                self.appendLog(o["message"] as? String ?? "生成完成")
                if self.settingsStore.notify {
                    telaNotify(title: "Sky MS · Tela 生成完成",
                               body: (out as NSString).lastPathComponent.isEmpty ? "视频 / 图片已生成" : (out as NSString).lastPathComponent,
                               sound: true)
                }
                self.store.refresh(force: true)
            } else {
                let msg = err.isEmpty ? "生成失败" : err
                self.errorText = msg
                self.progressLabel = "生成失败"
                self.appendLog("[错误] " + msg)
                self.store.refresh(force: true)
            }
        }
    }

    // MARK: - 生图网格 / 角色替换 / 提示词辅助

    private func ensurePreviewSelection() {
        if running || queueRunning { return }
        let exists = store.history.contains { ($0["output"] as? String) == previewPath }
        if previewPath.isEmpty || !exists {
            previewPath = (store.history.first?["output"] as? String) ?? ""
        }
    }

    private func applyImageGridSize() {
        guard let sz = TelaImageGrid.resolve(aspect: imgAspect, mp: imgMp) else { return }
        width = sz.0; height = sz.1; sizePreset = "custom"
    }

    private func appendPromptTag(_ tag: String) {
        if !prompt.isEmpty && !prompt.hasSuffix(" ") && !prompt.hasSuffix("\n") { prompt += " " }
        prompt += tag + " "
    }

    private func onSelectSwapEngine(_ v: String) {
        if v == "viggle_swap" || v == "viggle_edit" {
            windowEnabled = false
            useControl = false
            facefix = false
            slgEnabled = false
            guidance = "off"
            if latentMode == "split" { latentMode = "refine" }
            if steps < 6 { steps = 6 }
            sampler = "euler"
            cfg = 1.0
            checkpoint = "auto"
            pinsText = ""
            appendLog(v == "viggle_edit"
                      ? "已切换 Viggle Edit：6 步 Euler，编辑模型自动选择；每张参考图可用 --pins 锁定关键帧"
                      : "已切换 Viggle Swap：6 步 Euler，Remake 模型自动选择；每张参考图可用 --pins 锁定关键帧")
        } else if v == "ref2va" {
            checkpoint = "auto"
            pinsText = ""
            if audio == "auto" { audio = "forced" }
            appendLog("已切换 Ref2VA 经典换人：角色图在前、动作引导视频作为 <Video 1>；采样参数保持当前设置")
        } else {
            pinsText = ""
        }
    }

    // MARK: - 后台任务队列

    private func refreshQueue(initial: Bool = false) {
        if queuePolling { return }
        queuePolling = true
        TelaBridge.run("queue_list", [:]) { obj, _ in
            self.queuePolling = false
            guard let o = obj, (o["ok"] as? Bool) == true else {
                if initial { self.queuePollActive = false }
                return
            }
            self.applyQueueSnapshot(o)
        }
    }

    private func applyQueueSnapshot(_ o: [String: Any]) {
        let items = o["items"] as? [[String: Any]] ?? []
        let alive = o["worker_alive"] as? Bool ?? false
        queueItems = items
        queueWorkerAlive = alive
        // 实时 HUD 帧
        if let rows = o["hud_rows"] as? [String], !rows.isEmpty {
            DispatchQueue.global(qos: .userInitiated).async {
                let img = TelaHUDRenderer.image(from: rows)
                DispatchQueue.main.async { self.queueHUDImage = img }
            }
        } else if !alive || !items.contains(where: { ($0["status"] as? String) == "running" }) {
            queueHUDImage = nil
        }
        // 状态跃迁检测：完成通知 / 自动切预览 / 刷新历史
        var needHistory = false
        for it in items {
            let id = it["id"] as? String ?? ""
            let st = it["status"] as? String ?? ""
            if st == "running" {
                queueSeenRunning.insert(id)
            } else if queueSeenRunning.contains(id) {
                queueSeenRunning.remove(id)
                let out = it["output"] as? String ?? ""
                let title = it["title"] as? String ?? ""
                if st == "done" {
                    needHistory = true
                    if !out.isEmpty { previewPath = out }
                    appendLog("队列完成：" + title)
                    if settingsStore.notify {
                        telaNotify(title: "Sky MS · 队列任务完成",
                                   body: (out as NSString).lastPathComponent.isEmpty ? title : (out as NSString).lastPathComponent,
                                   sound: true)
                    }
                } else if st == "failed" {
                    let msg = it["error"] as? String ?? "渲染失败"
                    appendLog("[队列失败] " + title + "：" + msg)
                }
            }
        }
        if needHistory { store.refresh(force: true) }
        let active = items.contains { let s = $0["status"] as? String ?? ""; return s == "queued" || s == "running" }
        queuePollActive = alive || active
    }

    private func addCurrentToQueue() {
        errorText = ""
        if mode != "img" && prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            errorText = "请填写提示词"
            appendLog("[错误] 请填写提示词")
            return
        }
        let payload = buildPayload()
        queuePollActive = true
        if let jid = payload["job_id"] as? String { queueSeenRunning.insert(jid) }
        TelaBridge.run("queue_add", ["payload": payload]) { obj, err in
            if let o = obj, (o["ok"] as? Bool) == true {
                self.appendLog("已加入后台队列：" + ((payload["prompt"] as? String ?? "").prefix(18).description))
                self.applyQueueSnapshot(o)
            } else {
                let msg = err.isEmpty ? "加入队列失败" : err
                self.errorText = msg
                self.appendLog("[错误] " + msg)
            }
        }
    }

    private func cancelCurrentQueue() {
        guard let it = queueRunningItem, let id = it["id"] as? String else { return }
        appendLog("正在取消队列任务：" + (it["title"] as? String ?? id))
        TelaBridge.run("queue_cancel", ["id": id]) { obj, _ in
            if let o = obj { self.applyQueueSnapshot(o) }
        }
    }

    private func cancelQueue(id: String) {
        TelaBridge.run("queue_cancel", ["id": id]) { obj, _ in
            if let o = obj { self.applyQueueSnapshot(o) }
        }
    }

    private func removeQueue(id: String) {
        TelaBridge.run("queue_remove", ["id": id]) { obj, _ in
            if let o = obj { self.applyQueueSnapshot(o) }
        }
    }

    private func resumeQueue() {
        queuePollActive = true
        TelaBridge.run("queue_start", [:]) { obj, _ in
            if let o = obj { self.applyQueueSnapshot(o) }
        }
    }

    private func clearFinishedQueue() {
        TelaBridge.run("queue_clear", ["mode": "finished"]) { obj, _ in
            if let o = obj { self.applyQueueSnapshot(o) }
        }
    }

    private func queueStatusText(_ st: String) -> String {
        switch st {
        case "queued": return "排队中"
        case "running": return "运行中"
        case "done": return "已完成"
        case "failed": return "失败"
        case "cancelled": return "已取消"
        default: return st
        }
    }

    @ViewBuilder
    private var queueSection: some View {
        SectionBox("任务队列（运行 \(queueRunning ? 1 : 0) · 排队 \(queuedCount)）", icon: "list.bullet.rectangle") {
            HStack(spacing: 8) {
                Button {
                    addCurrentToQueue()
                } label: { Label("加入队列", systemImage: "plus.rectangle.on.rectangle") }
                    .controlSize(.small)
                    .disabled(!store.ready || !store.coreReady || running || generatingDepth)
                if queuedCount > 0 && !queueWorkerAlive {
                    SkyMSSecondaryButton(title: "继续队列") { resumeQueue() }.controlSize(.small)
                }
                if queueRunning { SkyMSSecondaryButton(title: "取消当前") { cancelCurrentQueue() }.controlSize(.small) }
                if queueItems.contains(where: { let s = $0["status"] as? String ?? ""; return s == "done" || s == "failed" || s == "cancelled" }) {
                    SkyMSSecondaryButton(title: "清空已结束记录") { clearFinishedQueue() }.controlSize(.small)
                }
                Spacer(minLength: 0)
                if queueWorkerAlive {
                    Label("后台队列进程运行中", systemImage: "gearshape.2")
                        .font(.caption2).foregroundStyle(.secondary)
                }
            }
            if queueItems.isEmpty {
                Text("队列空闲。填好参数后点「加入队列」：任务在独立后台进程中串行渲染，切换标签页、离开页面或关闭窗口回来仍会继续并保留进度；全部完成后会发出系统通知并自动切到成片预览。")
                    .font(.caption).foregroundColor(.secondary).fixedSize(horizontal: false, vertical: true)
            } else {
                VStack(spacing: 4) {
                    ForEach(Array(queueItems.enumerated()), id: \.offset) { _, row in
                        let id = row["id"] as? String ?? ""
                        let st = row["status"] as? String ?? ""
                        let pr = telaDouble(row["progress"]) ?? 0
                        let label = row["label"] as? String ?? ""
                        let title = row["title"] as? String ?? id
                        let out = row["output"] as? String ?? ""
                        HStack(spacing: 8) {
                            Image(systemName: st == "running" ? "arrow.triangle.2.circlepath" : st == "done" ? "checkmark.circle.fill" : st == "failed" ? "exclamationmark.triangle.fill" : st == "cancelled" ? "slash.circle" : "clock")
                                .font(.caption).foregroundStyle(st == "done" ? .green : st == "failed" ? .orange : st == "running" ? Color.accentColor : .secondary)
                                .frame(width: 16)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(title).font(.callout).lineLimit(1)
                                if st == "running" {
                                    HStack(spacing: 6) {
                                        ProgressView(value: min(100, max(0, pr)), total: 100).frame(maxWidth: 180)
                                        Text("\(Int(pr))% · \(label.isEmpty ? "渲染中" : label)")
                                            .font(.caption2).foregroundStyle(.secondary).lineLimit(1)
                                    }
                                } else if st == "failed" {
                                    Text(row["error"] as? String ?? "渲染失败").font(.caption2).foregroundStyle(.orange).lineLimit(2)
                                } else {
                                    Text(queueStatusText(st) + (out.isEmpty ? "" : " · " + (out as NSString).lastPathComponent))
                                        .font(.caption2).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                                }
                            }
                            Spacer(minLength: 6)
                            if st == "queued" {
                                SkyMSSecondaryButton(title: "取消") { cancelQueue(id: id) }.controlSize(.small)
                            } else if st == "running" {
                                SkyMSSecondaryButton(title: "取消") { cancelQueue(id: id) }.controlSize(.small)
                            } else {
                                if st == "done" && !out.isEmpty {
                                    SkyMSSecondaryButton(title: "预览") { previewPath = out }.controlSize(.small)
                                }
                                SkyMSSecondaryButton(title: "移除") { removeQueue(id: id) }.controlSize(.small)
                            }
                        }
                        .padding(.horizontal, 8).padding(.vertical, 4)
                        .background(RoundedRectangle(cornerRadius: 6).fill(Color.primary.opacity(0.04)))
                    }
                }
            }
        }
    }

    private func applySettings(_ item: [String: Any]) {
        if let v = item["mode"] as? String { mode = v }
        if let v = item["prompt"] as? String { prompt = v }
        if let v = item["negative_prompt"] as? String { negativePrompt = v }
        if let v = telaInt(item["width"]), let h = telaInt(item["height"]) {
            width = v; height = h; sizePreset = "custom"
        }
        if let v = telaDouble(item["duration"]) { duration = v }
        if let v = telaInt(item["steps"]) { steps = v }
        if let v = item["sampler"] as? String { sampler = v }
        if let v = telaDouble(item["cfg"]) { cfg = v }
        if let v = telaInt(item["seed"]) { seedText = String(v) }
        if let v = item["shift"] as? String { shift = v }
        if item["checkpoint"] != nil { checkpoint = "auto" }
        if let v = item["spectral"] as? String { spectral = v }
        liteca = (item["step_cache"] as? String) == "liteca"
        if let v = item["guidance"] as? String { guidance = v }
        if let v = item["slg"] as? String, v != "off", !v.isEmpty { slgEnabled = true; slgText = v } else { slgEnabled = false }
        windowEnabled = item["window_enabled"] as? Bool ?? false
        if let v = telaDouble(item["window_seconds"]) { windowSeconds = max(3, min(30, v)) }
        if let v = telaDouble(item["window_overlap_seconds"]) { windowOverlap = max(0, min(5, v)) }
        if let v = item["window_blend"] as? String { windowBlend = v }
        if let v = item["window_rope"] as? String { windowRope = v }
        useControl = item["use_control"] as? Bool ?? false
        if let v = item["control_path"] as? String { controlPath = v }
        if let v = telaDouble(item["control_strength"]) { controlStrength = v }
        if let v = telaDouble(item["control_start"]) { controlStart = v }
        if let v = telaDouble(item["control_end"]) { controlEnd = v }
        useTurbo = item["use_turbo_lora"] as? Bool ?? false
        useDwd = item["use_dwd"] as? Bool ?? false
        if let v = item["audio"] as? String { audio = v }
        if let v = item["video_codec"] as? String { codec = v }
        if let v = telaInt(item["crf"]) { crf = v }
        if let v = item["vram_budget"] as? String { vram = v }
        if let v = item["ram_budget"] as? String { ram = v }
        let m = item["mode"] as? String ?? mode
        if m == "ref" {
            if let se = item["swap_engine"] as? String, !se.isEmpty {
                swapEngine = se
            } else {
                swapEngine = (item["remake"] as? Bool ?? false) ? "viggle_swap" : ""
            }
        } else {
            swapEngine = ""
        }
        pinsText = item["pins"] as? String ?? ""
        keyframeUntil = telaDouble(item["keyframe_until"]) ?? 0.9
        imgAspect = item["image_aspect"] as? String ?? "custom"
        imgMp = item["image_megapixels"] as? String ?? "custom"
        if let w = telaInt(item["width"]), let h = telaInt(item["height"]) { width = w; height = h }
        canvasPath = item["canvas_path"] as? String ?? ""
        maskPath = item["mask_path"] as? String ?? ""
        maskInvert = item["mask_invert"] as? Bool ?? false
        maskGrow = telaInt(item["mask_grow"]) ?? 0
        maskFeather = telaInt(item["mask_feather"]) ?? 12
        denoise = telaDouble(item["denoise"]) ?? 1.0
        facefix = item["facefix"] as? Bool ?? false
        // 历史参考素材按槽位恢复
        refPics.removeAll(); refVideo.removeAll(); refVids.removeAll(); refAudio.removeAll(); imgRefs.removeAll()
        let imgExts = ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"]
        let audExts = ["wav", "mp3", "flac", "ogg", "m4a", "aac"]
        if let arr = item["refs"] as? [String] {
            for r in arr {
                let ext = (r as NSString).pathExtension.lowercased()
                if imgExts.contains(ext) {
                    if m == "img" { imgRefs.append(r) } else { refPics.append(r) }
                } else if audExts.contains(ext) {
                    refAudio.append(r)
                } else {
                    if refVideo.isEmpty { refVideo.append(r) } else { refVids.append(r) }
                }
            }
        }
        selectedRefMods.removeAll(); refmodStrength.removeAll(); refmodCopies.removeAll()
        if let rms = item["refmods"] as? [[String: Any]] {
            for rm in rms {
                if let nm = rm["name"] as? String, !nm.isEmpty {
                    selectedRefMods.append(nm)
                    refmodStrength[nm] = telaDouble(rm["strength"]) ?? 1.0
                    refmodCopies[nm] = telaInt(rm["copies"]) ?? 1
                }
            }
        }
        selectedDials.removeAll(); dialStrength.removeAll(); dialHold.removeAll()
        if let dls = item["dials"] as? [[String: Any]] {
            for d in dls {
                if let fv = d["file"] as? String, !fv.isEmpty {
                    selectedDials.append(fv)
                    dialStrength[fv] = telaDouble(d["strength"]) ?? 1.0
                    dialHold[fv] = d["hold"] as? Bool ?? false
                }
            }
        }
        selectedLoras.removeAll(); loraStrength.removeAll()
        if let lls = item["loras"] as? [[String: Any]] {
            for l in lls {
                if let lf = l["file"] as? String, !lf.isEmpty {
                    selectedLoras.append(lf)
                    loraStrength[lf] = telaDouble(l["strength"]) ?? 1.0
                }
            }
        }
        upscalerName = item["upscaler_name"] as? String ?? ""
        if let lu = item["latent_upscaler"] as? [String: Any], let lm = lu["mode"] as? String, lm != "off" {
            latentMode = lm
            latentModel = lu["model"] as? String ?? ""
            latentScale = telaDouble(lu["scale"]) ?? 1.5
            latentS1 = telaInt(lu["s1"]) ?? 6
            latentS2 = telaInt(lu["s2"]) ?? 2
            latentDenoise = telaDouble(lu["denoise"]) ?? 0.55
        } else {
            latentMode = "off"
        }
        storyboardPath = item["storyboard_path"] as? String ?? ""
        storyboardInfo = ""; storyboardError = ""; storyboardBlocks = []
        if !storyboardPath.isEmpty, FileManager.default.fileExists(atPath: storyboardPath) {
            parseStoryboard()
        }
    }

    private func parseStoryboard() {
        let path = storyboardPath.trimmingCharacters(in: .whitespaces)
        storyboardInfo = ""
        storyboardError = ""
        storyboardBlocks = []
        guard !path.isEmpty else { return }
        TelaBridge.run("storyboard_parse", ["path": path]) { obj, err in
            if let o = obj, (o["ok"] as? Bool) == true {
                let count = telaInt(o["count"]) ?? 0
                let total = telaDouble(o["total_seconds"]) ?? 0
                self.storyboardInfo = "\(count) 个分镜块 · 总时长 \(String(format: "%.1f", total)) 秒"
                self.storyboardBlocks = o["blocks"] as? [[String: Any]] ?? []
                if self.swapActive { self.swapEngine = "" }
                if let es = o["errors"] as? [String], !es.isEmpty {
                    self.storyboardInfo += "（有 \(es.count) 条忽略提示）"
                }
                self.appendLog("已读取分镜 md：\(self.storyboardInfo)")
            } else {
                self.storyboardError = err.isEmpty ? "分镜 md 解析失败" : err
            }
        }
    }

    private func extractLastFrame() {
        let src = previewPath
        guard !src.isEmpty, FileManager.default.fileExists(atPath: src) else { return }
        let ext = (src as NSString).pathExtension.lowercased()
        let imgExts: Set<String> = ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"]
        guard !imgExts.contains(ext) else { return }
        appendLog("正在抽取尾帧：\((src as NSString).lastPathComponent)…")
        TelaBridge.run("extract_last_frame", ["src": src]) { obj, err in
            if let o = obj, (o["ok"] as? Bool) == true, let out = o["output"] as? String {
                self.mode = "i2v"
                self.firstFrame = out
                self.lastFrame = ""
                self.extendPath = ""
                self.dubPath = ""
                self.swapEngine = ""
                self.pinsText = ""
                self.storyboardPath = ""
                self.useControl = false
                self.canvasPath = ""
                self.maskPath = ""
                self.latentMode = "off"
                self.selectedRefMods = []
                self.selectedDials = []
                self.upscalerName = ""
                self.previewPath = out
                self.errorText = ""
                self.appendLog("尾帧已设为图生视频首帧：\((out as NSString).lastPathComponent)（请填写提示词后点击“开始生成”）")
            } else {
                let msg = err.isEmpty ? "抽取尾帧失败" : err
                self.appendLog("[错误] " + msg)
            }
        }
    }

    private func prepareExtend(_ item: [String: Any]) {
        let out = item["output"] as? String ?? ""
        guard !out.isEmpty, FileManager.default.fileExists(atPath: out) else { return }
        applySettings(item)
        mode = "extend"
        extendPath = out
        windowEnabled = false; spectral = "off"; liteca = false; useControl = false; slgEnabled = false
        useTurbo = false
        errorText = ""
        appendLog("已载入历史视频用于续写：\((out as NSString).lastPathComponent)（请调整提示词后点击“开始生成”）")
    }

    private func prepareDub(_ item: [String: Any]) {
        let out = item["output"] as? String ?? ""
        guard !out.isEmpty, FileManager.default.fileExists(atPath: out) else { return }
        applySettings(item)
        mode = "dub"
        dubPath = out
        prompt = ""
        windowEnabled = false; spectral = "off"; liteca = false; useControl = false; slgEnabled = false
        useTurbo = false
        checkpoint = "auto"
        errorText = ""
        appendLog("已载入历史视频用于配音：\((out as NSString).lastPathComponent)（请填写音频 / 对白描述后点击“开始生成”）")
    }
}
