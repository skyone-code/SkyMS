import SwiftUI
import AppKit
import UniformTypeIdentifiers

// MARK: - RVC 进程桥（离线 / 设备 / 参数，统一走 rvc-macos 包装器）

enum RVCBridge {
    private static let procLock = NSLock()
    private static var currentProcess: Process?

    static func cancelCurrent() {
        procLock.lock()
        let p = currentProcess
        procLock.unlock()
        guard let p, p.isRunning else { return }
        p.terminate()
        let pid = p.processIdentifier
        DispatchQueue.global().asyncAfter(deadline: .now() + 2) {
            if p.isRunning { kill(pid, SIGKILL) }
        }
    }

    static func run(_ cmd: String, _ payload: [String: Any] = [:], onProgress: ((Double, String) -> Void)? = nil, completion: @escaping ([String: Any]?, String) -> Void) {
        let json = bridgeJSON(payload)
        DispatchQueue.global().async {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: ROOT + "/rvc-macos")
            p.arguments = [ROOT + "/app-src/rvc_bridge.py", cmd, json]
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
                } else if !s.trimmingCharacters(in: .whitespaces).isEmpty {
                    tailText = String((tailText + "\n" + s).suffix(800))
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
                // 取最后一条有意义的错误行，避免把整段警告堆给用户
                let lines = tailText.split(separator: "\n").map(String.init).filter { !$0.isEmpty && !$0.hasPrefix("nv") }
                msg = lines.last ?? "进程异常退出（\(p.terminationStatus)）"
            }
            DispatchQueue.main.async { completion(obj, msg) }
        }
    }
}

func rvcDouble(_ v: Any?) -> Double? {
    if let n = v as? NSNumber { return n.doubleValue }
    if let s = v as? String { return Double(s) }
    return nil
}
func rvcInt(_ v: Any?) -> Int? {
    if let n = v as? NSNumber { return n.intValue }
    if let s = v as? String { return Int(s) }
    return nil
}
func rvcBytes(_ n: Int64) -> String {
    if n <= 0 { return "—" }
    return ByteCountFormatter.string(fromByteCount: n, countStyle: .file)
}

// MARK: - RVC 模型 / 设备清单

final class RVCStore: ObservableObject {
    @Published var models: [[String: Any]] = []
    @Published var indices: [[String: Any]] = []
    @Published var assets: [String: Any] = [:]
    @Published var f0Methods: [String] = ["rmvpe", "pm"]
    @Published var inputs: [[String: Any]] = []
    @Published var outputs: [[String: Any]] = []
    @Published var defaultInput = -1
    @Published var defaultOutput = -1
    @Published var loaded = false
    @Published var loading = false
    @Published var devicesLoaded = false
    @Published var devicesLoading = false
    @Published var error = ""

    var assetsReady: Bool { (assets["ready"] as? Bool) ?? false }
    var modelNames: [String] { models.compactMap { $0["name"] as? String } }
    var indexNames: [String] { indices.compactMap { $0["name"] as? String } }

    func defaultIndex(for model: String) -> String {
        guard let m = models.first(where: { ($0["name"] as? String) == model }) else { return "" }
        return m["default_index"] as? String ?? ""
    }

    func refresh(force: Bool = false, done: (() -> Void)? = nil) {
        if (loaded && !force) || loading { done?(); return }
        loading = true
        RVCBridge.run("list", [:]) { obj, err in
            self.loading = false
            if let o = obj, err.isEmpty {
                self.models = (o["weights"] as? [[String: Any]]) ?? []
                self.indices = (o["indices"] as? [[String: Any]]) ?? []
                self.assets = (o["assets"] as? [String: Any]) ?? [:]
                self.f0Methods = (o["f0Methods"] as? [String]) ?? ["rmvpe", "pm"]
                self.error = ""
                self.loaded = true
            } else {
                self.error = err.isEmpty ? "读取 RVC 模型列表失败" : err
            }
            done?()
        }
    }

    func refreshDevices(force: Bool = false) {
        if (devicesLoaded && !force) || devicesLoading { return }
        devicesLoading = true
        RVCBridge.run("devices", [:]) { obj, err in
            self.devicesLoading = false
            if let o = obj, err.isEmpty {
                self.inputs = (o["inputs"] as? [[String: Any]]) ?? []
                self.outputs = (o["outputs"] as? [[String: Any]]) ?? []
                self.defaultInput = rvcInt(o["defaultInput"]) ?? -1
                self.defaultOutput = rvcInt(o["defaultOutput"]) ?? -1
                self.devicesLoaded = true
            } else if self.error.isEmpty {
                self.error = err.isEmpty ? "读取音频设备失败" : err
            }
        }
    }
}

// MARK: - 共用的进度 / 日志面板

struct RVCProgressRow: View {
    var busy: Bool
    var progress: Double
    var label: String
    var body: some View {
        if busy {
            HStack(spacing: 10) {
                ProgressView(value: max(0, min(1, progress))).progressViewStyle(.linear).frame(width: 360)
                Text("\(Int(max(0, min(1, progress)) * 100))%").font(.caption).monospacedDigit().frame(width: 42, alignment: .trailing)
                if !label.isEmpty {
                    Text(label).font(.caption).foregroundColor(.secondary).lineLimit(1)
                }
                Spacer()
            }
        }
    }
}

struct RVCLogPanel: View {
    var lines: [String]
    var busy: Bool = false
    var onClear: () -> Void
    var body: some View {
        VStack(alignment: .leading) {
            HStack {
                Text(busy ? "运行中…" : "日志").font(.caption).foregroundColor(.secondary)
                Spacer()
                Button("清空") { onClear() }.buttonStyle(.link).font(.caption)
            }
            ScrollView {
                Text(lines.isEmpty ? " " : lines.suffix(240).joined(separator: "\n"))
                    .font(.system(.subheadline, design: .monospaced))
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
            }
            .skyMSInnerPanel(radius: 10)
        }
    }
}

struct RVCCompactLog: View {
    var lines: [String]
    var busy: Bool = false
    var onClear: (() -> Void)? = nil
    @State var expanded = false
    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Button {
                expanded.toggle()
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: expanded ? "chevron.down" : "chevron.right").font(.caption)
                    Text("运行日志").font(.callout.weight(.medium))
                    if busy { ProgressView().controlSize(.mini) }
                    Spacer()
                    Text(lines.isEmpty ? "暂无输出" : "点击查看").font(.caption2).foregroundColor(.secondary)
                }.contentShape(Rectangle())
            }.buttonStyle(.plain)
            if expanded {
                RVCLogPanel(lines: lines, busy: busy, onClear: { onClear?() }).frame(height: 130)
            }
        }
    }
}

// MARK: - 转换页：SVC / RVC 分栏

struct ConvertView: View {
    @AppStorage("convert.tab") var tab = "svc"
    var body: some View {
        if tab == "rvc" { RVCInferView() } else { SVCInferView() }
    }
}

// 实际承载 SVC / RVC 切换的容器（SVCInferView / RVCInferView 的页头共用同一个分段控件）
struct ConvertTabBar: View {
    @Binding var tab: String
    var body: some View {
        SkySegmentedTabs(selection: $tab, items: [
            SkySegmentedTabItem("svc", "So-VITS-SVC", icon: "music.mic"),
            SkySegmentedTabItem("rvc", "RVC", icon: "waveform.badge.mic")
        ], compact: true)
    }
}

struct RVCInferView: View {
    @Environment(AppState.self) private var appState
    @EnvironmentObject var store: RVCStore
    @AppStorage("convert.tab") var convertTab = "rvc"
    @AppStorage("rvc.model") var model = ""
    @AppStorage("rvc.indexSel") var indexSel = "__none__"
    @AppStorage("rvc.indexRate") var indexRate = 0.75
    @AppStorage("rvc.f0") var f0 = "rmvpe"
    @AppStorage("rvc.pitch") var pitch = 0.0
    @AppStorage("rvc.rmsMix") var rmsMix = 1.0
    @AppStorage("rvc.protect") var protect = 0.33
    @AppStorage("rvc.fmt") var fmt = "wav"
    @AppStorage("rvc.outputDir") var outputDir = RVC_OUTPUT_DIR
    @State var inputs: [String] = []
    @State var outputs: [String] = []
    @State var sourceLabel = "单个音频或文件夹"
    @State var busy = false
    @State var cancelling = false
    @State var progress: Double = 0
    @State var progressLabel = ""
    @State var logLines: [String] = []
    let audioExts: Set<String> = ["wav", "flac", "mp3", "m4a", "aac", "ogg", "opus", "wma"]

    var modelOpts: [(String, String)] {
        [("", "请选择模型")] + store.modelNames.map { ($0, $0) }
    }
    var indexOpts: [(String, String)] {
        [("__none__", "不使用索引"), ("", "自动匹配同名 .index")] + store.indexNames.map { ($0, $0) }
    }
    var f0Opts: [(String, String)] {
        store.f0Methods.map { m in
            let label: String
            switch m {
            case "rmvpe": label = "rmvpe（推荐）"
            case "pm": label = "pm（快速）"
            case "fcpe": label = "fcpe（高音质）"
            default: label = m
            }
            return (m, label)
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ConvertTabBar(tab: $convertTab)
                .padding(.horizontal, 20).padding(.top, 8)
            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    if !store.assetsReady && store.loaded {
                        SectionBox("RVC 底模未就绪", icon: "exclamationmark.triangle") {
                            HStack(spacing: 10) {
                                Text("hubert_base 与 rmvpe 底模不打进 App，请到「模型管理 → RVC 模型」从云端下载。")
                                    .font(.callout).foregroundColor(.orange)
                                Spacer(minLength: 8)
                                SkyMSSecondaryButton(title: "前往模型管理下载") {
                                    UserDefaults.standard.set("rvc", forKey: "skyMSRequestModelTab")
                                    appState.tab = 6
                                }
                                SkyMSSecondaryButton(title: "重新检查") { store.refresh(force: true) }
                            }
                        }
                    }
                    SectionBox("模型与参数") {
                        TwoCol {
                            CompactRow("RVC 模型", help: "用户目录 ~/SkyMS/resources/models/RVC/weights 中的 .pth") {
                                FixedPicker(options: modelOpts, selection: $model, width: 260) { _ in modelChanged() }
                            }
                            CompactRow("检索索引", help: "added_*.index；用于提升音色相似度，不使用索引时 indexRate 自动为 0") {
                                FixedPicker(options: indexOpts, selection: $indexSel, width: 260)
                            }
                            CompactRow("f0 预测器", help: "rmvpe 质量最好；pm 更快") {
                                FixedPicker(options: f0Opts, selection: $f0, width: 260)
                            }
                            CompactRow("输出格式") {
                                FixedPicker(options: [("wav", "wav"), ("flac", "flac"), ("mp3", "mp3")], selection: $fmt, width: 260)
                            }
                            CompactRow("变调", help: "半音数量，可为正负；男转女常用 +12，女转男常用 -12") {
                                HStack(spacing: 8) {
                                    Slider(value: $pitch, in: -24...24, step: 1).frame(maxWidth: 200)
                                    Text(String(format: "%.0f 半音", pitch)).font(.caption.monospacedDigit()).foregroundColor(.secondary).frame(width: 58, alignment: .leading)
                                }
                            }
                            CompactRow("索引混合比例", help: "0–1，越大越贴近索引音色；需选择索引后生效") {
                                HStack(spacing: 8) {
                                    Slider(value: $indexRate, in: 0...1, step: 0.05).frame(maxWidth: 200).disabled(indexSel == "__none__")
                                    Text(String(format: "%.2f", indexSel == "__none__" ? 0 : indexRate)).font(.caption.monospacedDigit()).foregroundColor(.secondary).frame(width: 58, alignment: .leading)
                                }
                            }
                            CompactRow("响度包络", help: "rmsMixRate：1 完全使用模型输出响度，0 贴近输入原声") {
                                HStack(spacing: 8) {
                                    Slider(value: $rmsMix, in: 0...1, step: 0.05).frame(maxWidth: 200)
                                    Text(String(format: "%.2f", rmsMix)).font(.caption.monospacedDigit()).foregroundColor(.secondary).frame(width: 58, alignment: .leading)
                                }
                            }
                            CompactRow("保护清辅音", help: "protect：0–0.5，保护清辅音与呼吸声，减轻电音感") {
                                HStack(spacing: 8) {
                                    Slider(value: $protect, in: 0...0.5, step: 0.01).frame(maxWidth: 200)
                                    Text(String(format: "%.2f", protect)).font(.caption.monospacedDigit()).foregroundColor(.secondary).frame(width: 58, alignment: .leading)
                                }
                            }
                        }
                    }
                    SectionBox("输入音频") {
                        CompactRow("输入源") {
                            SkyMSSecondaryButton(title: "单个音频…") {
                                if let p = pickFile(types: ["wav", "flac", "mp3", "m4a", "aac", "ogg"], startDir: SVC_INPUT_DIR) {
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
                            }.frame(maxHeight: 44).padding(.leading, 128)
                        }
                    }
                    SectionBox("输出") {
                        CompactRow("输出目录") {
                            TextField("", text: $outputDir).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 140, maxWidth: 360)
                            SkyMSSecondaryButton(title: "选择文件夹…") { if let p = pickFolder(startDir: outputDir) { outputDir = p } }.fixedSize()
                            SkyMSSecondaryButton(title: "在访达打开") { NSWorkspace.shared.open(URL(fileURLWithPath: outputDir)) }.fixedSize()
                            SkyMSSecondaryButton(title: "恢复默认") { outputDir = RVC_OUTPUT_DIR }.fixedSize()
                                .disabled(outputDir == RVC_OUTPUT_DIR)
                        }
                        if !outputs.isEmpty {
                            HStack(spacing: 10) {
                                Spacer()
                                ForEach(outputs, id: \.self) { o in
                                    HStack(spacing: 4) {
                                        Text((o as NSString).lastPathComponent).font(.caption).lineLimit(1)
                                        OpenPathButton(path: o, title: "打开结果")
                                    }
                                }
                            }
                        }
                    }
                }
                .padding(16)
            }
            RVCProgressRow(busy: busy, progress: progress, label: progressLabel)
                .padding(.horizontal, 16)
            RVCCompactLog(lines: logLines, busy: busy, onClear: { logLines.removeAll() })
                .padding(.horizontal, 16).padding(.bottom, 12)
        }
        .skyMSPageHeader(title: "声音转换", sub: "So-VITS-SVC 歌声转换 · RVC 变声转换（离线转换与实时变声共用模型）", icon: "music.note") {
            if busy {
                Button("停止") {
                    cancelling = true
                    progressLabel = "正在停止…"
                    RVCBridge.cancelCurrent()
                }.buttonStyle(SkyMSPrimaryButtonStyle())
            } else {
                Button("开始转换") { infer() }
                    .buttonStyle(SkyMSPrimaryButtonStyle())
                    .disabled(inputs.isEmpty || model.isEmpty)
            }
            SkyMSRefreshButton(help: "刷新 RVC 模型与底模状态") { store.refresh(force: true) }
                .disabled(busy || store.loading)
        }
        .onAppear {
            store.refresh(force: false) {
                if model.isEmpty || !store.modelNames.contains(model) { model = store.modelNames.first ?? "" }
                if !f0Opts.contains(where: { $0.0 == f0 }) { f0 = store.f0Methods.first ?? "rmvpe" }
                DispatchQueue.main.async { NSApp.keyWindow?.makeFirstResponder(nil) }
            }
        }
    }

    func modelChanged() {
        if indexSel == "__none__" { return }
        if indexSel.isEmpty {
            let auto = store.defaultIndex(for: model)
            if !auto.isEmpty { indexSel = auto }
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

    func infer() {
        var payload: [String: Any] = [
            "model": model,
            "f0Method": f0,
            "pitch": Int(round(pitch)),
            "rmsMixRate": rmsMix,
            "protect": protect,
            "inputs": inputs,
            "output_dir": outputDir,
            "format": fmt
        ]
        if indexSel == "__none__" {
            payload["index"] = ""
            payload["indexRate"] = 0.0
        } else {
            payload["index"] = indexSel
            payload["indexRate"] = indexRate
        }
        busy = true
        cancelling = false
        progress = 0
        progressLabel = "正在加载 RVC 模型与底模…"
        outputs = []
        logLines = ["开始转换 \(inputs.count) 个音频，模型 \(model)，f0 \(f0)"]
        RVCBridge.run("infer", payload, onProgress: { pct, label in
            self.progress = max(0, min(1, pct / 100.0))
            self.progressLabel = label
            self.logLines.append("\(Int(pct))% \(label)")
        }) { obj, err in
            self.busy = false
            if self.cancelling {
                self.cancelling = false
                self.progressLabel = "已取消"
                self.logLines.append("已取消转换")
                return
            }
            if let o = obj, (o["ok"] as? Bool) == true {
                self.outputs = (o["outputs"] as? [String]) ?? []
                self.progress = 1.0
                self.progressLabel = "转换完成"
                let idxUsed = (o["indexUsed"] as? Bool) ?? false
                self.logLines.append("完成：\(self.outputs.count) 个输出 · f0=\(o["f0"] as? String ?? self.f0) · 索引=\(idxUsed ? "启用" : "关闭")")
            } else {
                self.progressLabel = "转换失败"
                self.logLines.append("转换失败：\(err.isEmpty ? "未知错误" : err)")
            }
        }
    }
}

// MARK: - 实时变声 worker 控制器

final class RVCRealtimeController: ObservableObject {
    @Published var workerReady = false
    @Published var state = "stopped"          // stopped / loading / warming / running
    @Published var message = "未启动"
    @Published var errorText = ""
    @Published var latestMs = 0.0
    @Published var lastBlockMs = 0.0
    @Published var metrics: [Double] = []
    @Published var totalBlocks = 0
    @Published var graphStats: [String: Any] = [:]
    @Published var latency: [String: Any] = [:]
    @Published var samplerate = 0
    @Published var modelSr = 0
    @Published var logLines: [String] = []

    private var proc: Process?
    private var stdinPipe: Pipe?
    private var stdoutPipe: Pipe?
    private var stderrPipe: Pipe?
    private let parseQueue = DispatchQueue(label: "sky.rvc.realtime.parse")
    private var buffer = ""
    private var quitting = false

    var active: Bool { state == "loading" || state == "warming" || state == "running" }
    var stateLabel: String {
        switch state {
        case "loading": return "加载模型中"
        case "warming": return "预热中"
        case "running": return "实时运行中"
        default: return "已停止"
        }
    }
    var avgMs: Double {
        guard !metrics.isEmpty else { return 0 }
        return metrics.reduce(0, +) / Double(metrics.count)
    }
    var p95Ms: Double {
        guard !metrics.isEmpty else { return 0 }
        let s = metrics.sorted()
        let i = min(s.count - 1, Int(round(Double(s.count - 1) * 0.95)))
        return s[i]
    }
    var graphSummary: String {
        if graphStats.isEmpty { return "尚未预热" }
        var captured = 0, fallbacks = 0, replays = 0
        for (_, v) in graphStats {
            guard let d = v as? [String: Any] else { continue }
            if (rvcInt(d["entries"]) ?? 0) > 0 { captured += 1 }
            fallbacks += rvcInt(d["fallbacks"]) ?? 0
            replays += rvcInt(d["replays"]) ?? 0
        }
        return "已捕获 \(captured) 项 · 回放 \(replays) 次 · 回退 \(fallbacks) 次"
    }

    func ensureStarted() {
        if let p = proc, p.isRunning { return }
        quitting = false
        let p = Process()
        p.executableURL = URL(fileURLWithPath: ROOT + "/rvc-macos")
        p.arguments = [ROOT + "/app-src/rvc_bridge.py", "realtime"]
        p.currentDirectoryURL = URL(fileURLWithPath: ROOT)
        let inp = Pipe(), out = Pipe(), err = Pipe()
        p.standardInput = inp
        p.standardOutput = out
        p.standardError = err
        var env = ProcessInfo.processInfo.environment
        env["PYTHONUNBUFFERED"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        p.environment = env
        out.fileHandleForReading.readabilityHandler = { [weak self] h in
            let d = h.availableData
            if d.isEmpty { h.readabilityHandler = nil; return }
            if let s = String(data: d, encoding: .utf8) { self?.consume(s) }
        }
        err.fileHandleForReading.readabilityHandler = { [weak self] h in
            let d = h.availableData
            if d.isEmpty { h.readabilityHandler = nil; return }
            if let s = String(data: d, encoding: .utf8) {
                let lines = s.split(whereSeparator: { $0 == "\n" || $0 == "\r" }).map(String.init)
                let useful = lines.filter { !$0.isEmpty && !$0.hasPrefix("nv") && !$0.contains("FutureWarning") && !$0.contains("WeightNorm") }
                if !useful.isEmpty {
                    DispatchQueue.main.async {
                        for l in useful { self?.appendLog("stderr: " + l) }
                    }
                }
            }
        }
        p.terminationHandler = { [weak self] exited in
            DispatchQueue.main.async {
                guard let self, self.proc === exited else { return }
                self.proc = nil
                self.workerReady = false
                if !self.quitting {
                    self.state = "stopped"
                    if self.message.isEmpty || self.message.hasPrefix("正在") {
                        self.message = "实时变声进程已退出"
                    }
                    self.appendLog("实时变声进程已退出（\(exited.terminationStatus)）")
                }
            }
        }
        do {
            try p.run()
            proc = p
            stdinPipe = inp
            stdoutPipe = out
            stderrPipe = err
            message = "正在启动实时引擎…"
        } catch {
            message = "启动失败：\(error.localizedDescription)"
            errorText = message
        }
    }

    private func consume(_ s: String) {
        parseQueue.async { [weak self] in
            guard let self else { return }
            self.buffer += s
            while let idx = self.buffer.firstIndex(where: { $0 == "\n" || $0 == "\r" }) {
                let line = String(self.buffer[..<idx]).trimmingCharacters(in: .whitespaces)
                self.buffer.removeSubrange(...idx)
                guard !line.isEmpty else { continue }
                if line.hasPrefix("@@JSON@@") {
                    let body = String(line.dropFirst(8))
                    if let d = body.data(using: .utf8), let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
                        DispatchQueue.main.async { self.handle(o) }
                    }
                } else {
                    DispatchQueue.main.async { self.appendLog(line) }
                }
            }
        }
    }

    private func send(_ obj: [String: Any]) {
        ensureStarted()
        guard let fh = stdinPipe?.fileHandleForWriting else { return }
        if let d = try? JSONSerialization.data(withJSONObject: obj), var s = String(data: d, encoding: .utf8) {
            s += "\n"
            if let bytes = s.data(using: .utf8) { try? fh.write(contentsOf: bytes) }
        }
    }

    func start(_ payload: [String: Any]) {
        errorText = ""
        latestMs = 0; lastBlockMs = 0; metrics.removeAll(); totalBlocks = 0
        graphStats = [:]; latency = [:]
        state = "loading"
        message = "正在加载 RVC 模型…"
        appendLog("请求启动：模型 \(payload["model"] as? String ?? "-")，f0 \(payload["f0method"] as? String ?? "-")")
        var cmd = payload
        cmd["cmd"] = "start"
        send(cmd)
    }

    func stop() {
        guard proc != nil else { return }
        state = "stopped"
        message = "已停止"
        send(["cmd": "stop"])
    }

    func setLive(_ payload: [String: Any]) {
        guard state == "running" else { return }
        var cmd = payload
        cmd["cmd"] = "set"
        send(cmd)
    }

    func shutdown() {
        quitting = true
        guard let p = proc else { return }
        try? stdinPipe?.fileHandleForWriting.write(contentsOf: Data("{\"cmd\":\"quit\"}\n".utf8))
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { [weak self, weak p] in
            if let p, p.isRunning { p.terminate() }
            self?.proc = nil
        }
    }

    private func appendLog(_ line: String) {
        let text = line.trimmingCharacters(in: .whitespaces)
        guard !text.isEmpty else { return }
        logLines.append(text)
        if logLines.count > 240 { logLines.removeFirst(logLines.count - 240) }
    }

    private func handle(_ ev: [String: Any]) {
        let event = ev["event"] as? String ?? ""
        switch event {
        case "ready":
            workerReady = true
            if state == "stopped" && (message.isEmpty || message.hasPrefix("正在启动")) {
                message = "实时引擎就绪"
            }
            appendLog("实时引擎就绪（pid \(ev["pid"] as? Int ?? 0)）")
        case "status":
            let st = ev["state"] as? String ?? ""
            if let msg = ev["message"] as? String, !msg.isEmpty {
                message = msg
                appendLog("[状态] " + msg)
            }
            if let l = ev["latency"] as? [String: Any] { latency = l }
            if let g = ev["graphStats"] as? [String: Any] { graphStats = g }
            if let s = rvcInt(ev["samplerate"]) { samplerate = s }
            if let t = rvcInt(ev["modelSr"]) { modelSr = t }
            if let g = ev["graphStats"] as? [String: Any] { graphStats = g }
            switch st {
            case "loading": state = "loading"
            case "warming", "warmed", "warm-skip", "warm-fallback": state = "warming"
            case "running": state = "running"
            case "stopped", "cancelled": state = "stopped"
            case "params": break
            default: break
            }
            if st == "params" {
                if let b = rvcDouble(ev["blockMs"]) { lastBlockMs = b }
            }
        case "metrics":
            if let ms = rvcDouble(ev["ms"]) {
                latestMs = ms
                metrics.append(ms)
                if metrics.count > 180 { metrics.removeFirst(metrics.count - 180) }
            }
            totalBlocks += 1
            if let b = rvcDouble(ev["blockMs"]) { lastBlockMs = b }
            if let s = rvcInt(ev["samplerate"]) { samplerate = s }
            if let t = rvcInt(ev["target"]) { modelSr = t }
        case "error":
            let msg = ev["message"] as? String ?? "未知错误"
            errorText = msg
            appendLog("[错误] " + msg)
        case "pong":
            break
        default:
            break
        }
    }
}

// MARK: - 实时变声独立页面

struct RealtimeView: View {
    @Environment(AppState.self) private var appState
    @EnvironmentObject var store: RVCStore
    @StateObject var ctl = RVCRealtimeController()
    @AppStorage("rvc.rt.model") var model = ""
    @AppStorage("rvc.rt.indexSel") var indexSel = "__none__"
    @AppStorage("rvc.rt.indexRate") var indexRate = 0.0
    @AppStorage("rvc.rt.f0") var f0 = "rmvpe"
    @AppStorage("rvc.rt.inDevice") var inDevice = -1
    @AppStorage("rvc.rt.outDevice") var outDevice = -1
    @AppStorage("rvc.rt.pitch") var pitch = 0.0
    @AppStorage("rvc.rt.formant") var formant = 0.0
    @AppStorage("rvc.rt.rmsMix") var rmsMix = 0.0
    @AppStorage("rvc.rt.threshold") var threshold = -60.0
    @AppStorage("rvc.rt.blockMs") var blockMs = 250.0
    @AppStorage("rvc.rt.crossfadeMs") var crossfadeMs = 50.0
    @AppStorage("rvc.rt.extraTime") var extraTime = 2.5

    var modelOpts: [(String, String)] { [("", "请选择模型")] + store.modelNames.map { ($0, $0) } }
    var indexOpts: [(String, String)] {
        [("__none__", "不使用索引"), ("", "自动匹配同名 .index")] + store.indexNames.map { ($0, $0) }
    }
    var f0Opts: [(String, String)] {
        store.f0Methods.map { m in
            let label: String
            switch m {
            case "rmvpe": label = "rmvpe（推荐）"
            case "pm": label = "pm（最快）"
            case "fcpe": label = "fcpe（高质量）"
            default: label = m
            }
            return (m, label)
        }
    }
    var inputOpts: [(String, String)] {
        [("-1", "跟随系统默认")] + store.inputs.compactMap { d in
            guard let id = rvcInt(d["id"]), let name = d["name"] as? String else { return nil }
            let sr = rvcInt(d["defaultSr"]) ?? 0
            let def = (d["default"] as? Bool) == true ? " · 默认" : ""
            return (String(id), "\(name)（\(sr) Hz\(def)）")
        }
    }
    var outputOpts: [(String, String)] {
        [("-1", "跟随系统默认")] + store.outputs.compactMap { d in
            guard let id = rvcInt(d["id"]), let name = d["name"] as? String else { return nil }
            let sr = rvcInt(d["defaultSr"]) ?? 0
            let def = (d["default"] as? Bool) == true ? " · 默认" : ""
            return (String(id), "\(name)（\(sr) Hz\(def)）")
        }
    }
    var inBinding: Binding<String> { Binding(get: { String(inDevice) }, set: { inDevice = Int($0) ?? -1 }) }
    var outBinding: Binding<String> { Binding(get: { String(outDevice) }, set: { outDevice = Int($0) ?? -1 }) }
    var effectiveIn: Int {
        if inDevice >= 0 && store.inputs.contains(where: { rvcInt($0["id"]) == inDevice }) { return inDevice }
        return store.defaultInput
    }
    var effectiveOut: Int {
        if outDevice >= 0 && store.outputs.contains(where: { rvcInt($0["id"]) == outDevice }) { return outDevice }
        return store.defaultOutput
    }
    var liveSignature: String {
        "\(Int(round(pitch)))|\(String(format: "%.2f", formant))|\(String(format: "%.2f", indexRate))|\(String(format: "%.2f", rmsMix))|\(String(format: "%.1f", threshold))|\(f0)"
    }
    var algoLatencyText: String {
        let block = rvcDouble(ctl.latency["blockMs"]) ?? blockMs
        let cross = rvcDouble(ctl.latency["crossfadeMs"]) ?? crossfadeMs
        let algo = rvcDouble(ctl.latency["algoLatencyMs"]) ?? (block + cross + 10)
        let e2e = rvcDouble(ctl.latency["e2eEstimateMs"]) ?? (block * 2 + cross + 10)
        return String(format: "算法 %.0f ms（块 %.0f + 淡入 %.0f + 10）· 端到端估算 %.0f ms", algo, block, cross, e2e)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    if !store.assetsReady && store.loaded {
                        SectionBox("RVC 底模未就绪", icon: "exclamationmark.triangle") {
                            HStack(spacing: 10) {
                                Text("实时变声需要 hubert_base 与 rmvpe 底模；底模不打进 App，请在模型管理从云端下载。")
                                    .font(.callout).foregroundColor(.orange)
                                Spacer(minLength: 8)
                                SkyMSSecondaryButton(title: "前往模型管理下载") {
                                    UserDefaults.standard.set("rvc", forKey: "skyMSRequestModelTab")
                                    appState.tab = 6
                                }
                                SkyMSSecondaryButton(title: "重新检查") {
                                    store.refresh(force: true)
                                    if ctl.state == "stopped" { ctl.shutdown(); ctl.ensureStarted() }
                                }
                            }
                        }
                    }
                    SectionBox("运行状态") {
                        TwoCol {
                            CompactRow("当前状态") {
                                HStack(spacing: 7) {
                                    Circle()
                                        .fill(statusColor)
                                        .frame(width: 8, height: 8)
                                    Text(ctl.stateLabel).font(.callout.weight(.semibold))
                                    Text(ctl.message).font(.caption).foregroundColor(.secondary).lineLimit(1)
                                }
                            }
                            CompactRow("实时推理耗时") {
                                if ctl.totalBlocks > 0 {
                                    Text(String(format: "最近 %.1f ms · 平均 %.1f ms · P95 %.1f ms · 已处理 %d 块", ctl.latestMs, ctl.avgMs, ctl.p95Ms, ctl.totalBlocks))
                                        .font(.callout.monospacedDigit())
                                } else {
                                    Text("尚未开始").font(.callout).foregroundColor(.secondary)
                                }
                            }
                            CompactRow("延迟估算", help: "算法延迟 = 块长 + 交叉淡入 + 10ms；端到端还包含输入/输出缓冲各一个块长") {
                                Text(algoLatencyText).font(.callout.monospacedDigit()).lineLimit(2).fixedSize(horizontal: false, vertical: true)
                            }
                            CompactRow("采样率") {
                                Text(ctl.samplerate > 0 ? "设备 \(ctl.samplerate) Hz · 模型 \(ctl.modelSr) Hz" : "尚未开始")
                                    .font(.callout.monospacedDigit()).foregroundColor(.secondary)
                            }
                            CompactRow("CUDA Graph") { Text(ctl.graphSummary).font(.callout).foregroundColor(.secondary) }
                        }
                        if !ctl.errorText.isEmpty {
                            Text(ctl.errorText).font(.caption).foregroundColor(.red).textSelection(.enabled).lineLimit(3)
                        }
                    }
                    SectionBox("模型与声卡设备") {
                        TwoCol {
                            CompactRow("RVC 模型") {
                                FixedPicker(options: modelOpts, selection: $model, width: 280) { _ in
                                    if indexSel == "" {
                                        let auto = store.defaultIndex(for: model)
                                        if !auto.isEmpty { indexSel = auto }
                                    }
                                }.disabled(ctl.active)
                            }
                            CompactRow("检索索引", help: "启用索引可提升音色相似度；实时模式下需停止后重新选择") {
                                FixedPicker(options: indexOpts, selection: $indexSel, width: 280).disabled(ctl.active)
                            }
                            CompactRow("f0 预测器") {
                                FixedPicker(options: f0Opts, selection: $f0, width: 280)
                            }
                            CompactRow("输入设备（麦克风）") {
                                HStack(spacing: 8) {
                                    FixedPicker(options: inputOpts, selection: inBinding, width: 280).disabled(ctl.active)
                                    if store.devicesLoading { ProgressView().controlSize(.mini) }
                                }
                            }
                            CompactRow("输出设备（监听）") {
                                FixedPicker(options: outputOpts, selection: outBinding, width: 280).disabled(ctl.active)
                            }
                        }
                        Text("使用耳机监听可避免扬声器回授；修改设备、模型、索引或缓冲参数需先停止再开始。")
                            .font(.caption).foregroundColor(.secondary)
                    }
                    SectionBox("实时变声参数") {
                        TwoCol {
                            CompactRow("变调", help: "半音数量；运行中可实时调整") {
                                HStack(spacing: 8) {
                                    Slider(value: $pitch, in: -24...24, step: 1).frame(maxWidth: 200)
                                    Text(String(format: "%.0f 半音", pitch)).font(.caption.monospacedDigit()).foregroundColor(.secondary).frame(width: 58, alignment: .leading)
                                }
                            }
                            CompactRow("共振峰", help: "formant，运行中可实时调整；正数更偏女声，负数更偏男声") {
                                HStack(spacing: 8) {
                                    Slider(value: $formant, in: -2...2, step: 0.05).frame(maxWidth: 200)
                                    Text(String(format: "%.2f", formant)).font(.caption.monospacedDigit()).foregroundColor(.secondary).frame(width: 58, alignment: .leading)
                                }
                            }
                            CompactRow("索引混合比例", help: "运行中可实时调整；启动时未加载索引则只能为 0") {
                                HStack(spacing: 8) {
                                    Slider(value: $indexRate, in: 0...1, step: 0.05).frame(maxWidth: 200).disabled(indexSel == "__none__")
                                    Text(String(format: "%.2f", indexSel == "__none__" ? 0 : indexRate)).font(.caption.monospacedDigit()).foregroundColor(.secondary).frame(width: 58, alignment: .leading)
                                }
                            }
                            CompactRow("响度包络", help: "0 贴近输入原声响度，1 完全使用模型输出响度") {
                                HStack(spacing: 8) {
                                    Slider(value: $rmsMix, in: 0...1, step: 0.05).frame(maxWidth: 200)
                                    Text(String(format: "%.2f", rmsMix)).font(.caption.monospacedDigit()).foregroundColor(.secondary).frame(width: 58, alignment: .leading)
                                }
                            }
                            CompactRow("静音门限", help: "dB，低于该值的输入会被静音，用于抑制底噪与回声") {
                                HStack(spacing: 8) {
                                    Slider(value: $threshold, in: -60...0, step: 1).frame(maxWidth: 200)
                                    Text(String(format: "%.0f dB", threshold)).font(.caption.monospacedDigit()).foregroundColor(.secondary).frame(width: 58, alignment: .leading)
                                }
                            }
                        }
                    }
                    SectionBox("延迟与缓冲") {
                        TwoCol {
                            CompactRow("块大小", help: "越小延迟越低，但推理频率更高、更吃显卡；默认 250 ms") {
                                HStack(spacing: 8) {
                                    Slider(value: $blockMs, in: 20...500, step: 10).frame(maxWidth: 200).disabled(ctl.active)
                                    Text(String(format: "%.0f ms", blockMs)).font(.caption.monospacedDigit()).foregroundColor(.secondary).frame(width: 58, alignment: .leading)
                                }
                            }
                            CompactRow("交叉淡入", help: "SOLA 交叉淡入时长，默认 50 ms；过短可能有接缝感") {
                                HStack(spacing: 8) {
                                    Slider(value: $crossfadeMs, in: 10...150, step: 5).frame(maxWidth: 200).disabled(ctl.active)
                                    Text(String(format: "%.0f ms", crossfadeMs)).font(.caption.monospacedDigit()).foregroundColor(.secondary).frame(width: 58, alignment: .leading)
                                }
                            }
                            CompactRow("上下文缓冲", help: "extra 时间越长音色越稳定，但会增加显存占用；默认 2.5 s") {
                                HStack(spacing: 8) {
                                    Slider(value: $extraTime, in: 0.5...3.0, step: 0.1).frame(maxWidth: 200).disabled(ctl.active)
                                    Text(String(format: "%.1f s", extraTime)).font(.caption.monospacedDigit()).foregroundColor(.secondary).frame(width: 58, alignment: .leading)
                                }
                            }
                        }
                        Text("推荐先用默认 250 ms 块 / 50 ms 淡入；若推理耗时接近块长（超过 90%），请调大块长或缩短上下文缓冲。")
                            .font(.caption).foregroundColor(.secondary)
                    }
                }
                .padding(16)
            }
            .skyMSPageHeader(title: "实时变声", sub: "RVC 实时变声 · 原生 CoreAudio 直连 · CUDA Graph 加速", icon: "waveform.badge.mic") {
                if ctl.active {
                    Button("停止") { ctl.stop() }.buttonStyle(SkyMSPrimaryButtonStyle())
                } else {
                    Button("开始实时变声") { startRealtime() }
                        .buttonStyle(SkyMSPrimaryButtonStyle())
                        .disabled(!store.assetsReady || model.isEmpty || store.loaded == false || effectiveIn < 0 || effectiveOut < 0)
                }
                SkyMSRefreshButton(help: "刷新 RVC 模型、底模与声卡设备") {
                    store.refresh(force: true) { store.refreshDevices(force: true) }
                }
            }
            RVCCompactLog(lines: ctl.logLines, busy: ctl.active, onClear: { ctl.logLines.removeAll() })
                .padding(.horizontal, 16).padding(.bottom, 12)
        }
        .onAppear {
            store.refresh(force: false) {
                if model.isEmpty || !store.modelNames.contains(model) { model = store.modelNames.first ?? "" }
                if !f0Opts.contains(where: { $0.0 == f0 }) { f0 = store.f0Methods.first ?? "rmvpe" }
            }
            store.refreshDevices(force: false)
            ctl.ensureStarted()
            DispatchQueue.main.async { NSApp.keyWindow?.makeFirstResponder(nil) }
        }
        .onDisappear {
            ctl.shutdown()
        }
        .onChange(of: liveSignature) { _, _ in
            guard ctl.state == "running" else { return }
            var p: [String: Any] = [
                "pitch": Int(round(pitch)),
                "formant": formant,
                "rmsMixRate": rmsMix,
                "threshold": threshold,
                "f0method": f0
            ]
            p["indexRate"] = indexSel == "__none__" ? 0.0 : indexRate
            ctl.setLive(p)
        }
    }

    var statusColor: Color {
        switch ctl.state {
        case "running": return .green
        case "loading", "warming": return .orange
        default: return Color.secondary
        }
    }

    func startRealtime() {
        var p: [String: Any] = [
            "model": model,
            "f0method": f0,
            "blockTime": blockMs / 1000.0,
            "crossfadeTime": crossfadeMs / 1000.0,
            "extraTime": extraTime,
            "pitch": Int(round(pitch)),
            "formant": formant,
            "rmsMixRate": rmsMix,
            "threshold": threshold,
            "inDevice": effectiveIn,
            "outDevice": effectiveOut
        ]
        if indexSel == "__none__" {
            p["index"] = ""
            p["indexRate"] = 0.0
        } else {
            p["index"] = indexSel
            p["indexRate"] = indexRate
        }
        ctl.ensureStarted()
        ctl.start(p)
    }
}