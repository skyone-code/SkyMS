import SwiftUI
import AppKit
import Observation
import UniformTypeIdentifiers

let ROOT: String = {
    let fm = FileManager.default
    let b = Bundle.main.bundleURL
    var candidates: [String] = [
        b.deletingLastPathComponent().path,
        b.appendingPathComponent("Contents/Resources").path,
        b.path,
        fm.currentDirectoryPath
    ]
    let env = (ProcessInfo.processInfo.environment["SKYMS_ROOT"] ?? ProcessInfo.processInfo.environment["MSST_SVC_ROOT"])
    if let e = env, !e.isEmpty { candidates.insert(e, at: 0) }
    for c in candidates {
        if fm.fileExists(atPath: c + "/engines/msst") && fm.fileExists(atPath: c + "/engines/svc") { return c }
    }
    return b.deletingLastPathComponent().path
}()

/// 用户目录下的统一数据目录：输入 / 输出 / 音源下载按 MSST、SVC 分开存放
let WORKSPACE = NSHomeDirectory() + "/SkyMS"
let MSST_INPUT_DIR = WORKSPACE + "/input/separation"
let MSST_OUTPUT_DIR = WORKSPACE + "/output/separation"
let MSST_ARCHIVE_DIR = WORKSPACE + "/archive"
let MSST_PYMSS_OUTPUT_DIR = WORKSPACE + "/output/separation/pymss"
let SVC_INPUT_DIR = WORKSPACE + "/input/conversion"
let SVC_OUTPUT_DIR = WORKSPACE + "/output/conversion"
let RVC_OUTPUT_DIR = WORKSPACE + "/output/conversion/rvc"
let SVC_DATASET_DIR = WORKSPACE + "/input/conversion/dataset_raw"
let RVC_TRAIN_DATASET_DIR = WORKSPACE + "/input/conversion/dataset_raw_rvc"
let RVC_TRAIN_OUTPUT_DIR = WORKSPACE + "/output/conversion/training/rvc"
let RVC_MODELS_DIR = WORKSPACE + "/resources/models/RVC"
let RVC_WEIGHTS_DIR = RVC_MODELS_DIR + "/weights"
let RVC_INDICES_DIR = RVC_MODELS_DIR + "/indices"
let RVC_PRETRAIN_DIR = RVC_MODELS_DIR + "/pretrain"
let PIPELINE_INPUT_DIR = WORKSPACE + "/input/conversion/pipeline"
let PIPELINE_OUTPUT_DIR = WORKSPACE + "/output/conversion/pipeline"
let SOURCE_DOWNLOAD_DIR = WORKSPACE + "/input/conversion/sources/5sing"

func ensureWorkspace() {
    let fm = FileManager.default
    for d in [MSST_INPUT_DIR, MSST_OUTPUT_DIR, MSST_ARCHIVE_DIR, MSST_PYMSS_OUTPUT_DIR,
              SVC_INPUT_DIR, SVC_OUTPUT_DIR, SVC_DATASET_DIR, RVC_TRAIN_DATASET_DIR,
              PIPELINE_INPUT_DIR, PIPELINE_OUTPUT_DIR, SOURCE_DOWNLOAD_DIR,
              WORKSPACE + "/input/conversion/sources", WORKSPACE + "/output/conversion/lyric_edit", RVC_OUTPUT_DIR,
              RVC_TRAIN_OUTPUT_DIR, RVC_WEIGHTS_DIR, RVC_INDICES_DIR, RVC_PRETRAIN_DIR,
              WORKSPACE + "/resources/models", WORKSPACE + "/resources/runtime"] {
        try? fm.createDirectory(atPath: d, withIntermediateDirectories: true)
    }
}

/// 旧版 ~/SkyMS/{MSST,SVC,Pipeline,sources,models,runtime} 路径迁移到新目录结构。
func migrateLegacyUserDefaults() {
    let ud = UserDefaults.standard
    let map: [(String, String)] = [
        ("/SkyMS/MSST/output", "/SkyMS/output/separation"),
        ("/SkyMS/MSST/input", "/SkyMS/input/separation"),
        ("/SkyMS/SVC/output", "/SkyMS/output/conversion"),
        ("/SkyMS/SVC/input", "/SkyMS/input/conversion"),
        ("/SkyMS/Pipeline/output", "/SkyMS/output/conversion/pipeline"),
        ("/SkyMS/Pipeline/input", "/SkyMS/input/conversion/pipeline"),
        ("/SkyMS/sources", "/SkyMS/input/conversion/sources"),
        ("/SkyMS/models", "/SkyMS/resources/models"),
        ("/SkyMS/runtime", "/SkyMS/resources/runtime"),
        ("/SkyMS/msst/input", "/SkyMS/input/separation")
    ]
    for key in ud.dictionaryRepresentation().keys {
        guard let s = ud.string(forKey: key) else { continue }
        var t = s
        for (old, new) in map where t.contains(old) { t = t.replacingOccurrences(of: old, with: new) }
        if t != s { ud.set(t, forKey: key) }
    }
}

@Observable
final class Backend {
    var log = ""
    var running = false
    var progress: Double = 0
    var progressLabel: String = ""
    @ObservationIgnored var lastObj: Any?
    var lastJSON: [String: Any] { lastObj as? [String: Any] ?? [:] }
    private var process: Process?
    private var stageBase: Double = 0
    private var stageEnd: Double = 100

    private func descendantPIDs(of root: Int32) -> [Int32] {
        let t = Process()
        t.executableURL = URL(fileURLWithPath: "/bin/ps")
        t.arguments = ["-axo", "pid=,ppid="]
        let pipe = Pipe(); t.standardOutput = pipe
        do { try t.run() } catch { return [] }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        t.waitUntilExit()
        let text = String(data: data, encoding: .utf8) ?? ""
        var children: [Int32: [Int32]] = [:]
        for line in text.split(separator: "\n") {
            let cols = line.split(whereSeparator: { $0 == " " || $0 == "\t" })
            if cols.count >= 2, let pid = Int32(cols[0]), let ppid = Int32(cols[1]) {
                children[ppid, default: []].append(pid)
            }
        }
        var out: [Int32] = []
        var stack = children[root] ?? []
        while let cur = stack.popLast() {
            out.append(cur)
            stack.append(contentsOf: children[cur] ?? [])
        }
        return out
    }

    func stop() {
        guard let p = process, p.isRunning else { return }
        log += "正在终止任务…\n"
        let pid = p.processIdentifier
        let descendants = descendantPIDs(of: pid)
        for c in descendants.reversed() { kill(c, SIGTERM) }
        p.terminate()
        DispatchQueue.global().asyncAfter(deadline: .now() + 2) {
            for c in descendants where kill(c, 0) == 0 { kill(c, SIGKILL) }
            if p.isRunning { kill(pid, SIGKILL) }
        }
    }

    @discardableResult
    func run(_ executable: String, _ args: [String], onFinish: ((Int32) -> Void)? = nil) -> Bool {
        if running { return false }
        running = true; log = ""; lastObj = nil; progress = 0; progressLabel = "准备中…"; stageBase = 0; stageEnd = 100
        let p = Process()
        self.process = p
        let exe = executable.hasPrefix("/") ? executable : ROOT + "/" + executable
        p.executableURL = URL(fileURLWithPath: exe)
        p.arguments = args
        p.currentDirectoryURL = URL(fileURLWithPath: ROOT)
        let pipe = Pipe(); p.standardOutput = pipe; p.standardError = pipe
        var env = ProcessInfo.processInfo.environment
        env["PYTHONUNBUFFERED"] = "1"; env["PYTORCH_SKIP_CUDNN_COMPATIBILITY_CHECK"] = "1"
        p.environment = env
        DispatchQueue.global().async {
            do { try p.run() } catch {
                DispatchQueue.main.async {
                    if self.process === p { self.process = nil }
                    self.log += "启动失败: \(error)\n"
                    self.running = false
                    onFinish?(-1)
                }
                return
            }
            let h = pipe.fileHandleForReading
            var buf = Data()
            while true {
                let d = h.availableData
                if d.isEmpty { break }
                buf.append(d)
                while let nl = buf.firstIndex(where: { $0 == 10 || $0 == 13 }) {
                    let ld = buf.subdata(in: 0..<nl); buf.removeSubrange(0...nl)
                    let line = String(data: ld, encoding: .utf8) ?? ""
                    DispatchQueue.main.async { self.consume(line) }
                }
            }
            if !buf.isEmpty, let line = String(data: buf, encoding: .utf8) { DispatchQueue.main.async { self.consume(line) } }
            p.waitUntilExit()
            let code = p.terminationStatus
            DispatchQueue.main.async {
                if self.process === p { self.process = nil }
                self.running = false
                onFinish?(code)
            }
        }
        return true
    }
    private func consume(_ line: String) {
        if line.hasPrefix("@@RANGE@@") {
            let parts = String(line.dropFirst(9)).split(separator: "|", maxSplits: 2, omittingEmptySubsequences: false)
            if parts.count >= 2, let b = Double(parts[0]), let e = Double(parts[1]) {
                stageBase = b; stageEnd = e
                if parts.count > 2 { progressLabel = String(parts[2]) }
            }
            return
        }
        if line.contains("Processing audio chunks:") {
            if let pi = line.firstIndex(of: "%") {
                let prefix = line[..<pi]
                let digits = prefix.reversed().prefix { $0.isNumber }.reversed()
                if let pct = Double(String(digits)) {
                    progress = (stageBase + (stageEnd - stageBase) * pct / 100.0) / 100.0
                    return
                }
            }
        }
        if line.hasPrefix("@@PROGRESS@@") {
            let payload = String(line.dropFirst(12))
            let parts = payload.split(separator: "|", maxSplits: 1, omittingEmptySubsequences: false)
            if let first = parts.first, let v = Double(first) {
                progress = min(1, max(0, v / 100.0))
                if parts.count > 1 { progressLabel = String(parts[1]) }
            }
            return
        }
        if line.hasPrefix("@@JSON@@") {
            let s = String(line.dropFirst(8))
            if let d = s.data(using: .utf8), let o = try? JSONSerialization.jsonObject(with: d) { lastObj = o }
            return
        }
        log += line + "\n"
        if log.count > 250000 { log = String(log.suffix(180000)) }
    }
}

func pickFolder(startDir: String? = nil) -> String? {
    let p = NSOpenPanel(); p.canChooseFiles = false; p.canChooseDirectories = true; p.allowsMultipleSelection = false
    if let d = startDir {
        try? FileManager.default.createDirectory(atPath: d, withIntermediateDirectories: true)
        p.directoryURL = URL(fileURLWithPath: d)
    }
    return p.runModal() == .OK ? p.url?.path : nil
}
func pickFile(types: [String] = [], startDir: String? = nil) -> String? {
    let p = NSOpenPanel(); p.canChooseFiles = true; p.canChooseDirectories = false; p.allowsMultipleSelection = false
    if !types.isEmpty { p.allowedContentTypes = types.compactMap { UTType(filenameExtension: $0) } }
    if let d = startDir { p.directoryURL = URL(fileURLWithPath: d) }
    return p.runModal() == .OK ? p.url?.path : nil
}
func pickFiles(types: [String] = [], startDir: String? = nil) -> [String] {
    let p = NSOpenPanel(); p.canChooseFiles = true; p.canChooseDirectories = false; p.allowsMultipleSelection = true
    if !types.isEmpty { p.allowedContentTypes = types.compactMap { UTType(filenameExtension: $0) } }
    if let d = startDir { p.directoryURL = URL(fileURLWithPath: d) }
    return p.runModal() == .OK ? p.urls.map { $0.path } : []
}
func pickSave(name: String = "") -> String? {
    let p = NSSavePanel(); if !name.isEmpty { p.nameFieldStringValue = name }
    return p.runModal() == .OK ? p.url?.path : nil
}

struct LogPanel: View {
    @Environment(Backend.self) private var backend
    var body: some View {
        VStack(alignment: .leading) {
            HStack {
                Text(backend.running ? "运行中…" : "日志").font(.caption).foregroundColor(.secondary)
                Spacer()
                Button("清空") { backend.log = "" }.buttonStyle(.link).font(.caption)
            }
            ScrollView {
                Text(backend.log.isEmpty ? " " : backend.log)
                    .font(.system(.subheadline, design: .monospaced))
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
            }
            .skyMSInnerPanel(radius: 10)
        }
    }
}

struct OpenPathButton: View {
    var path: String
    var title: String = "打开位置"
    var body: some View {
        SkyMSSecondaryButton(title: title) {
            let u = URL(fileURLWithPath: path)
            if FileManager.default.fileExists(atPath: path) {
                NSWorkspace.shared.activateFileViewerSelecting([u])
            }
        }
    }
}

@Observable
final class AppState {
    var tab: Int = Int((ProcessInfo.processInfo.environment["SKYMS_TAB"] ?? ProcessInfo.processInfo.environment["MSST_SVC_TAB"]) ?? "0") ?? 0
    var pendingMSSTInput: String = ""
    var pendingPyMSSInput: String = ""
    var pendingPipelineInput: String = ""
}

final class PythonRuntime: ObservableObject {
    enum Phase {
        case checking
        case ready(String)
        case missing
        case installing(String)
        case failed(String)
    }
    @Published var phase: Phase = .checking
    @Published var needsInstall = false
    private var installing = false

    static func pythonCandidates() -> [String] {
        var out: [String] = []
        if let env = (ProcessInfo.processInfo.environment["SKYMS_PYTHON"] ?? ProcessInfo.processInfo.environment["MSST_SVC_PYTHON"]), !env.isEmpty { out.append(env) }
        out += [
            "/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13",
            "/usr/local/bin/python3.13",
            "/opt/homebrew/bin/python3.13"
        ]
        let which = Process()
        which.executableURL = URL(fileURLWithPath: "/usr/bin/which")
        which.arguments = ["python3.13"]
        let pipe = Pipe(); which.standardOutput = pipe
        if (try? which.run()) != nil {
            which.waitUntilExit()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            if let p = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines), !p.isEmpty {
                out.append(p)
            }
        }
        return out
    }

    static func isPython313(_ path: String) -> Bool {
        guard FileManager.default.isExecutableFile(atPath: path) else { return false }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: path)
        p.arguments = ["-c", "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 13) else 1)"]
        p.standardOutput = Pipe(); p.standardError = Pipe()
        do { try p.run() } catch { return false }
        p.waitUntilExit()
        return p.terminationStatus == 0
    }

    static func findPython313() -> String? {
        var seen = Set<String>()
        for p in pythonCandidates() where !seen.contains(p) {
            seen.insert(p)
            if isPython313(p) { return p }
        }
        return nil
    }

    func check() {
        DispatchQueue.global().async {
            let found = Self.findPython313()
            DispatchQueue.main.async {
                if let p = found {
                    self.phase = .ready(p)
                    self.needsInstall = false
                } else {
                    self.phase = .missing
                    self.needsInstall = true
                }
            }
        }
    }

    private static func shellQuote(_ s: String) -> String {
        "'" + s.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    private static func runCommand(_ exe: String, _ args: [String]) -> (Int32, String) {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: exe)
        p.arguments = args
        let pipe = Pipe(); p.standardOutput = pipe; p.standardError = pipe
        do { try p.run() } catch { return (-1, error.localizedDescription) }
        p.waitUntilExit()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        return (p.terminationStatus, String(data: data, encoding: .utf8) ?? "")
    }

    func install() {
        if installing { return }
        installing = true
        phase = .installing("正在准备下载 Python 3.13 安装包…")
        DispatchQueue.global().async {
            let fm = FileManager.default
            let downloads = NSHomeDirectory() + "/Downloads"
            try? fm.createDirectory(atPath: downloads, withIntermediateDirectories: true)
            let pkg = downloads + "/python-3.13.17-macos11.pkg"
            var needDownload = true
            if let attrs = try? fm.attributesOfItem(atPath: pkg), let size = attrs[.size] as? Int64, size > 1_000_000 {
                needDownload = false
            }
            if needDownload {
                DispatchQueue.main.async { self.phase = .installing("正在下载 Python 3.13.17 安装包…") }
                try? fm.removeItem(atPath: pkg)
                let url = "https://www.python.org/ftp/python/3.13.17/python-3.13.17-macos11.pkg"
                let (rc, out) = Self.runCommand("/usr/bin/curl", ["-L", "--fail", "--retry", "3", "-o", pkg, url])
                if rc != 0 || !fm.fileExists(atPath: pkg) {
                    DispatchQueue.main.async {
                        self.installing = false
                        self.phase = .failed("下载安装包失败：" + out.trimmingCharacters(in: .whitespacesAndNewlines))
                    }
                    return
                }
            }
            DispatchQueue.main.async { self.phase = .installing("正在安装 Python 3.13（可能需要输入管理员密码）…") }
            let q = Self.shellQuote(pkg)
            let escaped = q.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"")
            let script = "do shell script \"/usr/sbin/installer -pkg \(escaped) -target /\" with administrator privileges"
            let (rc2, out2) = Self.runCommand("/usr/bin/osascript", ["-e", script])
            if rc2 != 0 {
                DispatchQueue.main.async {
                    self.installing = false
                    self.phase = .failed("安装 Python 3.13 失败：" + out2.trimmingCharacters(in: .whitespacesAndNewlines))
                }
                return
            }
            let found = Self.findPython313()
            DispatchQueue.main.async {
                self.installing = false
                if let p = found {
                    self.phase = .ready(p)
                    self.needsInstall = false
                } else {
                    self.phase = .failed("安装完成后仍未检测到系统 Python 3.13，请确认安装路径 /Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13")
                }
            }
        }
    }
}

struct EnvironmentIncompleteSheet: View {
    let missing: [String]
    let onConfirm: () -> Void

    @Environment(\.colorScheme) private var colorScheme
    private var isDark: Bool { colorScheme == .dark }
    private var cardFill: Color { isDark ? Color.white.opacity(0.045) : Color.black.opacity(0.035) }
    private var cardBorder: Color { Color.primary.opacity(isDark ? 0.085 : 0.075) }
    private var dividerColor: Color { Color.primary.opacity(isDark ? 0.065 : 0.075) }
    private let warn = Color(red: 0.90, green: 0.71, blue: 0.42)

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            header

            VStack(spacing: 0) {
                ForEach(Array(missing.enumerated()), id: \.offset) { idx, item in
                    if idx > 0 {
                        Rectangle()
                            .fill(dividerColor)
                            .frame(height: 0.7)
                            .padding(.leading, 54)
                            .padding(.trailing, 14)
                    }
                    missingRow(item)
                }
            }
            .background(RoundedRectangle(cornerRadius: 18, style: .continuous).fill(cardFill))
            .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).strokeBorder(cardBorder, lineWidth: 0.8))

            Text("点击“确定”后将跳到「环境依赖」页面，再点「一键修复环境」即可自动下载安装缺失组件（管理员密码只需输入一次）。")
                .font(.system(size: 11.5))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            HStack {
                Spacer()
                Button("确定") { onConfirm() }
                    .buttonStyle(SkyMSPrimaryButtonStyle())
                    .keyboardShortcut(.defaultAction)
            }
        }
        .padding(22)
        .frame(width: 500)
    }

    private var header: some View {
        HStack(spacing: 13) {
            ZStack {
                RoundedRectangle(cornerRadius: 13, style: .continuous)
                    .fill(SkyMSTheme.tileGradient)
                RoundedRectangle(cornerRadius: 13, style: .continuous)
                    .strokeBorder(Color.white.opacity(0.28), lineWidth: 0.8)
                Image(systemName: "exclamationmark.triangle.fill")
                    .font(.system(size: 17, weight: .semibold))
                    .foregroundStyle(.white)
            }
            .frame(width: 44, height: 44)

            VStack(alignment: .leading, spacing: 4) {
                Text("运行环境不完整")
                    .font(.system(size: 19, weight: .bold))
                Text("基础运行依赖缺失或版本不符，需要先修复依赖环境")
                    .font(.system(size: 11.5))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            Spacer(minLength: 0)
        }
    }

    private func missingRow(_ item: String) -> some View {
        HStack(spacing: 12) {
            ZStack {
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .fill(warn.opacity(0.16))
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .strokeBorder(warn.opacity(0.28), lineWidth: 0.7)
                Image(systemName: icon(for: item))
                    .font(.system(size: 12.5, weight: .semibold))
                    .foregroundStyle(warn)
            }
            .frame(width: 28, height: 28)

            Text(item)
                .font(.system(size: 12.5, weight: .medium))
                .fixedSize(horizontal: false, vertical: true)

            Spacer(minLength: 10)

            SkyMSChip(text: "待修复", color: warn)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
    }

    private func icon(for item: String) -> String {
        if item.contains("PyTorch") { return "flame.fill" }
        if item.contains("Python") { return "terminal.fill" }
        if item.contains("CUDA") { return "cpu" }
        return "shippingbox.fill"
    }
}

enum SkyMSBrandAssets {
    static let menuBarIcon: NSImage = {
        let image = NSImage(size: NSSize(width: 26, height: 18))
        for name in ["SkyMS-MenuBar", "SkyMS-MenuBar@2x", "SkyMS-MenuBar@3x"] {
            guard let url = Bundle.main.url(forResource: name, withExtension: "png"),
                  let data = try? Data(contentsOf: url),
                  let rep = NSBitmapImageRep(data: data) else { continue }
            rep.size = NSSize(width: 26, height: 18)
            image.addRepresentation(rep)
        }
        image.isTemplate = true
        return image
    }()

    static let sidebarLogo: NSImage? = {
        let image = NSImage(size: NSSize(width: 146, height: 56))
        var loaded = false
        for name in ["SkyMS-Logo", "SkyMS-Logo@2x", "SkyMS-Logo@3x"] {
            guard let url = Bundle.main.url(forResource: name, withExtension: "png"),
                  let data = try? Data(contentsOf: url),
                  let rep = NSBitmapImageRep(data: data) else { continue }
            rep.size = NSSize(width: 146, height: 56)
            image.addRepresentation(rep)
            loaded = true
        }
        return loaded ? image : nil
    }()
}

extension Notification.Name {
    static let skyMSGoPage = Notification.Name("SkyMSGoPage")
}

struct SkyMSMenuBarMenu: View {
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        SkyMSSecondaryButton(title: "显示 Sky MS") {
            openWindow(id: "main")
            NSApp.activate()
        }
        Divider()
        SkyMSSecondaryButton(title: "退出 Sky MS") { NSApp.terminate(nil) }
    }
}

@main
struct SkyMSApp: App {
    init() { migrateLegacyUserDefaults() }

    var body: some Scene {
        Window("Sky MS", id: "main") { ContentView() }
            .windowStyle(.hiddenTitleBar)
            .defaultSize(width: 1280, height: 800)
            .commands {
                CommandGroup(replacing: .newItem) {}
                CommandMenu("前往") {
                    SkyMSSecondaryButton(title: "人声分离") { NotificationCenter.default.post(name: .skyMSGoPage, object: 0) }.keyboardShortcut("1", modifiers: .command)
                    SkyMSSecondaryButton(title: "声音转换") { NotificationCenter.default.post(name: .skyMSGoPage, object: 1) }.keyboardShortcut("2", modifiers: .command)
                    SkyMSSecondaryButton(title: "实时变声") { NotificationCenter.default.post(name: .skyMSGoPage, object: 9) }.keyboardShortcut("0", modifiers: .command)
                    SkyMSSecondaryButton(title: "一键翻唱") { NotificationCenter.default.post(name: .skyMSGoPage, object: 4) }.keyboardShortcut("3", modifiers: .command)
                    SkyMSSecondaryButton(title: "歌曲改词") { NotificationCenter.default.post(name: .skyMSGoPage, object: 8) }.keyboardShortcut("4", modifiers: .command)
                    SkyMSSecondaryButton(title: "音源") { NotificationCenter.default.post(name: .skyMSGoPage, object: 5) }.keyboardShortcut("5", modifiers: .command)
                    Divider()
                    SkyMSSecondaryButton(title: "模型训练") { NotificationCenter.default.post(name: .skyMSGoPage, object: 2) }.keyboardShortcut("6", modifiers: .command)
                    SkyMSSecondaryButton(title: "模型管理") { NotificationCenter.default.post(name: .skyMSGoPage, object: 6) }.keyboardShortcut("7", modifiers: .command)
                    Divider()
                    SkyMSSecondaryButton(title: "小工具") { NotificationCenter.default.post(name: .skyMSGoPage, object: 3) }.keyboardShortcut("8", modifiers: .command)
                    SkyMSSecondaryButton(title: "环境依赖") { NotificationCenter.default.post(name: .skyMSGoPage, object: 7) }.keyboardShortcut("9", modifiers: .command)
                }
            }
        MenuBarExtra {
            SkyMSMenuBarMenu()
        } label: {
            Image(nsImage: SkyMSBrandAssets.menuBarIcon)
        }
        .menuBarExtraStyle(.menu)
    }
}

struct SkyMSPageInfo: Identifiable {
    let id: Int
    let title: String
    let sub: String
    let icon: String
}

private struct SidebarStatusFooter: View {
    @Environment(Backend.self) private var backend

    private var statusColor: Color { backend.running ? .orange : .green }

    var body: some View {
        HStack(spacing: 9) {
            ZStack {
                Circle().fill(statusColor.opacity(0.14)).frame(width: 22, height: 22)
                Circle().fill(statusColor).frame(width: 6, height: 6)
                    .shadow(color: statusColor.opacity(0.65), radius: 4, x: 0, y: 0)
            }
            .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 0) {
                Text("核心服务")
                    .font(.system(size: 9.5, weight: .semibold))
                    .foregroundStyle(.secondary)
                Text(backend.running ? "运行中" : "引擎空闲")
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(.primary.opacity(0.86))
            }
            Spacer(minLength: 0)
        }
        .frame(height: 28)
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .padding(.bottom, 4)
    }
}

/// 运行中显示在页头操作区的明确「停止」按钮；未运行时自动隐藏。
struct TaskStopButton: View {
    @Environment(Backend.self) private var backend
    var body: some View {
        if backend.running {
            Button("停止") { backend.stop() }
                .buttonStyle(SkyMSPrimaryButtonStyle())
                .help("终止当前任务")
        }
    }
}

struct ContentView: View {
    @State private var backend = Backend()
    @State private var appState = AppState()
    @StateObject var sourceStore = SourceStore()
    @StateObject var msstStore = MSSTStore()
    @StateObject var secondSVCStore = SVCStore()
    @StateObject var rvcStore = RVCStore()
    @StateObject var modelStore = ModelStore()
    @State private var showRepairPrompt = false
    @State private var repairPromptMissing: [String] = []

    private let pageGroups: [(String, [SkyMSPageInfo])] = [
        ("音频", [
            SkyMSPageInfo(id: 0, title: "人声分离", sub: "MSST / PyMSS 多级分离", icon: "waveform"),
            SkyMSPageInfo(id: 1, title: "声音转换", sub: "So-VITS-SVC / RVC 转换与变调", icon: "music.note"),
            SkyMSPageInfo(id: 9, title: "实时变声", sub: "RVC 实时变声 · 低延迟声卡直连", icon: "waveform.badge.mic"),
            SkyMSPageInfo(id: 4, title: "一键翻唱", sub: "分离 → 转换 → 混音", icon: "wand.and.stars"),
            SkyMSPageInfo(id: 8, title: "歌曲改词", sub: "保留旋律 · 改写歌词", icon: "text.quote"),
            SkyMSPageInfo(id: 5, title: "音源", sub: "5sing 搜索与下载", icon: "music.note.list")
        ]),
        ("视频", [
            SkyMSPageInfo(id: 10, title: "H3 视频", sub: "MiniMax-H3 · Tela · 云端模型", icon: "film")
        ]),
        ("模型", [
            SkyMSPageInfo(id: 2, title: "模型训练", sub: "So-VITS-SVC / RVC 预处理与训练", icon: "brain.head.profile"),
            SkyMSPageInfo(id: 6, title: "模型管理", sub: "MSST / PyMSS / So-VITS-SVC / RVC / H3 / 改词模型", icon: "shippingbox")
        ]),
        ("其他", [
            SkyMSPageInfo(id: 3, title: "小工具", sub: "智能音频切片", icon: "wrench.and.screwdriver"),
            SkyMSPageInfo(id: 7, title: "环境依赖", sub: "运行环境 · So-VITS-SVC / RVC / Tela 依赖", icon: "cpu")
        ])
    ]

    var body: some View {
        NavigationSplitView {
            sidebar
        } detail: {
            detailView
        }
        .skyMSPageBackground()
        .tint(SkyMSTheme.accent)
        .progressViewStyle(SkyMSProgressStyle())
        .environment(backend)
        .environment(appState)
        .environmentObject(sourceStore)
        .environmentObject(msstStore)
        .environmentObject(secondSVCStore)
        .environmentObject(rvcStore)
        .environmentObject(modelStore)
        .sheet(isPresented: $showRepairPrompt) {
            EnvironmentIncompleteSheet(missing: repairPromptMissing) {
                showRepairPrompt = false
                appState.tab = 7
            }
        }
        .frame(minWidth: 1020, minHeight: 700)
        .onAppear {
            ensureWorkspace()
            SkyMSWindowStyle.sync()
            checkEnvironmentOnLaunch()
        }
        .onReceive(NotificationCenter.default.publisher(for: .skyMSGoPage)) { note in
            if let id = note.object as? Int { appState.tab = id }
        }
    }

    // MARK: 启动环境检查

    private func checkEnvironmentOnLaunch() {
        DispatchQueue.global(qos: .userInitiated).async {
            let missing = EnvironmentRepair.missingBasicComponents()
            DispatchQueue.main.async {
                repairPromptMissing = missing
                if !missing.isEmpty { showRepairPrompt = true }
            }
        }
    }

    // MARK: 侧边栏（参照 SkyCC 默认模式：全高毛玻璃 + 自定义分组导航）

    private var sidebar: some View {
        VStack(spacing: 0) {
            appHeaderRow
            ScrollView {
                VStack(spacing: 2) {
                    ForEach(pageGroups, id: \.0) { group in
                        VStack(alignment: .leading, spacing: 3) {
                            Text(group.0)
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(.secondary)
                                .padding(.horizontal, 10)
                                .padding(.top, 14)
                                .padding(.bottom, 4)
                            ForEach(group.1) { page in
                                SkyMSSidebarNavButton(page: page, selected: appState.tab == page.id) {
                                    appState.tab = page.id
                                }
                            }
                        }
                    }
                }
                .padding(.horizontal, 10)
                .padding(.bottom, 12)
            }
            SidebarStatusFooter()
        }
        .navigationSplitViewColumnWidth(min: 218, ideal: 238, max: 272)
        .skyMSSidebarGlass()
        .skyMSSidebarClearSystemChrome()
        .skyMSSidebarTopExtend()
        .overlay(alignment: .trailing) {
            Rectangle()
                .fill(Color.primary.opacity(0.07))
                .frame(width: 1)
                .ignoresSafeArea()
        }
    }

    private var appHeaderRow: some View {
        VStack(alignment: .leading, spacing: 5) {
            if let logo = SkyMSBrandAssets.sidebarLogo {
                Image(nsImage: logo)
                    .resizable()
                    .interpolation(.high)
                    .scaledToFit()
                    .frame(height: 56)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .accessibilityLabel("Sky MS")
            } else {
                Text("Sky MS").font(.title3.weight(.bold))
            }
        }
        .padding(.horizontal, 28)
        .padding(.vertical, 10)
        .padding(.top, 65)
    }

    // MARK: 详情页

    @ViewBuilder
    private var detailView: some View {
        switch appState.tab {
        case 1: ConvertView()
        case 2: TrainView()
        case 3: SVCToolsView()
        case 4: PipelineView()
        case 5: SourceView()
        case 6: ModelView()
        case 7: EnvironmentView()
        case 8: LyricEditView()
        case 9: RealtimeView()
        case 10: TelaView()
        default: MSSTView()
        }
    }
}

struct SkyMSSidebarNavButton: View {
    let page: SkyMSPageInfo
    let selected: Bool
    let action: () -> Void
    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 10) {
                ZStack {
                    if selected {
                        RoundedRectangle(cornerRadius: 7, style: .continuous)
                            .fill(SkyMSTheme.tileGradient)
                    } else {
                        RoundedRectangle(cornerRadius: 7, style: .continuous)
                            .fill(Color.primary.opacity(hovering ? 0.10 : 0.055))
                    }
                    Image(systemName: page.icon)
                        .font(.callout.weight(.medium))
                        .symbolRenderingMode(.monochrome)
                        .foregroundStyle(selected ? Color.white : (hovering ? Color.primary : Color.secondary))
                }
                .frame(width: 26, height: 26)
                .shadow(color: selected ? SkyMSTheme.accent.opacity(0.30) : .clear, radius: 5, x: 0, y: 2)
                .accessibilityHidden(true)

                Text(page.title)
                    .font(.callout.weight(selected ? .semibold : .regular))
                    .foregroundStyle(selected ? Color.primary : Color.primary.opacity(hovering ? 1 : 0.82))
                    .lineLimit(1)
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
            .background(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .fill(selected ? Color.accentColor.opacity(0.16) : (hovering ? Color.primary.opacity(0.045) : Color.clear))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(selected ? Color.accentColor.opacity(0.24) : Color.clear, lineWidth: 0.7)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
        .help(page.sub)
        .accessibilityElement(children: .combine)
        .accessibilityLabel(Text(page.title))
        .accessibilityHint(Text(page.sub))
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

struct CompactRow<Content: View>: View {
    let label: String
    var help: String? = nil
    let content: () -> Content
    init(_ label: String, help: String? = nil, @ViewBuilder content: @escaping () -> Content) {
        self.label = label; self.help = help; self.content = content
    }
    var body: some View {
        HStack(spacing: 10) {
            Text(label).font(.callout).foregroundColor(.secondary).lineLimit(1)
                .frame(width: 128, alignment: .leading)
                .help(help ?? "")
            content()
                .font(.callout)
            Spacer(minLength: 0)
        }
        .frame(minHeight: 28)
    }
}

struct FixedPicker: NSViewRepresentable {
    var options: [(String, String)]
    @Binding var selection: String
    var width: CGFloat = 320
    var onChange: ((String) -> Void)? = nil

    final class Coordinator: NSObject {
        var parent: FixedPicker
        init(_ parent: FixedPicker) { self.parent = parent }
        @objc func action(_ sender: NSPopUpButton) {
            let idx = sender.indexOfSelectedItem
            guard idx >= 0, idx < parent.options.count else { return }
            let v = parent.options[idx].0
            if parent.selection != v {
                parent.selection = v
                parent.onChange?(v)
            }
        }
    }
    func makeCoordinator() -> Coordinator { Coordinator(self) }
    func makeNSView(context: Context) -> NSPopUpButton {
        let b = NSPopUpButton(frame: NSRect(x: 0, y: 0, width: width, height: 28), pullsDown: false)
        b.controlSize = .regular
        b.target = context.coordinator
        b.action = #selector(Coordinator.action(_:))
        b.setContentHuggingPriority(.defaultLow, for: .horizontal)
        b.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        return b
    }
    func updateNSView(_ b: NSPopUpButton, context: Context) {
        context.coordinator.parent = self
        let titles = options.map { $0.1 }
        if b.itemTitles != titles {
            b.removeAllItems()
            b.addItems(withTitles: titles)
        }
        if let idx = options.firstIndex(where: { $0.0 == selection }), b.indexOfSelectedItem != idx {
            b.selectItem(at: idx)
        }
    }
    func sizeThatFits(_ proposal: ProposedViewSize, nsView: NSPopUpButton, context: Context) -> CGSize? {
        // 最大宽度保持原设计值；窗口变窄时跟随可用宽度实时收缩。
        let available = proposal.width ?? width
        let w = available.isFinite ? min(width, max(48, available)) : width
        return CGSize(width: w, height: 28)
    }
}

struct RunProgress: View {
    @Environment(Backend.self) private var backend
    var body: some View {
        if backend.running {
            HStack(spacing: 10) {
                ProgressView(value: backend.progress).progressViewStyle(.linear).frame(width: 360)
                Text("\(Int(backend.progress * 100))%").font(.caption).monospacedDigit().frame(width: 42, alignment: .trailing)
                if !backend.progressLabel.isEmpty {
                    Text(backend.progressLabel).font(.caption).foregroundColor(.secondary).lineLimit(1)
                }
                Spacer()
            }
        }
    }
}

struct TwoCol<Content: View>: View {
    let content: () -> Content
    init(@ViewBuilder content: @escaping () -> Content) { self.content = content }
    var body: some View {
        // 宽屏保持两列；当页面被右侧预览窗挤窄时自动折成单列，避免下拉框被压扁。
        ViewThatFits(in: .horizontal) {
            LazyVGrid(
                columns: [
                    GridItem(.flexible(minimum: 300), spacing: 18, alignment: .leading),
                    GridItem(.flexible(minimum: 300), spacing: 18, alignment: .leading)
                ],
                alignment: .leading,
                spacing: 8
            ) { content() }
            .frame(minWidth: 680, alignment: .leading)
            VStack(alignment: .leading, spacing: 8) { content() }
        }
    }
}

struct CompactLog: View {
    @Environment(Backend.self) private var backend
    @State var expanded = false
    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Button {
                expanded.toggle()
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: expanded ? "chevron.down" : "chevron.right").font(.caption)
                    Text("运行日志").font(.callout.weight(.medium))
                    if backend.running { ProgressView().controlSize(.mini) }
                    Spacer()
                    Text(backend.log.isEmpty ? "暂无输出" : "点击查看").font(.caption2).foregroundColor(.secondary)
                }.contentShape(Rectangle())
            }.buttonStyle(.plain)
            if expanded { LogPanel().frame(height: 130) }
        }
    }
}

struct Field: View {
    var label: String
    @Binding var value: String
    var width: CGFloat? = nil
    var body: some View {
        HStack {
            Text(label).frame(width: 150, alignment: .trailing).foregroundColor(.secondary)
            TextField("", text: $value).textFieldStyle(SkyMSFieldStyle()).frame(width: width)
            Spacer()
        }
    }
}

struct PathField: View {
    var label: String
    @Binding var value: String
    var folder: Bool
    var body: some View {
        HStack {
            Text(label).frame(width: 150, alignment: .trailing).foregroundColor(.secondary)
            TextField("", text: $value).textFieldStyle(SkyMSFieldStyle())
            SkyMSSecondaryButton(title: folder ? "选择文件夹" : "选择文件") {
                if folder { if let p = pickFolder() { value = p } } else if let p = pickFile() { value = p }
            }
        }
    }
}
struct SectionBox<Content: View>: View {
    let title: String
    let icon: String?
    let trailing: AnyView?
    let content: () -> Content
    init(_ title: String, icon: String? = nil, @ViewBuilder content: @escaping () -> Content) {
        self.title = title
        self.icon = icon
        self.trailing = nil
        self.content = content
    }
    init<Trailing: View>(_ title: String, icon: String? = nil, @ViewBuilder trailing: () -> Trailing, @ViewBuilder content: @escaping () -> Content) {
        self.title = title
        self.icon = icon
        self.trailing = AnyView(trailing())
        self.content = content
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 13) {
            HStack(spacing: 9) {
                if let icon {
                    ZStack {
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .fill(LinearGradient(
                                colors: [SkyMSTheme.accent.opacity(0.28), SkyMSTheme.accentAlt.opacity(0.11)],
                                startPoint: .topLeading, endPoint: .bottomTrailing))
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .strokeBorder(LinearGradient(
                                colors: [Color.white.opacity(0.28), SkyMSTheme.accent.opacity(0.18)],
                                startPoint: .topLeading, endPoint: .bottomTrailing), lineWidth: 0.8)
                        Image(systemName: icon)
                            .font(.system(size: 12.5, weight: .semibold))
                            .foregroundStyle(SkyMSTheme.accent)
                    }
                    .frame(width: 28, height: 28)
                } else {
                    RoundedRectangle(cornerRadius: 1.5, style: .continuous)
                        .fill(SkyMSTheme.accentGradient)
                        .frame(width: 3, height: 14)
                }
                Text(title)
                    .font(.system(size: 14.5, weight: .semibold))
                    .foregroundStyle(.primary)
                    .lineLimit(1)
                Spacer(minLength: 0)
                if let trailing { trailing }
            }
            content()
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .skyMSCard()
    }
}

struct FormRow<Content: View>: View {
    let label: String
    var help: String? = nil
    let content: () -> Content
    init(_ label: String, help: String? = nil, @ViewBuilder content: @escaping () -> Content) {
        self.label = label; self.help = help; self.content = content
    }
    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            VStack(alignment: .trailing, spacing: 2) {
                Text(label).multilineTextAlignment(.trailing).fixedSize(horizontal: false, vertical: true)
                if let h = help, !h.isEmpty {
                    Text(h).font(.caption).foregroundColor(.secondary).multilineTextAlignment(.trailing).fixedSize(horizontal: false, vertical: true)
                }
            }.frame(width: 220, alignment: .trailing)
            content()
            Spacer(minLength: 0)
        }
    }
}

struct PickerRow: View {
    let label: String
    var help: String? = nil
    @Binding var selection: String
    var options: [(String, String)]
    var width: CGFloat = 380
    var onChange: ((String) -> Void)? = nil
    var body: some View {
        FormRow(label, help: help) {
            Picker("", selection: $selection) {
                ForEach(options, id: \.0) { Text($0.1).tag($0.0) }
            }
            .labelsHidden().frame(maxWidth: width, alignment: .leading)
            .onChange(of: selection) { _, v in onChange?(v) }
        }
    }
}

struct TextRow: View {
    let label: String
    var help: String? = nil
    @Binding var value: String
    var placeholder: String = ""
    var width: CGFloat = 380
    var body: some View {
        FormRow(label, help: help) {
            TextField(placeholder, text: $value).textFieldStyle(SkyMSFieldStyle()).frame(width: width)
        }
    }
}

struct ActionRow<Content: View>: View {
    let content: () -> Content
    init(@ViewBuilder content: @escaping () -> Content) { self.content = content }
    var body: some View {
        HStack(spacing: 10) { Spacer().frame(width: 220); content(); Spacer(minLength: 0) }
    }
}

func options(_ items: [String], noneValue: String = "", noneLabel: String = "不使用") -> [(String, String)] {
    var r: [(String, String)] = [(noneValue, noneLabel)]
    r += items.map { ($0, $0) }
    return r
}
