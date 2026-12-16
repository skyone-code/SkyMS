import SwiftUI
import AppKit

struct EnvironmentSnapshot {
    var pythonReady = false
    var pythonVersion = ""
    var pythonPath = ""

    var cudaReady = false
    var cudaVersion = ""

    var torchReady = false
    var torchVersion = ""

    var runtimeReady = false
    var runtimeDetail = ""
}

struct EnvironmentView: View {
    @State private var snapshot = EnvironmentSnapshot()
    @State private var loading = true

    private let githubReleases = "https://github.com/skyone-code/nvidia-macos-driver-LAPQC71/releases"
    private let giteeReleases = "https://gitee.com/skyone021396/nvidia-macos-driver-LAPQC71/releases"
    private let pythonDownloads = "https://www.python.org/downloads/"

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    SectionBox("运行环境") {
                        EnvComponentRow(
                            title: "系统 Python 3.13",
                            subtitle: "Sky MS 推理运行时（仅支持 3.13.x）",
                            status: snapshot.pythonReady ? "已安装" : "未检测到",
                            ok: snapshot.pythonReady,
                            detail: snapshot.pythonReady
                                ? "\(snapshot.pythonVersion) · \(snapshot.pythonPath)"
                                : "未找到系统 Python 3.13",
                            actionTitle: snapshot.pythonReady ? nil : "官方下载页",
                            actionURL: snapshot.pythonReady ? nil : pythonDownloads
                        )
                        Divider()
                        EnvComponentRow(
                            title: "CUDA 用户态（NVK-CUDA sm_75）",
                            subtitle: "安装目录：/Library/SkyOneCode/cuda-sm75",
                            status: snapshot.cudaReady ? "已安装" : "未检测到",
                            ok: snapshot.cudaReady,
                            detail: snapshot.cudaReady ? "版本 \(snapshot.cudaVersion)" : "未找到 libcuda_nvk / VERSION",
                            folder: snapshot.cudaReady ? "/Library/SkyOneCode/cuda-sm75" : nil
                        )
                        Divider()
                        EnvComponentRow(
                            title: "PyTorch 适配包（sm_75）",
                            subtitle: "安装目录：/Library/SkyOneCode/pytorch-sm75",
                            status: snapshot.torchReady ? "已安装" : "未检测到",
                            ok: snapshot.torchReady,
                            detail: snapshot.torchReady ? snapshot.torchVersion : "未找到 torch 适配运行时",
                            folder: snapshot.torchReady ? "/Library/SkyOneCode/pytorch-sm75" : nil
                        )
                        Divider()
                        EnvComponentRow(
                            title: "Sky MS 运行依赖",
                            subtitle: "工作区：\(WORKSPACE)/resources/runtime",
                            status: snapshot.runtimeReady ? "已就绪" : "不完整",
                            ok: snapshot.runtimeReady,
                            detail: snapshot.runtimeDetail,
                            folder: snapshot.runtimeReady ? WORKSPACE + "/resources/runtime" : nil
                        )
                    }

                    SectionBox("组件发布页") {
                        VStack(alignment: .leading, spacing: 10) {
                            Text("CUDA 用户态与 PyTorch 适配包和 Sky CC「驱动组件」使用同一套发布仓库。这里只提供发布页入口，下载与安装请前往对应平台。")
                                .font(.system(size: 12))
                                .foregroundColor(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                            ReleaseLinkRow(
                                platform: "GitHub",
                                repo: "skyone-code/nvidia-macos-driver-LAPQC71",
                                url: githubReleases
                            )
                            ReleaseLinkRow(
                                platform: "Gitee",
                                repo: "skyone021396/nvidia-macos-driver-LAPQC71",
                                url: giteeReleases
                            )
                        }
                    }
                }
                .padding(.horizontal, 22)
                .padding(.top, 8)
                .padding(.bottom, 16)
            }
            .skyMSPageHeader(title: "环境", sub: "Sky MS 运行环境状态 · 组件发布页") {
                if loading { ProgressView().controlSize(.small) }
                Button("刷新") { reload() }
            }
        }
        .onAppear { reload() }
    }

    private func reload() {
        loading = true
        DispatchQueue.global().async {
            let next = Self.detect()
            DispatchQueue.main.async {
                snapshot = next
                loading = false
            }
        }
    }

    private static func readVersionLine(_ path: String, key: String) -> String? {
        guard let text = try? String(contentsOfFile: path, encoding: .utf8) else { return nil }
        for line in text.components(separatedBy: .newlines) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.lowercased().hasPrefix(key.lowercased() + ":") {
                return trimmed.dropFirst(key.count + 1).trimmingCharacters(in: .whitespaces)
            }
        }
        return nil
    }

    private static func detect() -> EnvironmentSnapshot {
        var s = EnvironmentSnapshot()
        let fm = FileManager.default

        if let py = PythonRuntime.findPython313() {
            s.pythonReady = true
            s.pythonPath = py
            let p = Process()
            p.executableURL = URL(fileURLWithPath: py)
            p.arguments = ["-V"]
            let pipe = Pipe(); p.standardOutput = pipe; p.standardError = pipe
            if (try? p.run()) != nil {
                p.waitUntilExit()
                let data = pipe.fileHandleForReading.readDataToEndOfFile()
                let text = (String(data: data, encoding: .utf8) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                s.pythonVersion = text.isEmpty ? "Python 3.13" : text
            }
        }

        let cudaDir = "/Library/SkyOneCode/cuda-sm75"
        if fm.fileExists(atPath: cudaDir + "/lib/libcuda_nvk.dylib"),
           fm.fileExists(atPath: cudaDir + "/VERSION") {
            s.cudaReady = true
            let ver = readVersionLine(cudaDir + "/VERSION", key: "version") ?? "未知"
            s.cudaVersion = ver + " · NVK-CUDA sm_75"
        }

        let torchDir = "/Library/SkyOneCode/pytorch-sm75"
        if fm.fileExists(atPath: torchDir + "/env.sh"),
           fm.fileExists(atPath: torchDir + "/pytorch/torch/__init__.py") {
            s.torchReady = true
            let ver = readVersionLine(torchDir + "/VERSION", key: "version") ?? "未知"
            let torch = readVersionLine(torchDir + "/VERSION", key: "torch") ?? ""
            s.torchVersion = torch.isEmpty ? "版本 \(ver)" : "版本 \(ver) · torch \(torch)"
        }

        let msstSite = WORKSPACE + "/resources/runtime/msst-venv/lib/python3.13/site-packages"
        let svcSite = WORKSPACE + "/resources/runtime/svc-venv/lib/python3.13/site-packages"
        let msstOK = fm.fileExists(atPath: msstSite)
        let svcOK = fm.fileExists(atPath: svcSite)
        s.runtimeReady = msstOK && svcOK
        var parts: [String] = []
        parts.append(msstOK ? "msst-venv 已就绪" : "msst-venv 缺失")
        parts.append(svcOK ? "svc-venv 已就绪" : "svc-venv 缺失")
        s.runtimeDetail = parts.joined(separator: " · ")
        return s
    }
}

struct EnvComponentRow: View {
    let title: String
    let subtitle: String
    let status: String
    let ok: Bool
    let detail: String
    var folder: String? = nil
    var actionTitle: String? = nil
    var actionURL: String? = nil

    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            Circle()
                .fill(ok ? Color.green : Color.orange)
                .frame(width: 8, height: 8)
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 8) {
                    Text(title).font(.system(size: 13, weight: .semibold))
                    Text(status)
                        .font(.system(size: 10, weight: .medium))
                        .foregroundColor(ok ? .green : .orange)
                        .padding(.horizontal, 6).padding(.vertical, 2)
                        .background(Capsule().fill((ok ? Color.green : Color.orange).opacity(0.12)))
                }
                Text(subtitle).font(.caption).foregroundColor(.secondary)
                    .textSelection(.enabled)
                if !detail.isEmpty {
                    Text(detail).font(.caption).foregroundColor(.secondary)
                        .lineLimit(2)
                        .textSelection(.enabled)
                }
            }
            Spacer(minLength: 12)
            if let t = actionTitle, let u = actionURL, let url = URL(string: u) {
                Button(t) { NSWorkspace.shared.open(url) }
            }
            if let folder = folder {
                OpenPathButton(path: folder, title: "在访达打开")
            }
        }
        .padding(.vertical, 2)
    }
}

struct ReleaseLinkRow: View {
    let platform: String
    let repo: String
    let url: String

    var body: some View {
        HStack(spacing: 12) {
            Text(platform)
                .font(.system(size: 12, weight: .semibold))
                .frame(width: 60, alignment: .leading)
            Text(repo)
                .font(.system(size: 12, design: .monospaced))
                .foregroundColor(.secondary)
                .textSelection(.enabled)
            Spacer()
            Button("打开发布页") {
                if let u = URL(string: url) { NSWorkspace.shared.open(u) }
            }
        }
        .padding(.horizontal, 12).padding(.vertical, 10)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color(nsColor: .controlBackgroundColor)))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.gray.opacity(0.18), lineWidth: 1))
    }
}