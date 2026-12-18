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
    @EnvironmentObject var store: ModelStore
    @State private var snapshot = EnvironmentSnapshot()
    @State private var loading = true
    @State private var installing = false
    @State private var installMessage = ""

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
                            status: installing ? "安装中" : (snapshot.runtimeReady ? "已就绪" : "不完整"),
                            ok: snapshot.runtimeReady,
                            detail: installing ? (installMessage.isEmpty ? "正在创建虚拟环境并安装 Python 依赖…" : installMessage) : snapshot.runtimeDetail,
                            folder: snapshot.runtimeReady ? WORKSPACE + "/resources/runtime" : nil,
                            extraButtonTitle: "安装 / 修复依赖",
                            extraButtonDisabled: installing,
                            extraAction: { installRuntime() }
                        )
                        if installing {
                            ProgressView().controlSize(.small)
                        } else if !installMessage.isEmpty {
                            Text(installMessage).font(.caption).foregroundColor(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }

                    SVCDependencySections()
                    RVCDependencySection()

                    SectionBox("组件发布页") {
                        VStack(alignment: .leading, spacing: 10) {
                            Text("CUDA 用户态与 PyTorch 适配包和 Sky CC「驱动组件」使用同一套发布仓库。这里只提供发布页入口，下载与安装请前往对应平台。")
                                .font(.callout)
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
                .padding(16)
            }
            .skyMSPageHeader(title: "环境依赖", sub: "运行环境 · SVC / RVC 训练与推理依赖 · 组件发布页", icon: "cpu") {
                if loading { ProgressView().controlSize(.small) }
                SkyMSRefreshButton(help: "刷新环境状态") { reload() }
                    .disabled(loading)
            }
        }
        .onAppear { reload() }
    }

    private func installRuntime() {
        if installing { return }
        installing = true
        installMessage = "正在创建虚拟环境并安装 Python 依赖，请保持网络连接…"
        DispatchQueue.global().async {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/bin/sh")
            p.arguments = [ROOT + "/install-runtime.sh"]
            var env = ProcessInfo.processInfo.environment
            env["SKYMS_WORKSPACE"] = WORKSPACE
            p.environment = env
            let pipe = Pipe()
            p.standardOutput = pipe
            p.standardError = pipe
            var ok = false
            var output = ""
            do {
                try p.run()
                let data = pipe.fileHandleForReading.readDataToEndOfFile()
                p.waitUntilExit()
                output = String(data: data, encoding: .utf8) ?? ""
                ok = p.terminationStatus == 0
            } catch {
                output = "启动安装脚本失败：\(error.localizedDescription)"
            }
            let tailLines = output.split(separator: "\n").suffix(6).joined(separator: "\n")
            DispatchQueue.main.async {
                installing = false
                installMessage = ok ? "运行依赖安装完成，可重新进入页面确认状态" : "安装未完成：\n" + (tailLines.isEmpty ? "请检查网络或环境后重试" : tailLines)
                reload()
            }
        }
    }

    private func reload() {
        loading = true
        store.loadSvcPretrain()
        store.loadSvcTrainPretrain()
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
        let rvcSite = WORKSPACE + "/resources/runtime/rvc-venv/lib/python3.13/site-packages"
        let msstOK = fm.fileExists(atPath: msstSite + "/transformers/__init__.py")
            && fm.fileExists(atPath: msstSite + "/librosa/__init__.py")
        let svcOK = fm.fileExists(atPath: svcSite + "/pymss/__init__.py")
            && fm.fileExists(atPath: svcSite + "/av/__init__.py")
        let rvcOK = fm.fileExists(atPath: rvcSite + "/transformers/__init__.py")
            && fm.fileExists(atPath: rvcSite + "/sounddevice.py")
        s.runtimeReady = msstOK && svcOK && rvcOK
        var parts: [String] = []
        parts.append(msstOK ? "msst-venv 已就绪" : "msst-venv 缺失")
        parts.append(svcOK ? "svc-venv 已就绪" : "svc-venv 缺失")
        parts.append(rvcOK ? "rvc-venv 已就绪" : "rvc-venv 缺失")
        s.runtimeDetail = parts.joined(separator: " · ")
        return s
    }
}

struct SVCDependencySections: View {
    @EnvironmentObject var store: ModelStore
    @EnvironmentObject var svcStore: SVCStore

    private let colStatus: CGFloat = 62
    private let colSize: CGFloat = 70
    private let colAction: CGFloat = 166

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if store.busy || !store.status.isEmpty {
                HStack(spacing: 8) {
                    if store.busy { ProgressView().controlSize(.small) }
                    Text(store.status)
                        .font(.caption)
                        .foregroundColor(store.statusIsError ? .red : .secondary)
                        .lineLimit(2)
                    Spacer(minLength: 0)
                }
                .padding(.horizontal, 4)
            }
            svcTrainPretrainSection
            svcRuntimePretrainSection
        }
    }

    private var svcTrainPretrainSection: some View {
        let installedCount = store.svcTrainPretrain.filter { ($0["installed"] as? Bool) == true }.count
        return SectionBox("SVC 训练底模 · 训练依赖（\(installedCount) / \(store.svcTrainPretrain.count)）") {
            Text("So-VITS 与扩散模型训练用的预训练底模（G_0.pth / D_0.pth / model_0.pt）；安装到 pre_trained_model，缺少时训练无法正常进行。")
                .font(.caption).foregroundColor(.secondary)
            if store.svcTrainPretrainLoading {
                HStack(spacing: 6) { ProgressView().controlSize(.small); Text("正在检查 SVC 训练底模…").font(.caption).foregroundColor(.secondary) }
                    .padding(.vertical, 4)
            }
            if !store.svcTrainPretrainWarning.isEmpty {
                Text(store.svcTrainPretrainWarning).font(.caption).foregroundColor(.orange)
            }
            if store.svcTrainPretrain.isEmpty && !store.svcTrainPretrainLoading {
                HStack(spacing: 8) {
                    Text("读取训练底模清单失败").font(.caption).foregroundColor(.secondary)
                    Button("重新检查") { store.loadSvcTrainPretrain() }
                }
            }
            if !store.svcTrainPretrain.isEmpty {
                HStack(spacing: 8) {
                    Text("训练底模 / 类别 · 说明").font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                    Text("状态").font(.caption).foregroundColor(.secondary).frame(width: colStatus, alignment: .leading)
                    Text("大小").font(.caption).foregroundColor(.secondary).frame(width: colSize, alignment: .leading)
                    Text("操作").font(.caption).foregroundColor(.secondary).frame(width: colAction, alignment: .leading)
                }.padding(.horizontal, 4)
                Divider()
                LazyVStack(alignment: .leading, spacing: 0) {
                    ForEach(Array(store.svcTrainPretrain.enumerated()), id: \.offset) { idx, item in
                        let id = item["id"] as? String ?? ""
                        let name = item["name"] as? String ?? ""
                        let cat = item["category_label"] as? String ?? ""
                        let desc = item["desc"] as? String ?? ""
                        let file = item["filename"] as? String ?? ""
                        let size = (item["size"] as? NSNumber)?.int64Value ?? 0
                        let installed = item["installed"] as? Bool ?? false
                        let path = item["path"] as? String ?? ""
                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 8) {
                                VStack(alignment: .leading, spacing: 2) {
                                    HStack(spacing: 6) {
                                        Text(name).font(.callout.weight(.medium)).lineLimit(1)
                                        Text(cat).font(.caption.weight(.medium))
                                            .padding(.horizontal, 5).padding(.vertical, 1)
                                            .background(Color.teal.opacity(0.18), in: Capsule())
                                            .foregroundStyle(.secondary)
                                    }
                                    Text(desc).font(.caption).foregroundColor(.secondary).lineLimit(1).truncationMode(.tail)
                                        .help(desc)
                                    Text(file).font(.caption).foregroundColor(.secondary.opacity(0.8)).lineLimit(1).truncationMode(.middle)
                                }.frame(maxWidth: .infinity, alignment: .leading)
                                Text(installed ? "已安装" : "未安装")
                                    .font(.subheadline)
                                    .foregroundColor(installed ? .green : .orange)
                                    .frame(width: colStatus, alignment: .leading)
                                Text(bytesText(size)).font(.subheadline).foregroundColor(.secondary)
                                    .frame(width: colSize, alignment: .leading)
                                HStack(spacing: 4) {
                                    if !installed {
                                        Button("下载") { downloadSvcTrainPretrain(id, name: name) }.disabled(store.busy)
                                    } else {
                                        Button("访达") { reveal(path) }
                                    }
                                }
                                .font(.subheadline).controlSize(.small)
                                .frame(width: colAction, alignment: .leading)
                            }
                            if store.downloadName == "trainpretrain:" + id && store.busy {
                                HStack(spacing: 6) {
                                    ProgressView(value: min(100, max(0, store.downloadPct)), total: 100).frame(width: 220)
                                    Text(store.downloadLabel.isEmpty ? String(format: "%.0f%%", store.downloadPct) : store.downloadLabel)
                                        .font(.caption).foregroundColor(.secondary).lineLimit(1)
                                }
                            }
                        }
                        .padding(.vertical, 5).padding(.horizontal, 4)
                        if idx < store.svcTrainPretrain.count - 1 { Divider() }
                    }
                }
            }
        }
    }

    private var svcRuntimePretrainSection: some View {
        let installedCount = store.svcPretrain.filter { ($0["installed"] as? Bool) == true }.count
        return SectionBox("SVC 运行组件 · 推理依赖（\(installedCount) / \(store.svcPretrain.count)）") {
            Text("推理运行所需的编码器、F0 预测器与声码器；缺少时歌声转换无法正常运行。已有文件会自动识别。")
                .font(.caption).foregroundColor(.secondary)
            if store.svcPretrainLoading {
                HStack(spacing: 6) { ProgressView().controlSize(.small); Text("正在检查 SVC 运行组件…").font(.caption).foregroundColor(.secondary) }
                    .padding(.vertical, 4)
            }
            if !store.svcPretrainWarning.isEmpty {
                Text(store.svcPretrainWarning).font(.caption).foregroundColor(.orange)
            }
            if store.svcPretrain.isEmpty && !store.svcPretrainLoading {
                HStack(spacing: 8) {
                    Text("读取运行组件清单失败").font(.caption).foregroundColor(.secondary)
                    Button("重新检查") { store.loadSvcPretrain() }
                }
            }
            if !store.svcPretrain.isEmpty {
                HStack(spacing: 8) {
                    Text("运行组件 / 类别 · 说明").font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                    Text("状态").font(.caption).foregroundColor(.secondary).frame(width: colStatus, alignment: .leading)
                    Text("大小").font(.caption).foregroundColor(.secondary).frame(width: colSize, alignment: .leading)
                    Text("操作").font(.caption).foregroundColor(.secondary).frame(width: colAction, alignment: .leading)
                }.padding(.horizontal, 4)
                Divider()
                LazyVStack(alignment: .leading, spacing: 0) {
                    ForEach(Array(store.svcPretrain.enumerated()), id: \.offset) { idx, item in
                        let id = item["id"] as? String ?? ""
                        let name = item["name"] as? String ?? ""
                        let cat = item["category_label"] as? String ?? ""
                        let desc = item["desc"] as? String ?? ""
                        let file = item["filename"] as? String ?? ""
                        let size = (item["size"] as? NSNumber)?.int64Value ?? 0
                        let installed = item["installed"] as? Bool ?? false
                        let path = item["path"] as? String ?? ""
                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 8) {
                                VStack(alignment: .leading, spacing: 2) {
                                    HStack(spacing: 6) {
                                        Text(name).font(.callout.weight(.medium)).lineLimit(1)
                                        if item["required"] as? Bool == true {
                                            Text("必装").font(.caption.weight(.semibold))
                                                .padding(.horizontal, 5).padding(.vertical, 1)
                                                .background(Color.orange.opacity(0.22), in: Capsule())
                                                .foregroundStyle(.orange)
                                        }
                                        Text(cat).font(.caption.weight(.medium))
                                            .padding(.horizontal, 5).padding(.vertical, 1)
                                            .background(Color.accentColor.opacity(0.14), in: Capsule())
                                            .foregroundStyle(.secondary)
                                    }
                                    Text(desc).font(.caption).foregroundColor(.secondary).lineLimit(1).truncationMode(.tail)
                                        .help(desc)
                                    Text(file).font(.caption).foregroundColor(.secondary.opacity(0.8)).lineLimit(1).truncationMode(.middle)
                                }.frame(maxWidth: .infinity, alignment: .leading)
                                Text(installed ? "已安装" : "未安装")
                                    .font(.subheadline)
                                    .foregroundColor(installed ? .green : .orange)
                                    .frame(width: colStatus, alignment: .leading)
                                Text(bytesText(size)).font(.subheadline).foregroundColor(.secondary)
                                    .frame(width: colSize, alignment: .leading)
                                HStack(spacing: 4) {
                                    if !installed {
                                        Button("下载") { downloadSvcPretrain(id, name: name) }.disabled(store.busy)
                                    } else {
                                        Button("访达") { reveal(path) }
                                    }
                                }
                                .font(.subheadline).controlSize(.small)
                                .frame(width: colAction, alignment: .leading)
                            }
                            if store.downloadName == "pretrain:" + id && store.busy {
                                HStack(spacing: 6) {
                                    ProgressView(value: min(100, max(0, store.downloadPct)), total: 100).frame(width: 220)
                                    Text(store.downloadLabel.isEmpty ? String(format: "%.0f%%", store.downloadPct) : store.downloadLabel)
                                        .font(.caption).foregroundColor(.secondary).lineLimit(1)
                                }
                            }
                        }
                        .padding(.vertical, 5).padding(.horizontal, 4)
                        if idx < store.svcPretrain.count - 1 { Divider() }
                    }
                }
            }
        }
    }

    private func bytesText(_ n: Int64) -> String {
        if n <= 0 { return "—" }
        return ByteCountFormatter.string(fromByteCount: n, countStyle: .file)
    }

    private func reveal(_ path: String) {
        let p = path.trimmingCharacters(in: .whitespaces)
        guard !p.isEmpty else { return }
        if FileManager.default.fileExists(atPath: p) {
            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: p)])
        } else {
            let dir = (p as NSString).deletingLastPathComponent
            if FileManager.default.fileExists(atPath: dir) { NSWorkspace.shared.open(URL(fileURLWithPath: dir)) }
        }
    }

    private func downloadSvcPretrain(_ id: String, name: String) {
        store.busy = true; store.status = "正在下载 SVC 运行组件 \(name)…"; store.statusIsError = false
        store.downloadName = "pretrain:" + id; store.downloadPct = 0; store.downloadLabel = "准备下载…"
        ModelTool.run("svc_pretrain_download", ["id": id], onProgress: { pct, label in
            store.downloadPct = pct; store.downloadLabel = label
        }) { obj, err in
            store.busy = false; store.downloadName = ""; store.downloadPct = 0; store.downloadLabel = ""
            if let o = obj, err.isEmpty {
                store.report(o["message"] as? String ?? "下载完成", ok: true)
                store.loadSvcPretrain()
                svcStore.loaded = false
            } else {
                store.report("下载失败：\(err)", ok: false)
            }
        }
    }

    private func downloadSvcTrainPretrain(_ id: String, name: String) {
        store.busy = true; store.status = "正在下载 SVC 训练底模 \(name)…"; store.statusIsError = false
        store.downloadName = "trainpretrain:" + id; store.downloadPct = 0; store.downloadLabel = "准备下载…"
        ModelTool.run("svc_train_pretrain_download", ["id": id], onProgress: { pct, label in
            store.downloadPct = pct; store.downloadLabel = label
        }) { obj, err in
            store.busy = false; store.downloadName = ""; store.downloadPct = 0; store.downloadLabel = ""
            if let o = obj, err.isEmpty {
                store.report(o["message"] as? String ?? "下载完成", ok: true)
                store.loadSvcTrainPretrain()
                svcStore.loaded = false
            } else {
                store.report("下载失败：\(err)", ok: false)
            }
        }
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
    var extraButtonTitle: String? = nil
    var extraButtonDisabled: Bool = false
    var extraAction: (() -> Void)? = nil

    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            Circle()
                .fill(ok ? Color.green : Color.orange)
                .frame(width: 8, height: 8)
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 8) {
                    Text(title).font(.body.weight(.semibold))
                    Text(status)
                        .font(.caption.weight(.medium))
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
            if let t = extraButtonTitle, let act = extraAction {
                Button(t) { act() }
                    .disabled(extraButtonDisabled)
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
                .font(.callout.weight(.semibold))
                .frame(width: 60, alignment: .leading)
            Text(repo)
                .font(.system(.callout, design: .monospaced))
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

struct RVCDependencySection: View {
    @EnvironmentObject var store: ModelStore
    private let colStatus: CGFloat = 62
    private let colSize: CGFloat = 70

    var body: some View {
        let installed = store.rvcAssets.filter { ($0["installed"] as? Bool) == true }.count
        return SectionBox("RVC 推理底模 · 实时变声依赖（\(installed) / \(store.rvcAssets.count)）", icon: "waveform.badge.mic") {
            Text("RVC 的 hubert_base 与 rmvpe 底模不打进 App；首次使用离线转换或实时变声前，在这里从云端下载到 ~/SkyMS/resources/models/RVC/pretrain。")
                .font(.caption).foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 8) {
                Text("底模").font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                Text("状态").font(.caption).foregroundColor(.secondary).frame(width: colStatus, alignment: .leading)
                Text("大小").font(.caption).foregroundColor(.secondary).frame(width: colSize, alignment: .leading)
                Text("操作").font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                Button("重新检查") { store.loadRVCAssets() }.disabled(store.rvcAssetsLoading)
            }.padding(.horizontal, 4)
            Divider()
            if store.rvcAssets.isEmpty {
                HStack(spacing: 8) {
                    if store.rvcAssetsLoading { ProgressView().controlSize(.small) }
                    Text(store.rvcAssetsLoading ? "正在检查 RVC 底模…" : "尚未读取底模清单")
                        .font(.caption).foregroundColor(.secondary)
                }
            }
            LazyVStack(alignment: .leading, spacing: 0) {
                ForEach(Array(store.rvcAssets.enumerated()), id: \.offset) { idx, item in
                    let id = item["id"] as? String ?? ""
                    let name = item["name"] as? String ?? ""
                    let desc = item["desc"] as? String ?? ""
                    let size = (item["size"] as? NSNumber)?.int64Value ?? 0
                    let ok = item["installed"] as? Bool ?? false
                    HStack(spacing: 8) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(name).font(.callout.weight(.medium))
                            Text(desc).font(.caption).foregroundColor(.secondary).lineLimit(1)
                        }.frame(maxWidth: .infinity, alignment: .leading)
                        Text(ok ? "已安装" : "缺失").font(.subheadline).foregroundColor(ok ? .green : .orange)
                            .frame(width: colStatus, alignment: .leading)
                        Text(rvcBytes(size)).font(.subheadline).foregroundColor(.secondary)
                            .frame(width: colSize, alignment: .leading)
                        if ok {
                            Text("已就绪").font(.caption).foregroundColor(.secondary)
                        } else if store.downloadName == "rvcasset:" + id && store.busy {
                            HStack(spacing: 6) {
                                ProgressView(value: min(100, max(0, store.downloadPct)), total: 100).frame(width: 120)
                                Text(store.downloadLabel.isEmpty ? "下载中…" : store.downloadLabel).font(.caption).foregroundColor(.secondary).lineLimit(1)
                            }
                        } else {
                            Button("从云端下载") { store.downloadRVCAsset(id) }.disabled(store.busy)
                        }
                    }
                    .padding(.vertical, 6).padding(.horizontal, 4)
                    if idx < store.rvcAssets.count - 1 { Divider() }
                }
            }
        }
        .onAppear { if store.rvcAssets.isEmpty && !store.rvcAssetsLoading { store.loadRVCAssets() } }
    }
}
