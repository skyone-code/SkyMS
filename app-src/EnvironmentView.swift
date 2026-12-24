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
    var torchDir = ""

    var runtimeReady = false
    var runtimeDetail = ""
}

struct EnvironmentView: View {
    @EnvironmentObject var store: ModelStore
    @State private var snapshot = EnvironmentSnapshot()
    @State private var loading = true
    @State private var installing = false
    @State private var installMessage = ""
    @State private var envTab = "base"
    @State private var showMirrorSheet = false

    private let githubReleases = "https://github.com/skyone-code/nvidia-macos-driver-LAPQC71/releases"
    private let giteeReleases = "https://gitee.com/skyone021396/nvidia-macos-driver-LAPQC71/releases"
    private let pythonDownloads = "https://www.python.org/downloads/"

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            SkySegmentedTabs(selection: $envTab, items: [
                SkySegmentedTabItem("base", "基础运行环境", icon: "cpu"),
                SkySegmentedTabItem("svc", "So-VITS-SVC 依赖", icon: "music.mic"),
                SkySegmentedTabItem("rvc", "RVC 依赖", icon: "waveform.badge.mic"),
                SkySegmentedTabItem("tela", "Tela / H3", icon: "film")
            ])
            .frame(maxWidth: 580, alignment: .leading)
            .padding(.horizontal, 20).padding(.top, 8)

            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 10) {
                        if envTab == "base" {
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
                                    title: "PyTorch（sm_75）",
                                    subtitle: snapshot.torchReady && !snapshot.torchDir.isEmpty
                                        ? "安装目录：\(snapshot.torchDir)"
                                        : "安装目录：Python 3.13 site-packages",
                                    status: snapshot.torchReady ? "已安装" : "未检测到",
                                    ok: snapshot.torchReady,
                                    detail: snapshot.torchReady ? snapshot.torchVersion : "未找到 torch 适配运行时",
                                    folder: snapshot.torchReady && !snapshot.torchDir.isEmpty ? snapshot.torchDir : nil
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

                            SectionBox("下载源与镜像") {
                                VStack(alignment: .leading, spacing: 8) {
                                    Text("所有必装依赖按「自定义源 → 官方直链 → 固定镜像 → 配置的 HF / GitHub 镜像」自动回退；公共代理不保证长期可用，可在这里修改，配置保存在 ~/SkyMS/config/mirrors.json。")
                                        .font(.caption)
                                        .foregroundColor(.secondary)
                                        .fixedSize(horizontal: false, vertical: true)
                                    Button("编辑镜像设置…") { showMirrorSheet = true }
                                }
                            }
                        } else if envTab == "svc" {
                            SVCDependencySections()
                        } else if envTab == "rvc" {
                            RVCDependencySection().id("env_rvc")
                            RVCTrainingDependencySection().id("env_rvc_train")
                        } else {
                            TelaDependencySection().id("env_tela_runtime")
                            TelaModelDependencySection().id("env_tela_models")
                        }
                    }
                    .padding(16)
                }
                .onAppear {
                    let target = ProcessInfo.processInfo.environment["SKYMS_ENV_SCROLL"] ?? ""
                    if !target.isEmpty {
                        DispatchQueue.main.asyncAfter(deadline: .now() + 1.6) {
                            proxy.scrollTo(target, anchor: .top)
                        }
                    }
                }
            }
        }
        .skyMSPageHeader(title: "环境依赖", sub: "基础运行环境 · So-VITS-SVC / RVC / Tela 推理依赖", icon: "cpu") {
            if loading { ProgressView().controlSize(.small) }
            SkyMSRefreshButton(help: "刷新环境状态") { reload() }
                .disabled(loading)
        }
        .sheet(isPresented: $showMirrorSheet) {
            MirrorSettingsSheet()
        }
        .onAppear {
            if let t = ProcessInfo.processInfo.environment["SKYMS_ENV_TAB"], ["base", "svc", "rvc", "tela"].contains(t) {
                envTab = t
            } else if let target = ProcessInfo.processInfo.environment["SKYMS_ENV_SCROLL"], !target.isEmpty {
                if target.contains("rvc") { envTab = "rvc" }
                else if target.contains("tela") { envTab = "tela" }
            }
            reload()
        }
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
        store.loadTelaDeps()
        store.loadRVCAssets()
        store.loadRVCTrainPretrain(force: true)
        store.loadTelaAssets()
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

    private static func torchSitePackages() -> String? {
        let fm = FileManager.default
        var candidates: [String] = []
        if let py = PythonRuntime.findPython313() {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: py)
            p.arguments = ["-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"]
            let pipe = Pipe(); p.standardOutput = pipe; p.standardError = pipe
            if (try? p.run()) != nil {
                p.waitUntilExit()
                let data = pipe.fileHandleForReading.readDataToEndOfFile()
                let path = (String(data: data, encoding: .utf8) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                if !path.isEmpty { candidates.append(path) }
            }
        }
        candidates.append(contentsOf: [
            "/Library/Frameworks/Python.framework/Versions/3.13/lib/python3.13/site-packages",
            "/usr/local/lib/python3.13/site-packages",
            "/opt/homebrew/lib/python3.13/site-packages"
        ])
        for path in candidates {
            if fm.fileExists(atPath: path + "/cuda_torch_runtime/env.sh"),
               fm.fileExists(atPath: path + "/torch/__init__.py") {
                return path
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

        if let site = torchSitePackages() {
            s.torchReady = true
            s.torchDir = site + "/torch"
            let ver = readVersionLine(site + "/cuda_torch_runtime/VERSION", key: "version") ?? "未知"
            let torch = readVersionLine(site + "/cuda_torch_runtime/VERSION", key: "torch") ?? ""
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
        return SectionBox("So-VITS-SVC 训练底模 · 训练依赖（\(installedCount) / \(store.svcTrainPretrain.count)）") {
            Text("So-VITS-SVC 与扩散模型训练用的预训练底模（G_0.pth / D_0.pth / model_0.pt）；默认 vec768l12 底模为必装，其余按所选编码器/扩散训练按需下载。")
                .font(.caption).foregroundColor(.secondary)
            if store.svcTrainPretrainLoading {
                HStack(spacing: 6) { ProgressView().controlSize(.small); Text("正在检查 So-VITS-SVC 训练底模…").font(.caption).foregroundColor(.secondary) }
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
                                        if item["required"] as? Bool == true { RequiredBadge() }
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
        let requiredItems = store.svcPretrain.filter { ($0["required"] as? Bool) == true }
        let reqInstalled = requiredItems.filter { ($0["installed"] as? Bool) == true }.count
        let reqTotal = requiredItems.count
        return SectionBox("So-VITS-SVC 运行组件 · 推理依赖（必装 \(reqInstalled) / \(reqTotal) · 全部 \(installedCount) / \(store.svcPretrain.count)）") {
            Text("默认流程只需 ContentVec 编码器与 RMVPE F0 预测器。其余为按需项：模型编码器为 hubertsoft / whisper-ppg 等时下载对应编码器，F0 选择 fcpe 时下载 FCPE，开启 NSF_HIFIGAN 增强时再下载声码器。已有文件会自动识别。")
                .font(.caption).foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if reqTotal > 0 {
                HStack(spacing: 8) {
                    Image(systemName: reqInstalled >= reqTotal ? "checkmark.seal.fill" : "exclamationmark.triangle.fill")
                        .foregroundStyle(reqInstalled >= reqTotal ? .green : .orange)
                    Text(reqInstalled >= reqTotal ? "So-VITS-SVC 必装运行组件已就绪" : "So-VITS-SVC 必装运行组件缺失 \(reqTotal - reqInstalled) 项，默认流程无法转换")
                        .font(.caption).foregroundColor(reqInstalled >= reqTotal ? .secondary : .orange)
                    Spacer(minLength: 0)
                }
                .padding(.vertical, 2)
            }
            if store.svcPretrainLoading {
                HStack(spacing: 6) { ProgressView().controlSize(.small); Text("正在检查 So-VITS-SVC 运行组件…").font(.caption).foregroundColor(.secondary) }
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
                                        if item["required"] as? Bool == true { RequiredBadge() }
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
        store.busy = true; store.status = "正在下载 So-VITS-SVC 运行组件 \(name)…"; store.statusIsError = false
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
        store.busy = true; store.status = "正在下载 So-VITS-SVC 训练底模 \(name)…"; store.statusIsError = false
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
                            HStack(spacing: 6) {
                                Text(name).font(.callout.weight(.medium))
                                if item["required"] as? Bool == true { RequiredBadge() }
                            }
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


struct RVCTrainingDependencySection: View {
    @EnvironmentObject var store: ModelStore
    private let colStatus: CGFloat = 62
    private let colSize: CGFloat = 70

    var body: some View {
        let installed = store.rvcTrainPretrain.filter { ($0["installed"] as? Bool) == true }.count
        return SectionBox("RVC 训练底模 · 训练依赖（\(installed) / \(store.rvcTrainPretrain.count)）", icon: "brain.head.profile") {
            Text("RVC 训练的预训练底模（v2 带音高 G/D 权重）与 mute 静音样本不打进 App；首次训练前从云端下载到 ~/SkyMS/resources/models/RVC/pretrain 与 output/conversion/training/rvc/mute。")
                .font(.caption).foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 8) {
                Text("训练底模").font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                Text("状态").font(.caption).foregroundColor(.secondary).frame(width: colStatus, alignment: .leading)
                Text("大小").font(.caption).foregroundColor(.secondary).frame(width: colSize, alignment: .leading)
                Text("操作").font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                Button("重新检查") { store.loadRVCTrainPretrain(force: true) }.disabled(store.rvcTrainPretrainLoading)
            }.padding(.horizontal, 4)
            Divider()
            if store.rvcTrainPretrain.isEmpty {
                HStack(spacing: 8) {
                    if store.rvcTrainPretrainLoading { ProgressView().controlSize(.small) }
                    Text(store.rvcTrainPretrainLoading ? "正在检查 RVC 训练底模…" : "尚未读取 RVC 训练底模清单")
                        .font(.caption).foregroundColor(.secondary)
                }
            }
            LazyVStack(alignment: .leading, spacing: 0) {
                ForEach(Array(store.rvcTrainPretrain.enumerated()), id: \.offset) { idx, item in
                    let id = item["id"] as? String ?? ""
                    let name = item["name"] as? String ?? ""
                    let desc = item["desc"] as? String ?? ""
                    let file = item["filename"] as? String ?? ""
                    let size = (item["size"] as? NSNumber)?.int64Value ?? 0
                    let ok = item["installed"] as? Bool ?? false
                    HStack(spacing: 8) {
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 6) {
                                Text(name).font(.callout.weight(.medium)).lineLimit(1)
                                if item["required"] as? Bool == true { RequiredBadge() }
                            }
                            Text(desc).font(.caption).foregroundColor(.secondary).lineLimit(1)
                            Text(file).font(.caption2).foregroundColor(.secondary.opacity(0.8)).lineLimit(1).truncationMode(.middle)
                        }.frame(maxWidth: .infinity, alignment: .leading)
                        Text(ok ? "已安装" : "缺失").font(.subheadline).foregroundColor(ok ? .green : .orange)
                            .frame(width: colStatus, alignment: .leading)
                        Text(rvcBytes(size)).font(.subheadline).foregroundColor(.secondary)
                            .frame(width: colSize, alignment: .leading)
                        if ok {
                            Text("已就绪").font(.caption).foregroundColor(.secondary)
                        } else if store.downloadName == "rvctrain:" + id && store.busy {
                            HStack(spacing: 6) {
                                ProgressView(value: min(100, max(0, store.downloadPct)), total: 100).frame(width: 120)
                                Text(store.downloadLabel.isEmpty ? "下载中…" : store.downloadLabel).font(.caption).foregroundColor(.secondary).lineLimit(1)
                            }
                        } else {
                            Button("从云端下载") { store.downloadRVCTrainPretrain(id) }.disabled(store.busy)
                        }
                    }
                    .padding(.vertical, 6).padding(.horizontal, 4)
                    if idx < store.rvcTrainPretrain.count - 1 { Divider() }
                }
            }
        }
        .onAppear { if store.rvcTrainPretrain.isEmpty && !store.rvcTrainPretrainLoading { store.loadRVCTrainPretrain() } }
    }
}


struct TelaDependencySection: View {
    @EnvironmentObject var store: ModelStore
    private let colStatus: CGFloat = 62
    private let colSize: CGFloat = 74

    var body: some View {
        let installed = store.telaDeps.filter { ($0["installed"] as? Bool) == true }.count
        return SectionBox("Tela 运行时 · H3 视频引擎依赖（\(installed) / \(store.telaDeps.count)）", icon: "film") {
            Text("App 只内置轻量 Tela 桥接脚本；Tela macOS 可执行文件（约 66 MB）与 ffmpeg / ffprobe 不打进 App、不进 DMG，首次使用前在此从云端下载到 ~/SkyMS/resources/runtime/tela。H3 必装模型在下方「H3 视频运行模型」下载；可选量化底座、加速 LoRA/Adapter、RelayVSR / SeedVR2 超分与潜空间二采放大器请到「模型管理 → H3 视频」。")
                .font(.caption).foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 8) {
                Text("组件").font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                Text("状态").font(.caption).foregroundColor(.secondary).frame(width: colStatus, alignment: .leading)
                Text("大小").font(.caption).foregroundColor(.secondary).frame(width: colSize, alignment: .leading)
                Text("操作").font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                Button("导入运行时包…") {
                    if let p = pickFile(types: ["gz", "tgz"], startDir: ROOT + "/app-src") { store.importTelaRuntime(p) }
                }.disabled(store.busy)
                Button("重新检查") { store.loadTelaDeps() }.disabled(store.telaDepsLoading)
            }.padding(.horizontal, 4)
            Divider()
            if store.telaDeps.isEmpty {
                HStack(spacing: 8) {
                    if store.telaDepsLoading { ProgressView().controlSize(.small) }
                    Text(store.telaDepsLoading ? "正在检查 Tela 运行时…" : "尚未读取 Tela 运行时清单")
                        .font(.caption).foregroundColor(.secondary)
                }
            }
            LazyVStack(alignment: .leading, spacing: 0) {
                ForEach(Array(store.telaDeps.enumerated()), id: \.offset) { idx, item in
                    let id = item["id"] as? String ?? ""
                    let name = item["name"] as? String ?? ""
                    let desc = item["desc"] as? String ?? ""
                    let size = (item["size"] as? NSNumber)?.int64Value ?? 0
                    let ok = item["installed"] as? Bool ?? false
                    let version = item["version"] as? String ?? ""
                    HStack(spacing: 8) {
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 6) {
                                Text(name).font(.callout.weight(.medium))
                                if item["required"] as? Bool == true { RequiredBadge() }
                            }
                            Text(desc).font(.caption).foregroundColor(.secondary).lineLimit(1)
                            if !version.isEmpty {
                                Text(version).font(.caption2).foregroundColor(.secondary).lineLimit(1)
                            }
                        }.frame(maxWidth: .infinity, alignment: .leading)
                        Text(ok ? "已安装" : "缺失").font(.subheadline).foregroundColor(ok ? .green : .orange)
                            .frame(width: colStatus, alignment: .leading)
                        Text(rvcBytes(size)).font(.subheadline).foregroundColor(.secondary)
                            .frame(width: colSize, alignment: .leading)
                        if ok {
                            Text("已就绪").font(.caption).foregroundColor(.secondary)
                        } else if store.downloadName == "teladep:" + id && store.busy {
                            HStack(spacing: 6) {
                                ProgressView(value: min(100, max(0, store.downloadPct)), total: 100).frame(width: 120)
                                Text(store.downloadLabel.isEmpty ? "下载中…" : store.downloadLabel).font(.caption).foregroundColor(.secondary).lineLimit(1)
                            }
                        } else {
                            Button(id == "tela" ? "从云端下载" : "从云端下载") { store.downloadTelaDep(id) }.disabled(store.busy)
                        }
                    }
                    .padding(.vertical, 6).padding(.horizontal, 4)
                    if idx < store.telaDeps.count - 1 { Divider() }
                }
            }
            if store.downloadName.hasPrefix("teladep:") && store.busy {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.small)
                    Text(store.downloadLabel.isEmpty ? "正在下载 Tela 依赖…" : store.downloadLabel).font(.caption).foregroundColor(.secondary)
                }
            }
        }
        .onAppear { if store.telaDeps.isEmpty && !store.telaDepsLoading { store.loadTelaDeps() } }
    }
}

struct TelaModelDependencySection: View {
    @EnvironmentObject var store: ModelStore
    private let colStatus: CGFloat = 62
    private let colSize: CGFloat = 74

    var body: some View {
        let req = store.telaAssets.filter { ($0["required"] as? Bool) == true }
        let installed = req.filter { ($0["installed"] as? Bool) == true }.count
        return SectionBox("H3 视频运行模型 · 必装（\(installed) / \(req.count)）", icon: "film.stack") {
            Text("H3 视频生成的前置必装权重：FL2VA 主模型、Qwen3-VL 文本编码器、视频 VAE、音频 VAE（INT4 必装合计约 30 GB）。参考生视频/配音用的 Ref2VA 主模型与 ControlNet、LoRA 等在「模型管理 → H3 视频」按需下载。这些模型不打进 App，从云端下载到 ~/SkyMS/resources/models/Tela；缺必装项时无法开始生成。")
                .font(.caption).foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 8) {
                Text("必装模型").font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                Text("状态").font(.caption).foregroundColor(.secondary).frame(width: colStatus, alignment: .leading)
                Text("大小").font(.caption).foregroundColor(.secondary).frame(width: colSize, alignment: .leading)
                Text("操作").font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                Button("重新检查") { store.loadTelaAssets() }.disabled(store.telaAssetsLoading)
            }.padding(.horizontal, 4)
            Divider()
            if req.isEmpty {
                HStack(spacing: 8) {
                    if store.telaAssetsLoading { ProgressView().controlSize(.small) }
                    Text(store.telaAssetsLoading ? "正在检查 H3 必装模型…" : "尚未读取 H3 必装模型清单")
                        .font(.caption).foregroundColor(.secondary)
                }
            }
            LazyVStack(alignment: .leading, spacing: 0) {
                ForEach(Array(req.enumerated()), id: \.offset) { idx, item in
                    let id = item["id"] as? String ?? ""
                    let name = item["name"] as? String ?? ""
                    let desc = item["desc"] as? String ?? ""
                    let size = (item["size"] as? NSNumber)?.int64Value ?? 0
                    let ok = item["installed"] as? Bool ?? false
                    let partial = item["partial"] as? Int ?? 0
                    let filesTotal = item["files_total"] as? Int ?? 1
                    let path = item["path"] as? String ?? ""
                    HStack(spacing: 8) {
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 6) {
                                Text(name).font(.callout.weight(.medium))
                                RequiredBadge()
                            }
                            Text(desc).font(.caption).foregroundColor(.secondary).lineLimit(1)
                            if partial > 0 {
                                Text("已下载 \(partial) / \(filesTotal) 个文件").font(.caption2).foregroundColor(.orange)
                            }
                        }.frame(maxWidth: .infinity, alignment: .leading)
                        Text(ok ? "已安装" : (partial > 0 ? "部分" : "缺失")).font(.subheadline).foregroundColor(ok ? .green : .orange)
                            .frame(width: colStatus, alignment: .leading)
                        Text(rvcBytes(size)).font(.subheadline).foregroundColor(.secondary)
                            .frame(width: colSize, alignment: .leading)
                        if ok {
                            Button("访达") {
                                if FileManager.default.fileExists(atPath: path) {
                                    NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
                                }
                            }.controlSize(.small)
                        } else if store.downloadName == "telaasset:" + id && store.busy {
                            HStack(spacing: 6) {
                                ProgressView(value: min(100, max(0, store.downloadPct)), total: 100).frame(width: 130)
                                Text(store.downloadLabel.isEmpty ? "下载中…" : store.downloadLabel).font(.caption).foregroundColor(.secondary).lineLimit(1)
                            }
                        } else {
                            Button(partial > 0 ? "继续下载" : "从云端下载") { store.downloadTelaAsset(id) }.disabled(store.busy)
                        }
                    }
                    .padding(.vertical, 6).padding(.horizontal, 4)
                    if idx < req.count - 1 { Divider() }
                }
            }
            if store.downloadName.hasPrefix("telaasset:") && store.busy {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.small)
                    Text(store.downloadLabel.isEmpty ? "正在下载 H3 模型…" : store.downloadLabel).font(.caption).foregroundColor(.secondary)
                }
            }
        }
        .onAppear { if store.telaAssets.isEmpty && !store.telaAssetsLoading { store.loadTelaAssets() } }
    }
}


// MARK: - 下载镜像设置
struct MirrorSettingsSheet: View {
    @Environment(\.dismiss) private var dismiss
    @State private var githubText = ""
    @State private var hfText = ""
    @State private var fileText = "{}"
    @State private var loading = true
    @State private var saving = false
    @State private var message = ""
    @State private var isError = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("下载镜像设置").font(.title3.weight(.bold))
            Text("每行一个地址。GitHub 代理会拼在 GitHub 原地址前，也可使用包含 {url} 的模板；留空则只尝试官方直链与固定镜像。保存后立即生效。")
                .font(.caption).foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            Text("GitHub 加速代理 / 镜像模板").font(.caption.weight(.semibold))
            TextEditor(text: $githubText)
                .font(.system(.caption, design: .monospaced))
                .frame(height: 84)
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.secondary.opacity(0.25)))

            Text("HuggingFace 镜像前缀").font(.caption.weight(.semibold))
            TextEditor(text: $hfText)
                .font(.system(.caption, design: .monospaced))
                .frame(height: 56)
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.secondary.opacity(0.25)))

            Text("按文件自定义源（JSON，可留空）").font(.caption.weight(.semibold))
            Text("键为文件名或原始 URL，值为 URL 数组；这些源会优先尝试。例如 {\"medium.pt\": [\"https://你的镜像/medium.pt\"]}")
                .font(.caption2).foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            TextEditor(text: $fileText)
                .font(.system(.caption, design: .monospaced))
                .frame(height: 88)
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.secondary.opacity(0.25)))

            if loading {
                HStack(spacing: 6) { ProgressView().controlSize(.small); Text("正在读取配置…").font(.caption).foregroundColor(.secondary) }
            } else if !message.isEmpty {
                Text(message).font(.caption).foregroundColor(isError ? .orange : .green)
                    .fixedSize(horizontal: false, vertical: true)
            }

            HStack {
                Spacer()
                Button("取消") { dismiss() }
                Button("保存") { save() }
                    .disabled(loading || saving)
            }
        }
        .padding(18)
        .frame(width: 620, height: 520)
        .onAppear { load() }
    }

    private func lines(_ text: String) -> [String] {
        text.components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
    }

    private func load() {
        loading = true
        ModelTool.run("mirror_config_get", [:]) { obj, err in
            loading = false
            guard let cfg = obj?["config"] as? [String: Any] else {
                message = err.isEmpty ? "读取配置失败" : err
                isError = true
                return
            }
            githubText = ((cfg["github_proxies"] as? [String]) ?? []).joined(separator: "\n")
            hfText = ((cfg["hf_mirrors"] as? [String]) ?? []).joined(separator: "\n")
            if let fm = cfg["file_mirrors"] as? [String: Any],
               let d = try? JSONSerialization.data(withJSONObject: fm, options: [.prettyPrinted, .sortedKeys]),
               let str = String(data: d, encoding: .utf8) {
                fileText = str
            } else {
                fileText = "{}"
            }
        }
    }

    private func save() {
        var fileMirrors: [String: Any] = [:]
        let raw = fileText.trimmingCharacters(in: .whitespacesAndNewlines)
        if !raw.isEmpty {
            guard let d = raw.data(using: .utf8),
                  let obj = try? JSONSerialization.jsonObject(with: d),
                  let dict = obj as? [String: Any] else {
                message = "按文件自定义源不是有效的 JSON 对象"
                isError = true
                return
            }
            fileMirrors = dict
        }
        saving = true
        message = ""
        ModelTool.run("mirror_config_set", [
            "github_proxies": lines(githubText),
            "hf_mirrors": lines(hfText),
            "file_mirrors": fileMirrors
        ]) { obj, err in
            saving = false
            if let o = obj, err.isEmpty, (o["ok"] as? Bool) == true {
                message = "已保存，后续下载立即生效"
                isError = false
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { dismiss() }
            } else {
                message = err.isEmpty ? "保存失败" : err
                isError = true
            }
        }
    }
}
