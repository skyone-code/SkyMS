import CryptoKit
import Foundation

enum RepairBar {
    /// 只更新标题/详情，不改动进度条形态
    case keep
    case indeterminate
    case value(Double)
}

struct RepairError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

/// 环境页「一键修复环境」的统一执行器：
/// Python 3.13.17 → CUDA 用户态 → cuda-torch 2.16.0 → torchaudio 源码包 + pip wheelhouse（离线安装）。
/// 所有需要管理员权限的安装先完成下载和解压，再合并到一次管理员授权里顺序执行；
/// 进度条按真实下载字节总量汇总，提权安装和离线 pip 安装阶段使用不确定进度与阶段日志。
final class EnvironmentRepair: ObservableObject {
    static let shared = EnvironmentRepair()

    @Published var running = false
    @Published var fraction: Double?
    @Published var title = ""
    @Published var detail = ""
    @Published var logText = ""
    @Published var succeeded: Bool?

    private init() {}

    static let expectedPythonVersion = "3.13.17"
    static let expectedUserlandVersion = "1.0.4"
    static let expectedTorchVersion = "2.16.0"

    private struct Package {
        let id: String
        let title: String
        let version: String
        let file: String
        let size: Int64
        let sha256: String
        let urls: [String]
        var isPkgInstaller: Bool = false
    }

    /// 需要管理员权限的一个安装步骤，全部合并到同一次授权里顺序执行。
    private struct PrivilegedStep {
        let component: String
        let command: String
    }

    private static let privilegedLogPath = "/tmp/skyms-env-install.log"

    private static let python = Package(
        id: "python",
        title: "Python 3.13.17",
        version: expectedPythonVersion,
        file: "python-3.13.17-macos11.pkg",
        size: 70_800_910,
        sha256: "3053592af66128269efab37fe7851a4894920b27c442aeec99ce4d34d17c07e3",
        urls: [
            "https://mirrors.huaweicloud.com/python/3.13.17/python-3.13.17-macos11.pkg",
            "https://www.python.org/ftp/python/3.13.17/python-3.13.17-macos11.pkg"
        ],
        isPkgInstaller: true
    )

    private static let userland = Package(
        id: "userland",
        title: "CUDA 用户态",
        version: expectedUserlandVersion,
        file: "Hackintosh-cuda-userland-v1.0.4-sm75.zip",
        size: 2_800_480,
        sha256: "159bc5b5e5af0e25e6447e0cdecbd786346e828d81dde2207a181ecabefb8b7c",
        urls: [
            "https://github.com/skyone-code/nvidia-macos-driver-LAPQC71/releases/download/userland-v1.0.4/Hackintosh-cuda-userland-v1.0.4-sm75.zip",
            "https://gitee.com/skyone021396/nvidia-macos-driver-LAPQC71/releases/download/userland-v1.0.4/Hackintosh-cuda-userland-v1.0.4-sm75.zip"
        ]
    )

    private static let torch = Package(
        id: "cuda-torch",
        title: "PyTorch 2.16 CUDA 运行时",
        version: expectedTorchVersion,
        file: "cuda-torch-v2.16.0-x86_64.zip",
        size: 231_151_456,
        sha256: "79fc16dc32c3b983591def9bf2d670744096e36dbe3fb40d5fb6abd819d6b1bf",
        urls: [
            "https://github.com/skyone-code/pytorch/releases/download/cuda-torch-v2.16.0/cuda-torch-v2.16.0-x86_64.zip"
        ]
    )

    private static let torchaudioSize: Int64 = 4_510_861
    private static let torchaudioCacheName = "torchaudio-2.8.0.tar.gz"

    private struct WheelhouseManifest: Decodable {
        struct File: Decodable {
            let filename: String
            let size: Int64
        }
        let files: [File]
    }

    /// 整个修复流程共享的下载字节预算（固定组件与脚本阶段汇总到同一个进度条）。
    private final class ByteBudget {
        var fixedCompleted: Int64 = 0
        var fixedTotal: Int64 = 0
        /// Swift 端按本地缓存缺失情况预估的脚本下载量（wheelhouse + torchaudio）
        var scriptExpected: Int64 = 0
        /// 脚本上报的真实下载总量；nil 表示脚本尚未开始上报
        var scriptTotal: Int64?
        var scriptBytes: Int64 = 0

        var total: Int64 { fixedTotal + (scriptTotal ?? scriptExpected) }
        var downloaded: Int64 { fixedCompleted + scriptBytes }

        var fraction: Double? {
            let t = total
            guard t > 0 else { return nil }
            return min(1, max(0, Double(downloaded) / Double(t)))
        }
    }

    private enum EmitEvent {
        case bar(RepairBar, title: String?, detail: String?)
        case log(String)
    }

    private typealias Emit = (EmitEvent) -> Void

    func dismissResult() {
        guard !running else { return }
        succeeded = nil
        logText = ""
        detail = ""
        fraction = nil
    }

    func start() {
        guard !running else { return }
        running = true
        succeeded = nil
        fraction = 0
        title = "正在检查基础运行环境…"
        detail = ""
        logText = ""

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            do {
                let foundPython = PythonRuntime.findPython313()
                let needPython = foundPython == nil
                let needUserland = !Self.userlandReady()
                let needTorch = foundPython.map { !Self.torchReady(python: $0) } ?? true
                let needPythonDependencies = !Self.pythonRuntimeReady()

                let budget = ByteBudget()
                budget.fixedTotal = (needPython ? Self.python.size : 0)
                    + (needUserland ? Self.userland.size : 0)
                    + (needTorch ? Self.torch.size : 0)
                budget.scriptExpected = needPythonDependencies ? Self.estimatedPythonDownloadBytes() : 0

                let emit: Emit = { event in
                    DispatchQueue.main.async {
                        self.apply(event)
                    }
                }

                if needPythonDependencies, Self.wheelhouseManifest() == nil {
                    emit(.log("未找到 requirements/wheelhouse.json，Python 依赖将使用在线 pip 安装（无下载总量进度）"))
                }
                if budget.total > 0 {
                    emit(.bar(.value(0), title: "准备修复基础运行环境", detail: Self.byteDetail(budget)))
                } else {
                    emit(.bar(.indeterminate, title: nil, detail: nil))
                }

                // 先把需要管理员权限的组件全部下载并解压好，安装合并成一次授权。
                var privilegedSteps: [PrivilegedStep] = []

                if needPython {
                    let archive = try Self.downloadPackage(Self.python, budget: budget, emit: emit)
                    budget.fixedCompleted += Self.python.size
                    privilegedSteps.append(PrivilegedStep(
                        component: Self.python.title,
                        command: "/usr/sbin/installer -pkg \(Self.shellQuote(archive.path)) -target / -verboseR"
                    ))
                } else {
                    emit(.log("Python 3.13 已存在，跳过下载安装"))
                }

                if needUserland {
                    let archive = try Self.downloadPackage(Self.userland, budget: budget, emit: emit)
                    budget.fixedCompleted += Self.userland.size
                    let script = try Self.prepareInstaller(Self.userland, archive: archive)
                    privilegedSteps.append(PrivilegedStep(
                        component: Self.userland.title,
                        command: "cd \(Self.shellQuote(script.deletingLastPathComponent().path))\n/bin/bash ./install.sh"
                    ))
                } else {
                    emit(.log("CUDA 用户态已存在，跳过下载安装"))
                }

                if needTorch {
                    let archive = try Self.downloadPackage(Self.torch, budget: budget, emit: emit)
                    budget.fixedCompleted += Self.torch.size
                    let script = try Self.prepareInstaller(Self.torch, archive: archive)
                    privilegedSteps.append(PrivilegedStep(
                        component: Self.torch.title,
                        command: "cd \(Self.shellQuote(script.deletingLastPathComponent().path))\n/bin/bash ./install.sh"
                    ))
                } else {
                    emit(.log("PyTorch 2.16 运行时已存在，跳过下载安装"))
                }

                if !privilegedSteps.isEmpty {
                    emit(.bar(.indeterminate, title: "正在安装基础组件，系统只需输入一次管理员密码", detail: nil))
                    try Self.runPrivilegedSteps(privilegedSteps, emit: emit)
                }

                // 安装结束后逐项校验
                var pythonPath = foundPython
                if needPython {
                    guard let found = PythonRuntime.findPython313() else {
                        throw RepairError(message: "Python 安装程序已结束，但未检测到 Python 3.13.x。")
                    }
                    pythonPath = found
                    emit(.log("Python 3.13.17 安装完成：\(found)"))
                }
                guard let python = pythonPath else {
                    throw RepairError(message: "未检测到 Python 3.13，无法继续修复。")
                }
                if needUserland {
                    guard Self.userlandReady() else {
                        throw RepairError(message: "安装程序已结束，但 /Library/SkyOneCode/cuda-sm75 的文件或版本 \(Self.userland.version) 校验失败。")
                    }
                    emit(.log("CUDA 用户态校验通过"))
                }
                if needTorch {
                    guard Self.torchReady(python: python) else {
                        throw RepairError(message: "安装程序已结束，但 Python 3.13 site-packages 中的 cuda-torch \(Self.torch.version) 校验失败。")
                    }
                    emit(.log("PyTorch 2.16 运行时校验通过"))
                }

                if needPythonDependencies {
                    try Self.installPythonDependencies(python: python, budget: budget, emit: emit)
                } else {
                    emit(.log("Python 引擎依赖已完整，跳过安装"))
                }

                let skippedAll = !needPython && !needUserland && !needTorch && !needPythonDependencies
                DispatchQueue.main.async {
                    self.running = false
                    self.fraction = 1
                    self.succeeded = true
                    self.title = skippedAll ? "环境已完整，无需下载" : "环境修复完成"
                    self.detail = skippedAll
                        ? "Python 3.13、CUDA 用户态、PyTorch 与各引擎 Python 依赖均已存在。"
                        : "缺失组件的下载、安装与 Python 依赖修复流程已结束。"
                }
            } catch {
                let message = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
                DispatchQueue.main.async {
                    self.running = false
                    self.fraction = nil
                    self.succeeded = false
                    self.title = "环境修复未完成"
                    self.detail = message
                    self.appendLog(message)
                }
            }
        }
    }

    private func apply(_ event: EmitEvent) {
        switch event {
        case .log(let line):
            appendLog(line)
        case .bar(let bar, let title, let detail):
            switch bar {
            case .keep:
                break
            case .indeterminate:
                fraction = nil
            case .value(let value):
                fraction = min(1, max(0, value))
            }
            if let title, !title.isEmpty { self.title = title }
            if let detail { self.detail = detail }
        }
    }

    private func appendLog(_ line: String) {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        logText += trimmed + "\n"
        if logText.count > 30_000 {
            logText = String(logText.suffix(22_000))
        }
    }

    // MARK: - 组件下载与安装

    private static func downloadPackage(
        _ package: Package,
        budget: ByteBudget,
        emit: @escaping Emit
    ) throws -> URL {
        let fm = FileManager.default
        let cache = URL(fileURLWithPath: WORKSPACE + "/resources/runtime/cache/base-components")
        try fm.createDirectory(at: cache, withIntermediateDirectories: true)
        let archive = cache.appendingPathComponent(package.file)

        if hash(of: archive.path) == package.sha256 {
            if let fraction = fractionAfter(budget, adding: package.size) {
                emit(.bar(.value(fraction), title: "使用已校验的\(package.title)安装包缓存", detail: byteDetail(budget, adding: package.size)))
            } else {
                emit(.bar(.indeterminate, title: "使用已校验的\(package.title)安装包缓存", detail: nil))
            }
            return archive
        }
        try? fm.removeItem(at: archive)

        var lastError = "所有下载源均失败"
        for urlString in package.urls {
            guard let url = URL(string: urlString) else { continue }
            do {
                if let fraction = budget.fraction {
                    emit(.bar(.value(fraction), title: "正在下载\(package.title)（\(package.version)）", detail: byteDetail(budget)))
                } else {
                    emit(.bar(.indeterminate, title: "正在下载\(package.title)（\(package.version)）", detail: nil))
                }
                let tmp = cache.appendingPathComponent(package.file + ".download")
                try? fm.removeItem(at: tmp)

                let semaphore = DispatchSemaphore(value: 0)
                var downloadedURL: URL?
                var response: URLResponse?
                var downloadError: Error?
                let session = URLSession(configuration: .default)
                let task = session.downloadTask(with: url) { location, resp, error in
                    response = resp
                    downloadError = error
                    if let location {
                        try? fm.moveItem(at: location, to: tmp)
                        downloadedURL = tmp
                    }
                    semaphore.signal()
                }
                var lastPercent = -1
                let observation = task.progress.observe(\.fractionCompleted) { progress, _ in
                    let fileFraction = max(0, min(1, progress.fractionCompleted))
                    let percent = Int((fileFraction * 100).rounded())
                    guard percent != lastPercent else { return }
                    lastPercent = percent

                    let inFile = min(package.size, max(0, progress.completedUnitCount))
                    let downloaded = budget.fixedCompleted + inFile
                    let value: Double
                    if budget.total > 0 {
                        value = min(1, Double(downloaded) / Double(budget.total))
                    } else {
                        value = fileFraction
                    }
                    emit(.bar(
                        .value(value),
                        title: "正在下载\(package.title) · \(percent)%",
                        detail: "已下载 \(byteCount(downloaded)) / 共 \(byteCount(budget.total))"
                    ))
                }
                task.resume()
                semaphore.wait()
                observation.invalidate()
                session.finishTasksAndInvalidate()

                if let downloadError { throw downloadError }
                let status = (response as? HTTPURLResponse)?.statusCode ?? 0
                guard (200..<300).contains(status), downloadedURL != nil else {
                    throw RepairError(message: "HTTP \(status)")
                }
                guard hash(of: tmp.path) == package.sha256 else {
                    try? fm.removeItem(at: tmp)
                    throw RepairError(message: "安装包 SHA-256 校验失败")
                }
                try? fm.removeItem(at: archive)
                try fm.moveItem(at: tmp, to: archive)
                return archive
            } catch {
                lastError = "\(url.host ?? urlString): \(error.localizedDescription)"
                emit(.log("下载源失败：\(lastError)"))
            }
        }

        throw RepairError(message: "\(package.title)下载失败：\(lastError)。可检查网络后重试，或手动放入 \(cache.path)。")
    }

    /// 解压 zip 安装包并定位其中的 install.sh（无需管理员权限，便于把所有安装合并到一次授权）。
    private static func prepareInstaller(_ package: Package, archive: URL) throws -> URL {
        let fm = FileManager.default
        let work = URL(fileURLWithPath: WORKSPACE + "/resources/runtime/cache/base-components/extract-\(package.id)-\(package.version)")
        try? fm.removeItem(at: work)
        try fm.createDirectory(at: work, withIntermediateDirectories: true)

        let unzip = Process()
        unzip.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        unzip.arguments = ["-x", "-k", archive.path, work.path]
        let unzipPipe = Pipe()
        unzip.standardOutput = unzipPipe
        unzip.standardError = unzipPipe
        try unzip.run()
        unzip.waitUntilExit()
        if unzip.terminationStatus != 0 {
            let data = unzipPipe.fileHandleForReading.readDataToEndOfFile()
            throw RepairError(message: "解压失败：" + (String(data: data, encoding: .utf8) ?? ""))
        }

        guard let script = findInstallScript(in: work) else {
            throw RepairError(message: "\(package.title)安装包中未找到 install.sh。")
        }
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: script.path)
        return script
    }

    /// 生成管理员 runner：所有需要提权的安装步骤合并到同一次 osascript 授权里顺序执行，
    /// 日志实时逐行推给界面，并用 @@SKYMS_STEP@@ 标记当前正在安装的组件。
    private static func runPrivilegedSteps(_ steps: [PrivilegedStep], emit: Emit) throws {
        let fm = FileManager.default
        let cache = URL(fileURLWithPath: WORKSPACE + "/resources/runtime/cache/base-components")
        try fm.createDirectory(at: cache, withIntermediateDirectories: true)
        let runnerURL = cache.appendingPathComponent("skyms-run-install.sh")
        let logPath = privilegedLogPath
        let user = NSUserName()
        let home = NSHomeDirectory()

        var body = """
        #!/bin/bash
        set -euo pipefail
        export SUDO_USER=\(shellQuote(user))
        export USER=\(shellQuote(user))
        export HOME=\(shellQuote(home))
        : > \(shellQuote(logPath))
        exec >> \(shellQuote(logPath)) 2>&1
        """
        for step in steps {
            body += "\necho '@@SKYMS_STEP@@' \(shellQuote(step.component))"
            body += "\n\(step.command)"
        }

        try body.write(to: runnerURL, atomically: true, encoding: .utf8)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: runnerURL.path)
        fm.createFile(atPath: logPath, contents: nil)

        let escapedCommand = "/bin/bash \(shellQuote(runnerURL.path))"
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
        let appleScript = """
        with timeout of 7200 seconds
            do shell script "\(escapedCommand)" with administrator privileges
        end timeout
        """

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        process.arguments = ["-e", appleScript]
        let errorPipe = Pipe()
        process.standardOutput = errorPipe
        process.standardError = errorPipe

        try process.run()

        var logHandle = FileHandle(forReadingAtPath: logPath)
        var offset: UInt64 = 0
        var residual = Data()
        var activeComponent = steps.first?.component ?? "基础组件"

        while process.isRunning {
            drainLog(
                path: logPath,
                handle: &logHandle,
                offset: &offset,
                residual: &residual,
                activeComponent: &activeComponent,
                emit: emit
            )
            Thread.sleep(forTimeInterval: 1.0)
        }
        process.waitUntilExit()
        drainLog(
            path: logPath,
            handle: &logHandle,
            offset: &offset,
            residual: &residual,
            activeComponent: &activeComponent,
            emit: emit
        )

        let errorData = errorPipe.fileHandleForReading.readDataToEndOfFile()
        let osascriptError = String(data: errorData, encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""

        if process.terminationStatus != 0 {
            let tail = logTail(logPath, maxLines: 20)
            let reason = tail.isEmpty ? osascriptError : tail
            if reason.localizedCaseInsensitiveContains("canceled")
                || reason.localizedCaseInsensitiveContains("cancel")
                || reason.localizedCaseInsensitiveContains("取消")
                || osascriptError.contains("-128") {
                throw RepairError(message: "已取消管理员授权，基础组件未安装。")
            }
            throw RepairError(message: "\(activeComponent)安装失败：\(reason.isEmpty ? "详见 \(logPath)" : reason)")
        }
    }

    private static func findInstallScript(in directory: URL) -> URL? {
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(
            at: directory,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else { return nil }

        let baseDepth = directory.pathComponents.count
        for case let url as URL in enumerator {
            guard url.lastPathComponent == "install.sh" else { continue }
            let depth = url.pathComponents.count - baseDepth
            if depth <= 3 { return url }
        }
        return nil
    }

    private static func drainLog(
        path: String,
        handle: inout FileHandle?,
        offset: inout UInt64,
        residual: inout Data,
        activeComponent: inout String,
        emit: Emit
    ) {
        if handle == nil { handle = FileHandle(forReadingAtPath: path) }
        guard let fileHandle = handle else { return }

        let attributes = try? FileManager.default.attributesOfItem(atPath: path)
        let size = (attributes?[.size] as? NSNumber)?.uint64Value ?? 0
        if size < offset {
            offset = 0
            residual.removeAll()
            try? fileHandle.seek(toFileOffset: 0)
        }
        guard size > offset else { return }

        try? fileHandle.seek(toFileOffset: offset)
        let data = fileHandle.readData(ofLength: Int(size - offset))
        offset += UInt64(data.count)
        residual.append(data)

        while let index = residual.firstIndex(where: { $0 == 10 || $0 == 13 }) {
            let lineData = residual.subdata(in: 0..<index)
            residual.removeSubrange(0...index)
            if let line = String(data: lineData, encoding: .utf8)?
                .trimmingCharacters(in: .whitespacesAndNewlines),
               !line.isEmpty {
                if line.hasPrefix("@@SKYMS_STEP@@") {
                    let payload = String(line.dropFirst("@@SKYMS_STEP@@".count))
                        .trimmingCharacters(in: .whitespaces)
                    if !payload.isEmpty {
                        activeComponent = payload
                        emit(.bar(.keep, title: "正在安装\(payload)（管理员授权）", detail: nil))
                    }
                    continue
                }
                emit(.log(line))
            }
        }
    }

    // MARK: - Python 依赖

    private static func installPythonDependencies(
        python: String,
        budget: ByteBudget,
        emit: Emit
    ) throws {
        guard let script = runtimeScriptPath() else {
            throw RepairError(message: "未找到 install-runtime.sh")
        }

        if let fraction = budget.fraction {
            emit(.bar(.value(fraction), title: "正在下载并安装 Sky MS Python 依赖", detail: byteDetail(budget)))
        } else {
            emit(.bar(.indeterminate, title: "正在下载并安装 Sky MS Python 依赖", detail: nil))
        }

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/sh")
        process.arguments = [script]
        var env = ProcessInfo.processInfo.environment
        env["SKYMS_WORKSPACE"] = WORKSPACE
        env["SKYMS_PYTHON"] = python
        env["PYTHONUNBUFFERED"] = "1"
        env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin:" + (env["PATH"] ?? "")
        process.environment = env

        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe

        do {
            try process.run()
        } catch {
            throw RepairError(message: "无法启动 Python 依赖安装脚本：\(error.localizedDescription)")
        }

        let handle = pipe.fileHandleForReading
        var residual = Data()
        var recent: [String] = []

        while process.isRunning {
            let data = handle.availableData
            if data.isEmpty { break }
            consumeProcessData(
                data,
                residual: &residual,
                budget: budget,
                emit: emit,
                recent: &recent
            )
        }

        let rest = handle.readDataToEndOfFile()
        if !rest.isEmpty {
            consumeProcessData(
                rest,
                residual: &residual,
                budget: budget,
                emit: emit,
                recent: &recent
            )
        }
        process.waitUntilExit()

        if process.terminationStatus != 0 {
            let tail = recent.suffix(12).joined(separator: "\n")
            throw RepairError(message: "Python 依赖安装失败（退出码 \(process.terminationStatus)）：\(tail)")
        }
        emit(.log("Python 依赖安装完成"))
    }

    private static func consumeProcessData(
        _ data: Data,
        residual: inout Data,
        budget: ByteBudget,
        emit: Emit,
        recent: inout [String]
    ) {
        residual.append(data)
        while let index = residual.firstIndex(where: { $0 == 10 || $0 == 13 }) {
            let lineData = residual.subdata(in: 0..<index)
            residual.removeSubrange(0...index)
            guard let line = String(data: lineData, encoding: .utf8)?
                .trimmingCharacters(in: .whitespacesAndNewlines),
                  !line.isEmpty else { continue }

            recent.append(line)
            if recent.count > 80 { recent.removeFirst(recent.count - 80) }

            if line.hasPrefix("@@SKYMS_BYTES_TOTAL@@") {
                let payload = line.dropFirst("@@SKYMS_BYTES_TOTAL@@".count)
                    .trimmingCharacters(in: .whitespaces)
                budget.scriptTotal = Int64(payload) ?? 0
                if let fraction = budget.fraction {
                    emit(.bar(.value(fraction), title: nil, detail: byteDetail(budget)))
                }
                continue
            }
            if line.hasPrefix("@@SKYMS_BYTES@@") {
                let payload = line.dropFirst("@@SKYMS_BYTES@@".count)
                    .trimmingCharacters(in: .whitespaces)
                budget.scriptBytes = max(0, Int64(payload) ?? 0)
                if let fraction = budget.fraction {
                    emit(.bar(.value(fraction), title: nil, detail: byteDetail(budget)))
                }
                continue
            }
            if line.hasPrefix("@@SKYMS_INSTALLING@@") {
                emit(.bar(.indeterminate, title: "依赖已下载，正在离线安装 Python 依赖", detail: nil))
                continue
            }
            if line.hasPrefix("@@SKYMS_PROGRESS@@") {
                let payload = String(line.dropFirst("@@SKYMS_PROGRESS@@".count))
                let parts = payload.split(separator: "|", maxSplits: 1, omittingEmptySubsequences: false)
                let message = parts.count > 1 ? String(parts[1]) : payload
                emit(.bar(.keep, title: message.isEmpty ? nil : message, detail: nil))
                continue
            }
            emit(.log(line))
        }
    }

    // MARK: - 本地版本检测

    /// 启动时检查基础运行环境是否齐全，返回缺失/版本不符的组件名称（空数组表示齐全）。
    static func missingBasicComponents() -> [String] {
        var missing: [String] = []
        let python = PythonRuntime.findPython313()
        if python == nil {
            missing.append("Python 3.13（固定版本 3.13.17）")
        }
        if !userlandReady() {
            missing.append("CUDA 用户态 \(expectedUserlandVersion)")
        }
        if let python, !torchReady(python: python) {
            missing.append("PyTorch \(expectedTorchVersion) CUDA 运行时（cuda-torch）")
        } else if python == nil {
            missing.append("PyTorch \(expectedTorchVersion) CUDA 运行时（cuda-torch）")
        }
        if !pythonRuntimeReady() {
            missing.append("各引擎 Python 依赖（svc / msst / lyric-edit / rvc + common-site，含 torchaudio 2.8.0）")
        }
        return missing
    }

    static func userlandReady() -> Bool {
        let root = "/Library/SkyOneCode/cuda-sm75"
        let fm = FileManager.default
        guard fm.fileExists(atPath: root + "/lib/libcuda_nvk.dylib"),
              fm.fileExists(atPath: root + "/VERSION"),
              normalizedVersion(readVersionFile(root + "/VERSION")) == expectedUserlandVersion else {
            return false
        }
        return true
    }

    static func torchReady(python: String) -> Bool {
        guard let site = pythonSitePackages(python) else { return false }
        let fm = FileManager.default
        let runtime = site + "/cuda_torch_runtime"
        guard fm.fileExists(atPath: runtime + "/env.sh"),
              fm.fileExists(atPath: site + "/torch/__init__.py"),
              normalizedVersion(readVersionFile(runtime + "/VERSION")) == expectedTorchVersion else {
            return false
        }
        return true
    }

    static func pythonRuntimeReady() -> Bool {
        let runtime = WORKSPACE + "/resources/runtime"
        let fm = FileManager.default
        let markers = [
            "common-site/torchaudio/__init__.py",
            "msst-venv/lib/python3.13/site-packages/transformers/__init__.py",
            "msst-venv/lib/python3.13/site-packages/librosa/__init__.py",
            "svc-venv/lib/python3.13/site-packages/pymss/__init__.py",
            "svc-venv/lib/python3.13/site-packages/av/__init__.py",
            "rvc-venv/lib/python3.13/site-packages/transformers/__init__.py",
            "rvc-venv/lib/python3.13/site-packages/sounddevice.py"
        ]
        guard markers.allSatisfy({ fm.fileExists(atPath: runtime + "/" + $0) }),
              let expected = requirementsFingerprint(),
              let installed = try? String(contentsOfFile: runtime + "/.requirements-fingerprint", encoding: .utf8)
                .trimmingCharacters(in: .whitespacesAndNewlines),
              installed == expected else {
            return false
        }
        return true
    }

    /// 按本地缓存缺失情况预估脚本阶段的下载总量：
    /// torchaudio 源码包（common-site 未安装且缓存无效时）+ wheelhouse 中缺失或大小不符的文件。
    private static func estimatedPythonDownloadBytes() -> Int64 {
        let runtime = WORKSPACE + "/resources/runtime"
        let fm = FileManager.default
        var total: Int64 = 0

        let commonTorchaudio = runtime + "/common-site/torchaudio/__init__.py"
        let torchaudioCache = runtime + "/cache/" + torchaudioCacheName
        if !fm.fileExists(atPath: commonTorchaudio) {
            if fileSize(torchaudioCache) != torchaudioSize {
                total += torchaudioSize
            }
        }

        guard let manifest = wheelhouseManifest() else { return total }
        let wheelhouse = runtime + "/cache/wheelhouse"
        for file in manifest.files {
            if fileSize(wheelhouse + "/" + file.filename) != file.size {
                total += file.size
            }
        }
        return total
    }

    private static func wheelhouseManifest() -> WheelhouseManifest? {
        guard let dir = requirementsDirectory() else { return nil }
        let path = dir + "/wheelhouse.json"
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)) else { return nil }
        return try? JSONDecoder().decode(WheelhouseManifest.self, from: data)
    }

    private static func requirementsFingerprint() -> String? {
        guard let requirementsDir = requirementsDirectory(),
              let scriptPath = runtimeScriptPath() else { return nil }
        let files = [
            requirementsDir + "/common.txt",
            requirementsDir + "/lyric_edit.txt",
            requirementsDir + "/msst.txt",
            requirementsDir + "/rvc.txt",
            requirementsDir + "/svc.txt",
            scriptPath
        ]
        var hasher = SHA256()
        for path in files {
            guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)) else {
                return nil
            }
            hasher.update(data: data)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func requirementsDirectory() -> String? {
        let candidates = [ROOT + "/requirements", ROOT + "/../requirements"]
        return candidates.first {
            FileManager.default.fileExists(atPath: $0 + "/common.txt")
        }
    }

    private static func runtimeScriptPath() -> String? {
        let candidates = [ROOT + "/install-runtime.sh", ROOT + "/scripts/install_runtime.sh"]
        return candidates.first { FileManager.default.fileExists(atPath: $0) }
    }

    private static func readVersionFile(_ path: String) -> String? {
        guard let text = try? String(contentsOfFile: path, encoding: .utf8) else { return nil }
        for rawLine in text.split(separator: "\n") {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            guard line.lowercased().hasPrefix("version:") else { continue }
            return String(line.dropFirst("version:".count))
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return nil
    }

    private static func normalizedVersion(_ value: String?) -> String? {
        guard var value = value?.trimmingCharacters(in: .whitespacesAndNewlines),
              !value.isEmpty else { return nil }
        if value.hasPrefix("v") || value.hasPrefix("V") {
            value.removeFirst()
        }
        // VERSION 中可能出现 2.16.0a0+git...；强绑定只比较发布版本前缀。
        if let plus = value.firstIndex(of: "+") {
            value = String(value[..<plus])
        }
        return value
    }

    private static func byteCount(_ bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }

    private static func byteDetail(_ budget: ByteBudget, adding extra: Int64 = 0) -> String {
        guard budget.total > 0 else { return "" }
        let done = min(budget.total, budget.downloaded + extra)
        return "已下载 \(byteCount(done)) / 共 \(byteCount(budget.total))"
    }

    private static func fractionAfter(_ budget: ByteBudget, adding extra: Int64) -> Double? {
        guard budget.total > 0 else { return nil }
        return min(1, max(0, Double(budget.downloaded + extra) / Double(budget.total)))
    }

    private static func fileSize(_ path: String) -> Int64 {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: path),
              let size = attrs[.size] as? NSNumber else { return -1 }
        return size.int64Value
    }

    // MARK: - 工具

    private static func pythonSitePackages(_ python: String) -> String? {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: python)
        process.arguments = ["-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"]
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = Pipe()
        do { try process.run() } catch { return nil }
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { return nil }
        let path = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return path.isEmpty ? nil : path
    }

    private static func hash(of path: String) -> String? {
        guard FileManager.default.fileExists(atPath: path) else { return nil }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/shasum")
        process.arguments = ["-a", "256", path]
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = Pipe()
        do { try process.run() } catch { return nil }
        process.waitUntilExit()
        let output = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        return output.split(separator: " ").first.map(String.init)?.lowercased()
    }

    private static func logTail(_ path: String, maxLines: Int) -> String {
        guard let text = try? String(contentsOfFile: path, encoding: .utf8) else { return "" }
        return text.split(separator: "\n").suffix(maxLines).joined(separator: "\n")
    }

    private static func shellQuote(_ value: String) -> String {
        "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }
}