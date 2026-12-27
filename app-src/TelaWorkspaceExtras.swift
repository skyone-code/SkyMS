import SwiftUI
import AppKit

// MARK: - RefMod 构建弹窗

struct TelaRefModBuildSheet: View {
    @Environment(\.dismiss) private var dismiss
    let onBuilt: (String) -> Void

    @State private var name = ""
    @State private var refs: [String] = []
    @State private var concept = "character"
    @State private var desc = ""
    @State private var retention = "fully_preserved"
    @State private var maxSeconds = 30.0
    @State private var building = false
    @State private var errorText = ""
    @State private var logs: [String] = []

    private let conceptOptions: [(String, String)] = [
        ("character", "角色 / 人物"), ("object", "物体 / 服装"), ("style", "风格 / 画风"), ("scene", "场景 / 环境")
    ]
    private let retentionOptions: [(String, String)] = [
        ("fully_preserved", "完全保留（角色 / 物体）"),
        ("partially_preserved", "部分保留"),
        ("attribute_transfer", "属性迁移（风格）"),
        ("weak_reference", "弱参考")
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("构建 RefMod 预编码模块").font(.title3.weight(.semibold))
                Spacer()
                SkyMSSecondaryButton(title: "关闭") { dismiss() }.disabled(building)
            }
            Text("把常用角色图 / 风格图 / 视频片段预编码成 RefMod（.safetensors），渲染时作为 --refmod 复用，省去每次重复编码。")
                .font(.caption).foregroundColor(.secondary).fixedSize(horizontal: false, vertical: true)

            HStack(spacing: 8) {
                Text("名称").font(.callout).foregroundColor(.secondary).frame(width: 68, alignment: .leading)
                TextField("英文 / 数字 / 下划线，如 dama_v1", text: $name).textFieldStyle(SkyMSFieldStyle()).disabled(building)
            }
            HStack(spacing: 8) {
                Text("概念类型").font(.callout).foregroundColor(.secondary).frame(width: 68, alignment: .leading)
                Picker("", selection: $concept) {
                    ForEach(conceptOptions, id: \.0) { Text($0.1).tag($0.0) }
                }.labelsHidden().pickerStyle(.menu).frame(width: 220).disabled(building)
                Text("保留方式").font(.callout).foregroundColor(.secondary)
                Picker("", selection: $retention) {
                    ForEach(retentionOptions, id: \.0) { Text($0.1).tag($0.0) }
                }.labelsHidden().pickerStyle(.menu).frame(width: 220).disabled(building)
            }
            HStack(spacing: 8) {
                Text("描述").font(.callout).foregroundColor(.secondary).frame(width: 68, alignment: .leading)
                TextField("可选：给这个 RefMod 写一句说明", text: $desc).textFieldStyle(SkyMSFieldStyle()).disabled(building)
                Text("音频上限").font(.callout).foregroundColor(.secondary)
                TextField("30", value: $maxSeconds, format: .number).textFieldStyle(SkyMSFieldStyle()).frame(width: 52).disabled(building)
                Text("秒").font(.caption).foregroundColor(.secondary)
            }

            HStack(spacing: 8) {
                Text("素材（\(refs.count)）").font(.callout).foregroundColor(.secondary).frame(width: 68, alignment: .leading)
                SkyMSSecondaryButton(title: "添加图片…") {
                    let p = pickFiles(types: ["png", "jpg", "jpeg", "webp"], startDir: WORKSPACE + "/input")
                    if !p.isEmpty { refs.append(contentsOf: p) }
                }.disabled(building)
                SkyMSSecondaryButton(title: "添加视频…") {
                    let p = pickFiles(types: ["mp4", "mov", "mkv", "webm", "m4v"], startDir: WORKSPACE + "/input")
                    if !p.isEmpty { refs.append(contentsOf: p) }
                }.disabled(building)
                SkyMSSecondaryButton(title: "添加音频…") {
                    let p = pickFiles(types: ["wav", "mp3", "flac", "ogg", "m4a"], startDir: WORKSPACE + "/input")
                    if !p.isEmpty { refs.append(contentsOf: p) }
                }.disabled(building)
                SkyMSSecondaryButton(title: "清空") { refs.removeAll() }.disabled(building || refs.isEmpty)
                Spacer(minLength: 0)
            }
            if !refs.isEmpty {
                ScrollView {
                    VStack(alignment: .leading, spacing: 4) {
                        ForEach(Array(refs.enumerated()), id: \.offset) { idx, r in
                            HStack(spacing: 8) {
                                Image(systemName: "link").font(.caption).foregroundColor(.secondary)
                                Text(r).font(.caption).lineLimit(1).truncationMode(.middle)
                                Spacer(minLength: 8)
                                SkyMSSecondaryButton(title: "移除") { if idx < refs.count { refs.remove(at: idx) } }.controlSize(.small).disabled(building)
                            }
                            .padding(.horizontal, 8).padding(.vertical, 3)
                            .background(RoundedRectangle(cornerRadius: 6).fill(Color.primary.opacity(0.04)))
                        }
                    }
                }.frame(maxHeight: 110)
            } else {
                Text("至少选择 1 个参考素材。").font(.caption).foregroundColor(.secondary)
            }

            if !errorText.isEmpty {
                Text(errorText).font(.caption).foregroundColor(.red).textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if !logs.isEmpty {
                ScrollView {
                    VStack(alignment: .leading, spacing: 1) {
                        ForEach(Array(logs.suffix(6).enumerated()), id: \.offset) { _, line in
                            Text(line).font(.caption2.monospaced()).foregroundColor(.secondary).lineLimit(1).truncationMode(.middle)
                        }
                    }
                }.frame(maxHeight: 76)
            }
            if building { ProgressView().progressViewStyle(.linear) }

            HStack {
                Spacer()
                SkyMSSecondaryButton(title: "取消") { dismiss() }.disabled(building)
                Button(building ? "正在构建…" : "开始构建") { build() }.buttonStyle(SkyMSPrimaryButtonStyle()).disabled(building)
                    .buttonStyle(SkyMSPrimaryButtonStyle())
                    .disabled(building || name.trimmingCharacters(in: .whitespaces).isEmpty || refs.isEmpty)
            }
        }
        .padding(18)
        .frame(width: 620)
    }

    private func build() {
        if building { return }
        errorText = ""
        logs.removeAll()
        building = true
        var payload: [String: Any] = [
            "name": name.trimmingCharacters(in: .whitespaces),
            "refs": refs,
            "concept": concept,
            "retention": retention,
        ]
        let d = desc.trimmingCharacters(in: .whitespacesAndNewlines)
        if !d.isEmpty { payload["description"] = d }
        if maxSeconds > 0 { payload["max_seconds"] = maxSeconds }
        TelaBridge.run("refmod_build", payload, onProgress: { _, label in
            if !label.isEmpty { logs.append(label) }
        }, onLog: { line in
            logs.append(line)
        }) { obj, err in
            building = false
            if let o = obj, (o["ok"] as? Bool) == true, let nm = o["name"] as? String {
                onBuilt(nm)
                dismiss()
            } else {
                errorText = err.isEmpty ? "RefMod 构建失败" : err
            }
        }
    }
}

// MARK: - 单独超分弹窗

struct TelaUpscaleSheet: View {
    @Environment(\.dismiss) private var dismiss
    let src: String
    let upscalers: [[String: Any]]
    let onDone: (String) -> Void

    @State private var upscaler = ""
    @State private var running = false
    @State private var progress = 0.0
    @State private var label = ""
    @State private var logs: [String] = []
    @State private var errorText = ""
    @State private var output = ""

    private var available: [[String: Any]] {
        upscalers.filter { $0["available"] as? Bool ?? false }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("像素超分 / 放大").font(.title3.weight(.semibold))
                Spacer()
                SkyMSSecondaryButton(title: "关闭") { dismiss() }.disabled(running)
            }
            Text("源文件：\((src as NSString).lastPathComponent)")
                .font(.callout).lineLimit(1).truncationMode(.middle)
            if available.isEmpty {
                Text("模型目录里还没有可用的超分模型。请把 RelayVSR / SeedVR2 主模型与配套 VAE 放到模型目录后再试。")
                    .font(.caption).foregroundColor(.orange).fixedSize(horizontal: false, vertical: true)
            } else {
                HStack(spacing: 8) {
                    Text("超分模型").font(.callout).foregroundColor(.secondary)
                    Picker("", selection: $upscaler) {
                        Text("请选择").tag("")
                        ForEach(Array(available.enumerated()), id: \.offset) { _, row in
                            if let id = row["id"] as? String, let name = row["name"] as? String {
                                Text(name).tag(id)
                            }
                        }
                    }.labelsHidden().pickerStyle(.menu).frame(width: 240).disabled(running)
                }
            }
            if running {
                HStack(spacing: 8) {
                    ProgressView(value: progress, total: 100).progressViewStyle(.linear).frame(maxWidth: 360)
                    Text(String(format: "%.0f%%", progress)).font(.caption.monospacedDigit()).frame(width: 42, alignment: .trailing)
                    Text(label).font(.caption).foregroundColor(.secondary).lineLimit(1)
                }
            }
            if !logs.isEmpty {
                ScrollView {
                    VStack(alignment: .leading, spacing: 1) {
                        ForEach(Array(logs.suffix(8).enumerated()), id: \.offset) { _, line in
                            Text(line).font(.caption2.monospaced()).foregroundColor(.secondary).lineLimit(1).truncationMode(.middle)
                        }
                    }
                }.frame(maxHeight: 100)
            }
            if !errorText.isEmpty {
                Text(errorText).font(.caption).foregroundColor(.red).textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if !output.isEmpty {
                HStack(spacing: 8) {
                    Image(systemName: "checkmark.circle.fill").foregroundColor(.green)
                    Text("输出：\((output as NSString).lastPathComponent)").font(.caption).lineLimit(1).truncationMode(.middle)
                    Spacer(minLength: 8)
                    SkyMSSecondaryButton(title: "打开") { NSWorkspace.shared.open(URL(fileURLWithPath: output)) }
                    SkyMSSecondaryButton(title: "在访达中显示") { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: output)]) }
                }
            }
            HStack {
                Spacer()
                SkyMSSecondaryButton(title: "取消") { dismiss() }.disabled(running)
                Button(running ? "超分中…" : "开始超分") { start() }.buttonStyle(SkyMSPrimaryButtonStyle()).disabled(running)
                    .buttonStyle(SkyMSPrimaryButtonStyle())
                    .disabled(running || upscaler.isEmpty)
            }
        }
        .padding(18)
        .frame(width: 560)
        .onAppear {
            if upscaler.isEmpty, let first = available.first, let id = first["id"] as? String { upscaler = id }
        }
    }

    private func start() {
        if running { return }
        running = true
        errorText = ""
        output = ""
        logs.removeAll()
        progress = 1
        label = "准备中…"
        let jobId = String(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(12)).lowercased()
        TelaBridge.run("upscale", ["src": src, "upscaler": upscaler, "job_id": jobId],
                       onProgress: { pct, l in
            progress = pct
            if !l.isEmpty { label = l }
        }, onLog: { line in
            logs.append(line)
        }) { obj, err in
            running = false
            if let o = obj, (o["ok"] as? Bool) == true, let out = o["output"] as? String {
                progress = 100
                label = "超分完成"
                output = out
                onDone(out)
            } else {
                let msg = err.isEmpty ? "超分失败" : err
                errorText = msg
                label = "超分失败"
                logs.append("[错误] " + msg)
            }
        }
    }
}
