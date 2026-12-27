import SwiftUI
import AppKit

struct PipelineView: View {
    @Environment(Backend.self) private var backend
    @Environment(AppState.self) private var appState
    @EnvironmentObject var msstStore: MSSTStore
    @EnvironmentObject var svcStore: SVCStore
    @State var audio = ""
    @State var outputDir = PIPELINE_OUTPUT_DIR
    @State var msstModel = "mel_band_roformer_vocals_becruily.ckpt"
    @State var karaModel = "mel_band_roformer_karaoke_becruily.ckpt"
    @State var reverbModel = "dereverb_mel_band_roformer_mono_anvuew_sdr_20.4029.ckpt"
    @State var otherModel = ""
    @State var svcModel = "models/xixi_11600.pth"
    @State var svcConfig = "models/xixi_11600.json"
    @State var diffModel = "models/diffusion/xixi_model_2000.pt"
    @State var diffConfig = "models/xixi_model_2000.yaml"
    @State var trans = "0"
    @State var kStep = "100"
    @State var shallow = true
    @State var outputs: [String] = []
    @State var history: [[String: Any]] = []
    @State var configMsg = ""

    var shallowAvailable: Bool { !diffModel.isEmpty && !diffConfig.isEmpty }
    var effectiveShallow: Bool { shallow && shallowAvailable }

    func uniqueOpts(_ first: [String], _ rest: [String], emptyTitle: String? = nil) -> [(String, String)] {
        var seen = Set<String>()
        var out: [(String, String)] = []
        if let e = emptyTitle { out.append(("", e)) }
        for v in first + rest where !v.isEmpty {
            if !seen.contains(v) { seen.insert(v); out.append((v, v)) }
        }
        return out
    }
    func slotOpts(_ d: [String: String], current: String) -> [(String, String)] {
        var keys = d.keys.sorted()
        if !current.isEmpty && !keys.contains(current) { keys.insert(current, at: 0) }
        return [("", "不使用（跳过此级）")] + keys.map { ($0, $0) }
    }
    var msstOpts: [(String, String)] { slotOpts(msstStore.vocal, current: msstModel) }
    var karaOpts: [(String, String)] { slotOpts(msstStore.kara, current: karaModel) }
    var reverbOpts: [(String, String)] { slotOpts(msstStore.reverb, current: reverbModel) }
    var otherOpts: [(String, String)] { slotOpts(msstStore.other, current: otherModel) }
    var svcModelOpts: [(String, String)] {
        uniqueOpts([svcModel], svcStore.models)
    }
    var diffModelOpts: [(String, String)] {
        uniqueOpts([diffModel], svcStore.diffs, emptyTitle: "不使用扩散模型")
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ScrollView {
                VStack(spacing: 10) {
                    SectionBox("输入与输出") {
                        CompactRow("输入歌曲") {
                            TextField("选择待处理的歌曲文件", text: $audio).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 140, maxWidth: 360)
                            SkyMSSecondaryButton(title: "文件…") { if let p = pickFile(types: ["wav","flac","mp3","m4a","aac","ogg"], startDir: PIPELINE_INPUT_DIR) { audio = p } }.fixedSize()
                            SkyMSSecondaryButton(title: "音源…") { appState.tab = 5 }.fixedSize()
                        }
                        CompactRow("最终输出目录") {
                            TextField("", text: $outputDir).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 140, maxWidth: 360)
                            SkyMSSecondaryButton(title: "选择文件夹…") { if let p = pickFolder(startDir: outputDir) { outputDir = p } }.fixedSize()
                            SkyMSSecondaryButton(title: "在访达打开") { NSWorkspace.shared.open(URL(fileURLWithPath: outputDir)) }.fixedSize()
                            SkyMSSecondaryButton(title: "恢复默认") { outputDir = PIPELINE_OUTPUT_DIR }.disabled(outputDir == PIPELINE_OUTPUT_DIR).fixedSize()
                        }
                        Divider()
                        HStack(spacing: 8) {
                            Text("配置预设").font(.callout).foregroundColor(.secondary).frame(width: 128, alignment: .leading)
                            SkyMSSecondaryButton(title: "导入配置…") { loadPipelineConfig() }
                            SkyMSSecondaryButton(title: "导出配置…") { savePipelineConfig() }
                            if !configMsg.isEmpty {
                                Text(configMsg).font(.caption).foregroundColor(.secondary).lineLimit(1)
                            }
                            Spacer(minLength: 8)
                        }
                    }
                    SectionBox("MSST 人声分离") {
                        TwoCol {
                            CompactRow("人声分离") {
                                FixedPicker(options: msstOpts, selection: $msstModel, width: 260)
                            }
                            CompactRow("和声分离") {
                                FixedPicker(options: karaOpts, selection: $karaModel, width: 260)
                            }
                            CompactRow("混响 / 和声分离") {
                                FixedPicker(options: reverbOpts, selection: $reverbModel, width: 260)
                            }
                            CompactRow("其他模型") {
                                FixedPicker(options: otherOpts, selection: $otherModel, width: 260)
                            }
                        }
                    }
                    SectionBox("So-VITS-SVC 歌声转换", trailing: {
                        HStack(spacing: 6) {
                            Toggle("浅层扩散", isOn: Binding(
                                get: { effectiveShallow },
                                set: { shallow = $0 }
                            ))
                            .toggleStyle(SkyMSLookSwitchStyle())
                            .font(.callout)
                            .disabled(!shallowAvailable)
                            .help(shallowAvailable ? "启用浅层扩散" : "没有可用的扩散模型配置时不启用")
                        }
                        .opacity(shallowAvailable ? 1 : 0.5)
                    }) {
                        TwoCol {
                            CompactRow("SoVITS 模型") {
                                FixedPicker(options: svcModelOpts, selection: $svcModel, width: 260)
                            }
                            CompactRow("扩散模型") {
                                FixedPicker(options: diffModelOpts, selection: $diffModel, width: 260)
                            }
                            CompactRow("变调") { TextField("", text: $trans).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                            CompactRow("浅扩散步数") { TextField("", text: $kStep).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                        }
                    }
                    SectionBox("成品记录（\(history.count)）", icon: "clock.arrow.circlepath") {
                        if history.isEmpty {
                            Text("还没有翻唱记录。完成一次翻唱后，成品和分轨路径会保存在这里。")
                                .font(.caption).foregroundColor(.secondary).padding(.vertical, 4)
                        } else {
                            VStack(alignment: .leading, spacing: 8) {
                                ForEach(Array(history.enumerated()), id: \.offset) { idx, rec in
                                    let items = recordItems(rec)
                                    let inputName = rec["input_name"] as? String ?? (((rec["input"] as? String ?? "") as NSString).lastPathComponent)
                                    let timeText = rec["time"] as? String ?? ""
                                    let summaryText = recordSummary(rec)
                                    VStack(alignment: .leading, spacing: 6) {
                                        HStack(spacing: 8) {
                                            Text(inputName.isEmpty ? "未命名" : inputName)
                                                .font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle)
                                            if idx == 0 {
                                                Text("最新").font(.caption2.weight(.semibold))
                                                    .padding(.horizontal, 5).padding(.vertical, 1)
                                                    .background(Color.accentColor.opacity(0.16), in: Capsule())
                                                    .foregroundStyle(Color.accentColor)
                                            }
                                            Spacer(minLength: 8)
                                            Text(timeText).font(.caption2).foregroundColor(.secondary).monospacedDigit()
                                        }
                                        if !summaryText.isEmpty {
                                            Text(summaryText).font(.caption).foregroundColor(.secondary).lineLimit(1).truncationMode(.tail)
                                        }
                                        ForEach(Array(items.enumerated()), id: \.offset) { _, item in
                                            let label = item["label"] as? String ?? "文件"
                                            let rawPath = item["path"] as? String ?? ""
                                            let exists = !rawPath.isEmpty && FileManager.default.fileExists(atPath: rawPath)
                                            HStack(spacing: 8) {
                                                Text(label).font(.caption.weight(.semibold))
                                                    .foregroundColor(.secondary)
                                                    .frame(width: 92, alignment: .leading)
                                                Text((rawPath as NSString).lastPathComponent)
                                                    .font(.caption)
                                                    .lineLimit(1).truncationMode(.middle)
                                                    .foregroundColor(exists ? .primary : .secondary)
                                                    .help(rawPath)
                                                Spacer(minLength: 8)
                                                Button {
                                                    if exists { NSWorkspace.shared.open(URL(fileURLWithPath: rawPath)) }
                                                } label: { Image(systemName: "play.circle") }
                                                    .buttonStyle(.borderless).controlSize(.small)
                                                    .disabled(!exists).help("用默认播放器打开")
                                                Button { revealPath(rawPath) } label: { Image(systemName: "folder") }
                                                    .buttonStyle(.borderless).controlSize(.small)
                                                    .disabled(rawPath.isEmpty).help("在访达中显示")
                                            }
                                        }
                                    }
                                    .padding(10)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .skyMSInnerPanel(radius: 10)
                                }
                            }
                        }
                    }
                }
                .padding(16)
            }
            .skyMSPageHeader(title: "一键翻唱", sub: "MSST 多级分离 → So-VITS-SVC 转换主 vocal → 与非 vocal 轨道混音", icon: "wand.and.stars") {
                if !outputs.isEmpty { OpenPathButton(path: outputs[0], title: "打开结果") }
                if backend.running {
                    TaskStopButton()
                } else {
                    Button("开始翻唱") { runPipe() }.buttonStyle(SkyMSPrimaryButtonStyle())
                        .keyboardShortcut(.return)
                        .disabled(audio.isEmpty)
                }
                SkyMSRefreshButton(help: "刷新模型") {
                    msstStore.load(force: true)
                    svcStore.refresh(backend, force: true) { ensureSvcSelection() }
                }
                .disabled(backend.running)
            }
            RunProgress().padding(.horizontal, 16)
            CompactLog().padding(.horizontal, 16).padding(.bottom, 12)
        }
        .onAppear {
            msstStore.load()
            ensureMSSTDefaults()
            DispatchQueue.main.async {
                if !appState.pendingPipelineInput.isEmpty {
                    audio = appState.pendingPipelineInput
                    appState.pendingPipelineInput = ""
                }
            }
            if !svcStore.loaded {
                svcStore.refresh(backend, includeDevices: false) { ensureSvcSelection() }
            } else {
                ensureSvcSelection()
            }
            loadHistory()
            DispatchQueue.main.async { NSApp.keyWindow?.makeFirstResponder(nil) }
        }
        .onChange(of: appState.pendingPipelineInput) { _, v in
            if !v.isEmpty { audio = v; DispatchQueue.main.async { appState.pendingPipelineInput = "" } }
        }
        .onChange(of: svcStore.loaded) { _, loaded in
            if loaded { ensureSvcSelection() }
        }
        .onChange(of: svcModel) { _, _ in refreshSvcConfig() }
        .onChange(of: diffModel) { _, _ in refreshDiffConfig() }
    }

    func ensureMSSTDefaults() {
        if !msstModel.isEmpty && msstStore.vocal[msstModel] == nil {
            if msstStore.vocal["mel_band_roformer_vocals_becruily.ckpt"] != nil { msstModel = "mel_band_roformer_vocals_becruily.ckpt" }
            else if let f = msstStore.vocal.keys.filter({ $0 != "None" }).sorted().first { msstModel = f }
        }
        if !karaModel.isEmpty && msstStore.kara[karaModel] == nil {
            if msstStore.kara["mel_band_roformer_karaoke_becruily.ckpt"] != nil { karaModel = "mel_band_roformer_karaoke_becruily.ckpt" }
            else if let f = msstStore.kara.keys.filter({ $0 != "None" }).sorted().first { karaModel = f }
        }
        if !reverbModel.isEmpty && msstStore.reverb[reverbModel] == nil {
            if msstStore.reverb["dereverb_mel_band_roformer_mono_anvuew_sdr_20.4029.ckpt"] != nil {
                reverbModel = "dereverb_mel_band_roformer_mono_anvuew_sdr_20.4029.ckpt"
            } else {
                reverbModel = ""
            }
        }
    }

    func matchSvcConfig(for model: String) -> String {
        svcStore.matchConfig(for: model)
    }

    func matchDiffConfig(for model: String) -> String {
        svcStore.matchDiffConfig(for: model)
    }

    func refreshSvcConfig() {
        if svcModel.isEmpty { svcConfig = ""; return }
        let matched = matchSvcConfig(for: svcModel)
        if !matched.isEmpty { svcConfig = matched }
        else if svcStore.loaded { svcConfig = "" }
    }

    func refreshDiffConfig() {
        if diffModel.isEmpty { diffConfig = ""; return }
        let matched = matchDiffConfig(for: diffModel)
        if !matched.isEmpty { diffConfig = matched }
        else if svcStore.loaded { diffConfig = "" }
    }

    func ensureSvcSelection() {
        guard svcStore.loaded else { return }
        if !svcStore.models.isEmpty && (svcModel.isEmpty || !svcStore.models.contains(svcModel)) {
            if svcStore.models.contains("models/xixi_11600.pth") { svcModel = "models/xixi_11600.pth" }
            else { svcModel = svcStore.models[0] }
        }
        if !diffModel.isEmpty && !svcStore.diffs.contains(diffModel) {
            if svcStore.diffs.contains("models/diffusion/xixi_model_2000.pt") { diffModel = "models/diffusion/xixi_model_2000.pt" }
            else { diffModel = "" }
        }
        refreshSvcConfig()
        refreshDiffConfig()
    }

    func cfgString(_ o: [String: Any], _ key: String, _ fallback: String) -> String {
        if let s = o[key] as? String { return s }
        return fallback
    }
    func cfgBool(_ o: [String: Any], _ key: String, _ fallback: Bool) -> Bool {
        if let b = o[key] as? Bool { return b }
        if let n = o[key] as? NSNumber { return n.boolValue }
        return fallback
    }
    func loadPipelineConfig() {
        guard let p = pickFile(types: ["json"], startDir: PIPELINE_OUTPUT_DIR) else { return }
        guard let d = try? Data(contentsOf: URL(fileURLWithPath: p)),
              let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else {
            configMsg = "配置读取失败"
            return
        }
        msstModel = cfgString(o, "msst_model", msstModel)
        karaModel = cfgString(o, "kara_model", karaModel)
        reverbModel = cfgString(o, "reverb_model", reverbModel)
        otherModel = cfgString(o, "other_model", otherModel)
        svcModel = cfgString(o, "svc_model", svcModel)
        diffModel = cfgString(o, "diff_model", diffModel)
        if let t = o["trans"] as? Int { trans = String(t) }
        else if let t = o["trans"] as? String { trans = t }
        if let k = o["k_step"] as? Int { kStep = String(k) }
        else if let k = o["k_step"] as? String { kStep = k }
        shallow = cfgBool(o, "shallow", shallow)
        let od = cfgString(o, "output_dir", outputDir)
        if !od.isEmpty { outputDir = od }
        ensureMSSTDefaults()
        if svcStore.loaded { ensureSvcSelection() }
        else { refreshSvcConfig(); refreshDiffConfig() }
        configMsg = "已导入配置：" + (p as NSString).lastPathComponent
    }
    func savePipelineConfig() {
        guard let p = pickSave(name: "pipeline-config.json") else { return }
        var target = p; if !target.hasSuffix(".json") { target += ".json" }
        let o: [String: Any] = [
            "version": 1,
            "msst_model": msstModel, "kara_model": karaModel,
            "reverb_model": reverbModel, "other_model": otherModel,
            "svc_model": svcModel, "svc_config": svcConfig,
            "diff_model": diffModel, "diff_config": diffConfig,
            "trans": Int(trans) ?? 0, "f0p": "rmvpe",
            "k_step": Int(kStep) ?? 100, "shallow": effectiveShallow,
            "output_dir": outputDir,
        ]
        if let d = try? JSONSerialization.data(withJSONObject: o, options: [.prettyPrinted, .sortedKeys]) {
            do {
                try d.write(to: URL(fileURLWithPath: target))
                configMsg = "已导出配置：" + (target as NSString).lastPathComponent
            } catch {
                configMsg = "配置导出失败：\(error.localizedDescription)"
            }
        } else {
            configMsg = "配置导出失败"
        }
    }

    func loadHistory() {
        let p = PIPELINE_OUTPUT_DIR + "/history.json"
        guard let d = try? Data(contentsOf: URL(fileURLWithPath: p)),
              let arr = try? JSONSerialization.jsonObject(with: d) as? [[String: Any]] else {
            history = []
            return
        }
        history = arr
    }

    func recordItems(_ rec: [String: Any]) -> [[String: Any]] {
        if let items = rec["items"] as? [[String: Any]], !items.isEmpty { return items }
        let outs = rec["outputs"] as? [String] ?? []
        return outs.enumerated().map { idx, p in
            ["label": idx == 0 ? "成品混音" : (idx == 1 ? "转换后主唱" : "分轨 \(idx - 1)"), "path": p]
        }
    }

    func recordSummary(_ rec: [String: Any]) -> String {
        var parts: [String] = []
        if let msst = rec["msst_models"] as? [String], !msst.isEmpty {
            parts.append("MSST: " + msst.joined(separator: " → "))
        }
        if let svc = rec["svc_model"] as? String, !svc.isEmpty {
            parts.append("SVC: " + (svc as NSString).lastPathComponent)
        }
        if let diff = rec["diff_model"] as? String, !diff.isEmpty {
            parts.append("扩散: " + (diff as NSString).lastPathComponent)
        }
        return parts.joined(separator: " · ")
    }

    func revealPath(_ path: String) {
        let p = path.trimmingCharacters(in: .whitespaces)
        guard !p.isEmpty else { return }
        if FileManager.default.fileExists(atPath: p) {
            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: p)])
        } else {
            let dir = (p as NSString).deletingLastPathComponent
            if FileManager.default.fileExists(atPath: dir) { NSWorkspace.shared.open(URL(fileURLWithPath: dir)) }
        }
    }

    func runPipe() {
        var stages: [String: String] = [:]
        if !msstModel.isEmpty { stages["vocal"] = msstModel }
        if !karaModel.isEmpty { stages["kara"] = karaModel }
        if !reverbModel.isEmpty { stages["reverb"] = reverbModel }
        if !otherModel.isEmpty { stages["other"] = otherModel }
        let o: [String: Any] = ["audio": audio, "output_dir": outputDir, "stages": stages,
                                "svc_model": svcModel, "svc_config": svcConfig,
                                "diff_model": shallowAvailable ? diffModel : "",
                                "diff_config": shallowAvailable ? diffConfig : "",
                                "trans": Int(trans) ?? 0, "f0p": "rmvpe", "k_step": kStep,
                                "shallow": effectiveShallow]
        backend.run("./svc-macos", [ROOT + "/app-src/pipeline.py", bridgeJSON(o)]) { _ in
            outputs = backend.lastJSON["outputs"] as? [String] ?? []
            loadHistory()
        }
    }
}
