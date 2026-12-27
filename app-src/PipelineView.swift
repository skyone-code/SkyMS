import SwiftUI
import AppKit

struct PipelineView: View {
    @Environment(Backend.self) private var backend
    @Environment(AppState.self) private var appState
    @EnvironmentObject var msstStore: MSSTStore
    @EnvironmentObject var svcStore: SVCStore
    @State var audio = ""
    @State var outputDir = PIPELINE_OUTPUT_DIR
    @State var msstModel = "MelBandRoformer_kim.ckpt"
    @State var karaModel = "mel_band_roformer_karaoke_becruily.ckpt"
    @State var reverbModel = ""
    @State var otherModel = ""
    @State var svcModel = "models/xixi_11600.pth"
    @State var svcConfig = "models/xixi_11600.json"
    @State var diffModel = "models/diffusion/xixi_model_2000.pt"
    @State var diffConfig = "models/xixi_model_2000.yaml"
    @State var spk = "xixi"
    @State var trans = "0"
    @State var f0p = "rmvpe"
    @State var kStep = "100"
    @State var fast = false
    @State var tta = false
    @State var enhance = false
    @State var shallow = true
    @State var featureRetrieval = false
    @State var outputs: [String] = []
    @State var configMsg = ""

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
    var svcConfigOpts: [(String, String)] {
        uniqueOpts([svcConfig], svcStore.configs)
    }
    var diffModelOpts: [(String, String)] {
        uniqueOpts([diffModel], svcStore.diffs, emptyTitle: "不使用扩散模型")
    }
    var diffConfigOpts: [(String, String)] {
        uniqueOpts([diffConfig], svcStore.diffConfigs, emptyTitle: "不使用扩散配置")
    }
    let f0Options: [(String, String)] = ["rmvpe","pm","dio","harvest","crepe","fcpe"].map { ($0, $0) }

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
                            CompactRow("推理选项") {
                                Toggle("快速配置", isOn: $fast).toggleStyle(SkyMSLookSwitchStyle())
                                Toggle("TTA", isOn: $tta).toggleStyle(SkyMSLookSwitchStyle())
                            }
                        }
                    }
                    SectionBox("So-VITS-SVC 歌声转换") {
                        TwoCol {
                            CompactRow("SoVITS 模型") {
                                FixedPicker(options: svcModelOpts, selection: $svcModel, width: 260)
                            }
                            CompactRow("模型配置") {
                                FixedPicker(options: svcConfigOpts, selection: $svcConfig, width: 260)
                            }
                            CompactRow("扩散模型") {
                                FixedPicker(options: diffModelOpts, selection: $diffModel, width: 260)
                            }
                            CompactRow("扩散配置") {
                                FixedPicker(options: diffConfigOpts, selection: $diffConfig, width: 260)
                            }
                            CompactRow("说话人") { TextField("", text: $spk).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                            CompactRow("变调") { TextField("", text: $trans).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                            CompactRow("f0 预测器") { FixedPicker(options: f0Options, selection: $f0p, width: 260) }
                            CompactRow("浅扩散步数") { TextField("", text: $kStep).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                        }
                        Divider()
                        HStack(spacing: 18) {
                            Toggle("NSF_HIFIGAN 增强", isOn: $enhance).toggleStyle(SkyMSLookSwitchStyle())
                            Toggle("浅层扩散", isOn: $shallow).toggleStyle(SkyMSLookSwitchStyle())
                            Toggle("特征检索", isOn: $featureRetrieval).toggleStyle(SkyMSLookSwitchStyle())
                            Spacer()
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
                    svcStore.refresh(backend, force: true)
                }
                .disabled(backend.running)
            }
            RunProgress().padding(.horizontal, 16)
            CompactLog().padding(.horizontal, 16).padding(.bottom, 12)
        }
        .onAppear {
            msstStore.load()
            DispatchQueue.main.async {
                if !appState.pendingPipelineInput.isEmpty {
                    audio = appState.pendingPipelineInput
                    appState.pendingPipelineInput = ""
                }
            }
            if karaModel.isEmpty || msstStore.kara[karaModel] == nil {
                if msstStore.kara["mel_band_roformer_karaoke_becruily.ckpt"] != nil { karaModel = "mel_band_roformer_karaoke_becruily.ckpt" }
                else if let f = msstStore.kara.keys.sorted().first { karaModel = f }
            }
            if !svcStore.loaded { svcStore.refresh(backend, includeDevices: false) }
            DispatchQueue.main.async { NSApp.keyWindow?.makeFirstResponder(nil) }
        }
        .onChange(of: appState.pendingPipelineInput) { _, v in
            if !v.isEmpty { audio = v; DispatchQueue.main.async { appState.pendingPipelineInput = "" } }
        }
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
        fast = cfgBool(o, "fast", fast)
        tta = cfgBool(o, "tta", tta)
        svcModel = cfgString(o, "svc_model", svcModel)
        svcConfig = cfgString(o, "svc_config", svcConfig)
        diffModel = cfgString(o, "diff_model", diffModel)
        diffConfig = cfgString(o, "diff_config", diffConfig)
        spk = cfgString(o, "spk", spk)
        if let t = o["trans"] as? Int { trans = String(t) }
        else if let t = o["trans"] as? String { trans = t }
        f0p = cfgString(o, "f0p", f0p)
        if let k = o["k_step"] as? Int { kStep = String(k) }
        else if let k = o["k_step"] as? String { kStep = k }
        enhance = cfgBool(o, "enhance", enhance)
        shallow = cfgBool(o, "shallow", shallow)
        featureRetrieval = cfgBool(o, "feature_retrieval", featureRetrieval)
        let od = cfgString(o, "output_dir", outputDir)
        if !od.isEmpty { outputDir = od }
        configMsg = "已导入配置：" + (p as NSString).lastPathComponent
    }
    func savePipelineConfig() {
        guard let p = pickSave(name: "pipeline-config.json") else { return }
        var target = p; if !target.hasSuffix(".json") { target += ".json" }
        let o: [String: Any] = [
            "version": 1,
            "msst_model": msstModel, "kara_model": karaModel,
            "reverb_model": reverbModel, "other_model": otherModel,
            "fast": fast, "tta": tta,
            "svc_model": svcModel, "svc_config": svcConfig,
            "diff_model": diffModel, "diff_config": diffConfig,
            "spk": spk, "trans": Int(trans) ?? 0, "f0p": f0p,
            "k_step": Int(kStep) ?? 100,
            "enhance": enhance, "shallow": shallow,
            "feature_retrieval": featureRetrieval,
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

    func runPipe() {
        var stages: [String: String] = [:]
        if !msstModel.isEmpty { stages["vocal"] = msstModel }
        if !karaModel.isEmpty { stages["kara"] = karaModel }
        if !reverbModel.isEmpty { stages["reverb"] = reverbModel }
        if !otherModel.isEmpty { stages["other"] = otherModel }
        let o: [String: Any] = ["audio": audio, "output_dir": outputDir, "stages": stages, "fast": fast, "tta": tta,
                                "svc_model": svcModel, "svc_config": svcConfig, "diff_model": diffModel, "diff_config": diffConfig,
                                "spk": spk, "trans": Int(trans) ?? 0, "f0p": f0p, "k_step": kStep,
                                "enhance": enhance, "shallow": shallow, "feature_retrieval": featureRetrieval]
        backend.run("./svc-macos", [ROOT + "/app-src/pipeline.py", bridgeJSON(o)]) { _ in
            outputs = backend.lastJSON["outputs"] as? [String] ?? []
        }
    }
}
