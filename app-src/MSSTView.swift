import SwiftUI
import AppKit

final class MSSTStore: ObservableObject {
    let path = ROOT + "/engines/msst/model_config_zh.json"
    @Published var vocal: [String: String] = [:]
    @Published var kara: [String: String] = [:]
    @Published var reverb: [String: String] = [:]
    @Published var other: [String: String] = [:]
    @Published var configPaths: [String: [String]] = [:]
    @Published var modelTypes: [String: String] = [:]
    @Published var mainTracks: [String: String] = [:]
    @Published var loaded = false

    func load(force: Bool = false) {
        if loaded && !force { return }
        guard let d = try? Data(contentsOf: URL(fileURLWithPath: path)),
              let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return }
        func dict(_ k: String) -> [String: String] { (o[k] as? [String: String]) ?? [:] }
        vocal = dict("vocal_models"); kara = dict("kara_models"); reverb = dict("reverb_models"); other = dict("other_models")
        configPaths = (o["config_paths"] as? [String: [String]]) ?? [:]
        modelTypes = dict("model_types")
        mainTracks = [:]
        if let raw = o["main_tracks"] as? [String: Any] {
            for (k, v) in raw {
                if let s = v as? String { mainTracks[k] = s }
                else if let arr = v as? [String], let first = arr.first { mainTracks[k] = first }
            }
        }
        loaded = true
    }
    func save() {
        guard var o = (try? Data(contentsOf: URL(fileURLWithPath: path))).flatMap({ try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }) else { return }
        o["vocal_models"] = vocal; o["kara_models"] = kara; o["reverb_models"] = reverb; o["other_models"] = other
        o["config_paths"] = configPaths; o["model_types"] = modelTypes; o["main_tracks"] = mainTracks
        if let d = try? JSONSerialization.data(withJSONObject: o, options: [.prettyPrinted, .sortedKeys]) {
            try? d.write(to: URL(fileURLWithPath: path))
        }
    }
    func config(for m: String, fast: Bool) -> (String, String) {
        let cp = configPaths[m] ?? []
        let p = (fast && cp.count > 1) ? cp[1] : (cp.first ?? "")
        return (p, modelTypes[m] ?? "unknown")
    }
    func description(for m: String, cat: Int) -> String {
        switch cat { case 0: return vocal[m] ?? ""; case 1: return kara[m] ?? ""; case 2: return reverb[m] ?? ""; default: return other[m] ?? "" }
    }
}

struct MSSTView: View {
    @Environment(Backend.self) private var backend
    @Environment(AppState.self) private var appState
    @EnvironmentObject var store: MSSTStore
    @AppStorage("msst.engine") var engine = (ProcessInfo.processInfo.environment["SKYMS_ENGINE"] ?? ProcessInfo.processInfo.environment["MSST_SVC_ENGINE"]) ?? "msst"
    @State var pymssInput = ""
    @AppStorage("msst.pymss_out") var pymssOut = MSST_PYMSS_OUTPUT_DIR
    @AppStorage("msst.pymss_model") var pymssModel = "MelBandRoformer_kim.ckpt"
    @AppStorage("msst.pymss_fast") var pymssFast = false
    @AppStorage("msst.pymss_tta") var pymssTTA = false
    @AppStorage("msst.pymss_device") var pymssDevice = "auto"
    @State var pymssLastDir = ""
    @State var input = ""
    @AppStorage("msst.store_root") var storeRoot = MSST_OUTPUT_DIR
    @AppStorage("msst.fast") var fast = false
    @AppStorage("msst.tta") var tta = false
    @AppStorage("msst.cpu") var cpu = false
    @AppStorage("msst.vocal") var vocal = ""
    @AppStorage("msst.kara") var kara = ""
    @AppStorage("msst.reverb") var reverb = ""
    @AppStorage("msst.other") var other = ""
    @State var showEditor = false
    @State var presetMsg = ""
    @State var lastStore = ""

    let slotTitles = ["人声分离", "和声分离", "混响 / 和声分离", "其他模型"]
    let slotHelps = ["原始歌曲输入，输出人声主轨道", "读取第 1 级主轨道，分离主唱/和声", "读取上一级主轨道，去除混响", "读取上一级主轨道，其他模型处理"]
    let slotDirs = ["separation_results", "karaoke_results", "deverb_results", "other_results"]
    func dict(_ cat: Int) -> [String: String] {
        switch cat { case 0: return store.vocal; case 1: return store.kara; case 2: return store.reverb; default: return store.other }
    }
    func selBinding(_ i: Int) -> Binding<String> {
        switch i { case 0: return $vocal; case 1: return $kara; case 2: return $reverb; default: return $other }
    }
    func modelName(_ s: String) -> String { s.isEmpty ? "（跳过）" : s }
    var allModels: [String] {
        Array(Set(store.vocal.keys).union(store.kara.keys).union(store.reverb.keys).union(store.other.keys)).filter { !$0.isEmpty && $0 != "None" }.sorted()
    }
    var pymssOutDefault: Bool { pymssOut.trimmingCharacters(in: .whitespaces) == MSST_PYMSS_OUTPUT_DIR }
    var pymssOutURL: URL { URL(fileURLWithPath: pymssOut.trimmingCharacters(in: .whitespaces).isEmpty ? MSST_PYMSS_OUTPUT_DIR : pymssOut) }
    var storeRootResolved: String {
        let r = storeRoot.trimmingCharacters(in: .whitespaces)
        return r.isEmpty ? MSST_OUTPUT_DIR : r
    }
    var rootIsDefault: Bool { storeRootResolved == MSST_OUTPUT_DIR }
    var outputRootURL: URL { URL(fileURLWithPath: storeRootResolved) }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            SkySegmentedTabs(selection: $engine, items: [
                SkySegmentedTabItem("msst", "MSST", icon: "waveform"),
                SkySegmentedTabItem("pymss", "PyMSS", icon: "square.stack.3d.up")
            ], compact: true)
            .padding(.horizontal, 20).padding(.top, 8)
            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    if engine == "msst" {
                    VStack(spacing: 10) {
                        SectionBox("输入与输出") {
                        CompactRow("输入音频/文件夹") {
                            TextField("选择待分离的歌曲文件夹或单个音频文件", text: $input).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 140, maxWidth: 360)
                            SkyMSSecondaryButton(title: "文件…") { if let p = pickFile(startDir: MSST_INPUT_DIR) { input = p } }.fixedSize()
                            SkyMSSecondaryButton(title: "文件夹…") { if let p = pickFolder(startDir: MSST_INPUT_DIR) { input = p } }.fixedSize()
                        }
                        CompactRow("输出根目录") {
                            VStack(alignment: .leading, spacing: 3) {
                                HStack(spacing: 8) {
                                    TextField(MSST_OUTPUT_DIR, text: $storeRoot).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 140, maxWidth: 360)
                                    SkyMSSecondaryButton(title: "选择文件夹…") { if let p = pickFolder(startDir: storeRootResolved) { storeRoot = p } }.fixedSize()
                                    SkyMSSecondaryButton(title: "在访达打开") { NSWorkspace.shared.open(outputRootURL) }.fixedSize()
                                    if !rootIsDefault {
                                        SkyMSSecondaryButton(title: "恢复默认") { storeRoot = MSST_OUTPUT_DIR }.fixedSize()
                                    }
                                }
                                Text(rootIsDefault ? "默认：~/SkyMS/output/separation" : "当前目录下生成四级子目录")
                                    .font(.caption2).foregroundColor(.secondary).lineLimit(1)
                            }
                        }
                        CompactRow("推理选项") {
                            Toggle("快速推理", isOn: $fast).toggleStyle(SkyMSLookSwitchStyle())
                            Toggle("TTA 测试时增强", isOn: $tta).toggleStyle(SkyMSLookSwitchStyle())
                            Toggle("强制 CPU 推理", isOn: $cpu).toggleStyle(SkyMSLookSwitchStyle())
                            if !presetMsg.isEmpty { Text(presetMsg).font(.caption).foregroundColor(.secondary) }
                        }
                    }
                    SectionBox("四级模型槽位") {
                        ForEach(0..<4, id: \.self) { i in
                            let d = dict(i)
                            let sb = selBinding(i)
                            let opts: [(String, String)] = [("", "不使用（跳过此级）")] + d.keys.sorted().map { ($0, $0) }
                            HStack(spacing: 12) {
                                Text(slotTitles[i]).font(.callout.weight(.medium))
                                    .frame(width: 128, alignment: .leading)
                                FixedPicker(options: opts, selection: sb, width: 340)
                                Text(slotHelps[i] + " · 输出 → \(slotDirs[i])/")
                                    .font(.caption).foregroundColor(.secondary).lineLimit(1)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .help(d[sb.wrappedValue] ?? "")
                            }.frame(height: 28)
                        }
                        Divider()
                        HStack(spacing: 6) {
                            Text("当前链路")
                                .font(.callout.weight(.medium)).frame(width: 128, alignment: .leading)
                            Text("原始输入 → \(modelName(vocal)) → \(modelName(kara)) → \(modelName(reverb)) → \(modelName(other))")
                                .font(.caption).foregroundColor(.secondary).lineLimit(1)
                            Spacer()
                        }
                        Divider()
                        HStack(spacing: 8) {
                            Text("预设与编辑").font(.callout).foregroundColor(.secondary).frame(width: 128, alignment: .leading)
                            SkyMSSecondaryButton(title: "配置编辑器…") { showEditor = true }
                            SkyMSSecondaryButton(title: "加载预设…") { loadPreset() }
                            SkyMSSecondaryButton(title: "保存预设…") { savePreset() }
                            Spacer(minLength: 8)
                        }
                        Divider()
                        HStack(spacing: 8) {
                            Text("恢复默认会重置输出目录、推理选项与四级模型槽位")
                                .font(.caption).foregroundColor(.secondary)
                            Spacer(minLength: 8)
                            SkyMSSecondaryButton(title: "恢复默认参数") { resetDefaults() }
                                .help("恢复 MSST / PyMSS 默认参数并清除记忆")
                            SkyMSSecondaryButton(title: "归档结果") {
                                backend.run("./SkyMS-Python", [ROOT + "/app-src/msst_bridge.py", "archive", bridgeJSON(["store_root": storeRootResolved, "archive_dir": MSST_ARCHIVE_DIR])])
                            }.disabled(backend.running)
                        }
                    }
                }
                } else {
                    VStack(spacing: 10) {
                        SectionBox("输入与输出") {
                            CompactRow("输入音频/文件夹") {
                                TextField("选择待分离的歌曲文件夹或单个音频文件", text: $pymssInput).textFieldStyle(SkyMSFieldStyle()).frame(width: 340)
                                SkyMSSecondaryButton(title: "文件…") { if let p = pickFile(startDir: MSST_INPUT_DIR) { pymssInput = p } }.fixedSize()
                                SkyMSSecondaryButton(title: "文件夹…") { if let p = pickFolder(startDir: MSST_INPUT_DIR) { pymssInput = p } }.fixedSize()
                                SkyMSSecondaryButton(title: "音源…") { appState.tab = 5 }.fixedSize()
                            }
                            CompactRow("输出目录") {
                                TextField("", text: $pymssOut).textFieldStyle(SkyMSFieldStyle()).frame(width: 340)
                                SkyMSSecondaryButton(title: "选择文件夹…") { if let p = pickFolder(startDir: MSST_OUTPUT_DIR) { pymssOut = p } }.fixedSize()
                                SkyMSSecondaryButton(title: "在访达打开") { NSWorkspace.shared.open(pymssOutURL) }.fixedSize()
                                if !pymssLastDir.isEmpty { OpenPathButton(path: pymssLastDir, title: "上次输出") }
                                SkyMSSecondaryButton(title: "恢复默认") { pymssOut = MSST_PYMSS_OUTPUT_DIR }.disabled(pymssOutDefault).fixedSize()
                            }
                            CompactRow("推理选项") {
                                Toggle("快速配置", isOn: $pymssFast).toggleStyle(SkyMSLookSwitchStyle())
                                Toggle("TTA 测试时增强", isOn: $pymssTTA).toggleStyle(SkyMSLookSwitchStyle())
                                Text("按歌曲名建立子目录保存全部分轨").font(.caption).foregroundColor(.secondary)
                            }
                        }
                        SectionBox("PyMSS 模型") {
                            CompactRow("分离模型") {
                                FixedPicker(options: allModels.map { ($0, $0) }, selection: $pymssModel, width: 340)
                                Text(store.modelTypes[pymssModel] ?? "自动识别")
                                    .font(.caption).foregroundColor(.secondary)
                                Spacer()
                            }
                            CompactRow("推理设备", help: "自动会优先使用可用的 CUDA GPU") {
                                FixedPicker(options: [("auto", "自动（优先 GPU）"), ("cuda", "CUDA GPU"), ("cpu", "CPU")], selection: $pymssDevice, width: 340)
                            }
                            HStack(spacing: 8) {
                                Text("说明").font(.callout).foregroundColor(.secondary).frame(width: 128, alignment: .leading)
                                Text("PyMSS 直接加载 msst/pretrain 中已下载的模型权重与 msst/configs 配置，输出到所选目录；不改变原 MSST 链路。")
                                    .font(.caption).foregroundColor(.secondary).lineLimit(2)
                                Spacer()
                            }
                            Divider()
                            HStack(spacing: 8) {
                                Text("恢复默认会重置 PyMSS 的输出目录、推理选项与分离模型")
                                    .font(.caption).foregroundColor(.secondary)
                                Spacer(minLength: 8)
                                SkyMSSecondaryButton(title: "恢复默认参数") { resetDefaults() }
                                    .help("恢复 MSST / PyMSS 默认参数并清除记忆")
                            }
                        }
                    }
                }
                }
                .padding(16)
            }
            RunProgress().padding(.horizontal, 16)
            CompactLog().padding(.horizontal, 16).padding(.bottom, 12)
        }
        .skyMSPageHeader(title: "人声分离", sub: engine == "msst" ? "MSST 四级串联 · 自动衔接下一级输入" : "PyMSS 统一推理 · 复用本地 MSST 权重与配置", icon: "waveform") {
            if backend.running {
                TaskStopButton()
            } else {
                Button("开始分离") { if engine == "msst" { run() } else { runPyMSS() } }
                    .buttonStyle(SkyMSPrimaryButtonStyle())
                    .disabled(engine == "msst" ? (input.isEmpty || (vocal.isEmpty && kara.isEmpty && reverb.isEmpty && other.isEmpty)) : (pymssInput.isEmpty || pymssModel.isEmpty))
            }
            SkyMSRefreshButton(help: "刷新模型") { store.load(force: true) }
                .disabled(backend.running)
        }
        .onAppear {
            store.load()
            if pymssModel.isEmpty || !allModels.contains(pymssModel) {
                pymssModel = allModels.contains("MelBandRoformer_kim.ckpt") ? "MelBandRoformer_kim.ckpt" : (allModels.first ?? "")
            }
            DispatchQueue.main.async {
                if !appState.pendingMSSTInput.isEmpty {
                    input = appState.pendingMSSTInput
                    pymssInput = appState.pendingMSSTInput
                    appState.pendingMSSTInput = ""
                }
                if !appState.pendingPyMSSInput.isEmpty {
                    pymssInput = appState.pendingPyMSSInput
                    appState.pendingPyMSSInput = ""
                }
                NSApp.keyWindow?.makeFirstResponder(nil)
            }
        }
        .onChange(of: appState.pendingMSSTInput) { _, v in
            if !v.isEmpty { input = v; pymssInput = v; DispatchQueue.main.async { appState.pendingMSSTInput = "" } }
        }
        .onChange(of: appState.pendingPyMSSInput) { _, v in
            if !v.isEmpty { pymssInput = v; DispatchQueue.main.async { appState.pendingPyMSSInput = "" } }
        }
        .sheet(isPresented: $showEditor) { ConfigEditorView(store: store).frame(minWidth: 900, minHeight: 620) }
    }

    func run() {
        var stages: [String: Any] = [:]
        if !vocal.isEmpty { stages["vocal"] = vocal }
        if !kara.isEmpty { stages["kara"] = kara }
        if !reverb.isEmpty { stages["reverb"] = reverb }
        if !other.isEmpty { stages["other"] = other }
        let root = storeRootResolved
        let payload: [String: Any] = ["input": input, "stages": stages, "fast": fast, "tta": tta, "cpu": cpu, "store_root": root]
        lastStore = root
        backend.run("./SkyMS-Python", [ROOT + "/app-src/msst_bridge.py", "run", bridgeJSON(payload)])
    }
    func runPyMSS() {
        let dir = pymssOut.trimmingCharacters(in: .whitespaces).isEmpty ? MSST_PYMSS_OUTPUT_DIR : pymssOut
        pymssLastDir = dir
        let payload: [String: Any] = ["input": pymssInput, "model": pymssModel, "output_dir": dir, "fast": pymssFast, "tta": pymssTTA, "device": pymssDevice]
        backend.run("./svc-macos", [ROOT + "/app-src/pymss_bridge.py", "run", bridgeJSON(payload)]) { _ in
            if let outs = backend.lastJSON["outputs"] as? [String], let first = outs.first {
                pymssLastDir = (first as NSString).deletingLastPathComponent
            }
        }
    }
    func resetDefaults() {
        storeRoot = MSST_OUTPUT_DIR
        fast = false; tta = false; cpu = false
        vocal = ""; kara = ""; reverb = ""; other = ""
        pymssOut = MSST_PYMSS_OUTPUT_DIR
        pymssFast = false; pymssTTA = false; pymssDevice = "auto"
        pymssModel = allModels.contains("MelBandRoformer_kim.ckpt") ? "MelBandRoformer_kim.ckpt" : (allModels.first ?? "")
        presetMsg = "已恢复默认参数"
    }
    func presetValue(_ o: [String: Any], _ keys: [String]) -> String {
        for k in keys {
            if let s = o[k] as? String {
                let t = s.trimmingCharacters(in: .whitespacesAndNewlines)
                if t.isEmpty || t == "None" || t.lowercased() == "false" || t.lowercased() == "null" { continue }
                return t
            }
            if let b = o[k] as? Bool, !b { continue }
        }
        return ""
    }
    func presetBool(_ o: [String: Any], _ keys: [String], _ def: Bool) -> Bool {
        for k in keys {
            if let b = o[k] as? Bool { return b }
            if let s = o[k] as? String {
                let l = s.lowercased()
                if ["true", "1", "yes", "on"].contains(l) { return true }
                if ["false", "0", "no", "off"].contains(l) { return false }
            }
            if let n = o[k] as? NSNumber { return n.boolValue }
        }
        return def
    }
    func loadPreset() {
        guard let p = pickFile(types: ["json"], startDir: ROOT + "/engines/msst/presets") else { return }
        guard let d = try? Data(contentsOf: URL(fileURLWithPath: p)),
              let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { presetMsg = "预设读取失败"; return }
        // 原版 MSST 预设字段（vocal_model_name / if_fast 等）与 App 早期字段（vocal / fast 等）都兼容
        vocal = presetValue(o, ["vocal_model_name", "vocal"])
        kara = presetValue(o, ["kara_model_name", "kara"])
        reverb = presetValue(o, ["reverb_model_name", "reverb"])
        other = presetValue(o, ["other_model_name", "other"])
        fast = presetBool(o, ["if_fast", "fast"], false)
        cpu = presetBool(o, ["force_cpu", "cpu"], false)
        tta = presetBool(o, ["use_tta", "tta"], false)
        let r = (o["store_root"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        storeRoot = (r.isEmpty || r == ".") ? MSST_OUTPUT_DIR : r
        presetMsg = "已加载预设：" + (p as NSString).lastPathComponent
    }
    func savePreset() {
        guard let p = pickSave(name: "preset.json") else { return }
        var target = p; if !p.hasSuffix(".json") { target += ".json" }
        let name = ((target as NSString).lastPathComponent as NSString).deletingPathExtension
        func v(_ s: String) -> Any { s.isEmpty ? false : s }
        let o: [String: Any] = [
            "vocal_model_name": v(vocal), "kara_model_name": v(kara),
            "reverb_model_name": v(reverb), "other_model_name": v(other),
            "if_fast": fast, "force_cpu": cpu, "use_tta": tta, "preset_name": name
        ]
        if let d = try? JSONSerialization.data(withJSONObject: o, options: [.prettyPrinted, .sortedKeys]) {
            try? d.write(to: URL(fileURLWithPath: target))
            presetMsg = "已保存预设：" + (target as NSString).lastPathComponent
        }
    }
}

struct ConfigEditorView: View {
    @ObservedObject var store: MSSTStore
    @Environment(\.dismiss) var dismiss
    @State var cat = 0
    @State var editingName: String? = nil
    @State var showEdit = false
    @State var selected = Set<String>()
    let catTitles = ["人声分离模型", "和声分离模型", "混响/和声分离模型", "其他模型"]
    func dict(for idx: Int) -> [String: String] {
        switch idx { case 0: return store.vocal; case 1: return store.kara; case 2: return store.reverb; default: return store.other }
    }
    var body: some View {
        VStack(spacing: 10) {
            Text("模型配置编辑器").font(.title3).bold().padding(.top, 12)
            SkySegmentedTabs(
                selection: Binding(get: { String(cat) }, set: { cat = Int($0) ?? 0 }),
                items: [
                    SkySegmentedTabItem("0", "人声分离模型", icon: "person.wave.2"),
                    SkySegmentedTabItem("1", "和声分离模型", icon: "music.quarternote.3"),
                    SkySegmentedTabItem("2", "混响/和声分离模型", icon: "sparkles"),
                    SkySegmentedTabItem("3", "其他模型", icon: "ellipsis.circle")
                ]
            ).padding(.horizontal, 16)
            HStack(spacing: 10) {
                SkyMSSecondaryButton(title: "添加模型…") { editingName = nil; showEdit = true }
                SkyMSSecondaryButton(title: "编辑选中…") { if let n = selected.first { editingName = n; showEdit = true } }.disabled(selected.count != 1)
                SkyMSSecondaryButton(title: "删除选中") { deleteSelected() }.disabled(selected.isEmpty)
                Text("共 \(dict(for: cat).count) 个模型").font(.caption).foregroundColor(.secondary)
                Spacer()
            }.padding(.horizontal, 16)
            List(selection: $selected) {
                ForEach(dict(for: cat).keys.sorted(), id: \.self) { k in
                    VStack(alignment: .leading, spacing: 2) {
                        Text(k).bold()
                        Text(dict(for: cat)[k] ?? "").font(.caption).foregroundColor(.secondary)
                        Text("类型：\(store.modelTypes[k] ?? "未知") · 主轨道：\(store.mainTracks[k] ?? "vocals")").font(.caption2).foregroundColor(.secondary)
                    }.tag(k)
                }
            }.padding(.horizontal, 8)
            HStack { Spacer(); Button("完成") { store.save(); dismiss() }.buttonStyle(SkyMSPrimaryButtonStyle()).keyboardShortcut(.defaultAction) }.padding(.horizontal, 16).padding(.bottom, 12)
        }
        .onChange(of: cat) { _, _ in selected.removeAll() }
        .sheet(isPresented: $showEdit, onDismiss: { store.save() }) {
            ModelEditSheet(store: store, cat: cat, original: editingName).frame(width: 640, height: 440)
        }
    }
    func deleteSelected() {
        for k in selected {
            switch cat {
            case 0: store.vocal.removeValue(forKey: k); case 1: store.kara.removeValue(forKey: k)
            case 2: store.reverb.removeValue(forKey: k); default: store.other.removeValue(forKey: k)
            }
            store.configPaths.removeValue(forKey: k); store.modelTypes.removeValue(forKey: k); store.mainTracks.removeValue(forKey: k)
        }
        selected = []
    }
}

struct ModelEditSheet: View {
    @ObservedObject var store: MSSTStore
    var cat: Int
    var original: String?
    @Environment(\.dismiss) var dismiss
    @State var name = ""
    @State var desc = ""
    @State var config = ""
    @State var fastConfig = ""
    @State var mtype = "mel_band_roformer"
    @State var mainTrack = "vocals"
    @State var loaded = false
    let types = ["mel_band_roformer", "bs_roformer", "mdx23c", "htdemucs", "scnet", "bandit", "apollo"]
    var body: some View {
        VStack(spacing: 10) {
            Text(original == nil ? "添加模型" : "编辑模型").font(.headline).padding(.top, 12)
            TextRow(label: "模型名称/文件名", value: $name, placeholder: "放入 pretrain 的模型文件名", width: 380)
            TextRow(label: "中文简述", value: $desc, width: 380)
            FormRow("配置文件路径") {
                TextField("", text: $config).textFieldStyle(SkyMSFieldStyle()).frame(width: 320)
                SkyMSSecondaryButton(title: "选择…") { if let p = pickFile(types: ["yaml","yml"], startDir: ROOT + "/engines/msst/configs") { config = (p as NSString).lastPathComponent } }
            }
            FormRow("快速配置文件路径") {
                TextField("", text: $fastConfig).textFieldStyle(SkyMSFieldStyle()).frame(width: 320)
                SkyMSSecondaryButton(title: "选择…") { if let p = pickFile(types: ["yaml","yml"], startDir: ROOT + "/engines/msst/configs") { fastConfig = (p as NSString).lastPathComponent } }
            }
            FormRow("模型类型") {
                Picker("", selection: $mtype) { ForEach(types, id: \.self) { Text($0) } }.labelsHidden().frame(width: 320)
            }
            TextRow(label: "主要轨道名", value: $mainTrack, placeholder: "如 vocals / Instrumental / noreverb", width: 250)
            Spacer()
            HStack {
                Spacer()
                SkyMSSecondaryButton(title: "取消") { dismiss() }
                Button("保存") { save(); dismiss() }.buttonStyle(SkyMSPrimaryButtonStyle()).keyboardShortcut(.defaultAction).disabled(name.isEmpty)
            }.padding(.horizontal, 16).padding(.bottom, 12)
        }
        .onAppear {
            guard !loaded, let n = original else { loaded = true; return }
            loaded = true; name = n; desc = store.description(for: n, cat: cat)
            let cp = store.configPaths[n] ?? []
            config = cp.count > 0 ? cp[0] : ""; fastConfig = cp.count > 1 ? cp[1] : ""
            mtype = store.modelTypes[n] ?? "mel_band_roformer"
            mainTrack = store.mainTracks[n] ?? "vocals"
        }
    }
    func save() {
        if let old = original, old != name {
            switch cat { case 0: store.vocal.removeValue(forKey: old); case 1: store.kara.removeValue(forKey: old); case 2: store.reverb.removeValue(forKey: old); default: store.other.removeValue(forKey: old) }
            store.configPaths.removeValue(forKey: old); store.modelTypes.removeValue(forKey: old); store.mainTracks.removeValue(forKey: old)
        }
        switch cat { case 0: store.vocal[name] = desc; case 1: store.kara[name] = desc; case 2: store.reverb[name] = desc; default: store.other[name] = desc }
        store.configPaths[name] = fastConfig.isEmpty ? [config] : [config, fastConfig]
        store.modelTypes[name] = mtype
        store.mainTracks[name] = mainTrack.isEmpty ? "vocals" : mainTrack
        store.save()
    }
}
