import SwiftUI
import AppKit
import UniformTypeIdentifiers

final class ModelTool {
    static func run(_ cmd: String, _ payload: [String: Any], onProgress: ((Double, String) -> Void)? = nil, completion: @escaping ([String: Any]?, String) -> Void) {
        let json: String
        if let d = try? JSONSerialization.data(withJSONObject: payload), let s = String(data: d, encoding: .utf8) { json = s } else { json = "{}" }
        DispatchQueue.global().async {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: ROOT + "/svc-macos")
            p.arguments = [ROOT + "/app-src/model_manager.py", cmd, json]
            p.currentDirectoryURL = URL(fileURLWithPath: ROOT)
            let pipe = Pipe(); p.standardOutput = pipe; p.standardError = pipe
            var env = ProcessInfo.processInfo.environment
            env["PYTHONUNBUFFERED"] = "1"
            p.environment = env
            do { try p.run() } catch {
                DispatchQueue.main.async { completion(nil, "启动失败：\(error.localizedDescription)") }
                return
            }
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
                    tailText = String((tailText + "\n" + s).suffix(600))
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
            let err = obj?["error"] as? String
            let msg = err ?? (p.terminationStatus != 0 ? tailText : "")
            DispatchQueue.main.async { completion(obj, msg) }
        }
    }
}

final class ModelStore: ObservableObject {
    @Published var msst: [[String: Any]] = []
    @Published var pymss: [[String: Any]] = []
    @Published var remote: [[String: Any]] = []
    @Published var remoteWarning = ""
    @Published var remoteLoading = false
    @Published var svc: [[String: Any]] = []
    @Published var svcHub: [[String: Any]] = []
    @Published var svcHubLoading = false
    @Published var svcHubWarning = ""
    @Published var svcPretrain: [[String: Any]] = []
    @Published var svcPretrainLoading = false
    @Published var svcPretrainWarning = ""
    @Published var svcTrainPretrain: [[String: Any]] = []
    @Published var svcTrainPretrainLoading = false
    @Published var svcTrainPretrainWarning = ""
    @Published var diffusions: [[String: Any]] = []
    @Published var lyric: [[String: Any]] = []
    @Published var paths: [String: String] = [:]
    @Published var loaded = false
    @Published var localLoading = false
    @Published var busy = false
    @Published var downloadName = ""
    @Published var downloadPct = 0.0
    @Published var downloadLabel = ""
    @Published var status = ""
    @Published var statusIsError = false

    func refresh(silent: Bool = false) {
        if localLoading { return }
        localLoading = true
        if !silent { status = "正在读取本地模型目录…"; statusIsError = false }
        ModelTool.run("list", [:]) { obj, err in
            self.localLoading = false
            if let o = obj, err.isEmpty {
                self.msst = (o["msst"] as? [[String: Any]]) ?? []
                self.pymss = (o["pymss"] as? [[String: Any]]) ?? []
                self.svc = (o["svc"] as? [[String: Any]]) ?? []
                self.diffusions = (o["diffusions"] as? [[String: Any]]) ?? []
                self.lyric = (o["lyric"] as? [[String: Any]]) ?? []
                self.paths = (o["paths"] as? [String: String]) ?? [:]
                self.loaded = true
                if !silent {
                    self.status = "共 \(self.msst.count) 个 MSST 模型、\(self.pymss.count) 个 PyMSS 目录模型、\(self.svc.count) 个 SVC 模型、\(self.lyric.count) 个改词模型组件"
                    self.statusIsError = false
                }
            } else {
                self.status = "读取本地模型列表失败：\(err)"
                self.statusIsError = true
            }
        }
    }

    func loadRemote(force: Bool = false) {
        if remoteLoading { return }
        if !force && !remote.isEmpty { return }
        remoteLoading = true
        ModelTool.run("msst_remote_list", [:]) { obj, err in
            self.remoteLoading = false
            if let o = obj {
                self.remote = (o["models"] as? [[String: Any]]) ?? []
                self.remoteWarning = (o["warning"] as? String) ?? ""
            } else if force {
                self.remoteWarning = err
            }
        }
    }

    func loadSvcHub(q: String = "") {
        if svcHubLoading { return }
        svcHubLoading = true
        ModelTool.run("svc_hub_list", ["q": q]) { obj, err in
            self.svcHubLoading = false
            if let o = obj {
                self.svcHub = (o["models"] as? [[String: Any]]) ?? []
                self.svcHubWarning = (o["warning"] as? String) ?? ""
            } else {
                self.svcHubWarning = err
            }
        }
    }

    func loadSvcPretrain() {
        if svcPretrainLoading { return }
        svcPretrainLoading = true
        ModelTool.run("svc_pretrain_list", [:]) { obj, err in
            self.svcPretrainLoading = false
            if let o = obj {
                self.svcPretrain = (o["items"] as? [[String: Any]]) ?? []
                self.svcPretrainWarning = ""
            } else {
                self.svcPretrainWarning = err
            }
        }
    }

    func loadSvcTrainPretrain() {
        if svcTrainPretrainLoading { return }
        svcTrainPretrainLoading = true
        ModelTool.run("svc_train_pretrain_list", [:]) { obj, err in
            self.svcTrainPretrainLoading = false
            if let o = obj {
                self.svcTrainPretrain = (o["items"] as? [[String: Any]]) ?? []
                self.svcTrainPretrainWarning = ""
            } else {
                self.svcTrainPretrainWarning = err
            }
        }
    }

    func report(_ msg: String, ok: Bool) {
        status = msg
        statusIsError = !ok
    }
}

struct ModelView: View {
    @EnvironmentObject var backend: Backend
    @EnvironmentObject var msstStore: MSSTStore
    @EnvironmentObject var svcStore: SVCStore
    @EnvironmentObject var store: ModelStore
    @State var tab = (ProcessInfo.processInfo.environment["SKYMS_MODEL_TAB"] ?? ProcessInfo.processInfo.environment["MSST_SVC_MODEL_TAB"]) ?? "msst"
    @State var msstFilter = "all"
    @State var msstLocalQuery = ""
    @State var pymssQuery = ""
    @State var pymssCategory = "all"
    @State var pymssCloudQuery = ""
    @State var pymssCloudCategory = "all"
    @State var remoteQuery = ""
    @State var remoteCategory = "all"
    @State var onlyMissingRemote = true
    @State var svcHubQuery = ""
    @State var svcHubOnlyCompatible = true
    @State var showImport = false
    @State var pendingDelete: PendingDelete? = nil
    @State var multiSelect = false
    @State var selected = Set<String>()
    @State var batchQueue: [BatchTask] = []
    @State var batchPosition = 0
    @State var batchDone = 0
    @State var batchFailed: [String] = []
    @State var exportQueue: [BatchTask] = []
    @State var exportPosition = 0
    @State var exportDone = 0
    @State var exportFailed: [String] = []

    struct BatchTask {
        let cmd: String
        let payload: [String: Any]
        let key: String
        let label: String
    }

    struct PendingDelete: Identifiable {
        let id = UUID()
        let engine: String
        let name: String
        let title: String
        let detail: String
        var batch: [(engine: String, name: String)] = []
    }

    let colCat: CGFloat = 74
    let colStatus: CGFloat = 62
    let colSize: CGFloat = 70
    let colAction: CGFloat = 166

    let msstPinnedOrder = [
        "mel_band_roformer_vocals_becruily.ckpt",
        "mel_band_roformer_karaoke_becruily.ckpt",
        "dereverb_mel_band_roformer_mono_anvuew_sdr_20.4029.ckpt",
    ]
    var msstFiltered: [[String: Any]] {
        let q = msstLocalQuery.trimmingCharacters(in: .whitespaces).lowercased()
        let base = store.msst.filter { item in
            if msstFilter != "all" && (item["category"] as? String) != msstFilter { return false }
            if q.isEmpty { return true }
            let n = (item["name"] as? String ?? "").lowercased()
            let t = (item["type"] as? String ?? "").lowercased()
            let d = (item["desc"] as? String ?? "").lowercased()
            let c = (item["category_label"] as? String ?? "").lowercased()
            return n.contains(q) || t.contains(q) || d.contains(q) || c.contains(q)
        }
        func rank(_ item: [String: Any]) -> Int {
            let n = item["name"] as? String ?? ""
            return msstPinnedOrder.firstIndex(of: n) ?? msstPinnedOrder.count
        }
        return base.enumerated().sorted { a, b in
            let ra = rank(a.element), rb = rank(b.element)
            return ra != rb ? ra < rb : a.offset < b.offset
        }.map { $0.element }
    }
    var filterOpts: [(String, String)] {
        [("all", "全部分类"), ("vocal", "人声分离"), ("kara", "和声分离"), ("reverb", "混响分离"), ("other", "其他模型")]
    }
    var pymssLocalAll: [[String: Any]] {
        store.pymss.filter { ($0["installed"] as? Bool) == true }
    }
    var pymssCloudAll: [[String: Any]] {
        store.pymss.filter { (($0["installed"] as? Bool) ?? false) == false && (($0["supported"] as? Bool) ?? false) }
    }
    var pymssLocalCategories: [String] {
        var seen = Set<String>()
        var out: [String] = []
        for item in pymssLocalAll {
            let c = item["category_label"] as? String ?? ""
            if !c.isEmpty && seen.insert(c).inserted { out.append(c) }
        }
        return out.sorted()
    }
    var pymssCloudCategories: [String] {
        var seen = Set<String>()
        var out: [String] = []
        for item in pymssCloudAll {
            let c = item["category_label"] as? String ?? ""
            if !c.isEmpty && seen.insert(c).inserted { out.append(c) }
        }
        return out.sorted()
    }
    var pymssFiltered: [[String: Any]] {
        let q = pymssQuery.trimmingCharacters(in: .whitespaces).lowercased()
        return pymssLocalAll.filter { item in
            if pymssCategory != "all" && (item["category_label"] as? String ?? "") != pymssCategory { return false }
            if q.isEmpty { return true }
            let n = (item["name"] as? String ?? "").lowercased()
            let c = (item["category_label"] as? String ?? "").lowercased()
            let t = (item["type"] as? String ?? "").lowercased()
            return n.contains(q) || c.contains(q) || t.contains(q)
        }
    }
    var pymssCloudFiltered: [[String: Any]] {
        let q = pymssCloudQuery.trimmingCharacters(in: .whitespaces).lowercased()
        return pymssCloudAll.filter { item in
            if pymssCloudCategory != "all" && (item["category_label"] as? String ?? "") != pymssCloudCategory { return false }
            if q.isEmpty { return true }
            let n = (item["name"] as? String ?? "").lowercased()
            let c = (item["category_label"] as? String ?? "").lowercased()
            let t = (item["type"] as? String ?? "").lowercased()
            return n.contains(q) || c.contains(q) || t.contains(q)
        }
    }
    var remoteCategories: [String] {
        var seen = Set<String>()
        var out: [String] = []
        for item in store.remote {
            let c = item["category_label"] as? String ?? ""
            if !c.isEmpty && seen.insert(c).inserted { out.append(c) }
        }
        return out.sorted()
    }
    var remoteFiltered: [[String: Any]] {
        let q = remoteQuery.trimmingCharacters(in: .whitespaces).lowercased()
        return store.remote.filter { item in
            if item["registered"] as? Bool == true { return false }
            if onlyMissingRemote && (item["installed"] as? Bool == true) { return false }
            if remoteCategory != "all" && (item["category_label"] as? String ?? "") != remoteCategory { return false }
            if q.isEmpty { return true }
            let n = (item["name"] as? String ?? "").lowercased()
            let c = (item["category_label"] as? String ?? "").lowercased()
            let t = (item["type"] as? String ?? "").lowercased()
            return n.contains(q) || c.contains(q) || t.contains(q)
        }
    }
    var svcHubFiltered: [[String: Any]] {
        store.svcHub.filter { item in
            if svcHubOnlyCompatible && (item["compatible"] as? Bool) != true { return false }
            return true
        }
    }
    var currentPath: String {
        if tab == "msst" { return store.paths["msst_pretrain"] ?? (ROOT + "/engines/msst/pretrain") }
        if tab == "pymss" { return store.paths["pymss_models"] ?? "/Users/skyone/SkyMS/resources/models/PyMSS" }
        if tab == "lyric" { return store.paths["lyric_root"] ?? "/Users/skyone/SkyMS/resources/models/LyricEdit" }
        return store.paths["svc_models"] ?? (ROOT + "/engines/svc/models")
    }

    private var modelDirButton: some View {
        Button {
            let p = currentPath
            if FileManager.default.fileExists(atPath: p) { NSWorkspace.shared.open(URL(fileURLWithPath: p)) }
        } label: {
            Label("打开模型目录", systemImage: "folder")
        }
        .disabled(store.busy)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    HStack(spacing: 8) {
                        Text("本地模型与云端列表分开显示")
                            .font(.caption)
                            .foregroundColor(.secondary)
                        Spacer(minLength: 8)
                        Button {
                            if multiSelect { selected.removeAll() }
                            withAnimation(.easeInOut(duration: 0.15)) { multiSelect.toggle() }
                        } label: {
                            Label(multiSelect ? "退出多选" : "多选", systemImage: multiSelect ? "checkmark.circle.fill" : "checklist")
                        }
                        .buttonStyle(SkyMSToggleChipStyle(active: multiSelect))
                        .help("进入多选后可全选当前列表，并批量下载、导出或删除")
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)

                    if multiSelect {
                        HStack(spacing: 10) {
                            HStack(spacing: 6) {
                                Image(systemName: "checkmark.circle.fill")
                                    .foregroundStyle(SkyMSTheme.accent)
                                Text(selected.isEmpty ? "未选择模型" : "已选 \(selected.count) 项")
                                    .font(.callout.weight(.semibold))
                            }
                            Button(allVisibleSelected ? "取消全选" : "全选当前列表（\(visibleSelectableKeys.count)）") { toggleSelectAllVisible() }
                                .disabled(visibleSelectableKeys.isEmpty)
                            if !selected.isEmpty {
                                Button("清空") { selected.removeAll() }
                            }
                            Spacer(minLength: 8)
                            Button("下载所选（\(selectedDownloadTasks.count)）") { startBatchDownload() }
                                .disabled(store.busy || selectedDownloadTasks.isEmpty)
                            Button("导出所选（\(selectedExportTargets.count)）") { startBatchExport() }
                                .disabled(store.busy || selectedExportTargets.isEmpty)
                            Button("删除所选（\(selectedDeleteTargets.count)）") { askBatchDelete() }
                                .disabled(store.busy || selectedDeleteTargets.isEmpty)
                                .tint(.red)
                        }
                        .padding(.horizontal, 12)
                        .padding(.vertical, 9)
                        .background(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .fill(SkyMSTheme.accent.opacity(0.10))
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .strokeBorder(SkyMSTheme.accent.opacity(0.30), lineWidth: 0.8)
                        )
                    }

                    if tab == "msst" {
                        msstSection
                        msstRemoteSection
                    } else if tab == "pymss" {
                        pymssSection
                    } else if tab == "lyric" {
                        lyricSection
                    } else {
                        svcSection
                        svcHubSection
                    }
                }
                .padding(.horizontal, 24)
                .padding(.top, 12)
                .padding(.bottom, 14)
            }
            .skyMSPageHeader(title: "模型管理", sub: "统一管理 MSST / PyMSS / SVC / 改词模型：拉取、导入、导出、删除", icon: "shippingbox") {
                Picker("", selection: $tab) {
                    Text("MSST 模型").tag("msst")
                    Text("PyMSS 模型").tag("pymss")
                    Text("SVC 模型").tag("svc")
                    Text("改词模型").tag("lyric")
                }.pickerStyle(.segmented).labelsHidden().frame(width: 380)
                if store.busy { ProgressView().controlSize(.small) }
                if tab == "svc" {
                    Button("导入模型…") { showImport = true }
                        .buttonStyle(SkyMSPrimaryButtonStyle())
                        .disabled(store.busy)
                }
                SkyMSRefreshButton(help: "刷新本地模型列表") { store.refresh() }
                    .disabled(store.busy)
            }

            if !store.status.isEmpty {
                Text(store.status)
                    .font(.caption)
                    .foregroundColor(store.statusIsError ? .red : .secondary)
                    .lineLimit(2)
                    .textSelection(.enabled)
                    .padding(.horizontal, 24).padding(.bottom, 12)
            }
        }
        .onAppear {
            if !store.loaded && !store.localLoading { store.refresh() }
            if tab == "msst" && store.remote.isEmpty && !store.remoteLoading { store.loadRemote() }
            if tab == "svc" && store.svcHub.isEmpty { store.loadSvcHub(q: svcHubQuery) }
            if store.svcPretrain.isEmpty { store.loadSvcPretrain() }
            if store.svcTrainPretrain.isEmpty { store.loadSvcTrainPretrain() }
            DispatchQueue.main.async { NSApp.keyWindow?.makeFirstResponder(nil) }
        }
        .onChange(of: tab) {
            selected.removeAll()
            if tab == "msst" && store.remote.isEmpty && !store.remoteLoading { store.loadRemote() }
            if tab == "svc" && store.svcHub.isEmpty { store.loadSvcHub(q: svcHubQuery) }
            if store.svcPretrain.isEmpty { store.loadSvcPretrain() }
            if store.svcTrainPretrain.isEmpty { store.loadSvcTrainPretrain() }
            DispatchQueue.main.async { NSApp.keyWindow?.makeFirstResponder(nil) }
        }
        .sheet(isPresented: $showImport) {
            ModelImportSheet(engine: tab) { ok in
                if ok {
                    store.refresh(silent: true)
                    refreshSharedStores()
                }
            }
        }
        .alert(item: $pendingDelete) { item in
            Alert(
                title: Text(item.title),
                message: Text(item.detail),
                primaryButton: .destructive(Text("删除并移到废纸篓")) { performDelete(item) },
                secondaryButton: .cancel(Text("取消"))
            )
        }
    }

    var msstSection: some View {
        SectionBox("本地 MSST 模型（\(msstFiltered.count)）", icon: "internaldrive") {
            HStack(spacing: 8) {
                Image(systemName: "line.3.horizontal.decrease.circle").foregroundStyle(.secondary)
                TextField("搜索本地 MSST 模型…", text: $msstLocalQuery)
                    .textFieldStyle(.roundedBorder).frame(width: 220)
                FixedPicker(options: filterOpts.map { ($0.0, $0.0 == "all" ? "本地全部分类" : $0.1) },
                            selection: $msstFilter, width: 140)
                if !msstLocalQuery.isEmpty || msstFilter != "all" {
                    Button("清除筛选") { msstLocalQuery = ""; msstFilter = "all" }
                }
                Spacer()
                modelDirButton
                Text("范围：仅本地模型").font(.caption).foregroundColor(.secondary)
            }
            HStack(spacing: 8) {
                Text("模型 / 类型 · 主轨 · 描述").font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                Text("分类").font(.caption).foregroundColor(.secondary).frame(width: colCat, alignment: .leading)
                Text("配置").font(.caption).foregroundColor(.secondary).frame(width: colStatus, alignment: .leading)
                Text("大小").font(.caption).foregroundColor(.secondary).frame(width: colSize, alignment: .leading)
                Text("操作").font(.caption).foregroundColor(.secondary).frame(width: colAction, alignment: .leading)
            }.padding(.horizontal, 4)
            Divider()
            if msstFiltered.isEmpty {
                Text(store.loaded ? "当前分类没有模型" : "正在读取模型…").font(.caption).foregroundColor(.secondary).padding(.vertical, 12)
            }
            LazyVStack(alignment: .leading, spacing: 0) {
                ForEach(Array(msstFiltered.enumerated()), id: \.offset) { idx, item in
                    let name = item["name"] as? String ?? ""
                    let desc = item["desc"] as? String ?? ""
                    let type = item["type"] as? String ?? ""
                    let mainTrack = item["main_track"] as? String ?? ""
                    let cat = item["category_label"] as? String ?? ""
                    let exists = item["exists"] as? Bool ?? false
                    let cfgOK = item["configs_ok"] as? Bool ?? false
                    let size = (item["size"] as? NSNumber)?.int64Value ?? 0
                    let path = item["path"] as? String ?? ""
                    HStack(spacing: 8) {
                        if multiSelect { selBox("msst:" + name) }
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 6) {
                                Text(name).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle)
                                if msstPinnedOrder.contains(name) {
                                    Text("模型1").font(.caption.weight(.semibold))
                                        .padding(.horizontal, 5).padding(.vertical, 1)
                                        .background(Color.accentColor.opacity(0.18), in: Capsule())
                                        .foregroundStyle(Color.accentColor)
                                }
                            }
                            Text([type, mainTrack, desc].filter { !$0.isEmpty }.joined(separator: " · "))
                                .font(.caption).foregroundColor(.secondary).lineLimit(1).truncationMode(.tail)
                                .help(desc)
                        }.frame(maxWidth: .infinity, alignment: .leading)
                        Text(cat).font(.subheadline).frame(width: colCat, alignment: .leading)
                        Text(!exists ? "缺权重" : (cfgOK ? "完整" : "缺配置"))
                            .font(.subheadline)
                            .foregroundColor((exists && cfgOK) ? .green : .orange)
                            .frame(width: colStatus, alignment: .leading)
                        Text(bytesText(size)).font(.subheadline).foregroundColor(.secondary).frame(width: colSize, alignment: .leading)
                        HStack(spacing: 4) {
                            Button("导出") { exportMSST(name) }.disabled(store.busy || !exists)
                            Button("访达") { reveal(path) }
                            Button("删除") { askDelete(engine: "msst", name: name, extra: "配置文件如仅被该模型引用也会一并移入废纸篓。") }.tint(.red)
                        }
                        .font(.subheadline).controlSize(.small)
                        .frame(width: colAction, alignment: .leading)
                    }
                    .padding(.vertical, 5).padding(.horizontal, 4)
                    .background(rowHighlight("msst:" + name))
                    if idx < msstFiltered.count - 1 { Divider() }
                }
            }
        }
    }

    var msstRemoteSection: some View {
        SectionBox("云端仓库 · MSST 模型（可拉取 \(remoteFiltered.count)）", icon: "icloud.and.arrow.down") {
            HStack(spacing: 8) {
                Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                TextField("搜索云端仓库模型…", text: $remoteQuery)
                    .textFieldStyle(.roundedBorder).frame(width: 220)
                FixedPicker(options: [("all", "仓库全部分类")] + remoteCategories.map { ($0, $0) },
                            selection: $remoteCategory, width: 150)
                Toggle("仅显示未安装", isOn: $onlyMissingRemote).toggleStyle(.checkbox).font(.caption)
                Button(store.remoteLoading ? "刷新仓库…" : "刷新仓库") { store.loadRemote(force: true) }
                    .disabled(store.remoteLoading)
                Spacer()
                Text("范围：仅云端仓库").font(.caption).foregroundColor(.secondary)
            }
            if store.remoteLoading {
                HStack(spacing: 6) { ProgressView().controlSize(.small); Text("正在读取仓库模型清单…").font(.caption).foregroundColor(.secondary) }
                    .padding(.vertical, 6)
            }
            if !store.remoteWarning.isEmpty {
                Text(store.remoteWarning).font(.caption).foregroundColor(.orange).lineLimit(2)
            }
            HStack(spacing: 8) {
                Text("模型 / 分类 · 类型").font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                Text("状态").font(.caption).foregroundColor(.secondary).frame(width: colStatus, alignment: .leading)
                Text("大小").font(.caption).foregroundColor(.secondary).frame(width: colSize, alignment: .leading)
                Text("操作").font(.caption).foregroundColor(.secondary).frame(width: 130, alignment: .leading)
            }.padding(.horizontal, 4)
            Divider()
            if remoteFiltered.isEmpty && !store.remoteLoading {
                Text(store.remote.isEmpty ? "仓库清单不可用" : "仓库模型都已安装").font(.caption).foregroundColor(.secondary).padding(.vertical, 10)
            }
            LazyVStack(alignment: .leading, spacing: 0) {
                ForEach(Array(remoteFiltered.enumerated()), id: \.offset) { idx, item in
                    let name = item["name"] as? String ?? ""
                    let cat = item["category_label"] as? String ?? ""
                    let type = item["type"] as? String ?? ""
                    let installed = item["installed"] as? Bool ?? false
                    let size = (item["size"] as? NSNumber)?.int64Value ?? 0
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 8) {
                            if multiSelect { selBox("remote:" + name) }
                            VStack(alignment: .leading, spacing: 2) {
                                Text(name).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle)
                                Text([cat, type].filter { !$0.isEmpty }.joined(separator: " · "))
                                    .font(.caption).foregroundColor(.secondary).lineLimit(1)
                            }.frame(maxWidth: .infinity, alignment: .leading)
                            Text(installed ? "已下载" : "未下载").font(.subheadline)
                                .foregroundColor(installed ? .green : .orange)
                                .frame(width: colStatus, alignment: .leading)
                            Text(bytesText(size)).font(.subheadline).foregroundColor(.secondary).frame(width: colSize, alignment: .leading)
                            HStack(spacing: 4) {
                                Button(installed ? "补配置" : "下载") { downloadRemote(name) }.disabled(store.busy)
                                Button("访达") { reveal(store.paths["msst_pretrain"] ?? "") }
                            }
                            .font(.subheadline).controlSize(.small)
                            .frame(width: 130, alignment: .leading)
                        }
                        if store.downloadName == name && store.busy {
                            HStack(spacing: 6) {
                                ProgressView(value: min(100, max(0, store.downloadPct)), total: 100).frame(width: 220)
                                Text(store.downloadLabel.isEmpty ? String(format: "%.0f%%", store.downloadPct) : store.downloadLabel)
                                    .font(.caption).foregroundColor(.secondary).lineLimit(1)
                            }
                        }
                    }
                    .padding(.vertical, 5).padding(.horizontal, 4)
                    .background(rowHighlight("remote:" + name))
                    if idx < remoteFiltered.count - 1 { Divider() }
                }
            }
        }
    }

    var pymssSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            pymssLocalSection
            pymssCloudSection
        }
    }

    var pymssLocalSection: some View {
        SectionBox("本地 PyMSS 模型（\(pymssFiltered.count) / \(pymssLocalAll.count)）", icon: "internaldrive") {
            HStack(spacing: 8) {
                Image(systemName: "line.3.horizontal.decrease.circle").foregroundStyle(.secondary)
                TextField("搜索本地 PyMSS 模型…", text: $pymssQuery)
                    .textFieldStyle(.roundedBorder).frame(width: 220)
                FixedPicker(options: [("all", "本地全部分类")] + pymssLocalCategories.map { ($0, $0) },
                            selection: $pymssCategory, width: 150)
                if !pymssQuery.isEmpty || pymssCategory != "all" {
                    Button("清除筛选") { pymssQuery = ""; pymssCategory = "all" }
                }
                Spacer()
                modelDirButton
                Text("范围：仅本地模型").font(.caption).foregroundColor(.secondary)
            }
            HStack(spacing: 8) {
                Text("模型 / 分类 · 类型").font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                Text("状态").font(.caption).foregroundColor(.secondary).frame(width: colStatus, alignment: .leading)
                Text("大小").font(.caption).foregroundColor(.secondary).frame(width: colSize, alignment: .leading)
                Text("操作").font(.caption).foregroundColor(.secondary).frame(width: colAction, alignment: .leading)
            }.padding(.horizontal, 4)
            Divider()
            if pymssLocalAll.isEmpty {
                Text(store.loaded ? "尚未安装 PyMSS 模型，可在下方云端仓库下载" : "正在读取模型…")
                    .font(.caption).foregroundColor(.secondary).padding(.vertical, 12)
            }
            LazyVStack(alignment: .leading, spacing: 0) {
                ForEach(Array(pymssFiltered.enumerated()), id: \.offset) { idx, item in
                    let name = item["name"] as? String ?? ""
                    let cat = item["category_label"] as? String ?? ""
                    let type = item["type"] as? String ?? ""
                    let shared = item["shared"] as? Bool ?? false
                    let sharedName = item["shared_name"] as? String ?? ""
                    let size = (item["size"] as? NSNumber)?.int64Value ?? 0
                    let path = item["path"] as? String ?? ""
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 8) {
                            if multiSelect { selBox("pymss:" + name) }
                            VStack(alignment: .leading, spacing: 2) {
                                Text(name).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle)
                                Text([cat, type].filter { !$0.isEmpty }.joined(separator: " · "))
                                    .font(.caption).foregroundColor(.secondary).lineLimit(1)
                            }.frame(maxWidth: .infinity, alignment: .leading)
                            Text(shared ? "共用" : "已安装")
                                .font(.subheadline)
                                .foregroundColor(.green)
                                .frame(width: colStatus, alignment: .leading)
                                .help(shared && !sharedName.isEmpty ? "与 MSST 共用权重：\(sharedName)" : "已安装到本地模型目录")
                            Text(bytesText(size)).font(.subheadline).foregroundColor(.secondary).frame(width: colSize, alignment: .leading)
                            HStack(spacing: 4) {
                                Button("访达") { reveal(path) }
                                Button("删除") { askDelete(engine: "pymss", name: name, extra: "如果是共用权重，只删除 PyMSS 的链接，不会删除 MSST 的原始权重。") }.tint(.red)
                            }
                            .font(.subheadline).controlSize(.small)
                            .frame(width: colAction, alignment: .leading)
                        }
                    }
                    .padding(.vertical, 5).padding(.horizontal, 4)
                    .background(rowHighlight("pymss:" + name))
                    if idx < pymssFiltered.count - 1 { Divider() }
                }
            }
        }
    }

    var pymssCloudSection: some View {
        SectionBox("云端仓库 · PyMSS 模型（\(pymssCloudFiltered.count) / \(pymssCloudAll.count)）", icon: "globe") {
            HStack(spacing: 8) {
                Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                TextField("搜索云端 PyMSS 模型…", text: $pymssCloudQuery)
                    .textFieldStyle(.roundedBorder).frame(width: 220)
                FixedPicker(options: [("all", "云端全部分类")] + pymssCloudCategories.map { ($0, $0) },
                            selection: $pymssCloudCategory, width: 150)
                if !pymssCloudQuery.isEmpty || pymssCloudCategory != "all" {
                    Button("清除筛选") { pymssCloudQuery = ""; pymssCloudCategory = "all" }
                }
                Spacer()
                Text("范围：仅云端仓库").font(.caption).foregroundColor(.secondary)
            }
            HStack(spacing: 8) {
                Text("模型 / 分类 · 类型").font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                Text("状态").font(.caption).foregroundColor(.secondary).frame(width: colStatus, alignment: .leading)
                Text("大小").font(.caption).foregroundColor(.secondary).frame(width: colSize, alignment: .leading)
                Text("操作").font(.caption).foregroundColor(.secondary).frame(width: colAction, alignment: .leading)
            }.padding(.horizontal, 4)
            Divider()
            if store.pymss.isEmpty {
                Text(store.loaded ? "未读到 PyMSS 模型目录" : "正在读取模型…")
                    .font(.caption).foregroundColor(.secondary).padding(.vertical, 12)
            } else if pymssCloudFiltered.isEmpty {
                Text("没有匹配的可下载模型").font(.caption).foregroundColor(.secondary).padding(.vertical, 12)
            }
            LazyVStack(alignment: .leading, spacing: 0) {
                ForEach(Array(pymssCloudFiltered.enumerated()), id: \.offset) { idx, item in
                    let name = item["name"] as? String ?? ""
                    let cat = item["category_label"] as? String ?? ""
                    let type = item["type"] as? String ?? ""
                    let size = (item["size"] as? NSNumber)?.int64Value ?? 0
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 8) {
                            if multiSelect { selBox("pymssr:" + name) }
                            VStack(alignment: .leading, spacing: 2) {
                                Text(name).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle)
                                Text([cat, type].filter { !$0.isEmpty }.joined(separator: " · "))
                                    .font(.caption).foregroundColor(.secondary).lineLimit(1)
                            }.frame(maxWidth: .infinity, alignment: .leading)
                            Text("未下载")
                                .font(.subheadline)
                                .foregroundColor(.orange)
                                .frame(width: colStatus, alignment: .leading)
                            Text(bytesText(size)).font(.subheadline).foregroundColor(.secondary).frame(width: colSize, alignment: .leading)
                            HStack(spacing: 4) {
                                Button("下载") { downloadPyMSS(name) }.disabled(store.busy)
                            }
                            .font(.subheadline).controlSize(.small)
                            .frame(width: colAction, alignment: .leading)
                        }
                        if store.downloadName == name && store.busy {
                            HStack(spacing: 6) {
                                ProgressView(value: min(100, max(0, store.downloadPct)), total: 100).frame(width: 220)
                                Text(store.downloadLabel.isEmpty ? String(format: "%.0f%%", store.downloadPct) : store.downloadLabel)
                                    .font(.caption).foregroundColor(.secondary).lineLimit(1)
                            }
                        }
                    }
                    .padding(.vertical, 5).padding(.horizontal, 4)
                    .background(rowHighlight("pymssr:" + name))
                    if idx < pymssCloudFiltered.count - 1 { Divider() }
                }
            }
        }
    }

    var svcHubSection: some View {
        SectionBox("云端模型站 · SVC（魔搭 ModelScope）（\(svcHubFiltered.count) / \(store.svcHub.count)）", icon: "globe") {
            HStack(spacing: 8) {
                Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                TextField("搜索云端魔搭模型站…", text: $svcHubQuery)
                    .textFieldStyle(.roundedBorder).frame(width: 220)
                    .onSubmit { store.loadSvcHub(q: svcHubQuery) }
                Button("搜索云端") { store.loadSvcHub(q: svcHubQuery) }.disabled(store.svcHubLoading)
                Toggle("仅显示可下载", isOn: $svcHubOnlyCompatible).toggleStyle(.checkbox).font(.caption)
                Spacer()
                Text("范围：仅云端模型站").font(.caption).foregroundColor(.secondary)
            }
            if store.svcHubLoading {
                HStack(spacing: 6) { ProgressView().controlSize(.small); Text("正在搜索魔搭模型站…").font(.caption).foregroundColor(.secondary) }
                    .padding(.vertical, 6)
            }
            if !store.svcHubWarning.isEmpty {
                Text(store.svcHubWarning).font(.caption).foregroundColor(.orange)
            }
            if store.svcHub.isEmpty && !store.svcHubLoading {
                HStack(spacing: 8) {
                    Text("点击上方“搜索”加载 XB-SVCB 生态的魔搭音色模型").font(.caption).foregroundColor(.secondary)
                    Button("加载模型站") { store.loadSvcHub(q: svcHubQuery) }
                }.padding(.vertical, 8)
            }
            if !store.svcHub.isEmpty {
                HStack(spacing: 8) {
                    Text("模型 / 架构 · 标签 · 说明").font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                    Text("状态").font(.caption).foregroundColor(.secondary).frame(width: colStatus, alignment: .leading)
                    Text("操作").font(.caption).foregroundColor(.secondary).frame(width: 130, alignment: .leading)
                    Button("刷新模型站") { store.loadSvcHub(q: svcHubQuery) }.controlSize(.small).disabled(store.svcHubLoading)
                }.padding(.horizontal, 4)
                Divider()
                LazyVStack(alignment: .leading, spacing: 0) {
                    ForEach(Array(svcHubFiltered.enumerated()), id: \.offset) { idx, item in
                        let name = item["name"] as? String ?? ""
                        let repo = item["repo_id"] as? String ?? ""
                        let fw = item["framework_label"] as? String ?? ""
                        let sr = item["sample_rate"] as? String ?? ""
                        let desc = item["desc"] as? String ?? ""
                        let tags = (item["tags"] as? [String]) ?? []
                        let compatible = item["compatible"] as? Bool ?? false
                        let installed = item["installed"] as? Bool ?? false
                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 8) {
                                if multiSelect { selBox("hub:" + repo + "::" + name) }
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(name).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle)
                                    Text([fw, sr, tags.joined(separator: ","), desc].filter { !$0.isEmpty }.joined(separator: " · "))
                                        .font(.caption).foregroundColor(.secondary).lineLimit(1).truncationMode(.tail)
                                        .help(desc)
                                    Text(repo).font(.caption).foregroundColor(.secondary.opacity(0.8)).lineLimit(1).truncationMode(.middle)
                                }.frame(maxWidth: .infinity, alignment: .leading)
                                Text(installed ? "已安装" : (compatible ? "可下载" : "暂不支持"))
                                    .font(.subheadline)
                                    .foregroundColor(installed ? .green : (compatible ? .orange : .secondary))
                                    .frame(width: colStatus, alignment: .leading)
                                HStack(spacing: 4) {
                                    if !installed && compatible {
                                        Button("下载") { downloadSvcHub(repo, name: name) }.disabled(store.busy)
                                    }
                                    if installed {
                                        Button("访达") { reveal(store.paths["svc_models"] ?? "") }
                                    }
                                }
                                .font(.subheadline).controlSize(.small)
                                .frame(width: 130, alignment: .leading)
                            }
                            if store.downloadName == "svc:" + repo && store.busy {
                                HStack(spacing: 6) {
                                    ProgressView(value: min(100, max(0, store.downloadPct)), total: 100).frame(width: 220)
                                    Text(store.downloadLabel.isEmpty ? String(format: "%.0f%%", store.downloadPct) : store.downloadLabel)
                                        .font(.caption).foregroundColor(.secondary).lineLimit(1)
                                }
                            }
                        }
                        .padding(.vertical, 5).padding(.horizontal, 4)
                        .background(rowHighlight("hub:" + repo + "::" + name))
                        if idx < svcHubFiltered.count - 1 { Divider() }
                    }
                }
            }
        }
    }

    var svcPretrainSection: some View {
        let installedCount = store.svcPretrain.filter { ($0["installed"] as? Bool) == true }.count
        return SectionBox("本地 SVC 底模 / 运行组件（\(installedCount) / \(store.svcPretrain.count)）", icon: "internaldrive") {
            Text("推理运行所需的编码器、F0 预测器与声码器；不含训练底模与用户自装音色模型。已有文件会自动识别。")
                .font(.caption).foregroundColor(.secondary)
            if store.svcPretrainLoading {
                HStack(spacing: 6) { ProgressView().controlSize(.small); Text("正在检查 SVC 底模…").font(.caption).foregroundColor(.secondary) }
                    .padding(.vertical, 4)
            }
            if !store.svcPretrainWarning.isEmpty {
                Text(store.svcPretrainWarning).font(.caption).foregroundColor(.orange)
            }
            if store.svcPretrain.isEmpty && !store.svcPretrainLoading {
                HStack(spacing: 8) {
                    Text("读取底模清单失败").font(.caption).foregroundColor(.secondary)
                    Button("重新检查") { store.loadSvcPretrain() }
                }
            }
            if !store.svcPretrain.isEmpty {
                HStack(spacing: 8) {
                    Text("底模 / 类别 · 说明").font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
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
                                if multiSelect { selBox("pre:" + id) }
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
                        .background(rowHighlight("pre:" + id))
                        if idx < store.svcPretrain.count - 1 { Divider() }
                    }
                }
            }
        }
    }

    var svcTrainPretrainSection: some View {
        let installedCount = store.svcTrainPretrain.filter { ($0["installed"] as? Bool) == true }.count
        return SectionBox("本地 SVC 训练底模（\(installedCount) / \(store.svcTrainPretrain.count)）", icon: "internaldrive") {
            HStack(alignment: .top, spacing: 12) {
                Text("So-VITS 与扩散模型训练用的预训练底模（G_0.pth / D_0.pth / model_0.pt）；安装到 pre_trained_model，与训练页自动装载路径一致。")
                    .font(.caption).foregroundColor(.secondary)
                Spacer(minLength: 8)
                modelDirButton
            }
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
                                if multiSelect { selBox("tpre:" + id) }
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
                        .background(rowHighlight("tpre:" + id))
                        if idx < store.svcTrainPretrain.count - 1 { Divider() }
                    }
                }
            }
        }
    }

    var lyricSection: some View {
        let installedCount = store.lyric.filter { ($0["installed"] as? Bool) == true }.count
        return SectionBox("本地改词模型 / 运行组件（\(installedCount) / \(store.lyric.count)）", icon: "internaldrive") {
            HStack(alignment: .top, spacing: 12) {
                Text("歌曲改词引擎所需的模型与中文 G2P 资源；不随 App 打包，全部存放在用户模型目录，可按组件下载、导入、导出和删除。")
                    .font(.caption).foregroundColor(.secondary)
                Spacer(minLength: 8)
                modelDirButton
            }
            if store.lyric.isEmpty && !store.localLoading {
                HStack(spacing: 8) {
                    Text("读取改词模型清单失败").font(.caption).foregroundColor(.secondary)
                    Button("重新检查") { store.refresh() }
                }
            }
            if !store.lyric.isEmpty {
                HStack(spacing: 8) {
                    Text("组件 / 说明").font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                    Text("状态").font(.caption).foregroundColor(.secondary).frame(width: colStatus, alignment: .leading)
                    Text("大小").font(.caption).foregroundColor(.secondary).frame(width: colSize, alignment: .leading)
                    Text("操作").font(.caption).foregroundColor(.secondary).frame(width: colAction + 44, alignment: .leading)
                }.padding(.horizontal, 4)
                Divider()
                LazyVStack(alignment: .leading, spacing: 0) {
                    ForEach(Array(store.lyric.enumerated()), id: \.offset) { idx, item in
                        let id = item["id"] as? String ?? ""
                        let name = item["name"] as? String ?? ""
                        let desc = item["desc"] as? String ?? ""
                        let size = (item["size"] as? NSNumber)?.int64Value ?? 0
                        let installed = item["installed"] as? Bool ?? false
                        let partial = item["partial"] as? Bool ?? false
                        let okCount = item["files_ok"] as? Int ?? 0
                        let totalCount = item["files_total"] as? Int ?? 0
                        let path = item["path"] as? String ?? ""
                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 8) {
                                if multiSelect { selBox("lyric:" + id) }
                                VStack(alignment: .leading, spacing: 2) {
                                    HStack(spacing: 6) {
                                        Text(name).font(.callout.weight(.medium)).lineLimit(1)
                                        if item["required"] as? Bool == true {
                                            Text("必装").font(.caption.weight(.semibold))
                                                .padding(.horizontal, 5).padding(.vertical, 1)
                                                .background(Color.orange.opacity(0.22), in: Capsule())
                                                .foregroundStyle(.orange)
                                        }
                                        Text("\(okCount)/\(totalCount) 文件").font(.caption.weight(.medium))
                                            .padding(.horizontal, 5).padding(.vertical, 1)
                                            .background(Color.accentColor.opacity(0.14), in: Capsule())
                                            .foregroundStyle(.secondary)
                                    }
                                    Text(desc).font(.caption).foregroundColor(.secondary).lineLimit(1).truncationMode(.tail)
                                        .help(desc)
                                    if !installed && partial {
                                        Text("缺少：" + ((item["missing"] as? [String]) ?? []).joined(separator: "、"))
                                            .font(.caption).foregroundColor(.orange).lineLimit(1).truncationMode(.middle)
                                    }
                                }.frame(maxWidth: .infinity, alignment: .leading)
                                Text(installed ? "已安装" : (partial ? "不完整" : "未安装"))
                                    .font(.subheadline)
                                    .foregroundColor(installed ? .green : .orange)
                                    .frame(width: colStatus, alignment: .leading)
                                Text(bytesText(size)).font(.subheadline).foregroundColor(.secondary)
                                    .frame(width: colSize, alignment: .leading)
                                HStack(spacing: 4) {
                                    if !installed {
                                        Button("下载") { downloadLyric(id, name: name) }.disabled(store.busy)
                                    } else {
                                        Button("导出") { exportCmd("lyric_export", id) }.disabled(store.busy)
                                        Button("访达") { reveal(path) }
                                    }
                                    if installed || partial {
                                        Button("删除") {
                                            pendingDelete = PendingDelete(engine: "lyric", name: id,
                                                title: "删除改词模型组件：\(name)？",
                                                detail: "将把该组件文件移到废纸篓；删除后歌曲改词需要重新下载才能运行。")
                                        }.tint(.red)
                                    }
                                }
                                .font(.subheadline).controlSize(.small)
                                .frame(width: colAction + 44, alignment: .leading)
                            }
                            if store.downloadName == "lyric:" + id && store.busy {
                                HStack(spacing: 6) {
                                    ProgressView(value: min(100, max(0, store.downloadPct)), total: 100).frame(width: 220)
                                    Text(store.downloadLabel.isEmpty ? String(format: "%.0f%%", store.downloadPct) : store.downloadLabel)
                                        .font(.caption).foregroundColor(.secondary).lineLimit(1)
                                }
                            }
                        }
                        .padding(.vertical, 5).padding(.horizontal, 4)
                        .background(rowHighlight("lyric:" + id))
                        if idx < store.lyric.count - 1 { Divider() }
                    }
                }
            }
        }
    }

    var svcSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            svcTrainPretrainSection
            svcPretrainSection
            SectionBox("本地 SVC 推理模型（\(store.svc.count)）", icon: "internaldrive") {
                HStack(spacing: 8) {
                    Text("模型 / 配置文件").font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                    Text("配置").font(.caption).foregroundColor(.secondary).frame(width: colStatus, alignment: .leading)
                    Text("大小").font(.caption).foregroundColor(.secondary).frame(width: colSize, alignment: .leading)
                    Text("操作").font(.caption).foregroundColor(.secondary).frame(width: colAction, alignment: .leading)
                }.padding(.horizontal, 4)
                Divider()
                if store.svc.isEmpty {
                    Text(store.loaded ? "models 目录中没有 .pth 模型" : "正在读取模型…").font(.caption).foregroundColor(.secondary).padding(.vertical, 12)
                }
                LazyVStack(alignment: .leading, spacing: 0) {
                    ForEach(Array(store.svc.enumerated()), id: \.offset) { idx, item in
                        let name = item["name"] as? String ?? ""
                        let cfg = item["config"] as? String ?? ""
                        let size = (item["size"] as? NSNumber)?.int64Value ?? 0
                        let path = item["path"] as? String ?? ""
                        HStack(spacing: 8) {
                            if multiSelect { selBox("svc:" + name) }
                            VStack(alignment: .leading, spacing: 2) {
                                Text(name).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle)
                                Text(cfg.isEmpty ? "缺少同名 .json 配置" : "models/\(name) + models/\(cfg)")
                                    .font(.caption).foregroundColor(.secondary).lineLimit(1)
                            }.frame(maxWidth: .infinity, alignment: .leading)
                            Text(cfg.isEmpty ? "缺配置" : "完整").font(.subheadline).foregroundColor(cfg.isEmpty ? .orange : .green)
                                .frame(width: colStatus, alignment: .leading)
                            Text(bytesText(size)).font(.subheadline).foregroundColor(.secondary).frame(width: colSize, alignment: .leading)
                            HStack(spacing: 4) {
                                Button("导出") { exportSVC(name) }.disabled(store.busy)
                                Button("访达") { reveal(path) }
                                Button("删除") { askDelete(engine: "svc", name: name, extra: "同名 .json 配置文件也会一并移入废纸篓。") }.tint(.red)
                            }
                            .font(.subheadline).controlSize(.small)
                            .frame(width: colAction, alignment: .leading)
                        }
                        .padding(.vertical, 6).padding(.horizontal, 4)
                        .background(rowHighlight("svc:" + name))
                        if idx < store.svc.count - 1 { Divider() }
                    }
                }
            }

            SectionBox("本地 SVC 扩散模型（\(store.diffusions.count)）", icon: "internaldrive") {
                HStack(spacing: 8) {
                    Text("扩散模型 / 配置文件").font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                    Text("配置").font(.caption).foregroundColor(.secondary).frame(width: colStatus, alignment: .leading)
                    Text("大小").font(.caption).foregroundColor(.secondary).frame(width: colSize, alignment: .leading)
                    Text("操作").font(.caption).foregroundColor(.secondary).frame(width: colAction, alignment: .leading)
                }.padding(.horizontal, 4)
                Divider()
                if store.diffusions.isEmpty {
                    Text(store.loaded ? "models/diffusion 目录中没有 .pt 模型" : "正在读取模型…").font(.caption).foregroundColor(.secondary).padding(.vertical, 12)
                }
                LazyVStack(alignment: .leading, spacing: 0) {
                    ForEach(Array(store.diffusions.enumerated()), id: \.offset) { idx, item in
                        let name = item["name"] as? String ?? ""
                        let cfg = item["config"] as? String ?? ""
                        let size = (item["size"] as? NSNumber)?.int64Value ?? 0
                        let path = item["path"] as? String ?? ""
                        HStack(spacing: 8) {
                            if multiSelect { selBox("diff:" + name) }
                            VStack(alignment: .leading, spacing: 2) {
                                Text(name).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle)
                                Text(cfg.isEmpty ? "缺少同名 .yaml 配置" : "models/diffusion/\(name) + models/\(cfg)")
                                    .font(.caption).foregroundColor(.secondary).lineLimit(1)
                            }.frame(maxWidth: .infinity, alignment: .leading)
                            Text(cfg.isEmpty ? "缺配置" : "完整").font(.subheadline).foregroundColor(cfg.isEmpty ? .orange : .green)
                                .frame(width: colStatus, alignment: .leading)
                            Text(bytesText(size)).font(.subheadline).foregroundColor(.secondary).frame(width: colSize, alignment: .leading)
                            HStack(spacing: 4) {
                                Button("导出") { exportDiff(name) }.disabled(store.busy)
                                Button("访达") { reveal(path) }
                                Button("删除") { askDelete(engine: "diff", name: name, extra: "对应 .yaml 配置文件也会一并移入废纸篓。") }.tint(.red)
                            }
                            .font(.subheadline).controlSize(.small)
                            .frame(width: colAction, alignment: .leading)
                        }
                        .padding(.vertical, 6).padding(.horizontal, 4)
                        .background(rowHighlight("diff:" + name))
                        if idx < store.diffusions.count - 1 { Divider() }
                    }
                }
            }
        }
    }

    func bytesText(_ n: Int64) -> String {
        if n <= 0 { return "—" }
        return ByteCountFormatter.string(fromByteCount: n, countStyle: .file)
    }

    func reveal(_ path: String) {
        let fm = FileManager.default
        if fm.fileExists(atPath: path) {
            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
        } else {
            let dir = (path as NSString).deletingLastPathComponent
            if fm.fileExists(atPath: dir) { NSWorkspace.shared.open(URL(fileURLWithPath: dir)) }
            store.report("文件不存在，已打开所在目录", ok: false)
        }
    }

    var allVisibleSelected: Bool {
        let keys = visibleSelectableKeys
        return !keys.isEmpty && keys.allSatisfy { selected.contains($0) }
    }

    func toggleSelectAllVisible() {
        let keys = visibleSelectableKeys
        if allVisibleSelected {
            selected.subtract(keys)
        } else {
            selected.formUnion(keys)
        }
    }

    func rowHighlight(_ key: String) -> some View {
        RoundedRectangle(cornerRadius: 8, style: .continuous)
            .fill(multiSelect && selected.contains(key) ? Color.accentColor.opacity(0.12) : Color.clear)
    }

    @ViewBuilder func selBox(_ key: String) -> some View {
        let on = selected.contains(key)
        Button {
            if on { selected.remove(key) } else { selected.insert(key) }
        } label: {
            ZStack {
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .fill(Color.primary.opacity(0.06))
                if on {
                    RoundedRectangle(cornerRadius: 5, style: .continuous)
                        .fill(SkyMSTheme.accentGradient)
                }
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .strokeBorder(on ? Color.white.opacity(0.35) : Color.primary.opacity(0.25), lineWidth: 1)
                if on {
                    Image(systemName: "checkmark")
                        .font(.caption2.weight(.bold))
                        .foregroundStyle(.white)
                }
            }
            .frame(width: 18, height: 18)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(on ? "取消选择" : "选择该项")
        .accessibilityLabel(Text(on ? "取消选择" : "选择该项"))
        .accessibilityAddTraits(on ? .isSelected : [])
    }

    var visibleSelectableKeys: [String] {
        if tab == "msst" {
            let a = msstFiltered.map { "msst:" + ($0["name"] as? String ?? "") }
            let b = remoteFiltered.map { "remote:" + ($0["name"] as? String ?? "") }
            return a + b
        }
        if tab == "pymss" {
            let local = pymssFiltered.map { "pymss:" + ($0["name"] as? String ?? "") }
            let cloud = pymssCloudFiltered.map { "pymssr:" + ($0["name"] as? String ?? "") }
            return local + cloud
        }
        if tab == "lyric" {
            return store.lyric.map { "lyric:" + ($0["id"] as? String ?? "") }
        }
        var out: [String] = []
        out += store.svcTrainPretrain.map { "tpre:" + ($0["id"] as? String ?? "") }
        out += store.svcPretrain.map { "pre:" + ($0["id"] as? String ?? "") }
        out += store.svc.map { "svc:" + ($0["name"] as? String ?? "") }
        out += store.diffusions.map { "diff:" + ($0["name"] as? String ?? "") }
        out += svcHubFiltered.map { "hub:" + ($0["repo_id"] as? String ?? "") + "::" + ($0["name"] as? String ?? "") }
        return out.filter { !$0.hasSuffix(":") }
    }

    var selectedDeleteTargets: [(engine: String, name: String)] {
        var out: [(engine: String, name: String)] = []
        for key in selected.sorted() {
            if key.hasPrefix("msst:") {
                out.append(("msst", String(key.dropFirst(5))))
            } else if key.hasPrefix("svc:") {
                out.append(("svc", String(key.dropFirst(4))))
            } else if key.hasPrefix("diff:") {
                out.append(("diff", String(key.dropFirst(5))))
            } else if key.hasPrefix("pymss:") {
                let n = String(key.dropFirst(6))
                if store.pymss.contains(where: { ($0["name"] as? String) == n && (($0["installed"] as? Bool) ?? false) }) {
                    out.append(("pymss", n))
                }
            } else if key.hasPrefix("lyric:") {
                let id = String(key.dropFirst(6))
                if store.lyric.contains(where: { ($0["id"] as? String) == id && ((($0["installed"] as? Bool) ?? false) || (($0["partial"] as? Bool) ?? false)) }) {
                    out.append(("lyric", id))
                }
            }
        }
        return out
    }

    var selectedDownloadTasks: [BatchTask] {
        var out: [BatchTask] = []
        for key in selected.sorted() {
            if key.hasPrefix("remote:") {
                let n = String(key.dropFirst(7))
                if store.remote.contains(where: { ($0["name"] as? String) == n }) {
                    out.append(BatchTask(cmd: "msst_download", payload: ["name": n], key: key, label: n))
                }
            } else if key.hasPrefix("pymssr:") {
                let n = String(key.dropFirst(7))
                if store.pymss.contains(where: { ($0["name"] as? String) == n && (($0["installed"] as? Bool) ?? false) == false && (($0["supported"] as? Bool) ?? false) }) {
                    out.append(BatchTask(cmd: "pymss_download", payload: ["name": n], key: key, label: n))
                }
            } else if key.hasPrefix("hub:") {
                let body = String(key.dropFirst(4))
                let parts = body.components(separatedBy: "::")
                if parts.count == 2 {
                    let repo = parts[0], n = parts[1]
                    if store.svcHub.contains(where: { ($0["repo_id"] as? String) == repo && ($0["name"] as? String) == n && (($0["installed"] as? Bool) ?? false) == false && (($0["compatible"] as? Bool) ?? false) }) {
                        out.append(BatchTask(cmd: "svc_hub_download", payload: ["repo_id": repo], key: "svc:" + repo, label: n))
                    }
                }
            } else if key.hasPrefix("pre:") {
                let id = String(key.dropFirst(4))
                if let it = store.svcPretrain.first(where: { ($0["id"] as? String) == id && (($0["installed"] as? Bool) ?? false) == false }) {
                    out.append(BatchTask(cmd: "svc_pretrain_download", payload: ["id": id], key: "pretrain:" + id, label: it["name"] as? String ?? id))
                }
            } else if key.hasPrefix("tpre:") {
                let id = String(key.dropFirst(5))
                if let it = store.svcTrainPretrain.first(where: { ($0["id"] as? String) == id && (($0["installed"] as? Bool) ?? false) == false }) {
                    out.append(BatchTask(cmd: "svc_train_pretrain_download", payload: ["id": id], key: "trainpretrain:" + id, label: it["name"] as? String ?? id))
                }
            } else if key.hasPrefix("lyric:") {
                let id = String(key.dropFirst(6))
                if let it = store.lyric.first(where: { ($0["id"] as? String) == id && (($0["installed"] as? Bool) ?? false) == false }) {
                    out.append(BatchTask(cmd: "lyric_download", payload: ["id": id], key: "lyric:" + id, label: it["name"] as? String ?? id))
                }
            }
        }
        return out
    }

    var selectedExportTargets: [(cmd: String, name: String)] {
        var out: [(cmd: String, name: String)] = []
        for key in selected.sorted() {
            if key.hasPrefix("msst:") {
                out.append(("msst_export", String(key.dropFirst(5))))
            } else if key.hasPrefix("svc:") {
                out.append(("svc_export", String(key.dropFirst(4))))
            } else if key.hasPrefix("diff:") {
                out.append(("diff_export", String(key.dropFirst(5))))
            } else if key.hasPrefix("lyric:") {
                let id = String(key.dropFirst(6))
                if store.lyric.contains(where: { ($0["id"] as? String) == id && (($0["installed"] as? Bool) ?? false) }) {
                    out.append(("lyric_export", id))
                }
            }
        }
        return out
    }

    func startBatchExport() {
        let targets = selectedExportTargets
        guard !targets.isEmpty, !store.busy else { return }
        guard let dest = pickFolder() else { return }
        exportQueue = targets.map { BatchTask(cmd: $0.cmd, payload: ["model": $0.name, "dest": dest], key: "", label: $0.name) }
        exportPosition = 0; exportDone = 0; exportFailed = []
        store.busy = true; store.statusIsError = false
        store.status = "正在导出 \(targets.count) 个模型包…"
        runNextBatchExport()
    }

    func runNextBatchExport() {
        if exportPosition >= exportQueue.count {
            let done = exportDone
            let fail = exportFailed
            store.busy = false
            store.report(fail.isEmpty ? "已导出 \(done) 个模型包" : "已导出 \(done) 个，失败 \(fail.count) 个：\(fail.joined(separator: "、"))", ok: fail.isEmpty)
            selected.removeAll()
            return
        }
        let t = exportQueue[exportPosition]
        exportPosition += 1
        store.status = "正在导出（\(exportPosition)/\(exportQueue.count)）\(t.label)…"
        ModelTool.run(t.cmd, t.payload) { obj, err in
            if obj != nil && err.isEmpty { self.exportDone += 1 }
            else { self.exportFailed.append(t.label) }
            self.runNextBatchExport()
        }
    }

    func startBatchDownload() {
        let tasks = selectedDownloadTasks
        guard !tasks.isEmpty, !store.busy else { return }
        batchQueue = tasks; batchPosition = 0; batchDone = 0; batchFailed = []
        store.busy = true; store.statusIsError = false
        store.status = "开始批量下载 \(tasks.count) 项…"
        runNextBatchTask()
    }

    func runNextBatchTask() {
        if batchPosition >= batchQueue.count {
            let done = batchDone
            let fail = batchFailed
            store.busy = false; store.downloadName = ""; store.downloadPct = 0; store.downloadLabel = ""
            store.report(fail.isEmpty ? "已完成 \(done) 项下载" : "已完成 \(done) 项，失败 \(fail.count) 项：\(fail.joined(separator: "、"))", ok: fail.isEmpty)
            store.refresh(silent: true)
            store.loadSvcHub(q: svcHubQuery)
            store.loadSvcPretrain()
            store.loadSvcTrainPretrain()
            refreshSharedStores()
            selected.removeAll()
            return
        }
        let t = batchQueue[batchPosition]
        batchPosition += 1
        store.downloadName = t.key; store.downloadPct = 0; store.downloadLabel = t.label
        store.status = "正在批量下载（\(batchPosition)/\(batchQueue.count)）\(t.label)…"
        ModelTool.run(t.cmd, t.payload, onProgress: { pct, label in
            store.downloadPct = pct; store.downloadLabel = label
        }) { obj, err in
            if obj != nil && err.isEmpty { self.batchDone += 1 }
            else { self.batchFailed.append(t.label) }
            self.runNextBatchTask()
        }
    }

    func askBatchDelete() {
        let targets = selectedDeleteTargets
        guard !targets.isEmpty else { return }
        pendingDelete = PendingDelete(
            engine: "batch", name: "\(targets.count) 个模型",
            title: "删除所选 \(targets.count) 个模型？",
            detail: "将把选中的模型文件移到废纸篓，并清理对应配置文件。",
            batch: targets
        )
    }

    func runBatchDelete(_ items: [(engine: String, name: String)], index: Int, done: Int, failed: [String]) {
        if index >= items.count {
            store.busy = false
            store.report(failed.isEmpty ? "已删除 \(done) 个模型" : "已删除 \(done) 个，失败：\(failed.joined(separator: "、"))", ok: failed.isEmpty)
            store.refresh(silent: true)
            refreshSharedStores()
            selected.removeAll()
            return
        }
        let it = items[index]
        let cmd: String
        let payload: [String: Any]
        switch it.engine {
        case "msst": cmd = "msst_delete"; payload = ["model": it.name]
        case "pymss": cmd = "pymss_delete"; payload = ["name": it.name]
        case "svc": cmd = "svc_delete"; payload = ["model": it.name]
        case "lyric": cmd = "lyric_delete"; payload = ["id": it.name]
        default: cmd = "diff_delete"; payload = ["model": it.name]
        }
        store.busy = true; store.statusIsError = false
        store.status = "正在删除（\(index + 1)/\(items.count)）\(it.name)…"
        ModelTool.run(cmd, payload) { obj, err in
            let ok = (obj != nil && err.isEmpty)
            self.runBatchDelete(items, index: index + 1, done: done + (ok ? 1 : 0), failed: ok ? failed : failed + [it.name])
        }
    }

    func askDelete(engine: String, name: String, extra: String) {
        pendingDelete = PendingDelete(engine: engine, name: name, title: "删除模型：\(name)？", detail: "将删除模型记录并把文件移到废纸篓。\(extra)")
    }

    func performDelete(_ item: PendingDelete) {
        if item.engine == "batch" {
            runBatchDelete(item.batch, index: 0, done: 0, failed: [])
            return
        }
        let cmd: String
        let payload: [String: Any]
        switch item.engine {
        case "msst": cmd = "msst_delete"; payload = ["model": item.name]
        case "pymss": cmd = "pymss_delete"; payload = ["name": item.name]
        case "svc": cmd = "svc_delete"; payload = ["model": item.name]
        case "lyric": cmd = "lyric_delete"; payload = ["id": item.name]
        default: cmd = "diff_delete"; payload = ["model": item.name]
        }
        store.busy = true; store.status = "正在删除 \(item.name)…"; store.statusIsError = false
        ModelTool.run(cmd, payload) { obj, err in
            store.busy = false
            if let o = obj, err.isEmpty {
                store.report(o["message"] as? String ?? "已删除", ok: true)
                store.refresh(silent: true)
                refreshSharedStores()
            } else {
                store.report("删除失败：\(err)", ok: false)
            }
        }
    }

    func exportMSST(_ name: String) { exportCmd("msst_export", name) }
    func exportSVC(_ name: String) { exportCmd("svc_export", name) }
    func exportDiff(_ name: String) { exportCmd("diff_export", name) }

    func exportCmd(_ cmd: String, _ name: String) {
        guard let dest = pickFolder() else { return }
        store.busy = true; store.status = "正在导出 \(name)…"; store.statusIsError = false
        ModelTool.run(cmd, ["model": name, "dest": dest]) { obj, err in
            store.busy = false
            if let o = obj, err.isEmpty {
                store.report(o["message"] as? String ?? "已导出", ok: true)
            } else {
                store.report("导出失败：\(err)", ok: false)
            }
        }
    }

    func downloadRemote(_ name: String) {
        store.busy = true; store.status = "正在下载仓库模型 \(name)…"; store.statusIsError = false
        store.downloadName = name; store.downloadPct = 0; store.downloadLabel = "准备下载…"
        ModelTool.run("msst_download", ["name": name], onProgress: { pct, label in
            store.downloadPct = pct; store.downloadLabel = label
        }) { obj, err in
            store.busy = false; store.downloadName = ""; store.downloadPct = 0; store.downloadLabel = ""
            if let o = obj, err.isEmpty {
                store.report(o["message"] as? String ?? "下载完成", ok: true)
                store.refresh(silent: true)
                refreshSharedStores()
            } else {
                store.report("下载失败：\(err)", ok: false)
            }
        }
    }

    func downloadPyMSS(_ name: String) {
        store.busy = true; store.status = "正在下载 PyMSS 模型 \(name)…"; store.statusIsError = false
        store.downloadName = name; store.downloadPct = 0; store.downloadLabel = "准备下载…"
        ModelTool.run("pymss_download", ["name": name], onProgress: { pct, label in
            store.downloadPct = pct; store.downloadLabel = label
        }) { obj, err in
            store.busy = false; store.downloadName = ""; store.downloadPct = 0; store.downloadLabel = ""
            if let o = obj, err.isEmpty {
                store.report(o["message"] as? String ?? "下载完成", ok: true)
                store.refresh(silent: true)
                refreshSharedStores()
            } else {
                store.report("下载失败：\(err)", ok: false)
            }
        }
    }

    func downloadSvcHub(_ repoId: String, name: String) {
        store.busy = true; store.status = "正在下载 SVC 模型 \(name)…"; store.statusIsError = false
        store.downloadName = "svc:" + repoId; store.downloadPct = 0; store.downloadLabel = "准备下载…"
        ModelTool.run("svc_hub_download", ["repo_id": repoId], onProgress: { pct, label in
            store.downloadPct = pct; store.downloadLabel = label
        }) { obj, err in
            store.busy = false; store.downloadName = ""; store.downloadPct = 0; store.downloadLabel = ""
            if let o = obj, err.isEmpty {
                store.report(o["message"] as? String ?? "下载完成", ok: true)
                store.refresh(silent: true)
                store.loadSvcHub(q: svcHubQuery)
                refreshSharedStores()
            } else {
                store.report("下载失败：\(err)", ok: false)
            }
        }
    }

    func downloadSvcPretrain(_ id: String, name: String) {
        store.busy = true; store.status = "正在下载 SVC 底模 \(name)…"; store.statusIsError = false
        store.downloadName = "pretrain:" + id; store.downloadPct = 0; store.downloadLabel = "准备下载…"
        ModelTool.run("svc_pretrain_download", ["id": id], onProgress: { pct, label in
            store.downloadPct = pct; store.downloadLabel = label
        }) { obj, err in
            store.busy = false; store.downloadName = ""; store.downloadPct = 0; store.downloadLabel = ""
            if let o = obj, err.isEmpty {
                store.report(o["message"] as? String ?? "下载完成", ok: true)
                store.loadSvcPretrain()
                refreshSharedStores()
            } else {
                store.report("下载失败：\(err)", ok: false)
            }
        }
    }

    func downloadSvcTrainPretrain(_ id: String, name: String) {
        store.busy = true; store.status = "正在下载 SVC 训练底模 \(name)…"; store.statusIsError = false
        store.downloadName = "trainpretrain:" + id; store.downloadPct = 0; store.downloadLabel = "准备下载…"
        ModelTool.run("svc_train_pretrain_download", ["id": id], onProgress: { pct, label in
            store.downloadPct = pct; store.downloadLabel = label
        }) { obj, err in
            store.busy = false; store.downloadName = ""; store.downloadPct = 0; store.downloadLabel = ""
            if let o = obj, err.isEmpty {
                store.report(o["message"] as? String ?? "下载完成", ok: true)
                store.loadSvcTrainPretrain()
                refreshSharedStores()
            } else {
                store.report("下载失败：\(err)", ok: false)
            }
        }
    }

    func downloadLyric(_ id: String, name: String) {
        store.busy = true; store.status = "正在下载改词模型组件 \(name)…"; store.statusIsError = false
        store.downloadName = "lyric:" + id; store.downloadPct = 0; store.downloadLabel = "准备下载…"
        ModelTool.run("lyric_download", ["id": id], onProgress: { pct, label in
            store.downloadPct = pct; store.downloadLabel = label
        }) { obj, err in
            store.busy = false; store.downloadName = ""; store.downloadPct = 0; store.downloadLabel = ""
            if let o = obj, err.isEmpty {
                store.report(o["message"] as? String ?? "下载完成", ok: true)
                store.refresh(silent: true)
            } else {
                store.report("下载失败：\(err)", ok: false)
            }
        }
    }

    func refreshSharedStores() {
        msstStore.load(force: true)
        if !backend.running {
            svcStore.refresh(backend, secondMode: true, force: true)
        }
    }
}

struct ModelImportSheet: View {
    @Environment(\.dismiss) var dismiss
    let engine: String
    let onDone: (Bool) -> Void

    @State var weight = ""
    @State var config = ""
    @State var fastConfig = ""
    @State var category = "vocal"
    @State var modelType = "mel_band_roformer"
    @State var mainTrack = "vocals"
    @State var description = ""
    @State var diffsion = ""
    @State var diffConfig = ""
    @State var name = ""
    @State var overwrite = false
    @State var busy = false
    @State var error = ""

    var catOpts: [(String, String)] = [("vocal", "人声分离"), ("kara", "和声分离"), ("reverb", "混响分离"), ("other", "其他模型")]
    var typeOpts: [(String, String)] = [("mel_band_roformer", "mel_band_roformer"), ("bs_roformer", "bs_roformer"), ("bandit", "bandit"), ("apollo", "apollo")]

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(engine == "msst" ? "导入 MSST 模型" : (engine == "lyric" ? "导入改词模型" : "导入 SVC 模型")).font(.title3.weight(.bold))
            Text(engine == "msst" ? "权重会复制到 engines/msst/pretrain，并自动写入模型配置。" : (engine == "lyric" ? "模型包会解压到用户模型目录 ~/SkyMS/resources/models/LyricEdit，不写入 App。" : "权重和同名 JSON 会复制到 engines/svc/models；扩散模型为可选项。"))
                .font(.caption).foregroundColor(.secondary)

            if engine == "lyric" {
                HStack(spacing: 8) {
                    Button("选择改词模型包（.zip）…") { importLyricZip() }.disabled(busy)
                    Text("支持由改词模型页导出的 zip（包含 model/ 或 g2p/ 目录）").font(.caption).foregroundColor(.secondary)
                }
                CompactRow("") {
                    Toggle("覆盖已有文件", isOn: $overwrite).toggleStyle(.checkbox)
                }
                if !error.isEmpty {
                    Text(error).font(.caption).foregroundColor(.red).lineLimit(3).textSelection(.enabled)
                }
                HStack {
                    Spacer()
                    Button("关闭") { dismiss() }.disabled(busy)
                }
            } else {
            HStack(spacing: 8) {
                Button("选择模型包（.zip）一键导入…") { importZip() }.disabled(busy)
                Text("自动识别 MSST / SVC / 扩散模型并导入全部文件").font(.caption).foregroundColor(.secondary)
            }
            Divider()
            Text("或手动选择文件导入").font(.caption).foregroundColor(.secondary)

            CompactRow("权重文件") {
                TextField(engine == "msst" ? "选择 .ckpt / .chpt" : "选择 .pth", text: $weight).textFieldStyle(.roundedBorder).frame(width: 360)
                Button("选择…") {
                    if let p = pickFile(types: engine == "msst" ? ["ckpt","chpt"] : ["pth"]) {
                        weight = p
                        if name.isEmpty { name = (p as NSString).lastPathComponent }
                        if engine == "svc" && config.isEmpty {
                            let guess = (p as NSString).deletingPathExtension + ".json"
                            if FileManager.default.fileExists(atPath: guess) { config = guess }
                        }
                    }
                }
            }
            CompactRow(engine == "msst" ? "配置文件" : "JSON 配置") {
                TextField(engine == "msst" ? "选择模型 YAML 配置" : "选择同名 .json 配置", text: $config).textFieldStyle(.roundedBorder).frame(width: 360)
                Button("选择…") {
                    if let p = pickFile(types: engine == "msst" ? ["yaml","yml"] : ["json"]) { config = p }
                }
            }
            if engine == "msst" {
                CompactRow("fast 配置") {
                    TextField("可选", text: $fastConfig).textFieldStyle(.roundedBorder).frame(width: 360)
                    Button("选择…") { if let p = pickFile(types: ["yaml","yml"]) { fastConfig = p } }
                }
                CompactRow("模型分类") {
                    FixedPicker(options: catOpts, selection: $category, width: 360)
                }
                CompactRow("模型类型") {
                    FixedPicker(options: typeOpts, selection: $modelType, width: 360)
                }
                CompactRow("主轨名称") {
                    TextField("vocals / karaoke / instrumental …", text: $mainTrack).textFieldStyle(.roundedBorder).frame(width: 360)
                }
            } else {
                CompactRow("扩散模型") {
                    TextField("可选 .pt", text: $diffsion).textFieldStyle(.roundedBorder).frame(width: 360)
                    Button("选择…") { if let p = pickFile(types: ["pt"]) { diffsion = p } }
                }
                CompactRow("扩散配置") {
                    TextField("可选同名 .yaml", text: $diffConfig).textFieldStyle(.roundedBorder).frame(width: 360)
                    Button("选择…") { if let p = pickFile(types: ["yaml","yml"]) { diffConfig = p } }
                }
            }
            CompactRow("保存文件名") {
                TextField("默认使用源文件名", text: $name).textFieldStyle(.roundedBorder).frame(width: 360)
            }
            if engine == "msst" {
                CompactRow("模型描述") {
                    TextField("可选说明", text: $description).textFieldStyle(.roundedBorder).frame(width: 360)
                }
            }
            CompactRow("") {
                Toggle("覆盖已有文件", isOn: $overwrite).toggleStyle(.checkbox)
            }
            if !error.isEmpty {
                Text(error).font(.caption).foregroundColor(.red).lineLimit(3).textSelection(.enabled)
            }
            HStack {
                Spacer()
                Button("取消") { dismiss() }.disabled(busy)
                Button(busy ? "正在导入…" : "导入") { submit() }
                    .buttonStyle(SkyMSPrimaryButtonStyle())
                    .disabled(busy || weight.isEmpty || config.isEmpty)
            }
            }
        }
        .padding(20)
        .frame(width: 570)
    }

    func importLyricZip() {
        guard let p = pickFile(types: ["zip"]) else { return }
        busy = true; error = ""
        ModelTool.run("lyric_import", ["path": p, "overwrite": overwrite]) { obj, err in
            busy = false
            if let o = obj, err.isEmpty, (o["ok"] as? Bool ?? false) {
                onDone(true)
                dismiss()
            } else {
                error = err.isEmpty ? "导入失败" : err
                onDone(false)
            }
        }
    }

    func importZip() {
        guard let p = pickFile(types: ["zip"]) else { return }
        busy = true; error = ""
        ModelTool.run("zip_import", ["path": p, "overwrite": overwrite]) { obj, err in
            busy = false
            if let o = obj, err.isEmpty, (o["ok"] as? Bool ?? false) {
                onDone(true)
                dismiss()
            } else {
                error = err.isEmpty ? "导入失败" : err
                onDone(false)
            }
        }
    }

    func submit() {
        busy = true; error = ""
        var payload: [String: Any] = ["weight": weight, "config": config, "overwrite": overwrite]
        if !name.isEmpty { payload["name"] = name }
        let cmd: String
        if engine == "msst" {
            cmd = "msst_import"
            payload["fast_config"] = fastConfig
            payload["category"] = category
            payload["type"] = modelType
            payload["main_track"] = mainTrack
            payload["description"] = description
        } else {
            cmd = "svc_import"
            payload["diffusion"] = diffsion
            payload["diff_config"] = diffConfig
        }
        ModelTool.run(cmd, payload) { obj, err in
            busy = false
            if let o = obj, err.isEmpty, (o["ok"] as? Bool ?? false) {
                onDone(true)
                dismiss()
            } else {
                error = err.isEmpty ? "导入失败" : err
                onDone(false)
            }
        }
    }
}
