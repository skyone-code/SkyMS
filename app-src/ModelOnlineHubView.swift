import SwiftUI
import AppKit

/// 模型管理里的通用在线音色库（RVC / So-VITS-SVC）
/// 数据源：魔搭 ModelScope + Hugging Face 镜像（hf-mirror）；下载走统一镜像兜底。
struct ModelOnlineHubView: View {
    let kind: String                 // "rvc" | "svc"
    var externallyBusy: Bool = false
    var onBusyChange: (Bool) -> Void = { _ in }
    var onInstalled: () -> Void = {}

    @State private var query = ""
    @State private var sourceFilter = "all"
    @State private var results: [[String: Any]] = []
    @State private var warning = ""
    @State private var searchLoading = false
    @State private var didSearch = false

    @State private var expandedKey = ""
    @State private var fileLoadingKey = ""
    @State private var packagesByKey: [String: [[String: Any]]] = [:]
    @State private var fileInfoByKey: [String: [String: Any]] = [:]
    @State private var fileWarnings: [String: String] = [:]
    @State private var packageQuery = ""

    @State private var busy = false
    @State private var downloadKey = ""
    @State private var downloadPct = 0.0
    @State private var downloadLabel = ""
    @State private var status = ""
    @State private var statusError = false

    private var isRVC: Bool { kind == "rvc" }

    private var sectionTitle: String {
        isRVC ? "在线音色库 · RVC（魔搭 / HF 镜像）" : "在线音色库 · So-VITS-SVC（魔搭 / HF 镜像）"
    }

    private var searchPlaceholder: String {
        isRVC ? "搜索 RVC 音色模型，如：原神、周深、Taylor Swift" : "搜索 So-VITS-SVC 模型，如：原神、崩坏、Hanser"
    }

    private var externalURL: URL? {
        if isRVC { return URL(string: "https://voice-models.com/") }
        return URL(string: "https://hf-mirror.com/models?search=so-vits-svc")
    }

    private var externalLabel: String {
        isRVC ? "Voice-Models.com 浏览" : "HF 镜像网页浏览"
    }

    private var filteredResults: [[String: Any]] {
        results.filter { item in
            if sourceFilter == "all" { return true }
            return (item["source"] as? String ?? "") == sourceFilter
        }
    }

    private func repoKey(_ item: [String: Any]) -> String {
        let src = item["source"] as? String ?? ""
        let repo = item["repo_id"] as? String ?? ""
        return src + "::" + repo
    }

    private func packageRowKey(_ item: [String: Any], _ pkg: [String: Any]) -> String {
        let main = pkg["main"] as? String ?? ""
        let archive = pkg["archive"] as? String ?? ""
        return repoKey(item) + "::" + (main.isEmpty ? archive : main)
    }

    private func hubBytes(_ n: Int64) -> String {
        if n <= 0 { return "—" }
        return ByteCountFormatter.string(fromByteCount: n, countStyle: .file)
    }

    private func runSearch() {
        guard !searchLoading else { return }
        searchLoading = true
        warning = ""
        didSearch = true
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
        ModelTool.run("hub_search", ["kind": kind, "q": q]) { obj, err in
            searchLoading = false
            if let o = obj, err.isEmpty {
                results = (o["results"] as? [[String: Any]]) ?? []
                warning = (o["warning"] as? String) ?? ""
            } else {
                results = []
                warning = err.isEmpty ? "搜索失败，请稍后重试" : err
            }
        }
    }

    private func loadFiles(_ item: [String: Any], _ key: String) {
        guard fileLoadingKey != key else { return }
        let src = item["source"] as? String ?? ""
        let repo = item["repo_id"] as? String ?? ""
        fileLoadingKey = key
        fileWarnings[key] = ""
        ModelTool.run("hub_files", ["kind": kind, "source": src, "repo_id": repo]) { obj, err in
            fileLoadingKey = ""
            if let o = obj, err.isEmpty {
                packagesByKey[key] = (o["packages"] as? [[String: Any]]) ?? []
                fileInfoByKey[key] = [
                    "total": o["total_packages"] ?? 0,
                    "truncated": o["truncated"] ?? false,
                    "file_count": o["file_count"] ?? 0,
                ]
                fileWarnings[key] = (o["warning"] as? String) ?? ""
            } else {
                fileWarnings[key] = err.isEmpty ? "读取仓库文件失败" : err
            }
        }
    }

    private func toggleExpand(_ item: [String: Any]) {
        let k = repoKey(item)
        if expandedKey == k {
            expandedKey = ""
            return
        }
        expandedKey = k
        packageQuery = ""
        if packagesByKey[k] == nil && fileLoadingKey != k {
            loadFiles(item, k)
        }
    }

    private func markInstalled(_ key: String, main: String, archive: String) {
        guard var arr = packagesByKey[key] else { return }
        for i in arr.indices {
            let pMain = arr[i]["main"] as? String ?? ""
            let pArch = arr[i]["archive"] as? String ?? ""
            if (!main.isEmpty && pMain == main) || (!archive.isEmpty && pArch == archive) {
                arr[i]["installed"] = true
            }
        }
        packagesByKey[key] = arr
    }

    private func startDownload(_ item: [String: Any], _ pkg: [String: Any]) {
        guard !busy && !externallyBusy else { return }
        let k = repoKey(item)
        let src = item["source"] as? String ?? ""
        let repo = item["repo_id"] as? String ?? ""
        let name = pkg["name"] as? String ?? ""
        let main = pkg["main"] as? String ?? ""
        let archive = pkg["archive"] as? String ?? ""
        let rk = packageRowKey(item, pkg)
        busy = true
        onBusyChange(true)
        downloadKey = rk
        downloadPct = 0
        downloadLabel = "准备下载…"
        status = ""
        statusError = false
        var payload: [String: Any] = ["kind": kind, "source": src, "repo_id": repo, "name": name]
        if !main.isEmpty { payload["main"] = main }
        if !archive.isEmpty { payload["archive"] = archive }
        ModelTool.run("hub_download", payload, onProgress: { pct, label in
            downloadPct = pct
            downloadLabel = label
        }) { obj, err in
            busy = false
            onBusyChange(false)
            downloadKey = ""
            downloadPct = 0
            downloadLabel = ""
            if let o = obj, err.isEmpty, (o["ok"] as? Bool) == true {
                status = (o["message"] as? String) ?? "下载完成"
                statusError = false
                markInstalled(k, main: main, archive: archive)
                onInstalled()
            } else {
                status = err.isEmpty ? "下载失败" : err
                statusError = true
            }
        }
    }

    private func packages(_ key: String) -> [[String: Any]] {
        let all = packagesByKey[key] ?? []
        let q = packageQuery.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return all }
        return all.filter { p in
            let fields = ["name", "main", "archive", "index", "config", "diff"]
            return fields.contains { f in
                ((p[f] as? String) ?? "").lowercased().contains(q)
            }
        }
    }

    private func packageSubtitle(_ pkg: [String: Any]) -> String {
        if isRVC {
            if (pkg["kind"] as? String ?? "") == "zip" {
                return "ZIP 压缩包 · 下载后自动解压 .pth / .index"
            }
            let idx = pkg["index"] as? String ?? ""
            return idx.isEmpty ? "权重 .pth · 未匹配到检索索引" : "权重 .pth + 检索索引 .index"
        }
        var parts = ["权重 .pth + 配置 .json"]
        if !((pkg["diff"] as? String) ?? "").isEmpty {
            let y = (pkg["diff_config"] as? String) ?? ""
            parts.append(y.isEmpty ? "含扩散 .pt" : "含扩散 .pt + 扩散配置 .yaml")
        }
        return parts.joined(separator: " · ")
    }

    var body: some View {
        SectionBox(sectionTitle, icon: "globe") {
            HStack(spacing: 8) {
                Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                TextField(searchPlaceholder, text: $query)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 260)
                    .onSubmit { runSearch() }
                Button("搜索") { runSearch() }.disabled(searchLoading)
                FixedPicker(options: [("all", "全部来源"), ("modelscope", "魔搭 ModelScope"), ("hf", "HF 镜像")],
                            selection: $sourceFilter, width: 170) { _ in }
                Spacer(minLength: 6)
                if let url = externalURL {
                    Button(externalLabel) { NSWorkspace.shared.open(url) }.controlSize(.small)
                }
            }
            Text(isRVC
                 ? "社区音色模型来自 ModelScope 与 Hugging Face 镜像（hf-mirror），下载后自动归类到 RVC 的 weights / indices 目录；版权与声音使用授权请自行确认。"
                 : "社区 So-VITS-SVC 模型来自 ModelScope 与 Hugging Face 镜像（hf-mirror），下载时自动配对 .pth + .json 并识别扩散模型；版权与声音使用授权请自行确认。")
                .font(.caption).foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            if searchLoading {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.small)
                    Text("正在搜索魔搭 ModelScope 与 HF 镜像…").font(.caption).foregroundColor(.secondary)
                }.padding(.vertical, 4)
            }
            if !warning.isEmpty {
                Text(warning).font(.caption).foregroundColor(.orange).fixedSize(horizontal: false, vertical: true)
            }
            if !status.isEmpty {
                Text(status)
                    .font(.caption)
                    .foregroundColor(statusError ? .orange : .green)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if didSearch && !searchLoading && filteredResults.isEmpty && warning.isEmpty {
                Text(isRVC ? "没有搜索到相关 RVC 仓库，可试试「rvc + 角色名」或英文名。" : "没有搜索到相关 So-VITS-SVC 仓库，可试试「so-vits-svc」「svc + 角色名」或英文名。")
                    .font(.caption).foregroundColor(.secondary).padding(.vertical, 4)
            }

            if !filteredResults.isEmpty {
                HStack(spacing: 8) {
                    Text("仓库（\(filteredResults.count) / \(results.count)）").font(.caption).foregroundColor(.secondary)
                    Spacer()
                    if !expandedKey.isEmpty { Text("展开仓库可直接查看模型包并下载").font(.caption).foregroundColor(.secondary) }
                }.padding(.top, 2)
                Divider()
                LazyVStack(alignment: .leading, spacing: 0) {
                    ForEach(Array(filteredResults.enumerated()), id: \.offset) { idx, item in
                        repoRow(item)
                        if idx < filteredResults.count - 1 { Divider() }
                    }
                }
            }
        }
        .onAppear {
            if !didSearch { runSearch() }
        }
    }

    @ViewBuilder
    private func repoRow(_ item: [String: Any]) -> some View {
        let src = item["source"] as? String ?? ""
        let srcLabel = item["source_label"] as? String ?? (src == "hf" ? "HF 镜像" : "魔搭")
        let repo = item["repo_id"] as? String ?? ""
        let name = item["name"] as? String ?? repo
        let desc = item["desc"] as? String ?? ""
        let downloads = (item["downloads"] as? NSNumber)?.intValue ?? 0
        let likes = (item["likes"] as? NSNumber)?.intValue ?? 0
        let url = item["url"] as? String ?? ""
        let k = repoKey(item)
        let expanded = expandedKey == k

        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 8) {
                Text(srcLabel)
                    .font(.caption2.weight(.semibold))
                    .padding(.horizontal, 6).padding(.vertical, 2)
                    .background(src == "hf" ? Color.blue.opacity(0.18) : Color.orange.opacity(0.20), in: Capsule())
                    .foregroundStyle(src == "hf" ? Color.blue : Color.orange)
                VStack(alignment: .leading, spacing: 1) {
                    Text(name).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle)
                    if name != repo {
                        Text(repo).font(.caption).foregroundColor(.secondary).lineLimit(1).truncationMode(.middle)
                    }
                }
                Spacer(minLength: 8)
                if downloads > 0 {
                    Text("下载 \(downloads)").font(.caption).foregroundColor(.secondary)
                }
                if likes > 0 {
                    Text("♥ \(likes)").font(.caption).foregroundColor(.secondary)
                }
                if !url.isEmpty, let u = URL(string: url) {
                    Button {
                        NSWorkspace.shared.open(u)
                    } label: { Image(systemName: "arrow.up.right.square") }
                        .buttonStyle(.borderless).controlSize(.small).help("打开仓库网页")
                }
                Button(expanded ? "收起" : "查看文件") { toggleExpand(item) }.controlSize(.small)
            }
            if !desc.isEmpty {
                Text(desc).font(.caption).foregroundColor(.secondary).lineLimit(2).truncationMode(.tail)
            }
            if expanded {
                filePanel(item, k)
            }
        }
        .padding(.vertical, 6).padding(.horizontal, 4)
    }

    @ViewBuilder
    private func filePanel(_ item: [String: Any], _ k: String) -> some View {
        let loading = fileLoadingKey == k
        let warn = fileWarnings[k] ?? ""
        let list = packages(k)
        let info = fileInfoByKey[k] ?? [:]
        let total = (info["total"] as? NSNumber)?.intValue ?? (packagesByKey[k]?.count ?? 0)
        let truncated = (info["truncated"] as? Bool) ?? false
        let fileCount = (info["file_count"] as? NSNumber)?.intValue ?? 0

        VStack(alignment: .leading, spacing: 6) {
            if loading {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.small)
                    Text("正在读取仓库文件列表…").font(.caption).foregroundColor(.secondary)
                }
            }
            if !warn.isEmpty {
                Text(warn).font(.caption).foregroundColor(.orange)
            }
            if !loading && (packagesByKey[k]?.isEmpty == false) {
                HStack(spacing: 8) {
                    Text("共 \(total) 个模型包").font(.caption).foregroundColor(.secondary)
                    if truncated {
                        Text("（仅显示前 \(packagesByKey[k]?.count ?? 0) 个，输入关键词筛选）")
                            .font(.caption).foregroundColor(.orange)
                    }
                    if fileCount > 0 {
                        Text("· 仓库文件 \(fileCount) 个").font(.caption).foregroundColor(.secondary)
                    }
                    Spacer(minLength: 8)
                    if (packagesByKey[k]?.count ?? 0) > 8 {
                        HStack(spacing: 4) {
                            Image(systemName: "line.3.horizontal.decrease.circle").foregroundStyle(.secondary).font(.caption)
                            TextField("筛选当前仓库模型…", text: $packageQuery)
                                .textFieldStyle(.roundedBorder).frame(width: 180).controlSize(.small)
                            if !packageQuery.isEmpty {
                                Button("清除") { packageQuery = "" }.controlSize(.mini)
                            }
                        }
                    }
                }
                if list.isEmpty && !packageQuery.isEmpty {
                    Text("没有匹配“\(packageQuery)”的模型包").font(.caption).foregroundColor(.secondary).padding(.vertical, 3)
                }
                LazyVStack(alignment: .leading, spacing: 0) {
                    ForEach(Array(list.enumerated()), id: \.offset) { idx, pkg in
                        packageRow(item, pkg)
                        if idx < list.count - 1 { Divider() }
                    }
                }
            }
        }
        .padding(.leading, 10)
        .padding(.vertical, 6)
        .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(Color.primary.opacity(0.045)))
        .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(Color.primary.opacity(0.08), lineWidth: 0.8))
    }

    @ViewBuilder
    private func packageRow(_ item: [String: Any], _ pkg: [String: Any]) -> some View {
        let name = pkg["name"] as? String ?? ""
        let main = pkg["main"] as? String ?? ""
        let archive = pkg["archive"] as? String ?? ""
        let size = (pkg["total_size"] as? NSNumber)?.int64Value ?? 0
        let installed = (pkg["installed"] as? Bool) ?? false
        let rk = packageRowKey(item, pkg)

        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text(name).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle)
                        if installed {
                            Text("已安装").font(.caption2.weight(.semibold))
                                .padding(.horizontal, 5).padding(.vertical, 1)
                                .background(Color.green.opacity(0.20), in: Capsule())
                                .foregroundStyle(.green)
                        }
                    }
                    Text(packageSubtitle(pkg)).font(.caption).foregroundColor(.secondary).lineLimit(1).truncationMode(.tail)
                    Text(main.isEmpty ? archive : main)
                        .font(.caption2).foregroundColor(.secondary.opacity(0.75)).lineLimit(1).truncationMode(.middle)
                        .help(main.isEmpty ? archive : main)
                }.frame(maxWidth: .infinity, alignment: .leading)
                Text(hubBytes(size)).font(.subheadline).foregroundColor(.secondary).frame(width: 76, alignment: .trailing)
                Button(installed ? "重新下载" : "下载") { startDownload(item, pkg) }
                    .controlSize(.small)
                    .disabled(busy || externallyBusy)
                    .frame(width: 76, alignment: .trailing)
            }
            if busy && downloadKey == rk {
                HStack(spacing: 6) {
                    ProgressView(value: min(100, max(0, downloadPct)), total: 100).frame(width: 220)
                    Text(downloadLabel.isEmpty ? String(format: "%.0f%%", downloadPct) : downloadLabel)
                        .font(.caption).foregroundColor(.secondary).lineLimit(1)
                }
            }
        }
        .padding(.vertical, 5).padding(.horizontal, 4)
    }
}