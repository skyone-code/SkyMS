import SwiftUI
import AppKit
import AVFoundation

/// Lightweight one-shot runner for source provider commands.
final class SourceTool {
    static func run(_ cmd: String, _ payload: [String: Any], completion: @escaping ([String: Any]?, String) -> Void) {
        let json: String
        if let d = try? JSONSerialization.data(withJSONObject: payload), let s = String(data: d, encoding: .utf8) { json = s } else { json = "{}" }
        DispatchQueue.global().async {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: ROOT + "/svc-macos")
            p.arguments = [ROOT + "/app-src/music_source.py", cmd, json]
            p.currentDirectoryURL = URL(fileURLWithPath: ROOT)
            let pipe = Pipe(); p.standardOutput = pipe; p.standardError = pipe
            var env = ProcessInfo.processInfo.environment
            env["PYTHONUNBUFFERED"] = "1"
            p.environment = env
            do { try p.run() } catch {
                DispatchQueue.main.async { completion(nil, "启动失败：\(error.localizedDescription)") }
                return
            }
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            p.waitUntilExit()
            let text = String(data: data, encoding: .utf8) ?? ""
            var obj: [String: Any]? = nil
            for line in text.split(whereSeparator: { $0 == "\n" || $0 == "\r" }) {
                let s = String(line)
                if s.hasPrefix("@@JSON@@") {
                    let body = String(s.dropFirst(8))
                    if let d = body.data(using: .utf8), let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
                        obj = o
                    }
                }
            }
            let err = obj?["error"] as? String
            let msg = err ?? (p.terminationStatus != 0 ? String(text.suffix(300)) : "")
            DispatchQueue.main.async { completion(obj, msg) }
        }
    }
}

final class SourceStore: ObservableObject {
    @Published var provider = "5sing"
    @Published var keyword = ""
    @Published var category = "全部"
    @Published var sort = "1"
    @Published var results: [[String: Any]] = []
    @Published var total = 0
    @Published var currentPage = 1
    @Published var status = ""
    @Published var statusIsError = false
    @Published var downloadedPath = ""
    @Published var downloadedName = ""
    @Published var outDir = SOURCE_DOWNLOAD_DIR
    @Published var didAutoSearch = false
}

struct SourceView: View {
    @Environment(AppState.self) private var appState
    @EnvironmentObject var store: SourceStore
    @State var providers: [(String, String)] = [("5sing", "5sing")]
    @State var searching = false
    @State var downloadingID = ""
    @State var resolvingID = ""
    @State var playingID = ""
    @State var player: AVPlayer?

    let categories: [(String, String)] = [("全部", "全部分类"), ("原创", "原创"), ("翻唱", "翻唱"), ("伴奏", "伴奏")]
    let sortOptions: [(String, String)] = [("1", "最高人气"), ("2", "最多收藏"), ("3", "最多下载"), ("4", "最新上传")]
    var metricTitle: String { store.sort == "2" ? "收藏" : (store.sort == "3" ? "下载" : "人气") }
    let pageSize = 10
    var totalPages: Int { max(1, Int(ceil(Double(store.total) / Double(pageSize)))) }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ScrollView {
                VStack(spacing: 10) {
                    SectionBox("搜索") {
                        CompactRow("音源平台", help: "音源适配层，可继续扩展其他平台") {
                            FixedPicker(options: providers, selection: $store.provider, width: 340)
                        }
                        CompactRow("搜索关键词") {
                            TextField("输入歌名、歌手或关键词", text: $store.keyword).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 140, maxWidth: 340)
                                .onSubmit { search() }
                            Button("搜索") { search() }.buttonStyle(SkyMSPrimaryButtonStyle()).disabled(searching || store.keyword.trimmingCharacters(in: .whitespaces).isEmpty)
                            if searching { ProgressView().controlSize(.small) }
                        }
                        CompactRow("歌曲分类", help: "区分原创 / 翻唱 / 伴奏") {
                            FixedPicker(options: categories, selection: $store.category, width: 340, onChange: { _ in if !store.results.isEmpty { search() } })
                            Text("用于区分翻唱、原创与伴奏").font(.caption).foregroundColor(.secondary)
                        }
                        CompactRow("排序方式", help: "最高人气 / 最多收藏 / 最多下载 / 最新上传") {
                            FixedPicker(options: sortOptions, selection: $store.sort, width: 340, onChange: { _ in if !store.results.isEmpty { search() } })
                            Text("按 5sing 官方排行榜字段排序").font(.caption).foregroundColor(.secondary)
                        }
                        CompactRow("下载保存目录") {
                            TextField("", text: $store.outDir).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 140, maxWidth: 340)
                            SkyMSSecondaryButton(title: "选择文件夹…") { if let p = pickFolder(startDir: store.outDir) { store.outDir = p } }.fixedSize()
                            SkyMSSecondaryButton(title: "在访达打开") { NSWorkspace.shared.open(URL(fileURLWithPath: store.outDir)) }.fixedSize()
                            SkyMSSecondaryButton(title: "恢复默认") { store.outDir = SOURCE_DOWNLOAD_DIR }.disabled(store.outDir == SOURCE_DOWNLOAD_DIR).fixedSize()
                        }
                        if !store.status.isEmpty {
                            HStack(spacing: 8) {
                                Spacer().frame(width: 128)
                                Image(systemName: store.statusIsError ? "exclamationmark.triangle.fill" : "checkmark.circle.fill")
                                    .foregroundColor(store.statusIsError ? .orange : .green).font(.caption)
                                Text(store.status).font(.caption).foregroundColor(store.statusIsError ? .orange : .secondary)
                                    .lineLimit(2).textSelection(.enabled)
                                Spacer()
                            }
                        }
                    }
                    SectionBox("搜索结果") {
                        HStack(spacing: 12) {
                            Text("标题").frame(maxWidth: .infinity, alignment: .leading)
                            Text("演唱").frame(width: 120, alignment: .leading)
                            Text("分类").frame(width: 66, alignment: .leading)
                            Text(metricTitle).frame(width: 86, alignment: .trailing)
                            Text("操作").frame(width: 142, alignment: .center)
                        }
                        .font(.subheadline.weight(.medium)).foregroundColor(.secondary)
                        .padding(.horizontal, 8).padding(.vertical, 4)
                        .background(Color.gray.opacity(0.08))
                        Divider()
                        if store.results.isEmpty {
                            HStack {
                                Spacer()
                                Text(searching ? "正在搜索…" : "输入关键词开始搜索").font(.caption).foregroundColor(.secondary).padding(.vertical, 22)
                                Spacer()
                            }
                        } else {
                            VStack(spacing: 0) {
                                ForEach(Array(store.results.enumerated()), id: \.offset) { idx, item in
                                    resultRow(item, idx: idx)
                                    if idx < store.results.count - 1 { Divider().opacity(0.45) }
                                }
                            }
                        }
                        if store.total > 0 {
                            HStack(spacing: 10) {
                                Text("共 \(store.total) 首，第 \(store.currentPage) / \(totalPages) 页").font(.caption2).foregroundColor(.secondary)
                                Spacer()
                                SkyMSSecondaryButton(title: "上一页") { search(page: store.currentPage - 1) }
                                    .disabled(searching || store.currentPage <= 1)
                                Text("\(store.currentPage) / \(totalPages)").font(.caption2).foregroundColor(.secondary).frame(minWidth: 52)
                                SkyMSSecondaryButton(title: "下一页") { search(page: store.currentPage + 1) }
                                    .disabled(searching || store.currentPage >= totalPages)
                            }
                            .padding(.top, 6)
                        }
                    }
                }
                .padding(16)
            }
            .skyMSPageHeader(title: "音源", sub: "可扩展音源适配层 · 当前接入 5sing · 搜索、试听、下载并接入分离与翻唱", icon: "music.note.list") {
                if !store.downloadedPath.isEmpty {
                    SkyMSSecondaryButton(title: "在访达显示") { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: store.downloadedPath)]) }
                    SkyMSSecondaryButton(title: "前往人声分离") { appState.tab = 0 }
                    Button("前往一键翻唱") { appState.tab = 4 }.buttonStyle(SkyMSPrimaryButtonStyle())
                }
            }
            if !store.downloadedPath.isEmpty {
                HStack(spacing: 10) {
                    Image(systemName: "arrow.down.circle.fill").foregroundColor(.green)
                    Text("已下载并接入：\(store.downloadedName)").font(.caption).lineLimit(1)
                    Spacer()
                }
                .padding(.horizontal, 16)
            }
        }
        .onAppear {
            loadProviders()
            if let k = (ProcessInfo.processInfo.environment["SKYMS_SOURCE_KEYWORD"] ?? ProcessInfo.processInfo.environment["MSST_SVC_SOURCE_KEYWORD"]), !k.isEmpty, !store.didAutoSearch {
                store.didAutoSearch = true
                store.keyword = k
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.8) { search() }
            }
        }
        .onDisappear {
            player?.pause(); player = nil; playingID = ""
        }
    }

    @ViewBuilder
    func resultRow(_ item: [String: Any], idx: Int) -> some View {
        let id = (item["songid"] as? String) ?? ""
        let typ = (item["type"] as? String) ?? "未知"
        let title = (item["title"] as? String) ?? ""
        let singer = (item["singer"] as? String) ?? ""
        let metricKey: String = store.sort == "2" ? "collect_cnt" : (store.sort == "3" ? "download_cnt" : "popularity")
        let popNum = (item[metricKey] as? NSNumber)?.doubleValue ?? 0
        let isPlaying = playingID == id
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 1) {
                Text(title).font(.callout.weight(.medium)).lineLimit(1)
                if let origin = item["origin"] as? String, !origin.isEmpty {
                    Text("原唱：\(origin)").font(.caption2).foregroundColor(.secondary).lineLimit(1)
                }
            }.frame(maxWidth: .infinity, alignment: .leading)
            Text(singer).font(.callout).lineLimit(1).frame(width: 120, alignment: .leading)
            Text(typ).font(.subheadline.weight(.medium))
                .padding(.horizontal, 6).padding(.vertical, 2)
                .background(RoundedRectangle(cornerRadius: 4).fill(typeColor(typ).opacity(0.15)))
                .foregroundColor(typeColor(typ))
                .frame(width: 66, alignment: .leading)
            Text(formatCount(popNum)).font(.subheadline).monospacedDigit().foregroundColor(.secondary)
                .frame(width: 86, alignment: .trailing)
            HStack(spacing: 6) {
                SkyMSSecondaryButton(title: isPlaying ? "停止" : "试听") { preview(item) }
                    .disabled(searching || resolvingID == id)
                SkyMSSecondaryButton(title: downloadingID == id ? "下载中…" : "下载") { download(item) }
                    .disabled(!downloadingID.isEmpty || searching)
            }.frame(width: 142, alignment: .center)
        }
        .padding(.horizontal, 8).padding(.vertical, 5)
        .background(idx % 2 == 0 ? Color.clear : Color.gray.opacity(0.035))
    }

    func typeColor(_ t: String) -> Color {
        switch t {
        case "翻唱": return .blue
        case "伴奏": return .orange
        case "原创": return .green
        default: return .secondary
        }
    }
    func formatCount(_ v: Double) -> String {
        if v >= 1_0000_0000 { return String(format: "%.1f亿", v / 1_0000_0000) }
        if v >= 1_0000 { return String(format: "%.1f万", v / 1_0000) }
        return "\(Int(v))"
    }
    func loadProviders() {
        SourceTool.run("providers", [:]) { obj, _ in
            if let arr = obj?["providers"] as? [[String: Any]], !arr.isEmpty {
                let opts = arr.compactMap { p -> (String, String)? in
                    guard let id = p["id"] as? String else { return nil }
                    return (id, p["name"] as? String ?? id)
                }
                if !opts.isEmpty { providers = opts; if !opts.contains(where: { $0.0 == store.provider }) { store.provider = opts[0].0 } }
            }
        }
    }
    func search(page: Int = 1) {
        let kw = store.keyword.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !kw.isEmpty, !searching else { return }
        let targetPage = max(1, page)
        searching = true; store.status = ""; store.statusIsError = false
        SourceTool.run("search", ["provider": store.provider, "keyword": kw, "category": store.category, "sort": store.sort, "page": targetPage]) { obj, err in
            searching = false
            if !err.isEmpty { store.status = err; store.statusIsError = true; store.results = []; store.total = 0; store.currentPage = 1; return }
            store.results = (obj?["items"] as? [[String: Any]]) ?? []
            store.total = (obj?["total"] as? NSNumber)?.intValue ?? store.results.count
            store.currentPage = (obj?["page"] as? NSNumber)?.intValue ?? targetPage
            if store.results.isEmpty { store.status = "没有找到匹配歌曲"; store.statusIsError = true }
        }
    }
    func preview(_ item: [String: Any]) {
        let id = (item["songid"] as? String) ?? ""
        if playingID == id {
            player?.pause(); player = nil; playingID = ""; return
        }
        player?.pause(); player = nil; playingID = ""; resolvingID = id
        store.status = "正在解析试听地址：\((item["title"] as? String) ?? "")"; store.statusIsError = false
        SourceTool.run("resolve", ["provider": store.provider, "songid": id, "songtype": item["type_ename"] as? String ?? "fc"]) { obj, err in
            resolvingID = ""
            if !err.isEmpty { store.status = "试听失败：\(err)"; store.statusIsError = true; return }
            if let u = obj?["url"] as? String, let url = URL(string: u), !u.isEmpty {
                player = AVPlayer(url: url)
                player?.play(); playingID = id
                store.status = "正在试听：\((item["title"] as? String) ?? "") - \((item["singer"] as? String) ?? "")"; store.statusIsError = false
            } else {
                store.status = "试听失败：\((obj?["error"] as? String) ?? "未获取到音频地址")"; store.statusIsError = true
            }
        }
    }
    func download(_ item: [String: Any]) {
        let id = (item["songid"] as? String) ?? ""
        guard downloadingID.isEmpty else { return }
        downloadingID = id
        store.status = "正在下载：\((item["title"] as? String) ?? "") …"; store.statusIsError = false
        let dir = store.outDir.trimmingCharacters(in: .whitespaces).isEmpty ? SOURCE_DOWNLOAD_DIR : store.outDir
        SourceTool.run("download", ["provider": store.provider, "item": item, "out_dir": dir]) { obj, err in
            downloadingID = ""
            if !err.isEmpty { store.status = "下载失败：\(err)"; store.statusIsError = true; return }
            if let p = obj?["path"] as? String, !p.isEmpty {
                store.downloadedPath = p
                store.downloadedName = obj?["filename"] as? String ?? (p as NSString).lastPathComponent
                // Chain into both separation and one-click cover pages automatically.
                appState.pendingMSSTInput = p
                appState.pendingPyMSSInput = p
                appState.pendingPipelineInput = p
                store.status = "已下载：\(store.downloadedName)，已自动接入人声分离 / PyMSS / 一键翻唱输入"; store.statusIsError = false
            } else {
                store.status = "下载失败：返回数据异常"; store.statusIsError = true
            }
        }
    }
}
