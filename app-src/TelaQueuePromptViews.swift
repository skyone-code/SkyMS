import SwiftUI
import AppKit
import AVFoundation

// MARK: - 生图分辨率网格（与后端 tela_bridge.py 保持一致）

enum TelaImageGrid {
    static let aspectOptions: [(String, String)] = [
        ("9:16", "竖屏 9:16"), ("3:4", "竖屏 3:4"), ("4:3", "横屏 4:3"),
        ("16:9", "横屏 16:9"), ("21:9", "超宽 21:9"), ("1:1", "方形 1:1"),
        ("source", "跟随参考图（原图尺寸）"), ("custom", "自定义（用下方宽高）")
    ]
    static let mpOptions: [(String, String)] = [
        ("1mp", "1 MP"), ("2mp", "2 MP"), ("4mp", "4 MP（推荐）"), ("6mp", "6 MP"),
        ("8mp", "8 MP"), ("12mp", "12 MP"), ("16mp", "16 MP"),
        ("source", "跟随参考图（源像素面积）"), ("custom", "自定义（用下方宽高）")
    ]
    static let map: [String: String] = [
        "9:16|1mp": "736x1312", "9:16|2mp": "1088x1920", "9:16|4mp": "1536x2720",
        "9:16|6mp": "1856x3296", "9:16|8mp": "2144x3808", "9:16|12mp": "2592x4608", "9:16|16mp": "3072x5440",
        "3:4|1mp": "864x1152", "3:4|2mp": "1248x1664", "3:4|4mp": "1728x2304",
        "3:4|6mp": "2112x2816", "3:4|8mp": "2432x3264", "3:4|12mp": "3008x4000", "3:4|16mp": "3456x4608",
        "4:3|1mp": "1152x864", "4:3|2mp": "1664x1248", "4:3|4mp": "2304x1728",
        "4:3|6mp": "2816x2112", "4:3|8mp": "3264x2432", "4:3|12mp": "4000x3008", "4:3|16mp": "4608x3456",
        "16:9|1mp": "1312x736", "16:9|2mp": "1920x1088", "16:9|4mp": "2560x1440",
        "16:9|6mp": "3296x1856", "16:9|8mp": "3840x2176", "16:9|12mp": "4608x2592", "16:9|16mp": "5120x2880",
        "21:9|1mp": "1536x672", "21:9|2mp": "2176x928", "21:9|4mp": "3040x1312",
        "21:9|6mp": "3744x1600", "21:9|8mp": "4320x1856", "21:9|12mp": "5280x2272", "21:9|16mp": "6112x2624",
        "1:1|1mp": "1024x1024", "1:1|2mp": "1408x1408", "1:1|4mp": "2048x2048",
        "1:1|6mp": "2464x2464", "1:1|8mp": "2816x2816", "1:1|12mp": "3456x3456", "1:1|16mp": "4096x4096"
    ]
    static func resolve(aspect: String, mp: String) -> (Int, Int)? {
        guard aspect != "source", aspect != "custom", mp != "source", mp != "custom",
              let s = map["\(aspect)|\(mp)"] else { return nil }
        let p = s.split(separator: "x").compactMap { Int($0) }
        return p.count == 2 ? (p[0], p[1]) : nil
    }
}

// MARK: - 系统通知

func telaNotify(title: String, body: String, sound: Bool) {
    if sound { NSSound(named: "Glass")?.play() }
    let esc = { (s: String) in s.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"") }
    let script = "display notification \"\(esc(body))\" with title \"\(esc(title))\""
    DispatchQueue.global(qos: .utility).async {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        p.arguments = ["-e", script]
        try? p.run()
    }
}

// MARK: - 提示词展开编辑（大窗口 + 素材标签快捷插入）

struct TelaPromptExpandSheet: View {
    @Binding var text: String
    let tags: [String]
    let onClose: () -> Void
    @Environment(\.dismiss) private var dismiss

    private var charCount: Int { text.count }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("提示词展开编辑", systemImage: "text.alignleft")
                    .font(.title3.weight(.semibold))
                Spacer()
                Text("\(charCount) 字符")
                    .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
            }
            if !tags.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        Text("插入引用：").font(.caption).foregroundStyle(.secondary)
                        ForEach(tags, id: \.self) { t in
                            SkyMSSecondaryButton(title: t) {
                                if !text.isEmpty && !text.hasSuffix(" ") && !text.hasSuffix("\n") { text += " " }
                                text += t + " "
                            }
                            .controlSize(.small)
                        }
                    }
                }
            }
            TextEditor(text: $text)
                .font(.system(size: 12))
                .scrollContentBackground(.hidden)
                .padding(8)
                .skyMSInnerPanel(radius: 10)
            Text("支持多行描述；可用 <Picture n> / <Video n> / <Audio n> 引用上方槽位素材，对白写 <d>[Chinese] 台词</d>。此处编辑与主界面提示词实时同步。")
                .font(.caption).foregroundStyle(.secondary)
            HStack {
                SkyMSSecondaryButton(title: "粘贴剪贴板") {
                    if let s = NSPasteboard.general.string(forType: .string) { text += s }
                }
                SkyMSSecondaryButton(title: "清空") { text = "" }.disabled(text.isEmpty)
                Spacer()
                Button("完成") { onClose(); dismiss() }
                    .buttonStyle(SkyMSPrimaryButtonStyle())
                    .keyboardShortcut(.defaultAction)
            }
        }
        .padding(18)
        .frame(minWidth: 760, idealWidth: 820, minHeight: 520, idealHeight: 600)
    }
}

// MARK: - 图片灯箱（缩放 / 平移 / 双击复原）

struct TelaLightboxSheet: View {
    let path: String
    let title: String
    let onOpenExternal: () -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var zoom: CGFloat = 1.0
    @State private var lastZoom: CGFloat = 1.0
    @State private var offset: CGSize = .zero
    @State private var lastOffset: CGSize = .zero
    @State private var image: NSImage?

    var body: some View {
        VStack(spacing: 8) {
            HStack(spacing: 10) {
                Label(title, systemImage: "photo")
                    .font(.headline).lineLimit(1).truncationMode(.middle)
                Spacer()
                Text(String(format: "%.1f×", zoom)).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                Slider(value: $zoom, in: 0.5...6.0).frame(width: 150)
                SkyMSSecondaryButton(title: "适应") { zoom = 1; offset = .zero; lastZoom = 1; lastOffset = .zero }
                SkyMSSecondaryButton(title: "系统预览") { onOpenExternal() }
                SkyMSSecondaryButton(title: "关闭") { dismiss() }.keyboardShortcut(.cancelAction)
            }
            .padding(.horizontal, 12).padding(.top, 10)
            ZStack {
                Color.black
                if let image {
                    Image(nsImage: image)
                        .resizable()
                        .aspectRatio(contentMode: .fit)
                        .scaleEffect(zoom)
                        .offset(offset)
                        .gesture(DragGesture()
                            .onChanged { v in offset = CGSize(width: lastOffset.width + v.translation.width, height: lastOffset.height + v.translation.height) }
                            .onEnded { _ in lastOffset = offset })
                        .gesture(MagnificationGesture()
                            .onChanged { v in zoom = max(0.5, min(6.0, lastZoom * v)) }
                            .onEnded { _ in lastZoom = zoom })
                        .onTapGesture(count: 2) {
                            zoom = 1; offset = .zero; lastZoom = 1; lastOffset = .zero
                        }
                } else {
                    ProgressView()
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 8))
            .padding(.horizontal, 12).padding(.bottom, 12)
        }
        .frame(minWidth: 780, idealWidth: 900, minHeight: 560, idealHeight: 660)
        .onAppear { image = NSImage(contentsOfFile: path) }
        .onChange(of: path) { _, p in image = NSImage(contentsOfFile: p) }
    }
}

// MARK: - 原片 / 成片并排对比

struct TelaCompareSheet: View {
    let originalPath: String
    let resultPath: String
    @Environment(\.dismiss) private var dismiss
    @State private var originalImage: NSImage?
    @State private var resultImage: NSImage?

    private func isImage(_ p: String) -> Bool {
        ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"].contains((p as NSString).pathExtension.lowercased())
    }

    var body: some View {
        VStack(spacing: 10) {
            HStack {
                Label("原片 / 成片对比", systemImage: "rectangle.split.2x1")
                    .font(.title3.weight(.semibold))
                Spacer()
                SkyMSSecondaryButton(title: "关闭") { dismiss() }.keyboardShortcut(.cancelAction)
            }
            HStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("原片 · \((originalPath as NSString).lastPathComponent)")
                        .font(.caption.weight(.medium)).lineLimit(1).truncationMode(.middle)
                    ZStack {
                        RoundedRectangle(cornerRadius: 8).fill(Color.black)
                        if isImage(originalPath) {
                            if let originalImage {
                                Image(nsImage: originalImage).resizable().aspectRatio(contentMode: .fit)
                            }
                        } else {
                            TelaVideoPlayerView(path: originalPath)
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                VStack(alignment: .leading, spacing: 4) {
                    Text("成片 · \((resultPath as NSString).lastPathComponent)")
                        .font(.caption.weight(.medium)).lineLimit(1).truncationMode(.middle)
                    ZStack {
                        RoundedRectangle(cornerRadius: 8).fill(Color.black)
                        if isImage(resultPath) {
                            if let resultImage {
                                Image(nsImage: resultImage).resizable().aspectRatio(contentMode: .fit)
                            }
                        } else {
                            TelaVideoPlayerView(path: resultPath)
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            }
            Text("左右两侧独立播放/暂停，可分别拖动进度对比人物替换、动作迁移或超分前后效果。")
                .font(.caption).foregroundStyle(.secondary)
        }
        .padding(14)
        .frame(minWidth: 900, idealWidth: 1040, minHeight: 560, idealHeight: 640)
        .onAppear {
            originalImage = NSImage(contentsOfFile: originalPath)
            resultImage = NSImage(contentsOfFile: resultPath)
        }
    }
}
