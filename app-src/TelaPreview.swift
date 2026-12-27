import SwiftUI
import AppKit
import AVFoundation
import QuartzCore

// MARK: - 小肥猴 Tela ANSI 半块字符实时预览 → NSImage

enum TelaHUDRenderer {
    private struct RGB {
        var r: UInt8 = 0
        var g: UInt8 = 0
        var b: UInt8 = 0
    }

    private static func parseParams(_ s: String) -> [Int] {
        if s.isEmpty { return [0] }
        return s.split(separator: ";", omittingEmptySubsequences: false).map { Int($0) ?? 0 }
    }

    private static func applySGR(_ p: [Int], fg: inout RGB, bg: inout RGB) {
        var i = 0
        while i < p.count {
            let c = p[i]
            if c == 0 {
                fg = RGB(r: 255, g: 255, b: 255)
                bg = RGB(r: 0, g: 0, b: 0)
            } else if c == 39 {
                fg = RGB(r: 255, g: 255, b: 255)
            } else if c == 49 {
                bg = RGB(r: 0, g: 0, b: 0)
            } else if c == 38, i + 4 < p.count, p[i + 1] == 2 {
                fg = RGB(r: UInt8(max(0, min(255, p[i + 2]))),
                         g: UInt8(max(0, min(255, p[i + 3]))),
                         b: UInt8(max(0, min(255, p[i + 4]))))
                i += 4
            } else if c == 48, i + 4 < p.count, p[i + 1] == 2 {
                bg = RGB(r: UInt8(max(0, min(255, p[i + 2]))),
                         g: UInt8(max(0, min(255, p[i + 3]))),
                         b: UInt8(max(0, min(255, p[i + 4]))))
                i += 4
            }
            i += 1
        }
    }

    /// 一行 HUD 只取前半部分半块字符（▀ 每个字符 = 上下两个像素），忽略右侧文字指标。
    private static func parseRow(_ row: String) -> [(RGB, RGB)] {
        let scalars = Array(row.unicodeScalars)
        var cells: [(RGB, RGB)] = []
        var fg = RGB(r: 255, g: 255, b: 255)
        var bg = RGB(r: 0, g: 0, b: 0)
        var i = 0
        while i < scalars.count {
            let u = scalars[i]
            if u.value == 0x1B {
                if i + 1 < scalars.count, scalars[i + 1] == "[" {
                    var j = i + 2
                    var params = ""
                    while j < scalars.count {
                        let v = scalars[j].value
                        if v >= 0x40 && v <= 0x7E { break }
                        params.unicodeScalars.append(scalars[j])
                        j += 1
                    }
                    if j < scalars.count {
                        if scalars[j] == "m" {
                            applySGR(parseParams(params), fg: &fg, bg: &bg)
                        }
                        i = j + 1
                        continue
                    }
                    break
                }
                i += 2
                continue
            }
            if u.value == 0x2580 { // ▀
                cells.append((fg, bg))
                i += 1
                continue
            }
            if u.value == 0x2588 { // █
                cells.append((fg, fg))
                i += 1
                continue
            }
            if u == " " {
                if cells.isEmpty {
                    i += 1
                    continue
                }
                break
            }
            if cells.isEmpty {
                i += 1
                continue
            }
            break
        }
        return cells
    }

    static func image(from rows: [String]) -> NSImage? {
        guard !rows.isEmpty else { return nil }
        let parsed = rows.prefix(120).map { parseRow($0) }
        let width = parsed.map { $0.count }.max() ?? 0
        guard width > 0 else { return nil }
        let height = parsed.count * 2
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        for (r, cells) in parsed.enumerated() {
            for (c, cell) in cells.enumerated() {
                let top = ((r * 2) * width + c) * 4
                pixels[top] = cell.0.r
                pixels[top + 1] = cell.0.g
                pixels[top + 2] = cell.0.b
                pixels[top + 3] = 255
                let bottom = (((r * 2 + 1) * width) + c) * 4
                pixels[bottom] = cell.1.r
                pixels[bottom + 1] = cell.1.g
                pixels[bottom + 2] = cell.1.b
                pixels[bottom + 3] = 255
            }
        }
        let data = Data(pixels) as CFData
        guard let provider = CGDataProvider(data: data) else { return nil }
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)
        guard let cg = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                               bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                               bitmapInfo: info, provider: provider, decode: nil,
                               shouldInterpolate: false, intent: .defaultIntent) else { return nil }
        return NSImage(cgImage: cg, size: NSSize(width: width, height: height))
    }
}

// MARK: - 内嵌视频播放器（AVPlayerLayer，自定义控制条）

final class TelaPreviewPlayerModel: ObservableObject {
    let player = AVPlayer()
    @Published var isPlaying = false
    @Published var current: Double = 0
    @Published var duration: Double = 0
    @Published var muted = false

    private var loadedPath = ""
    private var timeObserver: Any?
    private var endObserver: NSObjectProtocol?

    init() {
        player.actionAtItemEnd = .none
        timeObserver = player.addPeriodicTimeObserver(
            forInterval: CMTime(seconds: 0.1, preferredTimescale: 600), queue: .main
        ) { [weak self] t in
            guard let self else { return }
            let sec = t.seconds
            if sec.isFinite { self.current = max(0, sec) }
            if let d = self.player.currentItem?.duration.seconds, d.isFinite, d > 0, self.duration == 0 {
                self.duration = d
            }
            self.isPlaying = self.player.timeControlStatus == .playing
        }
    }

    deinit {
        if let o = timeObserver { player.removeTimeObserver(o) }
        if let e = endObserver { NotificationCenter.default.removeObserver(e) }
    }

    func load(path: String) {
        guard !path.isEmpty else { return }
        if path == loadedPath && player.currentItem != nil { return }
        loadedPath = path
        player.pause()
        isPlaying = false
        current = 0
        duration = 0
        if let e = endObserver {
            NotificationCenter.default.removeObserver(e)
            endObserver = nil
        }
        let item = AVPlayerItem(url: URL(fileURLWithPath: path))
        player.replaceCurrentItem(with: item)
        endObserver = NotificationCenter.default.addObserver(
            forName: .AVPlayerItemDidPlayToEndTime, object: item, queue: .main
        ) { [weak self] _ in
            guard let self else { return }
            self.player.seek(to: .zero)
            self.player.play()
        }
        player.isMuted = muted
        player.play()
        isPlaying = true
    }

    func stop() {
        player.pause()
        isPlaying = false
    }

    func toggle() {
        if player.timeControlStatus == .playing {
            player.pause()
            isPlaying = false
        } else {
            if duration > 0.05 && current >= duration - 0.08 {
                player.seek(to: .zero)
            }
            player.play()
            isPlaying = true
        }
    }

    func seek(to sec: Double) {
        let target = max(0, min(max(duration, 0), sec))
        current = target
        player.seek(to: CMTime(seconds: target, preferredTimescale: 600),
                    toleranceBefore: .zero, toleranceAfter: .zero)
    }

    func toggleMute() {
        muted.toggle()
        player.isMuted = muted
    }
}

struct TelaAVPlayerSurface: NSViewRepresentable {
    let player: AVPlayer

    func makeNSView(context: Context) -> TelaAVPlayerNSView {
        let v = TelaAVPlayerNSView()
        v.playerLayer.player = player
        return v
    }

    func updateNSView(_ nsView: TelaAVPlayerNSView, context: Context) {
        if nsView.playerLayer.player !== player { nsView.playerLayer.player = player }
    }
}

final class TelaAVPlayerNSView: NSView {
    var playerLayer: AVPlayerLayer { layer as! AVPlayerLayer }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        _ = layer
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    override func makeBackingLayer() -> CALayer {
        let l = AVPlayerLayer()
        l.videoGravity = .resizeAspect
        l.backgroundColor = NSColor.black.cgColor
        return l
    }
}

struct TelaVideoPlayerView: View {
    let path: String
    @StateObject private var model = TelaPreviewPlayerModel()

    private func timeText(_ s: Double) -> String {
        guard s.isFinite, s >= 0 else { return "0:00" }
        let t = Int(s.rounded())
        return String(format: "%d:%02d", t / 60, t % 60)
    }

    var body: some View {
        VStack(spacing: 0) {
            TelaAVPlayerSurface(player: model.player)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(Color.black)
            HStack(spacing: 7) {
                Button { model.toggle() } label: {
                    Image(systemName: model.isPlaying ? "pause.fill" : "play.fill")
                        .font(.system(size: 11, weight: .semibold))
                        .frame(width: 18, height: 18)
                }
                .buttonStyle(.borderless)
                .foregroundStyle(.white)
                .help(model.isPlaying ? "暂停" : "播放")

                Text(timeText(model.current))
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.78))
                    .frame(width: 34, alignment: .trailing)

                Slider(value: Binding(get: { model.current },
                                      set: { model.seek(to: $0) }),
                       in: 0...max(0.05, model.duration))
                    .controlSize(.mini)
                    .tint(.white)

                Text(timeText(model.duration))
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.78))
                    .frame(width: 34, alignment: .leading)

                Button { model.toggleMute() } label: {
                    Image(systemName: model.muted ? "speaker.slash.fill" : "speaker.wave.2.fill")
                        .font(.system(size: 11))
                }
                .buttonStyle(.borderless)
                .foregroundStyle(.white)
                .help(model.muted ? "取消静音" : "静音")
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
            .background(Color.black.opacity(0.92))
        }
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        .onAppear { model.load(path: path) }
        .onChange(of: path) { _, p in model.load(path: p) }
        .onDisappear { model.stop() }
    }
}

// MARK: - 历史记录缩略图

final class TelaThumbnailCache {
    static let shared = TelaThumbnailCache()
    private let cache = NSCache<NSString, NSImage>()
    private let queue = DispatchQueue(label: "com.skyms.tela.thumbnails", qos: .utility)
    private let imageExts: Set<String> = ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"]

    func cached(_ path: String) -> NSImage? {
        cache.object(forKey: path as NSString)
    }

    func load(_ path: String, completion: @escaping (NSImage?) -> Void) {
        if let img = cache.object(forKey: path as NSString) {
            completion(img)
            return
        }
        queue.async {
            var img: NSImage?
            let ext = (path as NSString).pathExtension.lowercased()
            if self.imageExts.contains(ext) {
                img = NSImage(contentsOfFile: path)
            } else {
                let asset = AVURLAsset(url: URL(fileURLWithPath: path))
                let gen = AVAssetImageGenerator(asset: asset)
                gen.appliesPreferredTrackTransform = true
                gen.maximumSize = CGSize(width: 180, height: 120)
                if let cg = try? gen.copyCGImage(at: CMTime(seconds: 0.2, preferredTimescale: 600), actualTime: nil) {
                    img = NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
                }
            }
            if let img { self.cache.setObject(img, forKey: path as NSString) }
            DispatchQueue.main.async { completion(img) }
        }
    }
}

struct TelaThumbnailView: View {
    let path: String
    @State private var image: NSImage?

    private var isImage: Bool {
        let ext = (path as NSString).pathExtension.lowercased()
        return ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"].contains(ext)
    }

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .fill(Color.black.opacity(0.30))
            if let image {
                Image(nsImage: image)
                    .resizable()
                    .aspectRatio(contentMode: .fill)
            } else {
                Image(systemName: isImage ? "photo" : "film")
                    .font(.system(size: 12))
                    .foregroundStyle(.secondary)
            }
        }
        .frame(width: 56, height: 40)
        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous)
            .strokeBorder(Color.white.opacity(0.10), lineWidth: 0.6))
        .onAppear { load() }
        .onChange(of: path) { _, _ in load() }
    }

    private func load() {
        let p = path
        if let img = TelaThumbnailCache.shared.cached(p) {
            image = img
            return
        }
        TelaThumbnailCache.shared.load(p) { img in
            guard path == p else { return }
            image = img
        }
    }
}

struct TelaImagePreview: View {
    let path: String
    @State private var image: NSImage?

    var body: some View {
        Group {
            if let image {
                Image(nsImage: image)
                    .resizable()
                    .interpolation(.medium)
                    .aspectRatio(contentMode: .fit)
                    .padding(6)
            } else {
                VStack(spacing: 6) {
                    Image(systemName: "photo").font(.title2).foregroundStyle(.secondary)
                    Text((path as NSString).lastPathComponent)
                        .font(.caption2).foregroundColor(.secondary)
                        .lineLimit(1).truncationMode(.middle)
                }
            }
        }
        .onAppear { image = NSImage(contentsOfFile: path) }
        .onChange(of: path) { _, p in image = NSImage(contentsOfFile: p) }
    }
}

// MARK: - 右侧预览窗

struct TelaPreviewPanel: View {
    let previewPath: String
    let meta: [String: Any]?
    let running: Bool
    let liveImage: NSImage?
    let progress: Double
    let progressLabel: String
    let onClear: () -> Void
    let onReuse: () -> Void
    let onUpscale: () -> Void
    let onLastFrame: () -> Void
    let onOpen: () -> Void
    let onReveal: () -> Void
    @State private var showLightbox = false
    @State private var showCompare = false

    private var isImage: Bool {
        let ext = (previewPath as NSString).pathExtension.lowercased()
        return ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"].contains(ext)
    }

    /// 可对比的原片：超分条目取 source，Remake / 换人条目取参考视频中的第一段视频。
    private var compareSource: String {
        guard !previewPath.isEmpty, let m = meta else { return "" }
        let imgExts: Set<String> = ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"]
        func ok(_ p: String) -> Bool { !p.isEmpty && FileManager.default.fileExists(atPath: p) && p != previewPath }
        if let src = m["source"] as? String, ok(src) { return src }
        if let refs = m["refs"] as? [String] {
            let wantImage = imgExts.contains((previewPath as NSString).pathExtension.lowercased())
            for r in refs where ok(r) {
                let isImg = imgExts.contains((r as NSString).pathExtension.lowercased())
                if isImg == wantImage { return r }
            }
        }
        return ""
    }

    private var title: String {
        if running { return "实时预览" }
        if previewPath.isEmpty { return "视频预览" }
        return isImage ? "图片预览" : "视频预览"
    }

    private var metaText: String {
        guard let m = meta else { return "历史记录 · 点击左侧条目切换预览" }
        var parts: [String] = []
        if let t = m["time_text"] as? String, !t.isEmpty { parts.append(t) }
        let w = telaInt(m["width"]) ?? 0
        let h = telaInt(m["height"]) ?? 0
        if w > 0 && h > 0 { parts.append("\(w)×\(h)") }
        let frames = telaInt(m["frames"]) ?? 0
        if frames > 0 { parts.append("\(frames) 帧") }
        let size = (m["size"] as? NSNumber)?.int64Value ?? 0
        if size > 0 { parts.append(telaBytes(size)) }
        let ml = m["mode_label"] as? String ?? (m["mode"] as? String ?? "")
        if !ml.isEmpty { parts.insert(ml, at: 0) }
        return parts.joined(separator: " · ")
    }

    var body: some View {
        SectionBox(title, icon: running ? "waveform" : (isImage ? "photo" : "play.rectangle")) {
            VStack(alignment: .leading, spacing: 10) {
                ZStack {
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .fill(Color.black.opacity(0.60))
                    if running {
                        if let liveImage {
                            Image(nsImage: liveImage)
                                .resizable()
                                .interpolation(.medium)
                                .aspectRatio(contentMode: .fit)
                                .padding(4)
                        } else {
                            VStack(spacing: 8) {
                                ProgressView().controlSize(.small)
                                Text("等待第一帧采样画面…")
                                    .font(.callout).foregroundStyle(.secondary)
                                Text("Tela 正在加载 / 编码文本，采样开始后实时显示")
                                    .font(.caption2).foregroundStyle(.secondary.opacity(0.8))
                                    .multilineTextAlignment(.center)
                            }
                            .padding(.horizontal, 16)
                        }
                    } else if !previewPath.isEmpty {
                        if isImage {
                            TelaImagePreview(path: previewPath)
                                .onTapGesture { showLightbox = true }
                                .help("点击在灯箱中放大查看（支持缩放 / 拖动）")
                        } else {
                            TelaVideoPlayerView(path: previewPath)
                        }
                    } else {
                        VStack(spacing: 8) {
                            Image(systemName: "film.stack")
                                .font(.system(size: 24, weight: .light))
                                .foregroundStyle(.secondary)
                            Text("生成完成后在此预览")
                                .font(.callout.weight(.medium))
                            Text("点击左侧历史记录可切换预览；视频支持内嵌播放与快进")
                                .font(.caption2).foregroundStyle(.secondary)
                                .multilineTextAlignment(.center)
                                .padding(.horizontal, 18)
                        }
                    }
                }
                .frame(maxWidth: .infinity)
                .frame(height: 300)
                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))

                if running {
                    HStack(spacing: 8) {
                        ProgressView(value: min(100, max(0, progress)), total: 100)
                            .progressViewStyle(.linear)
                        Text(String(format: "%.0f%%", min(100, max(0, progress))))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 38, alignment: .trailing)
                    }
                    Text(progressLabel.isEmpty ? "正在采样…" : progressLabel)
                        .font(.caption).foregroundStyle(.secondary)
                        .lineLimit(1)
                    Text("采样实时画面（Tela ANSI HUD）；完成后自动切换到成片")
                        .font(.caption2).foregroundStyle(.secondary.opacity(0.8))
                        .lineLimit(2)
                } else if !previewPath.isEmpty {
                    VStack(alignment: .leading, spacing: 3) {
                        Text((previewPath as NSString).lastPathComponent)
                            .font(.callout.weight(.medium))
                            .lineLimit(1).truncationMode(.middle)
                        Text(metaText)
                            .font(.caption2).foregroundStyle(.secondary)
                            .lineLimit(1).truncationMode(.middle)
                    }
                    HStack(spacing: 6) {
                        SkyMSSecondaryButton(title: "复用参数", action: onReuse).controlSize(.small)
                        SkyMSSecondaryButton(title: "超分…", action: onUpscale).controlSize(.small)
                        if isImage {
                            SkyMSSecondaryButton(title: "放大") { showLightbox = true }.controlSize(.small)
                        } else {
                            SkyMSSecondaryButton(title: "尾帧→首帧", action: onLastFrame).controlSize(.small)
                        }
                        Spacer(minLength: 0)
                    }
                    HStack(spacing: 6) {
                        if !compareSource.isEmpty {
                            SkyMSSecondaryButton(title: "对比原片") { showCompare = true }.controlSize(.small)
                        }
                        SkyMSSecondaryButton(title: "打开", action: onOpen).controlSize(.small)
                        SkyMSSecondaryButton(title: "访达", action: onReveal).controlSize(.small)
                        Spacer(minLength: 0)
                        SkyMSSecondaryButton(title: "清除预览", action: onClear).controlSize(.small)
                    }
                    if (meta?["mode"] as? String) == "ref" {
                        let se = meta?["swap_engine"] as? String ?? ""
                        if se == "viggle_swap" || se == "viggle_edit" || (meta?["remake"] as? Bool ?? false) {
                            Text("角色替换成片 · 可点左侧历史右键续写 / 配音，或点「对比原片」查看前后差异")
                                .font(.caption2).foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                } else {
                    Text("预览窗口为空。生成一次或点击历史记录即可显示成片。")
                        .font(.caption2).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .sheet(isPresented: $showLightbox) {
            TelaLightboxSheet(path: previewPath,
                              title: (previewPath as NSString).lastPathComponent,
                              onOpenExternal: onOpen)
        }
        .sheet(isPresented: $showCompare) {
            TelaCompareSheet(originalPath: compareSource, resultPath: previewPath)
        }
    }
}