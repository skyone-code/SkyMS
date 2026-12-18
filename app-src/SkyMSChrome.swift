import SwiftUI
import AppKit

// MARK: - macOS 26 窗口与页头（参照 SkyCC 默认模式：毛玻璃 vibrancy + 半透面板，不用玻璃皮肤）

enum SkyMSChromeTheme {
    /// 毛玻璃蒙色（对齐 SkyCC 默认模式 mistTint：浅色 0xf2f3f5 / 深色 0x1e1f21）
    static let mistTint = Color(nsColor: NSColor(name: nil) { appearance in
        let isDark = appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
        return isDark
            ? NSColor(srgbRed: 0x1e / 255.0, green: 0x1f / 255.0, blue: 0x21 / 255.0, alpha: 1)
            : NSColor(srgbRed: 0xf2 / 255.0, green: 0xf3 / 255.0, blue: 0xf5 / 255.0, alpha: 1)
    })
}

/// NSVisualEffectView：underWindowBackground + behindWindow（半透模糊毛玻璃，非 Liquid Glass）。
struct SkyMSVibrancyView: NSViewRepresentable {
    func makeNSView(context: Context) -> NSVisualEffectView {
        let v = SkyMSOcclusionAwareVibrancy()
        v.material = .underWindowBackground
        v.blendingMode = .behindWindow
        v.state = .active
        return v
    }
    func updateNSView(_ nsView: NSVisualEffectView, context: Context) {}
}

/// 遮挡感知：窗口完全被盖住 / 最小化 / App 隐藏时暂停 behindWindow 模糊合成。
final class SkyMSOcclusionAwareVibrancy: NSVisualEffectView {
    private var observers: [NSObjectProtocol] = []

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        uninstallObservers()
        guard let w = window else { return }
        let nc = NotificationCenter.default
        let refresh: (Notification) -> Void = { [weak self, weak w] _ in
            guard let self, let w else { return }
            let visible = w.occlusionState.contains(.visible) && !w.isMiniaturized
            let shouldHide = !visible
            if self.isHidden != shouldHide { self.isHidden = shouldHide }
        }
        observers.append(nc.addObserver(forName: NSWindow.didChangeOcclusionStateNotification,
                                       object: w, queue: .main, using: refresh))
        observers.append(nc.addObserver(forName: NSWindow.didMiniaturizeNotification,
                                       object: w, queue: .main, using: refresh))
        observers.append(nc.addObserver(forName: NSWindow.didDeminiaturizeNotification,
                                       object: w, queue: .main, using: refresh))
        observers.append(nc.addObserver(forName: NSApplication.didHideNotification,
                                       object: nil, queue: .main, using: refresh))
        observers.append(nc.addObserver(forName: NSApplication.didUnhideNotification,
                                       object: nil, queue: .main, using: refresh))
    }

    private func uninstallObservers() {
        for o in observers { NotificationCenter.default.removeObserver(o) }
        observers.removeAll()
    }

    deinit {
        for o in observers { NotificationCenter.default.removeObserver(o) }
    }
}

// MARK: - 窗口标题栏配置

enum SkyMSWindowStyle {
    private static func isTarget(_ w: NSWindow) -> Bool {
        !(w is NSPanel) && w.styleMask.contains(.titled) && w.frame.width > 400
    }

    static func apply(to window: NSWindow) {
        if !window.styleMask.contains(.fullSizeContentView) {
            window.styleMask.insert(.fullSizeContentView)
        }
        window.toolbarStyle = .unified
        window.titleVisibility = .hidden
        if #available(macOS 26.0, *) {
            window.titlebarAppearsTransparent = true
            window.isOpaque = false
            window.backgroundColor = .clear
        }
    }

    static func sync(attempt: Int = 0) {
        var matched = false
        for w in NSApp.windows where isTarget(w) {
            apply(to: w)
            matched = true
        }
        if !matched && attempt < 20 {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.1) {
                sync(attempt: attempt + 1)
            }
        }
    }
}

// MARK: - Sky CC 默认模式壳层 modifier

struct SkyMSPageBackgroundModifier: ViewModifier {
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @Environment(\.colorScheme) private var colorScheme

    func body(content: Content) -> some View {
        ZStack {
            if reduceTransparency {
                Color(nsColor: .windowBackgroundColor).ignoresSafeArea()
            } else {
                SkyMSVibrancyView().ignoresSafeArea()
                SkyMSChromeTheme.mistTint.opacity(0.35).ignoresSafeArea()
                // 两团很轻的静态光晕，让毛玻璃底下有层次，不使用动态模糊。
                RadialGradient(
                    colors: [
                        Color(red: 0.28, green: 0.56, blue: 1.0).opacity(colorScheme == .dark ? 0.16 : 0.10),
                        Color.clear
                    ],
                    center: .topTrailing,
                    startRadius: 0,
                    endRadius: 620
                )
                .ignoresSafeArea()
                RadialGradient(
                    colors: [
                        Color(red: 0.55, green: 0.36, blue: 1.0).opacity(colorScheme == .dark ? 0.11 : 0.07),
                        Color.clear
                    ],
                    center: .bottomLeading,
                    startRadius: 0,
                    endRadius: 560
                )
                .ignoresSafeArea()
            }
            content
        }
    }
}

extension View {
    /// 整窗毛玻璃底（SkyCC 默认模式：系统 behindWindow 磨砂 + 35% 本色蒙层）。
    func skyMSPageBackground() -> some View {
        modifier(SkyMSPageBackgroundModifier())
    }

    /// 侧边栏上探进标题栏（红绿灯落进侧边栏，Finder 同形态）。
    @ViewBuilder
    func skyMSSidebarTopExtend() -> some View {
        if #available(macOS 26.0, *) {
            self.ignoresSafeArea(.container, edges: .top)
        } else {
            self
        }
    }

    /// 侧边栏半透底色：叠在毛玻璃底座上，不用 glassEffect / Liquid Glass。
    func skyMSSidebarGlass() -> some View {
        modifier(SkyMSSidebarTintModifier())
    }

    /// 页头标题栏：safeAreaBar 自绘条，内容可从其下滚过。
    /// 顺序固定：ignoresSafeArea 套在 safeAreaBar 外层；trailing 加 fixedSize 防按钮截断。
    @ViewBuilder
    func skyMSPageHeader<Trailing: View>(title: String, sub: String, icon: String = "sparkles",
                                        @ViewBuilder trailing: () -> Trailing) -> some View {
        let trailingView = trailing()
        let iconTile = ZStack {
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .fill(SkyMSTheme.tileGradient)
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(Color.white.opacity(0.28), lineWidth: 0.8)
            Image(systemName: icon)
                .font(.system(size: 19, weight: .semibold))
                .foregroundStyle(.white)
        }
        .frame(width: 44, height: 44)
        .shadow(color: SkyMSTheme.accent.opacity(0.32), radius: 10, x: 0, y: 5)
        .accessibilityHidden(true)

        let titleStack = HStack(alignment: .center, spacing: 13) {
            iconTile
            VStack(alignment: .leading, spacing: 3) {
                Text(title)
                    .font(.system(size: 21, weight: .bold))
                    .foregroundStyle(.primary)
                    .lineLimit(1)
                Text(sub)
                    .font(.system(size: 11.5))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .minimumScaleFactor(0.82)
            }
        }
        if #available(macOS 26.0, *) {
            let trailingStyled = trailingView
                .fixedSize(horizontal: true, vertical: false)
            let bar = HStack(alignment: .center, spacing: 12) {
                titleStack
                Spacer(minLength: 12)
                trailingStyled
            }
            .padding(.leading, 22)
            .padding(.trailing, 30)
            .padding(.top, 14)
            .padding(.bottom, 10)
            .frame(maxWidth: .infinity, alignment: .center)
            self
                .safeAreaBar(edge: .top) { bar }
                .ignoresSafeArea(.container, edges: .top)
        } else {
            let trailingStyled = trailingView
                .fixedSize(horizontal: true, vertical: false)
                .padding(.trailing, 30)
            self
                .toolbar {
                    ToolbarItem(placement: .navigation) { titleStack.padding(.top, 8) }
                    ToolbarItem(placement: .primaryAction) { trailingStyled }
                }
        }
    }

    func skyMSPageHeader(title: String, sub: String, icon: String = "sparkles") -> some View {
        skyMSPageHeader(title: title, sub: sub, icon: icon) { EmptyView() }
    }
}

private struct SkyMSSidebarTintModifier: ViewModifier {
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @Environment(\.colorScheme) private var colorScheme
    func body(content: Content) -> some View {
        let isDark = colorScheme == .dark
        content.background(
            ZStack {
                if reduceTransparency {
                    Color(nsColor: .windowBackgroundColor).opacity(0.96)
                } else {
                    // 与卡片同一套亮度参数（SkyCC Next）：半透底 + 柔光
                    SkyMSChromeTheme.mistTint.opacity(isDark ? 0.38 : 0.66)
                    (isDark ? Color.black : Color.white).opacity(isDark ? 0.06 : 0.16)
                }
            }
            .ignoresSafeArea(edges: [.top, .bottom])
        )
    }
}

// MARK: - macOS 26 系统侧栏附加玻璃壳清理（SkyCC Next 同款）

struct SkyMSSidebarChromeClearer: NSViewRepresentable {
    func makeNSView(context: Context) -> ProbeView { ProbeView() }
    func updateNSView(_ nsView: ProbeView, context: Context) { nsView.scheduleApply() }

    final class ProbeView: NSView {
        private var applyWork: DispatchWorkItem?

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            scheduleApply()
        }

        override func viewDidMoveToSuperview() {
            super.viewDidMoveToSuperview()
            scheduleApply()
        }

        func scheduleApply() {
            applyWork?.cancel()
            let work = DispatchWorkItem { [weak self] in self?.applyNow() }
            applyWork = work
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.08, execute: work)
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.45) { [weak self] in self?.applyNow() }
        }

        private func applyNow() {
            guard let root = window?.contentView else { return }
            func walk(_ v: NSView) {
                let name = String(describing: type(of: v))
                if name == "NSBlurryAlleywayView" {
                    v.isHidden = true
                }
                if #available(macOS 26.0, *), name == "NSContainerConcentricGlassEffectView",
                   let g = v as? NSGlassEffectView {
                    g.style = .clear
                    g.tintColor = .clear
                }
                for sub in v.subviews { walk(sub) }
            }
            walk(root)
        }
    }
}

extension View {
    /// 去掉 macOS 26 系统自动套在侧栏上的附加玻璃/背板，保留应用自己的半透底。
    func skyMSSidebarClearSystemChrome() -> some View {
        background(SkyMSSidebarChromeClearer().allowsHitTesting(false))
    }
}