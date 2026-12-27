import SwiftUI
import AppKit

// MARK: - Sky MS 视觉主题
// 与 SkyCC 共用同一套视觉语言：蓝紫渐变、半透卡片、同色系状态渐变、紧凑按钮。

enum SkyMSTheme {
    static let accent = Color(red: 0.31, green: 0.54, blue: 1.0)
    static let accentAlt = Color(red: 0.52, green: 0.38, blue: 1.0)

    static let accentGradient = LinearGradient(
        colors: [accent, accentAlt],
        startPoint: .topLeading,
        endPoint: .bottomTrailing
    )

    static let tileGradient = LinearGradient(
        colors: [
            Color(red: 0.34, green: 0.63, blue: 1.0),
            Color(red: 0.55, green: 0.40, blue: 1.0)
        ],
        startPoint: .topLeading,
        endPoint: .bottomTrailing
    )
}

// MARK: - 颜色工具

extension Color {
    init(hex: UInt32, alpha: Double = 1.0) {
        self.init(.sRGB,
                  red: Double((hex >> 16) & 0xFF) / 255,
                  green: Double((hex >> 8) & 0xFF) / 255,
                  blue: Double(hex & 0xFF) / 255,
                  opacity: alpha)
    }

    /// 同色系渐变：保持色相不变，只沿饱和度/明度变化（亮一档 → 浓郁一档），
    /// 不靠透明度衰减成背景灰。状态条、进度条、Chip 填充统一使用。
    func skyHueGradient(startPoint: UnitPoint = .leading,
                        endPoint: UnitPoint = .trailing) -> LinearGradient {
        guard let ns = NSColor(self).usingColorSpace(.sRGB) else {
            return LinearGradient(colors: [self, self.opacity(0.72)],
                                  startPoint: startPoint, endPoint: endPoint)
        }
        var h: CGFloat = 0, s: CGFloat = 0, b: CGFloat = 0, a: CGFloat = 0
        ns.getHue(&h, saturation: &s, brightness: &b, alpha: &a)
        if s < 0.06 {
            let light = Color(nsColor: NSColor(hue: h, saturation: 0,
                                               brightness: min(1, b * 1.08 + 0.06), alpha: 1))
            let deep = Color(nsColor: NSColor(hue: h, saturation: 0,
                                              brightness: max(0.22, b * 0.82), alpha: 1))
            return LinearGradient(colors: [light, deep], startPoint: startPoint, endPoint: endPoint)
        }
        let light = Color(nsColor: NSColor(hue: h,
                                           saturation: min(1, max(0.18, s * 0.78)),
                                           brightness: min(1, b * 1.06 + 0.08),
                                           alpha: 1))
        let deep = Color(nsColor: NSColor(hue: h,
                                          saturation: min(1, s * 1.06 + 0.04),
                                          brightness: max(0.32, b * 0.86),
                                          alpha: 1))
        return LinearGradient(colors: [light, deep], startPoint: startPoint, endPoint: endPoint)
    }
}

// MARK: - 卡片

struct SkyMSCardModifier: ViewModifier {
    @Environment(\.colorScheme) private var colorScheme

    func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: 18, style: .continuous)
        let isDark = colorScheme == .dark
        // 与 SkyCC Next 同源：单层半透底 + 柔光 + 统一提亮，无多层渐变/大阴影。
        content
            .background {
                ZStack {
                    shape.fill(SkyMSChromeTheme.mistTint.opacity(isDark ? 0.38 : 0.66))
                    shape.fill((isDark ? Color.black : Color.white).opacity(isDark ? 0.06 : 0.16))
                    shape.fill(Color.white.opacity(isDark ? 0.065 : 0.04))
                }
            }
            .overlay(
                shape.strokeBorder(Color.white.opacity(isDark ? 0.20 : 0.68), lineWidth: 0.8)
                    .allowsHitTesting(false)
            )
    }
}

extension View {
    /// 统一的半透卡片底、描边与柔和阴影。
    func skyMSCard() -> some View {
        modifier(SkyMSCardModifier())
    }

    /// 卡片内嵌面板：10 圆角 + 3.5% 轻底 + 6% 描边，无阴影。
    func skyMSInnerPanel(radius: CGFloat = 12) -> some View {
        modifier(SkyMSInnerPanelModifier(radius: radius))
    }
}

struct SkyMSInnerPanelModifier: ViewModifier {
    var radius: CGFloat = 12
    @Environment(\.colorScheme) private var colorScheme
    func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
        let isDark = colorScheme == .dark
        content
            .background(shape.fill(Color.primary.opacity(isDark ? 0.048 : 0.032)))
            .overlay(shape.strokeBorder(Color.primary.opacity(isDark ? 0.08 : 0.07), lineWidth: 0.8))
    }
}

/// 卡片内二级分组标题。
struct SkyMSSectionLabel: View {
    var text: String
    var sub: String? = nil
    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 6) {
            Text(text)
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(.secondary)
            if let sub {
                Text(sub)
                    .font(.system(size: 10.5))
                    .foregroundStyle(.tertiary)
            }
            Spacer(minLength: 0)
        }
    }
}

// MARK: - 主按钮

struct SkyMSPrimaryButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 12, weight: .semibold))
            .foregroundStyle(.white)
            .padding(.horizontal, 10)
            .frame(height: 24)
            .background(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .fill(SkyMSTheme.accentGradient)
                    .opacity(isEnabled ? 1 : 0.42)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .strokeBorder(
                        LinearGradient(
                            colors: [Color.white.opacity(0.34), Color.white.opacity(0.04)],
                            startPoint: .top,
                            endPoint: .bottom
                        ),
                        lineWidth: 0.7
                    )
            )
            .shadow(color: SkyMSTheme.accent.opacity(isEnabled ? 0.22 : 0), radius: 4, x: 0, y: 1)
            .opacity(configuration.isPressed ? 0.82 : 1)
            .scaleEffect(configuration.isPressed ? 0.985 : 1)
            .animation(.easeOut(duration: 0.12), value: configuration.isPressed)
    }
}

// MARK: - 次按钮

struct SkyMSSecondaryButton: View {
    var title: String
    var icon: String? = nil
    var isActive = false
    var width: CGFloat? = nil
    var action: () -> Void
    @Environment(\.isEnabled) private var isEnabled

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                if let icon { Image(systemName: icon) }
                Text(title)
            }
            .font(.system(size: 12, weight: .semibold))
            .foregroundStyle(isActive ? Color.white : Color.primary)
            .padding(.horizontal, 10)
            .frame(width: width, height: 24)
            .background(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .fill(isActive ? AnyShapeStyle(SkyMSTheme.accentGradient) : AnyShapeStyle(Color.primary.opacity(0.055)))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .strokeBorder(isActive ? Color.white.opacity(0.24) : Color.primary.opacity(0.08), lineWidth: 0.8)
            )
            .opacity(isEnabled ? 1 : 0.45)
        }
        .buttonStyle(.plain)
    }
}

// MARK: - 多选模式切换按钮

struct SkyMSToggleChipStyle: ButtonStyle {
    let active: Bool
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 12, weight: .semibold))
            .foregroundStyle(active ? Color.white : Color.primary)
            .padding(.horizontal, 10)
            .frame(height: 24)
            .background {
                if active {
                    RoundedRectangle(cornerRadius: 7, style: .continuous)
                        .fill(SkyMSTheme.accentGradient)
                } else {
                    RoundedRectangle(cornerRadius: 7, style: .continuous)
                        .fill(Color.primary.opacity(0.055))
                }
            }
            .overlay(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .strokeBorder(active ? Color.white.opacity(0.26) : Color.primary.opacity(0.08), lineWidth: 0.7)
            )
            .opacity(isEnabled ? (configuration.isPressed ? 0.80 : 1) : 0.45)
            .scaleEffect(configuration.isPressed ? 0.985 : 1)
            .animation(.easeOut(duration: 0.12), value: configuration.isPressed)
    }
}

// MARK: - 卡片标题栏图标按钮

struct SkyMSHeaderIconButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 11, weight: .semibold))
            .foregroundStyle(Color.primary.opacity(configuration.isPressed ? 0.95 : 0.72))
            .frame(width: 22, height: 20)
            .background(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(Color.primary.opacity(configuration.isPressed ? 0.11 : 0.055))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .strokeBorder(Color.primary.opacity(0.08), lineWidth: 0.8)
            )
            .opacity(isEnabled ? 1 : 0.4)
    }
}

// MARK: - 页头刷新按钮

struct SkyMSRefreshButton: View {
    var help: String = "刷新"
    var disabled: Bool = false
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: "arrow.clockwise")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(SkyMSTheme.accent)
        }
        .buttonStyle(SkyMSHeaderIconButtonStyle())
        .help(help)
        .accessibilityLabel(Text(help))
        .disabled(disabled)
        .opacity(disabled ? 0.40 : 1)
    }
}

// MARK: - 统一开关

struct SkyMSLookSwitchStyle: ToggleStyle {
    @Environment(\.isEnabled) private var isEnabled
    func makeBody(configuration: Configuration) -> some View {
        HStack(spacing: 8) {
            configuration.label
            Button {
                withAnimation(.easeOut(duration: 0.16)) { configuration.isOn.toggle() }
            } label: {
                ZStack(alignment: configuration.isOn ? .trailing : .leading) {
                    Capsule()
                        .fill(configuration.isOn
                              ? AnyShapeStyle(SkyMSTheme.accentGradient)
                              : AnyShapeStyle(Color.primary.opacity(0.22)))
                    Capsule()
                        .strokeBorder(configuration.isOn ? Color.white.opacity(0.26) : Color.primary.opacity(0.16), lineWidth: 0.8)
                    Circle()
                        .fill(Color.white)
                        .frame(width: 16, height: 16)
                        .shadow(color: Color.black.opacity(0.20), radius: 2, x: 0, y: 1)
                        .padding(2)
                }
                .frame(width: 38, height: 20)
                .contentShape(Capsule())
            }
            .buttonStyle(.plain)
        }
        .opacity(isEnabled ? 1 : 0.5)
    }
}

// MARK: - 同色系渐变数据条

struct SkyMSMiniBar: View {
    var value: Double
    var color: Color = SkyMSTheme.accent
    var height: CGFloat = 6
    var gradient: Bool = true

    var body: some View {
        GeometryReader { geo in
            ZStack(alignment: .leading) {
                RoundedRectangle(cornerRadius: height / 2).fill(Color.primary.opacity(0.08))
                Group {
                    if gradient {
                        RoundedRectangle(cornerRadius: height / 2)
                            .fill(color.skyHueGradient(startPoint: .leading, endPoint: .trailing))
                    } else {
                        RoundedRectangle(cornerRadius: height / 2).fill(color)
                    }
                }
                .frame(width: geo.size.width * min(max(value, 0), 1))
            }
        }
        .frame(height: height)
    }
}
// MARK: - 胶囊标签（对齐 SkyCC Chip）

struct SkyMSChip: View {
    var text: String
    var color: Color = SkyMSTheme.accent
    var filled: Bool = false

    var body: some View {
        Text(text)
            .font(.system(size: 10.5, weight: .semibold))
            .monospacedDigit()
            .foregroundStyle(filled ? Color.white : color)
            .lineLimit(1)
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background {
                if filled {
                    Capsule().fill(color.skyHueGradient(startPoint: .topLeading, endPoint: .bottomTrailing))
                } else {
                    Capsule().fill(color.opacity(0.14))
                }
            }
            .overlay(
                Capsule().strokeBorder(filled ? Color.white.opacity(0.26) : color.opacity(0.30), lineWidth: 0.8)
            )
    }
}

// MARK: - 规范次按钮样式（ButtonStyle 形态，便于在既有 Button 上直接套用）

struct SkyMSSecondaryButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 12, weight: .semibold))
            .foregroundStyle(Color.primary)
            .padding(.horizontal, 10)
            .frame(height: 24)
            .background(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .fill(Color.primary.opacity(0.055))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .strokeBorder(Color.primary.opacity(0.08), lineWidth: 0.8)
            )
            .opacity(isEnabled ? (configuration.isPressed ? 0.78 : 1) : 0.45)
            .scaleEffect(configuration.isPressed ? 0.985 : 1)
            .animation(.easeOut(duration: 0.12), value: configuration.isPressed)
    }
}

// MARK: - 规范输入框样式（替代系统 roundedBorder）

struct SkyMSFieldStyle: TextFieldStyle {
    func _body(configuration: TextField<Self._Label>) -> some View {
        configuration
            .textFieldStyle(.plain)
            .padding(.horizontal, 8)
            .frame(minHeight: 24)
            .background(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .fill(Color.primary.opacity(0.055))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .strokeBorder(Color.primary.opacity(0.08), lineWidth: 0.8)
            )
    }
}

// MARK: - 规范进度条样式（确定进度 → 同色系渐变 MiniBar；不确定 → 系统小转圈）

struct SkyMSProgressStyle: ProgressViewStyle {
    var tint: Color = SkyMSTheme.accent

    func makeBody(configuration: Configuration) -> some View {
        if let fraction = configuration.fractionCompleted {
            SkyMSMiniBar(value: fraction, color: tint, height: 6)
                .animation(.easeOut(duration: 0.15), value: fraction)
        } else {
            ProgressView().progressViewStyle(.circular).controlSize(.small)
        }
    }
}
