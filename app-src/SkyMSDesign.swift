import SwiftUI
import AppKit

// MARK: - Sky MS 视觉主题
// 统一强调色、渐变、卡片与主按钮样式；不改动任何功能逻辑。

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

// MARK: - 卡片

struct SkyMSCardModifier: ViewModifier {
    @Environment(\.colorScheme) private var colorScheme

    func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: 16, style: .continuous)
        let isDark = colorScheme == .dark
        content
            .background(
                ZStack {
                    shape.fill(
                        LinearGradient(
                            colors: [
                                Color(nsColor: .controlBackgroundColor).opacity(isDark ? 0.70 : 0.84),
                                Color(nsColor: .controlBackgroundColor).opacity(isDark ? 0.46 : 0.68)
                            ],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    )
                    shape.fill(
                        LinearGradient(
                            colors: [
                                Color.white.opacity(isDark ? 0.045 : 0.30),
                                Color.white.opacity(0.0)
                            ],
                            startPoint: .topLeading,
                            endPoint: .center
                        )
                    )
                }
            )
            .overlay(
                shape.strokeBorder(
                    LinearGradient(
                        colors: [
                            Color.white.opacity(isDark ? 0.17 : 0.90),
                            Color.white.opacity(isDark ? 0.04 : 0.30)
                        ],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    ),
                    lineWidth: 0.8
                )
                .allowsHitTesting(false)
            )
            .shadow(color: Color.black.opacity(isDark ? 0.20 : 0.07), radius: 10, x: 0, y: 4)
    }
}

extension View {
    /// 统一的半透卡片底、描边与柔和阴影。
    func skyMSCard() -> some View {
        modifier(SkyMSCardModifier())
    }

}

// MARK: - 主按钮

struct SkyMSPrimaryButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.callout.weight(.semibold))
            .foregroundStyle(.white)
            .padding(.horizontal, 14)
            .padding(.vertical, 7)
            .background(
                RoundedRectangle(cornerRadius: 9, style: .continuous)
                    .fill(SkyMSTheme.accentGradient)
                    .opacity(isEnabled ? 1 : 0.42)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 9, style: .continuous)
                    .strokeBorder(
                        LinearGradient(
                            colors: [Color.white.opacity(0.40), Color.white.opacity(0.05)],
                            startPoint: .top,
                            endPoint: .bottom
                        ),
                        lineWidth: 0.7
                    )
            )
            .shadow(color: SkyMSTheme.accent.opacity(isEnabled ? 0.38 : 0), radius: 8, x: 0, y: 3)
            .opacity(configuration.isPressed ? 0.82 : 1)
            .scaleEffect(configuration.isPressed ? 0.985 : 1)
            .animation(.easeOut(duration: 0.12), value: configuration.isPressed)
    }
}
// MARK: - 多选模式切换按钮

struct SkyMSToggleChipStyle: ButtonStyle {
    let active: Bool
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.callout.weight(.medium))
            .foregroundStyle(active ? Color.white : Color.primary)
            .padding(.horizontal, 11)
            .padding(.vertical, 6)
            .background {
                if active {
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .fill(SkyMSTheme.accentGradient)
                } else {
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .fill(Color.primary.opacity(0.07))
                }
            }
            .overlay(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .strokeBorder(active ? Color.white.opacity(0.28) : Color.primary.opacity(0.10), lineWidth: 0.7)
            )
            .opacity(isEnabled ? (configuration.isPressed ? 0.80 : 1) : 0.45)
            .scaleEffect(configuration.isPressed ? 0.985 : 1)
            .animation(.easeOut(duration: 0.12), value: configuration.isPressed)
    }
}

// MARK: - 页头图标按钮

struct SkyMSRefreshButton: View {
    var help: String = "刷新"
    var disabled: Bool = false
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: "arrow.clockwise")
                .font(.system(size: 15, weight: .semibold))
                .foregroundStyle(SkyMSTheme.accent)
                .frame(width: 26, height: 26)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(help)
        .accessibilityLabel(Text(help))
        .disabled(disabled)
        .opacity(disabled ? 0.40 : 1)
    }
}
