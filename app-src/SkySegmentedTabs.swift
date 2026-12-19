import SwiftUI

// MARK: - 统一胶囊式分段标签
// 替换系统灰色 segmented Picker：蓝紫渐变选中胶囊 + 半透轨道 + 图标文字，
// 空间不足时自动降级（去图标 → 收紧内边距），始终保持单行不换列。

struct SkySegmentedTabItem: Identifiable, Hashable {
    let id: String
    let title: String
    let icon: String

    init(_ id: String, _ title: String, icon: String = "") {
        self.id = id
        self.title = title
        self.icon = icon
    }
}

private struct SkySegPressStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? 0.96 : 1)
            .animation(.easeOut(duration: 0.12), value: configuration.isPressed)
    }
}

struct SkySegmentedTabs: View {
    @Binding var selection: String
    let items: [SkySegmentedTabItem]
    var compact = false

    @Environment(\.colorScheme) private var colorScheme
    @Namespace private var ns
    @State private var hoveredID: String?

    private var isDark: Bool { colorScheme == .dark }
    private var trayRadius: CGFloat { compact ? 11 : 13 }
    private var pillRadius: CGFloat { compact ? 8 : 9 }

    var body: some View {
        ViewThatFits(in: .horizontal) {
            row(showIcons: true, dense: false)
            row(showIcons: false, dense: false)
            row(showIcons: false, dense: true)
        }
        .padding(compact ? 3 : 4)
        .background(
            RoundedRectangle(cornerRadius: trayRadius, style: .continuous)
                .fill((isDark ? Color.white : Color.black).opacity(isDark ? 0.048 : 0.04))
        )
        .overlay(
            RoundedRectangle(cornerRadius: trayRadius, style: .continuous)
                .strokeBorder((isDark ? Color.white : Color.black).opacity(0.09), lineWidth: 0.8)
        )
    }

    private func row(showIcons: Bool, dense: Bool) -> some View {
        HStack(spacing: compact ? 1 : 2) {
            ForEach(items) { item in
                tab(item, showIcons: showIcons, dense: dense)
            }
        }
    }

    private func tab(_ item: SkySegmentedTabItem, showIcons: Bool, dense: Bool) -> some View {
        let on = selection == item.id
        let showIcon = showIcons && !item.icon.isEmpty
        let fontSize: CGFloat = compact ? (dense ? 11 : 12) : (dense ? 12 : 13)
        let iconSize: CGFloat = compact ? (dense ? 10 : 11) : (dense ? 11 : 12.5)
        let hPad: CGFloat = compact ? (dense ? 8 : 11) : (dense ? 10 : 14)
        let height: CGFloat = compact ? (dense ? 24 : 26) : (dense ? 28 : 30)
        let textColor: Color = on
            ? .white
            : (isDark ? Color.white : Color.black).opacity(isDark ? 0.62 : 0.58)

        return Button {
            guard selection != item.id else { return }
            withAnimation(.easeOut(duration: 0.2)) { selection = item.id }
        } label: {
            HStack(spacing: compact ? 5 : 6) {
                if showIcon {
                    Image(systemName: item.icon)
                        .font(.system(size: iconSize, weight: .semibold))
                }
                Text(item.title)
                    .font(.system(size: fontSize, weight: on ? .semibold : .medium))
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
                    .fixedSize(horizontal: true, vertical: false)
            }
            .foregroundStyle(textColor)
            .padding(.horizontal, hPad)
            .frame(height: height)
            .background {
                ZStack {
                    if !on && hoveredID == item.id {
                        RoundedRectangle(cornerRadius: pillRadius, style: .continuous)
                            .fill((isDark ? Color.white : Color.black).opacity(0.05))
                    }
                    if on {
                        RoundedRectangle(cornerRadius: pillRadius, style: .continuous)
                            .fill(LinearGradient(
                                colors: [Color(hex: 0x4F8AFF), Color(hex: 0x7B5CFF)],
                                startPoint: .topLeading, endPoint: .bottomTrailing))
                            .overlay(
                                RoundedRectangle(cornerRadius: pillRadius, style: .continuous)
                                    .strokeBorder(Color.white.opacity(0.26), lineWidth: 0.7)
                            )
                            .shadow(color: Color(hex: 0x5B6CFF).opacity(0.42), radius: 9, x: 0, y: 4)
                            .matchedGeometryEffect(id: "skySegSelection", in: ns)
                    }
                }
            }
            .contentShape(RoundedRectangle(cornerRadius: pillRadius, style: .continuous))
        }
        .buttonStyle(SkySegPressStyle())
        .onHover { inside in
            if inside { hoveredID = item.id }
            else if hoveredID == item.id { hoveredID = nil }
        }
        .accessibilityLabel(item.title)
        .accessibilityAddTraits(on ? .isSelected : [])
    }
}