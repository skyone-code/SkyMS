import SwiftUI
import AppKit

struct SVCToolsView: View {
    @Environment(Backend.self) private var backend
    @State var sliceIn = ""
    @State var sliceOut = SVC_DATASET_DIR
    @State var maxSec = "30"
    @State var minSec = "10"
    @State var minSil = "0.5"
    @State var maxKept = "0.1"

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    sliceSection
                }
                .padding(16)
            }
            .skyMSPageHeader(title: "小工具", sub: "智能音频切片", icon: "wrench.and.screwdriver") {
                TaskStopButton()
            }
            RunProgress().padding(.horizontal, 16)
            CompactLog().padding(.horizontal, 16).padding(.bottom, 12)
        }
        .onAppear {
            DispatchQueue.main.async { NSApp.keyWindow?.makeFirstResponder(nil) }
        }
    }

    var sliceSection: some View {
        SectionBox("智能音频切片") {
            CompactRow("输入音频") {
                TextField("选择待切片的音频文件", text: $sliceIn).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 140, maxWidth: 360)
                SkyMSSecondaryButton(title: "文件…") { if let p = pickFile(types: ["wav","flac","mp3","m4a","aac","ogg"], startDir: SVC_INPUT_DIR) { sliceIn = p } }.fixedSize()
            }
            CompactRow("输出目录") {
                TextField("", text: $sliceOut).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 140, maxWidth: 360)
                SkyMSSecondaryButton(title: "选择文件夹…") { if let p = pickFolder(startDir: sliceOut) { sliceOut = p } }.fixedSize()
                SkyMSSecondaryButton(title: "在访达打开") { NSWorkspace.shared.open(URL(fileURLWithPath: sliceOut)) }.fixedSize()
                SkyMSSecondaryButton(title: "恢复默认") { sliceOut = SVC_DATASET_DIR }.disabled(sliceOut == SVC_DATASET_DIR).fixedSize()
            }
            TwoCol {
                CompactRow("最大时长（秒）") { TextField("", text: $maxSec).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                CompactRow("最小时长（秒）") { TextField("", text: $minSec).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                CompactRow("最短静音（秒）") { TextField("", text: $minSil).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
                CompactRow("保留静音（秒）") { TextField("", text: $maxKept).textFieldStyle(SkyMSFieldStyle()).frame(minWidth: 90, maxWidth: 260) }
            }
            HStack {
                Spacer()
                Button("开始切片") {
                    backend.run("./svc-macos", [ROOT + "/app-src/svc_bridge.py", "slice", bridgeJSON(["input":sliceIn,"output":sliceOut,"max_sec":maxSec,"min_sec":minSec,"min_silence":minSil,"max_silence_kept":maxKept])])
                }.buttonStyle(SkyMSPrimaryButtonStyle()).disabled(backend.running || sliceIn.isEmpty)
            }
        }
    }
}
