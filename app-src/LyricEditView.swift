import SwiftUI
import AppKit

struct LyricEditView: View {
    @Environment(Backend.self) private var backend
    @EnvironmentObject var store: MSSTStore
    @State var audio = ""
    @State var outputDir = WORKSPACE + "/output/conversion/lyric_edit"
    @State var refText = ""
    @State var targetText = ""
    @State var nfeStep = "16"
    @State var cfgStrength = "3.0"
    @State var seed = ""
    @State var chunkSeconds = "16"
    @State var vocalGain = "1.0"
    @State var outputs: [String] = []
    @State var infoMsg = ""
    @State var showAdvanced = false
    @AppStorage("lyric.sep_engine") var sepEngine = "builtin"
    @AppStorage("lyric.sep_model") var sepModel = "mel_band_roformer_vocals_becruily.ckpt"
    @State var vocalFile = ""
    @State var accompFile = ""

    var sepModelOptions: [(String, String)] {
        if sepEngine == "msst" {
            let keys = store.vocal.keys.filter { !$0.isEmpty && $0 != "None" }.sorted()
            return keys.map { ($0, $0) }
        }
        if sepEngine == "pymss" {
            let all = Set(store.vocal.keys).union(store.kara.keys).union(store.reverb.keys).union(store.other.keys)
            return all.filter { !$0.isEmpty && $0 != "None" }.sorted().map { ($0, $0) }
        }
        return []
    }

    var sepHelp: String {
        switch sepEngine {
        case "msst", "pymss":
            return "先由 \(sepEngine == "msst" ? "MSST" : "PyMSS") 单级人声模型分离人声与伴奏，再改词并混回同一次分离出的伴奏；旋律与节奏保持不变。"
        case "existing":
            return "直接使用已分离好的人声进行改词；填写伴奏后会与改词后的人声混合，输出完整歌曲。"
        default:
            return "原曲可以是完整歌曲：程序会自动分离人声与伴奏，只改唱词部分，再把新的人声和原伴奏混回去；旋律与节奏保持不变。"
        }
    }

    var hasSource: Bool { sepEngine == "existing" ? !vocalFile.trimmingCharacters(in: .whitespaces).isEmpty : !audio.trimmingCharacters(in: .whitespaces).isEmpty }
    var canRun: Bool {
        if backend.running || !hasSource { return false }
        if (sepEngine == "msst" || sepEngine == "pymss") && sepModel.isEmpty { return false }
        return !refText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && !targetText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    func ensureSepModel() {
        guard sepEngine == "msst" || sepEngine == "pymss" else { return }
        let keys = sepModelOptions.map { $0.0 }
        if !keys.contains(sepModel) {
            let pref = sepEngine == "msst"
                ? ["mel_band_roformer_vocals_becruily.ckpt", "mel_band_roformer_kim.ckpt"]
                : ["mel_band_roformer_vocals_becruily.ckpt", "MelBandRoformer_kim.ckpt"]
            sepModel = pref.first(where: { keys.contains($0) }) ?? keys.first ?? ""
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ScrollView {
                VStack(spacing: 10) {
                    SectionBox("输入与输出") {
                        CompactRow("分离方式") {
                            FixedPicker(options: [
                                ("builtin", "内置分离（MelBandRoformer）"),
                                ("msst", "MSST 分离"),
                                ("pymss", "PyMSS 分离"),
                                ("existing", "使用已有分离结果")
                            ], selection: $sepEngine, width: 330, onChange: { _ in ensureSepModel() })
                        }
                        if sepEngine == "msst" || sepEngine == "pymss" {
                            CompactRow("分离模型") {
                                FixedPicker(options: sepModelOptions, selection: $sepModel, width: 330)
                                Text(sepEngine == "msst" ? "单级人声模型" : "单级人声模型（复用 MSST 权重）")
                                    .font(.caption).foregroundColor(.secondary)
                            }
                        }
                        if sepEngine == "existing" {
                            CompactRow("人声文件") {
                                TextField("选择已分离的人声文件", text: $vocalFile).textFieldStyle(.roundedBorder).frame(minWidth: 140, maxWidth: 360)
                                Button("文件…") { if let p = pickFile(types: ["wav","flac","mp3","m4a","aac","ogg"], startDir: SVC_INPUT_DIR) { vocalFile = p } }.fixedSize()
                                if !vocalFile.isEmpty { Button("清除") { vocalFile = "" }.buttonStyle(.link) }
                            }
                            CompactRow("伴奏文件") {
                                TextField("可选：选择已分离的伴奏", text: $accompFile).textFieldStyle(.roundedBorder).frame(minWidth: 140, maxWidth: 360)
                                Button("文件…") { if let p = pickFile(types: ["wav","flac","mp3","m4a","aac","ogg"], startDir: SVC_INPUT_DIR) { accompFile = p } }.fixedSize()
                                if !accompFile.isEmpty { Button("清除") { accompFile = "" }.buttonStyle(.link) }
                            }
                        } else {
                            CompactRow("原曲音频") {
                                TextField("选择要改词的歌曲", text: $audio).textFieldStyle(.roundedBorder).frame(minWidth: 140, maxWidth: 360)
                                Button("文件…") { if let p = pickFile(types: ["wav","flac","mp3","m4a","aac","ogg"], startDir: SVC_INPUT_DIR) { audio = p } }.fixedSize()
                                if !audio.isEmpty { Button("清除") { audio = "" }.buttonStyle(.link) }
                            }
                        }
                        CompactRow("输出目录") {
                            TextField("", text: $outputDir).textFieldStyle(.roundedBorder).frame(minWidth: 140, maxWidth: 360)
                            Button("选择文件夹…") { if let p = pickFolder(startDir: outputDir) { outputDir = p } }.fixedSize()
                            Button("在访达打开") { NSWorkspace.shared.open(URL(fileURLWithPath: outputDir)) }.fixedSize()
                            Button("恢复默认") { outputDir = WORKSPACE + "/output/conversion/lyric_edit" }.disabled(outputDir == WORKSPACE + "/output/conversion/lyric_edit").fixedSize()
                        }
                        Text(sepHelp)
                            .font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                    }

                    SectionBox("歌词") {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(spacing: 6) {
                                Text("原歌词").font(.callout).foregroundColor(.secondary)
                                Spacer()
                                Text("每句一行，或用 | 分隔").font(.caption).foregroundColor(.secondary)
                            }
                            TextEditor(text: $refText)
                                .font(.callout)
                                .scrollContentBackground(.hidden)
                                .padding(6)
                                .frame(minHeight: 96, maxHeight: 130)
                                .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(Color(nsColor: .textBackgroundColor).opacity(0.55)))
                                .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(Color(nsColor: .separatorColor).opacity(0.35), lineWidth: 0.8))
                                .overlay(alignment: .topLeading) {
                                    if refText.isEmpty {
                                        Text("粘贴原曲歌词，或按句用 | 分隔")
                                            .font(.callout).foregroundColor(.secondary.opacity(0.6))
                                            .padding(.horizontal, 11).padding(.vertical, 10).allowsHitTesting(false)
                                    }
                                }
                        }
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(spacing: 6) {
                                Text("新歌词").font(.callout).foregroundColor(.secondary)
                                Spacer()
                                Text("按原曲字数/时长比例分段改写").font(.caption).foregroundColor(.secondary)
                            }
                            TextEditor(text: $targetText)
                                .font(.callout)
                                .scrollContentBackground(.hidden)
                                .padding(6)
                                .frame(minHeight: 96, maxHeight: 130)
                                .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(Color(nsColor: .textBackgroundColor).opacity(0.55)))
                                .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(Color(nsColor: .separatorColor).opacity(0.35), lineWidth: 0.8))
                                .overlay(alignment: .topLeading) {
                                    if targetText.isEmpty {
                                        Text("输入要替换的新歌词，行数尽量与原歌词对应")
                                            .font(.callout).foregroundColor(.secondary.opacity(0.6))
                                            .padding(.horizontal, 11).padding(.vertical, 10).allowsHitTesting(false)
                                    }
                                }
                        }
                        Text("建议新歌词与原歌词保持相近的音节数、句式和押韵；段落太多或太少时，程序会按时间比例自动分配到各段。")
                            .font(.caption).foregroundColor(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                    }

                    VStack(alignment: .leading, spacing: 0) {
                        Button {
                            showAdvanced.toggle()
                        } label: {
                            HStack(spacing: 8) {
                                Image(systemName: "chevron.right")
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(.secondary)
                                    .rotationEffect(.degrees(showAdvanced ? 90 : 0))
                                Image(systemName: "slider.horizontal.3")
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(SkyMSTheme.accent)
                                Text("高级设置").font(.callout.weight(.semibold)).foregroundStyle(.primary)
                                Text("一般不动")
                                    .font(.caption2.weight(.medium))
                                    .foregroundStyle(.secondary)
                                    .padding(.horizontal, 7).padding(.vertical, 2)
                                    .background(Capsule().fill(Color.primary.opacity(0.07)))
                                Spacer()
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        if showAdvanced {
                            Divider().padding(.vertical, 10)
                            Text("显卡显存 8GB 时保持 16 秒分块；推理步数 8 更快，32 质量更高")
                                .font(.caption).foregroundColor(.secondary)
                                .padding(.bottom, 8)
                            TwoCol {
                                CompactRow("推理步数") { TextField("16", text: $nfeStep).textFieldStyle(.roundedBorder).frame(minWidth: 90, maxWidth: 180) }
                                CompactRow("CFG 强度") { TextField("3.0", text: $cfgStrength).textFieldStyle(.roundedBorder).frame(minWidth: 90, maxWidth: 180) }
                                CompactRow("随机种子") { TextField("留空随机", text: $seed).textFieldStyle(.roundedBorder).frame(minWidth: 90, maxWidth: 180) }
                                CompactRow("分块秒数") { TextField("16", text: $chunkSeconds).textFieldStyle(.roundedBorder).frame(minWidth: 90, maxWidth: 180) }
                                CompactRow("人声增益") { TextField("1.0", text: $vocalGain).textFieldStyle(.roundedBorder).frame(minWidth: 90, maxWidth: 180) }
                            }
                        }
                    }
                    .padding(.horizontal, 16).padding(.vertical, 14)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .skyMSCard()

                    if !outputs.isEmpty {
                        SectionBox("输出结果") {
                            ForEach(outputs, id: \.self) { p in
                                HStack(spacing: 8) {
                                    Image(systemName: "music.note").font(.subheadline).foregroundColor(.accentColor)
                                    Text((p as NSString).lastPathComponent).font(.callout).lineLimit(1)
                                    Spacer()
                                    Button("打开") { NSWorkspace.shared.open(URL(fileURLWithPath: p)) }
                                    OpenPathButton(path: p, title: "在访达显示")
                                }
                            }
                            if !infoMsg.isEmpty {
                                Text(infoMsg).font(.caption).foregroundColor(.secondary)
                            }
                        }
                    }
                }
                .padding(16)
            }
            .skyMSPageHeader(title: "歌曲改词", sub: "保留原曲旋律与演唱，只替换歌词重唱", icon: "text.quote") {
                if let first = outputs.first { OpenPathButton(path: first, title: "打开结果") }
                if backend.running {
                    TaskStopButton()
                } else {
                    Button("开始改词") { runLyricEdit() }
                        .buttonStyle(SkyMSPrimaryButtonStyle())
                        .keyboardShortcut(.return)
                        .disabled(!canRun)
                }
            }
            RunProgress().padding(.horizontal, 16)
            CompactLog().padding(.horizontal, 16).padding(.bottom, 12)
        }
        .onAppear {
            try? FileManager.default.createDirectory(atPath: outputDir, withIntermediateDirectories: true)
            ensureWorkspace()
            store.load()
            ensureSepModel()
        }
    }

    func runLyricEdit() {
        var payload: [String: Any] = [
            "input": audio,
            "output_dir": outputDir,
            "ref_text": refText,
            "target_text": targetText,
            "nfe_step": Int(nfeStep) ?? 16,
            "cfg_strength": Double(cfgStrength) ?? 3.0,
            "chunk_seconds": Double(chunkSeconds) ?? 16.0,
            "vocal_gain": Double(vocalGain) ?? 1.0,
            "separation_engine": sepEngine,
            "separation_model": sepModel
        ]
        if sepEngine == "existing" {
            payload["vocal_path"] = vocalFile
            payload["accompaniment_path"] = accompFile
        }
        if let s = Int(seed) { payload["seed"] = s }
        outputs = []
        infoMsg = ""
        backend.run("./lyric-edit", [ROOT + "/app-src/lyric_edit_bridge.py", "run", bridgeJSON(payload)]) { code in
            if let arr = backend.lastJSON["outputs"] as? [String] { outputs = arr }
            if let err = backend.lastJSON["error"] as? String, !err.isEmpty {
                infoMsg = err
            } else if code == 0 {
                let chunks = backend.lastJSON["chunks"] as? Int ?? 0
                let secs = backend.lastJSON["total_seconds"] as? Double ?? 0
                infoMsg = "完成：" + String(format: "%.1f 秒", secs) + (chunks > 1 ? "，分 \(chunks) 段推理" : "")
            }
        }
    }
}
