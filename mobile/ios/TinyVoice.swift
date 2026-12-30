import Foundation
import AVFoundation

/// Minimal iOS live voice-to-type wrapper around libtinyvoice.a (Telegram TinyASR .tzf).
/// Link with `include/tinyasr.h` in your bridging header and `libtinyvoice.a`.
public final class TinyVoiceEngine {
    private var model: OpaquePointer?
    private var session: OpaquePointer?
    private let audioEngine = AVAudioEngine()
    private let targetFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                             sampleRate: 16000, channels: 1, interleaved: false)!

    public init?(modelPath: String, perfCores: UInt32 = 2) {
        var err = [CChar](repeating: 0, count: 512)
        guard let m = tinyasr_load_file(modelPath, nil, &err, err.count) else {
            return nil
        }
        tinyasr_set_threads(m, max(1, perfCores))
        self.model = m
    }

    deinit {
        stop()
        if let m = model { tinyasr_free(m) }
    }

    public func start(lang: String = "en", beam: UInt32 = 4, onEvent: @escaping (String, Bool) -> Void) -> Bool {
        guard let m = model else { return false }
        var err = [CChar](repeating: 0, count: 512)
        guard let s = tinyasr_session_new(m, lang, nil, beam, 0, &err, err.count) else {
            return false
        }
        tinyvoice_session_set_instant(s, 80)
        tinyvoice_session_set_vad_skip(s, 1)
        self.session = s

        let input = audioEngine.inputNode
        let hwFormat = input.outputFormat(forBus: 0)
        guard let converter = AVAudioConverter(from: hwFormat, to: targetFormat) else {
            return false
        }

        input.installTap(onBus: 0, bufferSize: 1280, format: hwFormat) { [weak self] buf, _ in
            guard let self = self, let s = self.session else { return }
            let cap = AVAudioFrameCount(Double(buf.frameLength) * 16000.0 / hwFormat.sampleRate) + 16
            guard let outBuf = AVAudioPCMBuffer(pcmFormat: self.targetFormat, frameCapacity: cap) else { return }
            var done = false
            converter.convert(to: outBuf, error: nil) { _, status in
                if done { status.pointee = .noDataNow; return nil }
                done = true; status.pointee = .haveData; return buf
            }
            if let ch = outBuf.floatChannelData?[0], outBuf.frameLength > 0,
               let ev = tinyasr_session_push(s, ch, Int(outBuf.frameLength)) {
                let str = String(cString: ev)
                if str != "[]" { onEvent(str, false) }
            }
        }
        audioEngine.prepare()
        return (try? audioEngine.start()) != nil
    }

    public func stop(onFinal: ((String) -> Void)? = nil) {
        audioEngine.inputNode.removeTap(onBus: 0)
        audioEngine.stop()
        if let s = session {
            if let fin = tinyasr_session_finish(s) {
                onFinal?(String(cString: fin))
            }
            tinyasr_session_free(s)
            session = nil
        }
    }
}
