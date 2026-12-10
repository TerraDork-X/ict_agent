import UIKit
import AVFoundation
import Vision
import CoreML
import QuartzCore

final class VisionObjectRecognitionViewController: ViewController, AVSpeechSynthesizerDelegate {
    private enum Signal: Int {
        case red, green, countdownGreen, countdownBlank, unknown
        var title: String {
            switch self {
            case .red: return "检测到行人红灯"
            case .green: return "检测到行人绿灯"
            case .countdownGreen: return "检测到行人倒计时状态"
            case .countdownBlank: return "行人倒计时屏为空"
            case .unknown: return "暂时无法确认行人信号灯"
            }
        }
    }

    private let status = UILabel()
    private let metrics = UILabel()
    private let speaker = AVSpeechSynthesizer()
    private var request: VNCoreMLRequest?
    private var lastInference = -Double.infinity
    private var lastResult = -Double.infinity
    private var pending: Signal?
    private var confirmations = 0
    private var spoken: Signal?
    private var watchdog: Timer?
    private var visible = false
    private var requestStarted: CFTimeInterval = 0
    private var currentUtterance: AVSpeechUtterance?

    override func viewDidLoad() {
        super.viewDidLoad()
        status.text = "等待摄像头"
        status.font = .preferredFont(forTextStyle: .title2)
        metrics.font = .monospacedDigitSystemFont(ofSize: 14, weight: .regular)
        let panel = UIStackView(arrangedSubviews: [status, metrics])
        panel.axis = .vertical
        panel.spacing = 6
        panel.backgroundColor = UIColor.systemBackground.withAlphaComponent(0.91)
        panel.isLayoutMarginsRelativeArrangement = true
        panel.layoutMargins = UIEdgeInsets(top: 10, left: 14, bottom: 10, right: 14)
        panel.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(panel)
        NSLayoutConstraint.activate([
            panel.leadingAnchor.constraint(equalTo: view.safeAreaLayoutGuide.leadingAnchor, constant: 12),
            panel.bottomAnchor.constraint(equalTo: view.safeAreaLayoutGuide.bottomAnchor, constant: -12)
        ])
        speaker.delegate = self
        do {
            let vision = try VNCoreMLModel(for: LytNetV1(configuration: MLModelConfiguration()).model)
            let inference = VNCoreMLRequest(model: vision)
            inference.imageCropAndScaleOption = .scaleFill
            request = inference
        } catch {
            cameraMessage("模型加载失败")
        }
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        visible = true
        watchdog = Timer.scheduledTimer(withTimeInterval: 0.2, repeats: true) { [weak self] _ in
            guard let self = self, self.spoken != nil,
                  CACurrentMediaTime() - self.lastResult > 0.9 else { return }
            self.unknown(at: CACurrentMediaTime())
        }
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        visible = false
        watchdog?.invalidate()
        watchdog = nil
        speaker.stopSpeaking(at: .immediate)
        currentUtterance = nil
        pending = nil
        spoken = nil
        confirmations = 0
        lastResult = -.infinity
    }

    override func cameraMessage(_ message: String) { status.text = message }

    override func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                                from connection: AVCaptureConnection) {
        let start = CACurrentMediaTime()
        guard start - lastInference >= 0.20,
              let request = request,
              let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        lastInference = start
        let detected: Signal
        do {
            try VNImageRequestHandler(cvPixelBuffer: buffer, orientation: .up).perform([request])
            let scores = request.results?.compactMap {
                ($0 as? VNCoreMLFeatureValueObservation)?.featureValue.multiArrayValue
            }.first(where: { $0.count == 5 })
            let values = scores.map { array in (0..<5).map { array[$0].doubleValue } } ?? []
            if let best = values.indices.max(by: { values[$0] < values[$1] }), values[best] >= 0.80 {
                detected = Signal(rawValue: best) ?? .unknown
            } else { detected = .unknown }
        } catch { detected = .unknown }
        let duration = (CACurrentMediaTime() - start) * 1000
        DispatchQueue.main.async { [weak self] in
            guard let self = self, self.visible, CACurrentMediaTime() - start < 0.9 else { return }
            self.metrics.text = String(format: "识别 %.0f ms", duration)
            self.observe(detected, at: start)
        }
    }

    private func observe(_ state: Signal, at start: CFTimeInterval) {
        lastResult = CACurrentMediaTime()
        if state == .unknown {
            unknown(at: start)
            return
        }
        confirmations = state == pending ? confirmations + 1 : 1
        pending = state
        if confirmations >= 2 { announce(state, at: start) }
    }

    private func unknown(at start: CFTimeInterval) {
        pending = nil
        confirmations = 0
        announce(.unknown, at: start)
    }

    private func announce(_ state: Signal, at start: CFTimeInterval) {
        guard spoken != state else { return }
        spoken = state
        status.text = state.title
        speaker.stopSpeaking(at: .immediate)
        let phrase = AVSpeechUtterance(string: state.title)
        phrase.voice = AVSpeechSynthesisVoice(language: "zh-CN")
        currentUtterance = phrase
        requestStarted = start
        speaker.speak(phrase)
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didStart utterance: AVSpeechUtterance) {
        guard currentUtterance === utterance else { return }
        let milliseconds = (CACurrentMediaTime() - requestStarted) * 1000
        print(String(format: "inference-to-speech-callback %.1f ms", milliseconds))
    }
}
